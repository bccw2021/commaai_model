"""Learn patch reliability, shift logits and causal time filtering from calibrated camera correlations."""

import torch
from springbok.teacher import past
from torch import nn
from torch.nn import functional as F

from .cost import BINS, COLS, ROWS, rotation, unpack


def reflection(obs):
    # Horizontal reflection changes du, the epipolar normal and left/right template order.
    points, volume = unpack(obs)
    points = points.unflatten(-2, (2, ROWS, COLS)).flip(-2).flatten(-4, -2)
    points = points * points.new_tensor([1, -1, -1, 1, -1, 1])
    volume = volume.unflatten(-2, (3, 2)).flip(-2)
    return torch.cat([points.flatten(-2), volume.flatten(-3)], -1)


def shifted(x):
    return 0.60 * x + 0.27 * past(x, 1) + 0.13 * past(x, 2)


def smooth_distance(logits):
    ix = torch.arange(BINS, device=logits.device, dtype=logits.dtype)
    # Local expectation keeps weak, distant peaks from averaging into a spurious speed.
    best = logits.argmax(-1, keepdim=True)
    local = logits.masked_fill((ix - best).abs() > 3, -10000.0)
    return (local.softmax(-1) * ix).sum(-1) * 0.625


def measurements(v, w, conf):
    return torch.stack(
        [
            v / 15 - 1,
            w * 8,
            (w * v).clamp(-5, 5),
            (v - past(v, 1)).clamp(-3, 3),
            (v - past(v, 3)).clamp(-3, 3),
            (v - past(v, 5)).clamp(-4, 4),
            ((w - past(w, 1)) * 10).clamp(-2, 2),
            ((w - past(w, 3)) * 8).clamp(-2, 2),
            conf,
            (v < 1).float(),
        ],
        -1,
    )


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.reliable = nn.Sequential(
            nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 16), nn.SiLU(), nn.Linear(16, 1)
        )
        self.shifts = nn.Sequential(
            nn.Conv1d(36, 48, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(48, 32, 7, padding=3),
            nn.SiLU(),
            nn.Conv1d(32, 1, 3, padding=1),
        )
        self.filter = nn.Sequential(
            nn.Linear(40, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3)
        )
        for block in (self.reliable, self.shifts, self.filter):
            nn.init.normal_(block[-1].weight, std=0.004)
            nn.init.zeros_(block[-1].bias)
        coord = torch.linspace(-1, 1, COLS).repeat(2, ROWS, 1)
        row = torch.linspace(-1, 1, ROWS)[None, :, None].expand_as(coord)
        scale = torch.arange(2)[:, None, None].expand_as(coord)
        self.register_buffer("coords", torch.stack([coord.abs(), row, scale], -1).flatten(0, 2))

    def forward(self, obs, fixed=False):
        with torch.autocast(obs.device.type, enabled=False):
            pts, vol = unpack(obs.float())
            yaw, pitch = rotation(pts)
            w0 = yaw * 5
            if not fixed:
                a, b, z, q, dx, dy = pts.unbind(-1)
                err = (z - 455 * (yaw[..., None] * a + pitch[..., None] * b)).abs()
                local = torch.stack(
                    [a.abs(), b.abs(), z.abs() / 8, q * 6, dx.abs() / 8, dy.abs() / 5, err.clamp_max(6)], -1
                )
                xx = torch.cat([local, self.coords.expand(*local.shape[:-1], 3)], -1)
                weights = (self.reliable(xx).squeeze(-1).clamp(-4, 4)).exp()
                w0 = rotation(pts, weights)[0] * 5
            evidence = shifted(vol).mean(-2)
            logits = 45 * evidence
            if not fixed:
                # Shared weights across the 73 speed bins. Raw responses and narrow peak maps.
                volume = torch.cat([vol, past(vol, 1), past(vol, 2)], -2)
                prob = (volume * 25).softmax(-1)
                features = torch.cat([volume * 3, prob], -2)
                logits = logits + self.shifts(features.flatten(0, 1)).view_as(logits)
            v0 = smooth_distance(logits)
            confidence = evidence.amax(-1)
            base = measurements(v0, w0, confidence)
            speed, turn, accel = v0, w0, torch.zeros_like(v0)
            if not fixed:
                context = torch.cat([base, past(base, 1), past(base, 2), past(base, 4)], -1)
                dv, dw, da = self.filter(context).unbind(-1)
                speed = (v0 + 3 * torch.tanh(dv)).clamp(0, 46)
                turn = w0 + 0.035 * torch.tanh(dw)
                accel = 3 * torch.tanh(da)
            return dict(
                speed=speed,
                yaw=turn,
                accel=accel,
                logits=logits,
                features=measurements(speed, turn, confidence),
            )


def supervision(out, y):
    v, w, a = y[..., 0, 3], y[..., 0, 14], y[..., 0, 6]
    grid = torch.arange(BINS, device=v.device) * 0.625
    soft = (-0.5 * ((v[..., None] - grid) / 1.1).square()).softmax(-1)
    loss_class = -(soft * out["logits"].log_softmax(-1)).sum(-1).mean()
    loss_v = F.smooth_l1_loss(out["speed"], v, beta=0.6)
    loss_w = F.smooth_l1_loss(out["yaw"] * 40, w * 40, beta=0.25)
    loss_a = F.smooth_l1_loss(out["accel"], a, beta=0.25)
    return 0.24 * loss_class + loss_v + 1.5 * loss_w + 0.7 * loss_a
