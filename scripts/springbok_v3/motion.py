"""Causal speed, acceleration, yaw rate and an error scale. No trajectory labels in forward."""

import torch
from springbok.teacher import past
from springbok_match.cost import rotation, unpack
from springbok_match.history import track
from torch import nn

MODES = ("geometry", "pose", "fusion")


def geom_features(adjacent, extra):
    """Project 3 time gaps onto the same velocity axis, with no out-of-window history."""
    pts, vol = unpack(adjacent)
    yaw, pitch = rotation(pts)
    v, a = track(adjacent)
    fields = [v, 5 * yaw, a, pitch * 100, pts[..., 3].mean(-1) * 6, (v - past(v, 1)), (v - past(v, 4)) * 0.5]
    bins = torch.arange(73, device=v.device)
    t = torch.arange(v.shape[1], device=v.device)
    for gap, scores in enumerate((vol, extra[:, :, 0], extra[:, :, 1]), 1):
        # The first gap-1 tokens must not see frames preceding this 2 s window.
        valid = (t >= gap - 1) & (v < 44.5 / gap)
        grid = bins * (0.625 / gap)
        delta = grid - v[..., None]
        average = scores.mean(-2)
        logits = average * 50.0 - 0.5 * (delta / 1.75).square()
        prob = logits.softmax(-1)
        offset = (prob * delta).sum(-1)
        spread = (prob * (delta - offset[..., None]).square()).sum(-1).sqrt()
        alignment = (scores * prob.unsqueeze(-2)).sum(-1)
        features = [
            offset,
            spread,
            average.amax(-1),
            alignment.std(-1),
            *(alignment.unflatten(-1, (3, 2)).mean(-1).unbind(-1)),
        ]
        fields += [torch.where(valid, x, 0.0) for x in features]
    return torch.stack(fields, -1)


def pose_features(pose):
    v, yaw = pose[..., 0], pose[..., 5]
    return torch.stack(
        [
            v,
            yaw,
            pose[..., 6],
            pose[..., 11],
            v - past(v, 1),
            v - past(v, 3),
            v - past(v, 5),
            (yaw - past(yaw, 1)) * 20,
        ],
        -1,
    )


def features(adjacent, extra, pose):
    return torch.cat([geom_features(adjacent, extra), pose_features(pose)], -1)


def inputs(raw, mode):
    g, p = raw[..., :-8], raw[..., -8:]
    if mode == "geometry":
        return g
    if mode == "pose":
        return p
    assert mode == "fusion"
    gap = (g[..., :1] - p[..., :1]).clamp(-4, 4)
    return torch.cat([g, gap, p], -1)


class Odometry(nn.Module):
    """A shared per-time embedding and a causal GRU with bounded physical corrections."""

    def __init__(self, mode, width):
        super().__init__()
        self.mode = mode
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.embed = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Dropout(0.1))
        self.gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, 7)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def standardize(self, x):
        self.center.copy_(x.mean((0, 1)))
        self.scale.copy_(x.std((0, 1)).clamp_min(0.0005))

    def forward(self, x):
        z = self.embed(((x - self.center) / self.scale).clamp(-4, 4))
        h, _ = self.gru(z)
        dh, mix, dv, da, dw, logb, smooth = self.head(h).unbind(-1)
        acc = 4 * torch.tanh(da)
        # Only an effective projection scale is observable. No per-clip calibration parameters.
        if self.mode != "pose":
            height = 1.35 * (1 + 0.25 * dh.tanh())
            road = x[..., 0] * (height / 1.35)
        if self.mode == "geometry":
            speed, yaw = road, x[..., 1]
            speed = speed + 1.5 * dv.tanh()
            yaw = yaw + 0.045 * dw.tanh()
        else:
            raw, yaw = x[..., -8], x[..., -7]
            filt = 0.5 * raw + 0.30 * past(raw, 1) + 0.20 * past(raw, 2)
            weight = (smooth + 1.0).sigmoid()
            speed = raw + weight * (filt - raw) + (0.1 + 0.14 * weight) * acc
            if self.mode == "fusion":
                gate = (mix - 2.0).sigmoid()
                speed = speed + gate * (road - speed).clamp(-2.0, 2.0)
            speed = speed + 0.5 * dv.tanh()
            yaw = yaw + 0.01 * dw.tanh()
        out = {"speed": speed.clamp(0, 46), "accel": acc, "yaw": yaw, "logb": (logb - 0.7).clamp(-3, 2)}
        if self.mode != "pose":
            out.update(height=height, road=road)
        if self.mode == "fusion":
            out.update(gate=gate)
        return out
