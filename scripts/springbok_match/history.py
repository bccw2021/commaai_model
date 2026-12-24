"""Causal velocity hypotheses and a feature forecast head, with frozen base network."""

import torch
from springbok import SPLIT
from springbok.model import pair_frames
from springbok.teacher import past
from torch import nn

from . import CKPT
from .cost import sequence, unpack
from .matcher import measurements
from .model import MatchPolicy


def track(cost):
    # For each current speed, integrate image evidence along constant-acceleration histories.
    _, vol = unpack(cost)
    evidence = vol.mean(-2)
    center = evidence.mean(-1, keepdim=True)
    scaled = ((evidence - center) / evidence.std(-1, keepdim=True).clamp_min(0.025)).clamp(-2, 5)
    a = torch.linspace(-3, 3, 13, device=cost.device)
    k = torch.arange(73, device=cost.device, dtype=torch.float32)
    likelihood = -0.5 * (a[:, None] / 1.35).square()
    t = torch.arange(cost.shape[1], device=cost.device)[None, :, None, None]
    for lag in range(cost.shape[1]):
        old = k[None, :] - a[:, None] * (0.2 * lag / 0.625)
        floor = old.floor()
        frac = old - floor
        i = floor.long().clamp(0, 72)
        j = (floor.long() + 1).clamp(0, 72)
        hist = past(scaled, lag)
        score = hist[:, :, i] * (1 - frac) + hist[:, :, j] * frac
        score = score - (old < -0.5).float() * 2
        likelihood = likelihood + score * (t >= lag) * (0.9**lag)
    marginal = likelihood.logsumexp(-2)
    mode = marginal.argmax(-1)
    near = (k - mode[..., None]).abs() <= 3
    prob = likelihood.masked_fill(~near.unsqueeze(-2), -1e4).flatten(-2).softmax(-1).unflatten(-1, (13, 73))
    speed = (prob.sum(-2) * k).sum(-1) * 0.625
    acc = (prob.sum(-1) * a).sum(-1)
    return speed, acc


def speed_features(cost, m):
    v, a = track(cost)
    dv = (m["speed"] - v).clamp(-1.5, 1.5)
    delta = (v - past(v, 2)).clamp(-1.5, 1.5)
    return torch.stack([v / 15, dv, delta, a, m["accel"], (v / 15).clamp_max(1.0), v.clamp_max(2) / 2], -1)


class HistoryPolicy(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.register_buffer("speed_weight", torch.zeros(7))
        self.register_buffer("basis", torch.zeros(512, 16))
        self.register_buffer("mean", torch.zeros(1536))
        self.register_buffer("std", torch.ones(1536))
        self.register_buffer("future_weight", torch.zeros(1536, 512))
        self.register_buffer("bias", torch.zeros(512))

    def estimate(self, cost, m):
        with torch.autocast(cost.device.type, enabled=False):
            d = speed_features(cost, m)
            anchor = 15 * d[..., 0]
            v = (anchor + (d @ self.speed_weight).clamp(-2.5, 2.5)).clamp(0, 46)
            return dict(m, speed=v, features=measurements(v, m["yaw"], m["features"][..., 8]))

    def predictors(self, f, initial):
        with torch.autocast(f.device.type, enabled=False):
            pooled = f.float().mean(2)
            grid = (f.float() @ self.basis).flatten(-2)
            return torch.cat([pooled, grid, initial.float().flatten(-2)], -1)

    def from_features(self, f, cost):
        m = self.estimate(cost, self.base.match(cost))
        out = self.base.fuse(f, m)
        x = self.predictors(f, out["future"])
        with torch.autocast(f.device.type, enabled=False):
            out["future"] = (
                self.bias + ((x - self.mean) / self.std).clamp(-6, 6) @ self.future_weight
            ).unflatten(-1, (32, 16))
        return out

    def forward(self, frames):
        return self.from_features(self.base.vision(pair_frames(frames)), sequence(frames))


def load_history(path=CKPT / "history.pt", device="cuda"):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    assert saved["split"] == SPLIT
    model = HistoryPolicy(MatchPolicy())
    model.load_state_dict(saved["model"], strict=True, assign=True)
    model.to(device)
    model.base.vision.to(memory_format=torch.channels_last)
    return model.eval()
