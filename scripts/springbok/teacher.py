"""A local Springbok variant. Only calibrated camera pairs and optional policy conditions at inference."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from segment import TIMES
from torch import nn
from torch.nn import functional as F

from springbok import CKPT as ORIGINAL_CKPT
from springbok import ROOT, SPLIT, motion, sweep
from springbok.model import Springbok

BASE = ORIGINAL_CKPT
CACHE = ROOT / ".cache/springbok-teacher"
OUT = ROOT / "evidence/springbok-teacher"
CKPT = ROOT / "checkpoints/springbok-teacher"
for d in (CACHE, OUT, CKPT):
    d.mkdir(parents=True, exist_ok=True)
DEPTH = 108 + 8 * 73


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report(file, values):
    path = OUT / file
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def code_hashes():
    return {m.__name__: sha(Path(m.__file__)) for m in (motion, sweep)}


def raw_features(pairs):
    cv2.setNumThreads(1)
    # Camera-major packing, then previous/current. Use only these two times for each observation.
    p = pairs.detach().cpu().numpy().reshape(-1, 2, 2, 6, 128, 256)
    luma = motion.luma(p)
    raw = []
    for left, right in zip(luma[:, :, 0], luma[:, :, 1], strict=True):
        f = motion.features(left, right)
        sw = sweep.features(left, right, f)
        raw.append(np.concatenate([f, sw.ravel()]))
    return torch.from_numpy(np.stack(raw)).reshape(*pairs.shape[:2], DEPTH).to(pairs.device)


def packed_features(f, m):
    return torch.cat([f.float(), F.pad(m, (0, 1024 - DEPTH)).unflatten(-1, (2, 512))], dim=-2)


def past(x, delay):
    ids = (torch.arange(x.shape[1], device=x.device) - delay).clamp_min(0)
    return x[:, ids]


def estimate(m):
    # Narrow-camera ground-plane correlations. Adjacent bins are interpolated around the best match.
    corr = m[..., 108:].unflatten(-1, (8, 73))[..., :4, :].mean(-2)
    grid = torch.arange(73, device=m.device, dtype=m.dtype)

    def peak(x):
        idx = x.argmax(-1, keepdim=True)
        score = (x * 45).masked_fill((grid - idx).abs() > 2, -1e4)
        return (score.softmax(-1) * grid).sum(-1) * 0.125 / 0.2

    filtered = 0.60 * corr + 0.27 * past(corr, 1) + 0.13 * past(corr, 2)
    speed = peak(filtered)
    turn = (0.8 * m[..., 4] + 0.2 * m[..., 0]).clamp(-0.8, 0.8)
    dv = (speed - past(speed, 5)).clamp(-4, 4)
    dw = (turn - past(turn, 2)).clamp(-0.2, 0.2)
    signals = torch.stack(
        [
            speed / 10 - 1.4,
            turn * 10,
            (speed * turn).clamp(-6, 6),
            dv,
            dw * 10,
            (peak(corr) - speed).clamp(-4, 4),
            filtered.max(-1).values,
            (speed < 1).float(),
        ],
        -1,
    )
    return speed, turn, signals


def prior(v, w, t):
    # Exponentially relax the current turn rate. Integrate in the car's present coordinate frame.
    rate = w[..., None] * (-t / 3).exp()
    yaw = 3 * (w[..., None] - rate)
    vx = v[..., None] * yaw.cos()
    vy = v[..., None] * yaw.sin()

    def integral(speed):
        return F.pad(((speed[..., 1:] + speed[..., :-1]) * 0.5 * torch.diff(t)).cumsum(-1), (1, 0))

    zero = torch.zeros_like(rate)
    plan = torch.stack(
        [
            integral(vx),
            integral(vy),
            zero,
            vx,
            vy,
            zero,
            -vy * rate,
            vx * rate,
            zero,
            zero,
            zero,
            yaw,
            zero,
            zero,
            rate,
        ],
        -1,
    )
    return plan, torch.stack([(v * w).clamp(-5, 5), torch.zeros_like(v)], -1)


class Teacher(nn.Module):
    def __init__(self, base, mode="motion"):
        super().__init__()
        self.base = base
        self.mode = mode
        self.register_buffer("times", torch.tensor(TIMES, dtype=torch.float32))
        self.register_buffer("fmean", torch.zeros(32, 512))
        self.register_buffer("fstd", torch.ones(32, 512))
        self.register_buffer("mmean", torch.zeros(108))
        self.register_buffer("mstd", torch.ones(108))
        self.motion_proj = nn.Sequential(nn.Linear(116, 128), nn.SiLU(), nn.Linear(128, 512))
        self.speed_proj = nn.Sequential(nn.Linear(8, 128), nn.SiLU(), nn.Linear(128, 512))

    def vision(self, pairs):
        f = self.base.vision(pairs)
        return packed_features(f, raw_features(pairs)) if self.mode != "visual" else f

    def policy(self, features, action_t=None, traffic=None, desire=None):
        base = self.base
        z = ((features[:, :, :32].float() - self.fmean) / self.fstd).clamp(-5, 5)
        if self.training:
            z = F.dropout(z, 0.15)
        if self.mode != "visual":
            m = features[:, :, 32:].flatten(-2)[..., :DEPTH].float()
            v, w, signals = estimate(m)
            ref, act = prior(v, w, self.times)
            normalized = ((m[..., :108] - self.mmean) / self.mstd).clamp(-4, 4)
            obs = torch.cat((normalized, signals), -1)
            z = z * 0.30 + (self.motion_proj(obs) + self.speed_proj(signals) * 2)[:, :, None].float()
        else:
            ref, act = base.center, 0.0
        emb = base.temporal(z, *base.conditions(z, action_t, traffic, desire))
        mu, b = base.plan_head(emb).float().chunk(2, -1)
        cmd, lb = base.action_head(emb).float().chunk(2, -1)
        return dict(
            plan=ref + mu.unflatten(-1, (33, 15)) * base.scale,
            action=act + cmd,
            plan_logb=b.unflatten(-1, (33, 15)).clamp(-5, 4) + base.scale.log(),
            action_logb=lb.clamp(-5, 4),
            embedding=emb,
        )

    def forward(self, pairs, action_t=None, traffic=None, desire=None):
        return self.policy(self.vision(pairs), action_t, traffic, desire)


def load_teacher(path=CKPT / "best.pt", device="cuda"):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert state["split"] == SPLIT and state["features"] == code_hashes()
    # Instantiate only the graph. All parameters and persistent buffers come from this one file.
    with torch.device("cpu"):
        model = Teacher(Springbok(), state["mode"])
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.to(device)
    model.base.vision.to(memory_format=torch.channels_last)
    return model.eval(), state["summary"]
