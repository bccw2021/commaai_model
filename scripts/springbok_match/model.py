"""Camera-only local Springbok variant, with explicit geometry and learned temporal matching."""

import torch
from segment import TIMES
from springbok import SPLIT
from springbok.model import pair_frames
from springbok_joint import Joint
from torch import nn
from torch.nn import functional as F

from . import CKPT
from .cost import sequence
from .matcher import Matcher


def rollout(m, times):
    """Decay current yaw and acceleration, integrate in the current car frame."""
    v, w, a = m["speed"], m["yaw"], m["accel"]
    t = times
    decay = torch.exp(-t / 3)
    angle = 3 * w[..., None] * (1 - decay)
    turn = w[..., None] * decay
    speed = (v[..., None] + 1.6 * a[..., None] * (1 - torch.exp(-t / 1.6))).clamp(0, 50)
    rate = a[..., None] * torch.exp(-t / 1.6)
    vx = speed * angle.cos()
    vy = speed * angle.sin()

    def integrate(x):
        return F.pad(((x[..., 1:] + x[..., :-1]) * 0.5 * torch.diff(t)).cumsum(-1), (1, 0))

    zero = torch.zeros_like(vx)
    plan = torch.stack(
        [
            integrate(vx),
            integrate(vy),
            zero,
            vx,
            vy,
            zero,
            rate * angle.cos() - vy * turn,
            rate * angle.sin() + vx * turn,
            zero,
            zero,
            zero,
            angle,
            zero,
            zero,
            turn,
        ],
        -1,
    )
    return plan, torch.stack([(v * w).clamp(-6, 6), a * 0.85], -1)


class MatchPolicy(Joint):
    def __init__(self):
        super().__init__()
        self.match = Matcher()
        self.motion = nn.Sequential(nn.Linear(11, 128), nn.SiLU(), nn.Linear(128, 512), nn.LayerNorm(512))
        self.range_head = nn.Sequential(nn.Linear(523, 96), nn.SiLU(), nn.Linear(96, 3))
        self.future = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128), nn.GELU(), nn.Linear(128, 16))
        self.context = nn.Linear(512, 512)
        self.register_buffer("times", torch.tensor(TIMES, dtype=torch.float32))
        self.register_buffer("lead_prior", torch.zeros(2, 3))
        self.register_buffer(
            "residual",
            torch.tensor([0.11, 0.34, 0.5, 0.13, 0.45, 0.5, 0.4, 0.35, 0.45, 0.5, 0.5, 0.3, 0.4, 0.4, 0.3]),
        )
        self.register_buffer("future_basis", torch.zeros(512, 16))
        self.register_buffer("future_center", torch.zeros(32, 16))
        self.register_buffer("future_scale", torch.ones(32, 16))

    def target(self, f):
        with torch.autocast(f.device.type, enabled=False):
            return ((f.float() @ self.future_basis - self.future_center) / self.future_scale).clamp(-5, 5)

    def fuse(self, f, match, lag=None, reconstruct=False, hide_image=False):
        z = self.tokens(f)
        if hide_image:
            z = torch.zeros_like(z)
        state = torch.cat([match["features"], match["accel"][..., None]], -1)
        fused = z * 0.45 + self.motion(state).float().unsqueeze(-2)
        out = self.policy(fused, lag)
        base, cmd = rollout(match, self.times)
        out["plan"] = base + (out["plan"] - self.center) * self.residual
        out["plan_logb"] = out["plan_logb"] + self.residual.log()
        out["action"] = cmd + out["action"] * 0.4
        out["action_logb"] = out["action_logb"] - 0.91629073
        point = self.point(z.mean(2))
        ego, eb = self.pose_head(point).float().chunk(2, -1)
        geo, gb = self.geometry(point).float().chunk(2, -1)
        lead, lb = self.lead_head(out["embedding"]).float().chunk(2, -1)
        lead = (lead * self.lead_scale + self.lead_center).unflatten(-1, (3, 6, 4))
        # Predict conditional longitudinal distance, keeping the forecast trajectory relative to t=0.
        distance = self.lead_prior[0] + match["speed"][..., None] * self.lead_prior[1]
        offset = self.range_head(torch.cat([out["embedding"].float(), state], -1)).float()
        distance = (distance + 8 * torch.tanh(offset)).clamp(1.0, 160.0)
        shift = distance - lead[..., 0, 0]
        lead = lead + F.pad(shift[..., None, None], (0, 3))
        pred = self.future(z + self.context(out["embedding"]).unsqueeze(-2)).float()
        out.update(
            ego=self.ego_center + ego * self.ego_scale,
            ego_logb=eb.clamp(-3, 3),
            geometry=self.geo_center + geo * self.geo_scale,
            geo_logb=gb.clamp(-3, 3),
            lead=lead.flatten(-3),
            lead_logb=lb.clamp(-3, 3),
            lane_logits=self.lane_prob(point).float(),
            lead_logits=self.lead_prob(out["embedding"]).float(),
            future=pred,
        )
        if reconstruct:
            out["rgb"] = self.unvision(f[:, -1]).float()
        return out

    def forward(self, frames, action_t=None, reconstruct=False):
        if frames.ndim != 6 or frames.shape[2:] != (2, 6, 128, 256) or not 2 <= frames.shape[1] <= 11:
            raise ValueError("Expected 2 to 11 calibrated dual-camera frames at 5 Hz")
        match = self.match(sequence(frames))
        f = self.vision(pair_frames(frames))
        return self.fuse(f, match, action_t, reconstruct)


def load_match(path=CKPT / "match.pt", device="cuda"):
    saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert saved["split"] == SPLIT
    model = MatchPolicy()
    model.load_state_dict(saved["model"], strict=True, assign=True)
    model.to(device)
    model.vision.to(memory_format=torch.channels_last)
    return model.eval()
