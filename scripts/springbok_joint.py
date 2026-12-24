"""Image-only joint Springbok. No flow, odometry, reference network or cached features at inference."""

import json

import torch
from springbok import ROOT, SPLIT
from springbok.model import Springbok, pair_frames
from torch import nn

CKPT = ROOT / "checkpoints/springbok-joint"
OUT = ROOT / "evidence/springbok-joint"
CACHE = ROOT / ".cache/springbok-joint"
SEED = 20261222
for folder in (CKPT, OUT, CACHE):
    folder.mkdir(parents=True, exist_ok=True)


def report(name, obj):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def read(name):
    return json.loads((OUT / name).read_text())


class Joint(Springbok):
    def __init__(self):
        super().__init__()
        # Explicit dependence on position in addition to attention over all 32 tokens.
        self.spatial = nn.Sequential(
            nn.Linear(512, 32), nn.GELU(), nn.Flatten(-2), nn.Linear(1024, 512), nn.LayerNorm(512)
        )
        self.token_norm = nn.LayerNorm(512)
        self.register_buffer("offset", torch.zeros(32, 512))
        for key, n in (("geo", 396), ("lead", 72)):
            self.register_buffer(key + "_center", torch.zeros(n))
            self.register_buffer(key + "_scale", torch.ones(n))
        self.register_buffer("ego_scale", torch.tensor([8.0, 0.2, 0.2, 0.04, 0.04, 0.07, 1.0, 1.0, 0.4]))
        self.register_buffer("ego_center", torch.tensor([13.0, 0, 0, 0, 0, 0, 0, 0, 0]))

    def tokens(self, f):
        normalized = self.token_norm(f.float() - self.offset)
        summary = self.spatial(normalized).float()
        return normalized + 0.5 * summary.unsqueeze(-2)

    def predict_tokens(self, f, action_t=None, reconstruct=False):
        z = self.tokens(f)
        out = self.policy(z, action_t)
        point = self.point(z.mean(2))
        mu, logb = self.pose_head(point).float().chunk(2, -1)
        geo, gb = self.geometry(point).float().chunk(2, -1)
        lead, lb = self.lead_head(out["embedding"]).float().chunk(2, -1)
        out.update(
            ego=self.ego_center + mu * self.ego_scale,
            ego_logb=logb.clamp(-3, 3),
            geometry=self.geo_center + geo * self.geo_scale,
            geo_logb=gb.clamp(-3, 3),
            lane_logits=self.lane_prob(point).float(),
            lead=self.lead_center + lead * self.lead_scale,
            lead_logb=lb.clamp(-3, 3),
            lead_logits=self.lead_prob(out["embedding"]).float(),
        )
        if reconstruct:
            out["rgb"] = self.unvision(f[:, -1]).float()
        return out

    def forward(self, frames, action_t=None, reconstruct=False):
        if frames.ndim != 6 or frames.shape[2:] != (2, 6, 128, 256) or not 2 <= frames.shape[1] <= 11:
            raise ValueError("Expected B x 2..11 x 2 x 6 x 128 x 256 calibrated 5 Hz images")
        f = self.vision(pair_frames(frames))
        return self.predict_tokens(f, action_t, reconstruct)


def load_joint(path=CKPT / "joint.pt", device="cuda"):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    if state["split"] != SPLIT:
        raise ValueError("Changed data split")
    model = Joint()
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.to(device)
    model.vision.to(memory_format=torch.channels_last)
    return model.eval()
