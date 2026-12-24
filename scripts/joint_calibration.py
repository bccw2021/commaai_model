"""Frozen joint model with image-only calibrated mean heads for the fixed evaluation lag."""

import torch
from springbok import SPLIT
from springbok.model import pair_frames
from springbok_joint import CKPT, Joint
from springbok_visual import flip
from springbok_visual.model import PARITY
from springbok_visual.spatial import grid_features
from torch import nn


class Calibrated(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("basis", torch.zeros(512, 16))
        self.register_buffer("mean", torch.zeros(2, 1536))
        self.register_buffer("scale", torch.ones(2, 1536))
        self.register_buffer("bias", torch.zeros(len(PARITY)))
        self.register_buffer("weight", torch.zeros(2, 1536, len(PARITY)))
        self.register_buffer("lead_slope", torch.ones(3))
        self.register_buffer("lead_bias", torch.zeros(3))

    def features(self, f):
        # B x T x 2 orientations x 32 x 512
        original = self.net.predict_tokens(f[:, :, 0])
        mirror = self.net.predict_tokens(f[:, :, 1])
        with torch.autocast(f.device.type, enabled=False):
            embeddings = torch.stack([original["embedding"], mirror["embedding"]], 2).float()
            x = torch.cat([f.float().mean(-2), grid_features(f, self.basis), embeddings], -1)
            x = 0.5 * (x + torch.cat([x[:, :1], x[:, :-1]], 1))
            x = torch.stack([x.mean(2), (x[:, :, 0] - x[:, :, 1]) * 0.5], 2)
        return x, original

    def predict_tokens(self, f):
        x, out = self.features(f)
        with torch.autocast(f.device.type, enabled=False):
            norm = ((x - self.mean) / self.scale).clamp(-6, 6)
            mean = self.bias + norm[:, :, 0] @ self.weight[0] + norm[:, :, 1] @ self.weight[1]
            # A zero CV gain would otherwise replace a dynamic prediction with a constant.
            fitted = self.weight.ne(0).any(dim=(0, 1))
            native = torch.cat([out["plan"].flatten(-2), out["action"]], -1)
            mean = torch.where(fitted, mean, native)
            out["plan"] = mean[..., :495].unflatten(-1, (33, 15))
            out["action"] = mean[..., 495:]
            lead = out["lead"].clone().unflatten(-1, (3, 6, 4))
            x0 = lead[..., 0, 0]
            new_x = (x0 * self.lead_slope + self.lead_bias).clamp_min(0.0)
            lead[..., 0] += (new_x - x0).unsqueeze(-1)
            out["lead"] = lead.flatten(-3)
            for k in ("plan_logb", "action_logb", "lead_logb"):
                out.pop(k)
            return out

    def forward(self, frames):
        pairs = pair_frames(frames)
        f = torch.stack([self.net.vision(v) for v in (pairs, flip(pairs))], 2)
        return self.predict_tokens(f)


def load_calibrated(path=CKPT / "calibrated.pt", device="cuda"):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert state["split"] == SPLIT
    model = Calibrated(Joint())
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.to(device)
    model.net.vision.to(memory_format=torch.channels_last)
    return model.eval()
