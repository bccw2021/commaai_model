"""Springbok with a frozen motion policy and a camera-only residual readout."""

import torch
from springbok.model import Springbok
from springbok.teacher import Teacher, code_hashes, packed_features, past, raw_features
from torch import nn

from . import CKPT, SPLIT, flip

# Reflection in vehicle coordinates. Position, velocity and acceleration are polar vectors.
# Roll and yaw (and rates) change sign. Actions are lateral then longitudinal.
PARITY = [1, -1, 1, 1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1] * 33 + [-1, 1]
DIM = 1024


def descriptors(f):
    # Average two current views in time, then add the change from one second ago.
    recent = (f + past(f, 1)) * 0.5
    d = torch.cat([recent, recent - past(recent, 5)], -1)
    return torch.stack([0.5 * (d[:, :, 0] + d[:, :, 1]), 0.5 * (d[:, :, 0] - d[:, :, 1])], 2)


class VisualTeacher(nn.Module):
    def __init__(self, teacher):
        super().__init__()
        self.teacher = teacher
        self.register_buffer("mean", torch.zeros(2, DIM))
        self.register_buffer("scale", torch.ones(2, DIM))
        self.register_buffer("weight", torch.zeros(2, DIM, len(PARITY)))

    def vision(self, pairs):
        encoder = self.teacher.base.vision
        # Both evaluations contain the same camera observations. No extra history.
        z = torch.stack([encoder(pairs).float().mean(2), encoder(flip(pairs)).float().mean(2)], 2)
        return z, raw_features(pairs)

    def motion_policy(self, m, action_t=None, traffic=None, desire=None):
        centers = self.teacher.fmean.expand(*m.shape[:2], 32, 512)
        return self.teacher.policy(packed_features(centers, m), action_t, traffic, desire)

    def correct(self, d):
        with torch.autocast(device_type=d.device.type, enabled=False):
            z = ((d.float() - self.mean) / self.scale).clamp(-6, 6)
            return z[..., 0, :] @ self.weight[0] + z[..., 1, :] @ self.weight[1]

    def policy(self, features, action_t=None, traffic=None, desire=None, *, mask_visual=False):
        z, m = features
        result = self.motion_policy(m, action_t, traffic, desire)
        if not mask_visual:
            delta = self.correct(descriptors(z))
            result["plan"] = result["plan"] + delta[..., :495].unflatten(-1, (33, 15))
            result["action"] = result["action"] + delta[..., 495:]
        return result

    def forward(self, pairs, action_t=None, traffic=None, desire=None, *, mask_visual=False):
        return self.policy(self.vision(pairs), action_t, traffic, desire, mask_visual=mask_visual)


def load_visual(path=CKPT / "teacher.pt", device="cuda"):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state["split"] != SPLIT or state["features"] != code_hashes():
        raise ValueError("Teacher preprocessing or data split changed")
    model = VisualTeacher(Teacher(Springbok()))
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.to(device)
    model.teacher.base.vision.to(memory_format=torch.channels_last)
    return model.eval()
