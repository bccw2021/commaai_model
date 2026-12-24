"""Causal, camera-only visual descriptors. Keep texture motion and appearance independently ablatable."""

import torch
from springbok.model import Springbok
from springbok.teacher import Teacher, code_hashes, estimate, past, raw_features
from torch import nn

from . import CKPT, SPLIT, flip
from .model import PARITY, VisualTeacher, descriptors


def grid_features(x, basis):
    with torch.autocast(x.device.type, enabled=False):
        return (x.float() @ basis).flatten(-2)


def road_features(m):
    """Local match quality, velocity gradients and asymmetric evidence in an image history."""
    with torch.autocast(m.device.type, enabled=False):
        speed, yaw, _ = estimate(m.float())
        volumes = m[..., 108:].float().unflatten(-1, (4, 2, 73))
        # Each adjacent frame pair has 4 bands (narrow/wide, near/far), each with L/R.
        grid = torch.arange(73, device=m.device) * 0.625
        offsets = grid - speed[..., None, None, None]
        response = (volumes * 45 - 0.5 * (offsets / 1.8).square()).softmax(-1)
        bias = (response * offsets).sum(-1).clamp(-3, 3)
        strength = volumes.amax(-1)
        width = (response * offsets.square()).sum(-1).sqrt().clamp_max(4)
        patch = torch.cat([bias, strength, width], -2)
        symmetric = patch.mean(-1)
        asymmetric = (patch[..., 0] - patch[..., 1]) * 0.5
        lon, lat = [symmetric], [asymmetric]
        for delay in (1, 3, 5, 8):
            dv = (speed - past(speed, delay)).clamp(-3, 3)
            dw = (yaw - past(yaw, delay)).clamp(-0.15, 0.15)
            # Use angle rates and signed differences in the lateral readout only.
            lon.append(torch.stack([dv, dv.clamp(-1, 1), dv.abs(), dv * speed, dw.abs(), dw * yaw], -1))
            lat.append(
                torch.stack(
                    [dw, dw * speed, dw * speed.square(), dv * yaw, dv * yaw * speed, dw.clamp(-0.04, 0.04)],
                    -1,
                )
            )
        turn = (speed * yaw).clamp(-6, 6)
        lon.append(
            torch.stack([speed, speed.square(), yaw.abs(), turn.abs(), turn.square(), speed.clamp_max(2)], -1)
        )
        lat.append(
            torch.stack(
                [yaw, turn, turn * speed, yaw.clamp(-0.04, 0.04), yaw * turn.abs(), turn.clamp(-1, 1)], -1
            )
        )
        d = torch.stack([torch.cat(lon, -1), torch.cat(lat, -1)], -2)
        # Compare recent and past evidence without using any future pairs.
        recent = (d + past(d, 1)) * 0.5
        return torch.cat([d, recent, sum(past(d, i) for i in (2, 3, 4, 5)) * 0.25], -1)


class RoadHead(nn.Module):
    correct = VisualTeacher.correct

    def __init__(self):
        super().__init__()
        size = 3 * (12 + 4 * 6 + 6)
        self.register_buffer("mean", torch.zeros(2, size))
        self.register_buffer("scale", torch.ones(2, size))
        self.register_buffer("weight", torch.zeros(2, size, len(PARITY)))


class SpatialTeacher(VisualTeacher):
    def __init__(self, teacher):
        super().__init__(teacher)
        self.road = RoadHead()
        self.register_buffer("basis", torch.zeros(512, 16))

    def vision(self, pairs):
        encoder = self.teacher.base.vision
        z = torch.stack([grid_features(encoder(view), self.basis) for view in (pairs, flip(pairs))], 2)
        return z, raw_features(pairs)

    def policy(
        self, features, action_t=None, traffic=None, desire=None, *, mask_visual=False, mask_road=False
    ):
        z, m = features
        out = self.motion_policy(m, action_t, traffic, desire)
        if not mask_road:
            self.update_outputs(out, self.road.correct(road_features(m)))
        if not mask_visual:
            self.update_outputs(out, self.correct(descriptors(z)))
        return out

    @staticmethod
    def update_outputs(out, delta):
        out["plan"] = out["plan"] + delta[..., :495].unflatten(-1, (33, 15))
        out["action"] = out["action"] + delta[..., 495:]


def load_spatial(path=CKPT / "spatial.pt", device="cuda"):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if state["split"] != SPLIT or state["features"] != code_hashes():
        raise ValueError("Changed camera features or data split")
    model = SpatialTeacher(Teacher(Springbok()))
    model.load_state_dict(state["model"], strict=True, assign=True)
    model.to(device)
    model.teacher.base.vision.to(memory_format=torch.channels_last)
    return model.eval()
