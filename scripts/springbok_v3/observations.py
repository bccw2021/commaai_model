"""Frozen two-frame pose prior and multibaseline road matching. All inputs are pixels."""

import torch
from scarab_v2 import ScarabV2, graph
from springbok.model import pair_frames
from springbok_match import cost
from torch import nn


class Pose(nn.Module):
    """Use only FastViT and the point head. No Scarab temporal state, plans or actions."""

    def __init__(self):
        super().__init__()
        source = ScarabV2().float()
        self.vision = source.vision
        self.point_policy = source.point_policy
        self.requires_grad_(False)

    def one(self, pair):
        z = graph._vision(self, None, pair[None, :12], pair[None, 12:])
        return graph._point_policy(self, None, z)[-1][0]

    def forward(self, images):
        with torch.autocast(images.device.type, enabled=False):
            x = pair_frames(images).flatten(0, 1)
            parts = [torch.vmap(self.one)(batch) for batch in x.split(48)]
        return torch.cat(parts).view(len(images), -1, 12)


def multigap(images, adjacent):
    """0.4 s and 0.6 s ground-plane volumes using accumulated short-range rotations."""
    b, t = images.shape[:2]
    pts, _ = cost.unpack(adjacent)
    yaw, pitch = cost.rotation(pts.float())
    angles = torch.stack([yaw, pitch], -1)
    result = []
    for gap in (2, 3):
        # Short sums avoid cross-window dependencies and long cumsum rounding errors.
        rotation = angles.unfold(1, gap, 1).sum(-1).flatten(0, 1)
        a = images[:, :-gap, 0].flatten(0, 1)
        z = images[:, gap:, 0].flatten(0, 1)
        blocks = []
        for first, second, r in zip(a.split(24), z.split(24), rotation.split(24), strict=True):
            blocks.append(cost.surface(cost.gray(first), cost.gray(second), r[:, 0], r[:, 1]))
        volume = torch.cat(blocks).view(b, t - gap, cost.BANDS, cost.BINS)
        result.append(torch.nn.functional.pad(volume, (0, 0, 0, 0, gap - 1, 0)))
    return torch.stack(result, 2)
