"""Extract current spatial tokens and two causal temporal views. No Scarab policy heads."""

import torch
from scarab_v2 import ScarabV2, graph
from springbok_v3.motion import pose_features
from springbok_v3.policy import drive
from torch import nn


class Temporal(nn.Module):
    """Frozen 9-pair visual summary, stopping before the Scarab prediction heads."""

    def __init__(self, state=None):
        super().__init__()
        if state is None:
            source = ScarabV2().float()
            state = {
                k: v
                for k, v in source.state_dict().items()
                if k.startswith(("off_policy.temporal_summarizer.", "constants."))
            }
        for name, weight in state.items():
            assert name.startswith(("off_policy.temporal_summarizer.", "constants."))
            *path, key = name.split(".")
            parent = self
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            parent.register_buffer(key, weight)

    def one(self, seq):
        _, z = graph._off_condition(
            self,
            None,
            seq[-9:].view(1, 9, 1, 512),
            seq.new_zeros(1, 33, 8),
            seq.new_tensor([[1.0, 0.0]]),
            seq.new_tensor([[0.3, 0.5]]),
        )
        for layer in (
            graph._off_transformer_0,
            graph._off_transformer_1,
            graph._off_transformer_2,
            graph._off_transformer_3,
        ):
            z = layer(self, None, z)
        return z[0, -1]

    def forward(self, z):
        return torch.vmap(self.one)(z)


def visual_points(pose, pairs):
    def one(pair):
        f = graph._vision(pose, None, pair[None, :12], pair[None, 12:])
        lanes, prob, edges, _, _, _, _, ego = graph._point_policy(pose, None, f)
        road = torch.cat([lanes[0, :264:2], edges[0, :132:2], prob[0].sigmoid()])
        return f.flatten(), ego[0], road

    pieces = [torch.vmap(one)(x) for x in pairs.split(48)]
    return tuple(torch.cat(items) for items in zip(*pieces, strict=True))


def base_window(base, conv, pose):
    obs = base.estimator(pose_features(pose))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = drive(base.base, conv, obs)
    state = torch.stack([obs[key] for key in ("speed", "accel", "yaw", "logb")], -1)
    return state, out["plan"][:, -1], out["action"][:, -1]
