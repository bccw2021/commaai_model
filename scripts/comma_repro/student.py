"""Differentiable 5 Hz windows over the exact V2 deployment operations, zero desire, RHT."""

from copy import deepcopy

import numpy as np
import torch
from scarab_v2 import ScarabV2
from scarab_v2 import graph as G
from springbok.loss import action_target, laplace
from springbok.model import Unvision, pair_frames, rgb_target
from torch import nn
from torch.nn import functional as F

from . import CKPT, LABELS, SPLIT


def traffic(lag):
    return lag.new_tensor([[1.0, 0.0]])


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = ScarabV2().float()
        self.decoder = Unvision()
        self.register_buffer("std", torch.from_numpy(np.load(LABELS / "stats.npz")["scale"]))

    def encode_one(self, pair):
        trace = {}
        pooled = G._vision(self.base, trace, pair[None, :12], pair[None, 12:])
        return pooled.reshape(512), trace["conv2d_60"].reshape(512, 32).T

    def encode(self, paired):
        b, t = paired.shape[:2]
        pooled, grid = torch.vmap(self.encode_one)(paired.flatten(0, 1))
        return pooled.reshape(b, t, 512), grid.reshape(b, t, 32, 512)

    def vision(self, paired):
        return self.encode(paired)[0]

    def base_one(self, context, lag):
        m = self.base
        index = context[-9:].reshape(1, 9, 1, 512)
        _, z = G._off_condition(m, None, index, lag.new_zeros(1, 33, 8), traffic(lag), lag[None])
        for block in (G._off_transformer_0, G._off_transformer_1, G._off_transformer_2, G._off_transformer_3):
            z = block(m, None, z)
        prob, _, plan, lead, act = G._off_heads(m, None, z)
        return plan[0], lead[0], prob[0], act[0], z[0, -1]

    def policy(self, features, lag):
        plan, lead, lp, act, z = torch.vmap(self.base_one)(features, lag.reshape(len(features), -1, 2)[:, -1])
        return dict(
            plan=plan[:, :495].reshape(-1, 33, 15),
            plan_logb=plan[:, 495:].reshape(-1, 33, 15),
            lead=lead,
            lead_prob=lp,
            action=act[:, None, :2],
            action_logb=act[:, 2:],
            embedding=z[:, None],
        )

    def point_one(self, f):
        raw = G._point_policy(self.base, None, f.reshape(1, 1, 512))
        lane, prob, edges, _, _, _, calib, pose = raw
        return lane[0], prob[0], edges[0], calib[0], pose[0]

    def forward(self, frames, lag):
        f, grid = self.encode(pair_frames(frames)[:, -9:])
        out = self.policy(f, lag)
        lane, prob, edges, calib, pose = torch.vmap(self.point_one)(f[:, -1])
        out.update(
            lane=lane, lane_prob=prob, edges=edges, calib=calib, pose=pose, rgb=self.decoder(grid[:, -1])
        )
        return out


class OnPolicy(nn.Module):
    """Native 6.4M parameter residual model. Base action log-scales do not enter the residual MLP."""

    def __init__(self, student):
        super().__init__()
        self.on_policy = deepcopy(student.base.on_policy).requires_grad_(True)
        self.constants = deepcopy(student.base.constants)

    def one(self, features, lag, base):
        z = G._on_condition(
            self, None, features[-9:].reshape(1, 9, 1, 512), lag.new_zeros(1, 9, 200), traffic(lag), lag[None]
        )
        z = G._on_transformer_0(self, None, z)
        _, cmd = G._residual_action(self, None, z, F.pad(base[None], (0, 2)))
        return cmd[0]

    def forward(self, state):
        return torch.vmap(self.one)(state["features"], state["lag"], state["base"])


def losses(net, out, frames, gt, calib, weak, lag, times):
    def nll(y, mean, b):
        return laplace(y, mean, b.clamp(-5, 5)).mean()

    def paired(y, raw):
        return nll(y, *raw.chunk(2, -1))

    act = action_target(gt, lag, times)
    plan = nll(gt, out["plan"], out["plan_logb"])
    action = nll(act, out["action"][:, 0], out["action_logb"])
    pose = paired(torch.cat([gt[:, 0, 3:6], gt[:, 0, 12:15]], -1), out["pose"]) + paired(calib, out["calib"])
    aux = 0
    for pred, key in [("lane", "lane_lines"), ("edges", "road_edges"), ("lead", "lead")]:
        aux = aux + paired(weak[key].chunk(2, -1)[0], out[pred])
    for pred, key in [("lane_prob", "lane_lines_prob"), ("lead_prob", "lead_prob")]:
        aux = aux + F.binary_cross_entropy_with_logits(out[pred], weak[key].sigmoid())
    reconstruction = F.mse_loss(out["rgb"], rgb_target(frames[:, -1]))
    return plan + 0.25 * action + 0.1 * pose + 0.08 * aux + 25 * reconstruction


def restore_student(stage):
    state = torch.load(CKPT / f"scarab-{stage}.pt", map_location="cpu", weights_only=True, mmap=True)
    assert state["split"] == SPLIT
    net = Student()
    net.load_state_dict(state["model"])
    return net.cuda().eval()
