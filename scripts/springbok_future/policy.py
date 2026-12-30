"""One-file frozen base and learned future predictor. Pixel input only."""

from pathlib import Path

import torch
from scarab_v2 import graph
from springbok import SPLIT
from springbok.model import pair_frames
from springbok_match.model import MatchPolicy
from springbok_v3.motion import Odometry
from springbok_v3.policy import V3, PackedPose
from springbok_visual import flip
from torch import nn
from train_springbok import save

from . import CACHE, CKPT, OUT, PARENT, read, sha, write
from .behavior import Future, descriptors
from .vision import Temporal, base_window, visual_points

WEIGHTS = CKPT / "Springbok-V3-Stage2.pt"


def head(variant):
    path = CKPT / f"{variant}.pt"
    assert sha(path) == read("training.json")["variants"][variant]["sha"]
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["train"] == SPLIT["train"] and state["variant"] == variant
    net = Future(variant)
    net.load_state_dict(state["state"])
    return net.eval()


class Policy(nn.Module):
    def __init__(self, stage1, visual, future):
        super().__init__()
        self.stage1 = stage1
        self.visual = visual
        self.future = future

    def visual_features(self, images):
        if images.ndim != 6 or tuple(images.shape[1:]) != (11, 2, 6, 128, 256) or images.dtype != torch.uint8:
            raise ValueError("Expected uint8 calibrated camera windows [B,11,2,6,128,256]")
        b = len(images)
        pairs = pair_frames(images)
        p = pairs.flatten(0, 1)
        q = flip(p)
        a, poses, _ = visual_points(self.stage1.pose, p)
        b_flip, _, _ = visual_points(self.stage1.pose, q)
        pooled = torch.stack([a.view(b, 10, 512), b_flip.view(b, 10, 512)], 1)
        visual = self.visual(pooled.flatten(0, 1)).reshape(b, 2, 512)
        return pairs, q.view_as(pairs), poses.view(b, 10, 12), pooled[:, :, -1], visual

    def observe(self, images, controls=False):
        pairs, reflected, pose, point, summary = self.visual_features(images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            vision = self.stage1.base.vision(pairs)
            current = vision[:, -1]
            mirror = (
                self.stage1.base.vision(reflected[:, -1:])[:, 0]
                if controls or "conv" in self.future.branches
                else current
            )
        state, plan, action = base_window(self.stage1, vision, pose)
        data = descriptors(state, torch.stack([current, mirror], 1), point, summary)
        return dict(data, plan=plan, action=action)

    def forward(self, images):
        data = self.observe(images)
        pred = self.future.decode(data)
        return dict(pred, future=data["summary"] + pred["delta"])


def export():
    if WEIGHTS.exists():
        raise FileExistsError(WEIGHTS)
    record = read("training.json")
    cache = read("cache.json")
    kind = record["selected"]
    assert sha(PARENT) == cache["parent"] and cache["graph"] == sha(Path(graph.__file__))
    base = torch.load(PARENT, map_location="cpu", mmap=True, weights_only=True)
    state = torch.load(CACHE / "source.pt", map_location="cpu", weights_only=True)
    frozen = Temporal().state_dict()
    assert state.keys() == frozen.keys() and all(torch.equal(v, frozen[k]) for k, v in state.items())
    adapter = head(kind)
    meta = {
        "variant": kind,
        "train": record["train"],
        "parent": cache["parent"],
        "graph": cache["graph"],
        "training": sha(OUT / "training.json"),
        "head": record["variants"][kind]["sha"],
        "trainable": sum(p.numel() for p in adapter.parameters()),
    }
    save(WEIGHTS, {"meta": meta, "base": base, "visual": state, "head": adapter.state_dict()})
    write("model.json", dict(meta, sha=sha(WEIGHTS)))
    print("export", WEIGHTS.name, kind, meta["trainable"])


def load(path=WEIGHTS, device="cuda"):
    bundle = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    meta = bundle["meta"]
    assert meta["graph"] == sha(Path(graph.__file__))
    prev = bundle["base"]
    assert prev["meta"]["mode"] == "pose"
    base = MatchPolicy()
    base.load_state_dict(prev["base"], strict=True, assign=True)
    motion = Odometry("pose", prev["meta"]["width"])
    motion.load_state_dict(prev["motion"], strict=True, assign=True)
    stage1 = V3(base, motion, PackedPose(prev["pose"]))
    module = Future(meta["variant"])
    module.load_state_dict(bundle["head"], strict=True)
    model = Policy(stage1, Temporal(bundle["visual"]), module).eval().requires_grad_(False).to(device)
    model.stage1.base.vision.to(memory_format=torch.channels_last)
    return model
