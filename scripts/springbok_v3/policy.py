"""V3 motion heads coupled to the frozen Springbok match policy. No training data needed."""

import torch
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import SPLIT
from springbok.model import pair_frames
from springbok_match import CKPT as BASE
from springbok_match import cost
from springbok_match import read as old
from springbok_match.matcher import measurements
from springbok_match.model import MatchPolicy, load_match
from torch import nn
from train_springbok import save

from . import CKPT, read, sha, write
from .motion import Odometry, geom_features, pose_features
from .observations import Pose, multigap


def head(mode):
    meta = read("training.json")["modes"][mode]
    path = CKPT / f"{mode}.pt"
    assert sha(path) == meta["sha"]
    state = torch.load(path, weights_only=True, map_location="cpu")
    assert state["mode"] == mode and state["train"] == SPLIT["train"] and state["epoch"] == meta["selected"]
    net = Odometry(mode, state["width"])
    net.load_state_dict(state["model"])
    return net.eval()


class PackedPose(Pose):
    """Rebuild the two frozen ONNX submodules directly from the bundled tensor names."""

    def __init__(self, weights):
        nn.Module.__init__(self)
        for key, value in weights.items():
            *path, leaf = key.split(".")
            assert path[0] in ("vision", "point_policy")
            parent = self
            for part in path:
                if not hasattr(parent, part):
                    parent.add_module(part, nn.Module())
                parent = getattr(parent, part)
            parent.register_buffer(leaf, value)


def drive(base, vision, obs, hide=False):
    v, w = obs["speed"], obs["yaw"]
    b = obs["logb"].exp()
    match = dict(obs, features=measurements(v, w, 1.0 / (1 + 3 * b)))
    out = base.fuse(vision, match, hide_image=hide)
    # Keep current kinematics tied to the new odometry; only future knots get policy corrections.
    plan = out["plan"].clone()
    plan[..., 0, :3] = 0
    plan[..., 0, 3], plan[..., 0, 6], plan[..., 0, 14] = v, obs["accel"], w
    return {"plan": plan, "action": out["action"], "speed_scale": b}


class V3(nn.Module):
    def __init__(self, base, estimator, pose):
        super().__init__()
        self.base, self.estimator, self.pose = base, estimator, pose

    def forward(self, images):
        if images.ndim != 6 or images.dtype != torch.uint8 or tuple(images.shape[1:]) != (11, 2, 6, 128, 256):
            raise ValueError("Expected uint8 [B,11,2,6,128,256] calibrated cameras at 5 Hz")
        mode = self.estimator.mode
        with torch.autocast(images.device.type, enabled=False):
            if mode != "geometry":
                p = pose_features(self.pose(images))
            if mode != "pose":
                adj = cost.sequence(images)
                g = geom_features(adj, multigap(images, adj))
            if mode == "fusion":
                x = torch.cat([g, (g[..., :1] - p[..., :1]).clamp(-4, 4), p], -1)
            else:
                x = p if mode == "pose" else g
            estimate = self.estimator(x)
        with torch.autocast(images.device.type, enabled=images.is_cuda, dtype=torch.bfloat16):
            vision = self.base.vision(pair_frames(images))
            return drive(self.base, vision, estimate)


def package():
    from pathlib import Path

    path = CKPT / "Springbok-V3.pt"
    if path.exists():
        raise FileExistsError(path)
    mode = read("training.json")["selected"]
    origin = sha(BASE / "match.pt")
    assert origin == old("checks.json")["sha"]
    assert read("cache.json")["source"] == sha(DEFAULT_WEIGHTS)
    frozen = load_match(device="cpu")
    estimator = head(mode)
    pose = None if mode == "geometry" else Pose()
    meta = {
        "mode": mode,
        "parent": origin,
        "motion": sha(CKPT / f"{mode}.pt"),
        "graph": sha(Path(graph.__file__)),
        "pose_source": None if pose is None else sha(DEFAULT_WEIGHTS),
        "train": SPLIT["train"],
        "width": estimator.center.numel(),
        "trained": sum(p.numel() for p in estimator.parameters()),
        "frozen_base": sum(p.numel() for p in frozen.parameters()),
        "frozen_pose": sum(p.numel() for p in pose.parameters()) if pose else 0,
    }
    save(
        path,
        {
            "meta": meta,
            "base": frozen.state_dict(),
            "motion": estimator.state_dict(),
            "pose": pose.state_dict() if pose else {},
        },
    )
    write("model.json", dict(**meta, sha=sha(path)))
    print("exported", mode, path.relative_to(CKPT.parent.parent))


def load(path=CKPT / "Springbok-V3.pt", device="cuda"):
    from pathlib import Path

    spec = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    meta = spec["meta"]
    if meta["graph"] != sha(Path(graph.__file__)):
        raise ValueError("Unexpected Scarab-V2 graph")
    # The temporal causal mask is non-persistent and must be materialized on construction.
    base = MatchPolicy()
    motion = Odometry(meta["mode"], meta["width"])
    base.load_state_dict(spec["base"], strict=True, assign=True)
    motion.load_state_dict(spec["motion"], strict=True, assign=True)
    pose = PackedPose(spec["pose"]) if spec["pose"] else None
    model = V3(base, motion, pose).eval().requires_grad_(False).to(device)
    model.base.vision.to(memory_format=torch.channels_last)
    return model
