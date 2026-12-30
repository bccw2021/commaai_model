"""Materialize frozen feature sequences only on the 31 fitting clips."""

import time
from pathlib import Path

import numpy as np
import torch
from cache_visual import encode
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import IMAGES, LABELS, SPLIT
from springbok.model import pair_frames
from springbok_future import CACHE, PARENT, PRIOR, read, sha, vision, write
from springbok_match import CACHE as CONV
from springbok_match import read as prior_match
from springbok_v3.policy import load
from springbok_visual import flip
from train_springbok import save


@torch.no_grad()
def main():
    tic = time.monotonic()
    assert not (CACHE / "source.pt").exists()
    names = SPLIT["train"]
    assert not set(names) & set(SPLIT["val"])
    meta = read("model.json", PRIOR)
    assert (
        meta["mode"] == "pose" and meta["sha"] == sha(PARENT) and meta["pose_source"] == sha(DEFAULT_WEIGHTS)
    )
    old = prior_match("embed.json")
    assert old["model"] == meta["parent"] and names == list(old["files"])
    base = load()
    summary = vision.Temporal().cuda().eval()
    idx = torch.arange(240, device="cuda")[:, None] + torch.arange(10, device="cuda")
    report = {
        "train": names,
        "parent": meta["sha"],
        "visual_source": meta["pose_source"],
        "code": sha(Path(vision.__file__)),
        "graph": sha(Path(graph.__file__)),
        "files": {},
    }
    for i, n in enumerate(names):
        images = IMAGES / f"{n}.npy"
        x = torch.from_numpy(np.load(images, mmap_mode="c")).cuda()[None]
        pairs = pair_frames(x)[0]
        old_path = CONV / f"{n}.tokens.npy"
        assert old["files"][n] == sha(old_path)
        cnn = torch.from_numpy(np.load(old_path)).cuda().float()
        views = []
        for j, pixels in enumerate((pairs, flip(pairs))):
            pooled, p, road = vision.visual_points(base.pose, pixels)
            grid = cnn if j == 0 else encode(base.base.vision, pixels)
            z = torch.cat([summary(pooled[batch]) for batch in idx.split(60)])
            views.append(
                {"summary": z, "point": pooled[9:], "grid": grid[9:].half(), "road": road[9:], "pose": p}
            )
        data = {key: torch.stack([view[key] for view in views], 1) for key in views[0]}
        batches = [vision.base_window(base, cnn[b], views[0]["pose"][b]) for b in idx.split(24)]
        data["motion"], data["plan"], data["action"] = [
            torch.cat(parts) for parts in zip(*batches, strict=True)
        ]
        assert all(x.isfinite().all() for x in data.values())
        path = CACHE / f"{n}.pt"
        save(path, {k: v.cpu() for k, v in data.items()})
        report["files"][n] = {"cache": sha(path), "image": sha(images), "label": sha(LABELS / f"{n}.npz")}
        if not i:
            report["shapes"] = {k: list(v.shape) for k, v in data.items()}
            print(report["shapes"])
        print(i + 1, n[:8], round(time.monotonic() - tic, 1), "s")
    report["seconds"] = time.monotonic() - tic
    write("cache.json", report)
    save(CACHE / "source.pt", summary.state_dict())


if __name__ == "__main__":
    main()
