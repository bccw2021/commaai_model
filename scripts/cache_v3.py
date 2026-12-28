"""Precompute only image-derived observations, on the 31 training clips."""

import time
from pathlib import Path

import numpy as np
import torch
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import IMAGES, LABELS, SPLIT
from springbok_match import CACHE as OLD
from springbok_match import cost
from springbok_match import read as prior
from springbok_v3 import CACHE, sha, write
from springbok_v3 import observations as obs


@torch.no_grad()
def main():
    tic = time.monotonic()
    names = SPLIT["train"]
    old = prior("cache.json")
    assert old["train"] == names and not set(names) & set(SPLIT["val"])
    assert old["sha"] == sha(Path(cost.__file__))
    source = sha(DEFAULT_WEIGHTS)
    pose = obs.Pose().cuda().eval()
    meta = {
        "train": names,
        "source": source,
        "graph": sha(Path(graph.__file__)),
        "cost": old["sha"],
        "code": sha(Path(obs.__file__)),
        "clips": {},
        "device": torch.cuda.get_device_name(),
    }
    for i, n in enumerate(names):
        src = IMAGES / f"{n}.npy"
        x = torch.from_numpy(np.load(src, mmap_mode="c")).cuda()[None]
        assert x.shape == (1, 250, 2, 6, 128, 256) and x.dtype == torch.uint8
        path = OLD / f"{n}.cost.npy"
        assert sha(path) == old["clips"][n]
        c = torch.from_numpy(np.load(path)).cuda()[None]
        long = obs.multigap(x, c)[0]
        p = pose(x)[0]
        assert p.shape == (249, 12) and long.shape == (249, 2, 6, 73)
        assert p.isfinite().all() and long.isfinite().all()
        dest = CACHE / f"{n}.npz"
        np.savez(dest, long=long.cpu().numpy(), pose=p.cpu().numpy())
        meta["clips"][n] = {
            "images": sha(src),
            "labels": sha(LABELS / f"{n}.npz"),
            "adjacent": sha(path),
            "extra": sha(dest),
        }
        print(i + 1, n[:8], round(time.monotonic() - tic, 1), "s")
    meta["seconds"] = time.monotonic() - tic
    write("cache.json", meta)


if __name__ == "__main__":
    main()
