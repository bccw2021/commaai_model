"""Build all 31 x 240 overlapping training windows. Masks reset at each window."""

from pathlib import Path

import numpy as np
import torch
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import LABELS, SPLIT
from springbok_match import CACHE as PREVIOUS
from springbok_match import cost
from springbok_v3 import CACHE, motion, observations, read, sha, write


@torch.no_grad()
def main():
    meta = read("cache.json")
    names = SPLIT["train"]
    assert meta["train"] == names and set(meta["clips"]) == set(names)
    assert sha(Path(cost.__file__)) == meta["cost"] and sha(Path(observations.__file__)) == meta["code"]
    assert sha(DEFAULT_WEIGHTS) == meta["source"] and sha(Path(graph.__file__)) == meta["graph"]
    ids = torch.arange(240, device="cuda")[:, None] + torch.arange(10, device="cuda")
    assert ids.min() == 0 and ids.max() == 248
    x, y = [], []
    for n in names:
        row = meta["clips"][n]
        adj, extra, label = PREVIOUS / f"{n}.cost.npy", CACHE / f"{n}.npz", LABELS / f"{n}.npz"
        assert sha(adj) == row["adjacent"] and sha(extra) == row["extra"] and sha(label) == row["labels"]
        c = torch.from_numpy(np.load(adj)).cuda()
        with np.load(extra) as data:
            long, p = [torch.from_numpy(data[k]).cuda() for k in ("long", "pose")]
        with np.load(label) as data:
            plan = torch.from_numpy(data["plan"][1:]).cuda()
        x.append(motion.features(c[ids], long[ids], p[ids]))
        # 0.625 s, 1.40625 s and 2.5 s forward positions on the 33 plan knots.
        y.append(torch.cat([plan[:, 0, [3, 6, 14]], plan[:, [8, 12, 16], 0]], -1)[ids])
    x, y = torch.stack(x), torch.stack(y)
    assert x.isfinite().all() and y.isfinite().all()
    path = CACHE / "windows.pt"
    torch.save({"train": names, "x": x.cpu(), "y": y.cpu()}, path)
    metrics = {
        k: float((v[:, :, -1] - y[:, :, -1, 0]).abs().mean())
        for k, v in {"geometry": x[..., 0], "raw_pose": x[..., -8]}.items()
    }
    print(x.shape, y.shape, metrics)
    write(
        "windows.json",
        {
            "train": names,
            "shape": list(x.shape),
            "sha": sha(path),
            "code": sha(Path(motion.__file__)),
            "train_mae": metrics,
        },
    )


if __name__ == "__main__":
    main()
