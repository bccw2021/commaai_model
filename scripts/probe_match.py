"""Measure pooled rank and fixed-protocol probes, separately from the image matcher."""

import numpy as np
import torch
from cache_visual import encode
from probe_visual import labels
from spatial_visual import probes, projection
from springbok import IMAGES, SPLIT
from springbok.model import pair_frames
from springbok_joint import read as prior
from springbok_match import CKPT, read, sha, write
from springbok_match.model import load_match
from springbok_visual import flip
from springbok_visual.spatial import grid_features
from train_springbok import END


def tiles(net, names):
    out = []
    for i, n in enumerate(names):
        cam = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        pairs = pair_frames(cam[None])[0]
        out.append(torch.stack([encode(net.vision, v) for v in (pairs, flip(pairs))], 1))
        if (i + 1) % 5 == 0 or i == len(names) - 1:
            print(i + 1, len(names))
    return torch.stack(out)


@torch.no_grad()
def run():
    h = sha(CKPT / "match.pt")
    assert read("model.json")["sha"] == h
    assert prior("probes.json")["model"] == read("train.json")["base"]
    tr, va = SPLIT["train"], SPLIT["val"]
    net = load_match()
    x = tiles(net, tr)
    basis, frac = projection(x)
    mu = x[:, :, 0].mean(-2).flatten(0, 1)
    eig = torch.linalg.eigvalsh(torch.cov(mu.T)).clamp_min(0)
    weights = eig / eig.sum()
    rank = float((-(weights * weights.clamp_min(1e-10).log()).sum()).exp())
    z = tiles(net, va)[:, END - 1]
    y, t = labels(tr), labels(va)[:, END - 1]
    result = dict(
        model=h,
        train=tr,
        val=va,
        rank=rank,
        variance=frac,
        mean_std=float(mu.std(0).mean()),
        mean=probes(x.mean(-2), z.mean(-2), y, t),
        grid=probes(grid_features(x, basis), grid_features(z, basis), y, t),
    )
    print(
        "entropy rank",
        rank,
        "variance fraction",
        frac,
        "global",
        result["mean"]["single"],
        "grid",
        result["grid"]["single"],
    )
    write("probes.json", result)


if __name__ == "__main__":
    run()
