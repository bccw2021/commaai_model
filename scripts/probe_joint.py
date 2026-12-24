"""Compare representations with identical post-hoc linear probes and frozen road policy."""

import time

import numpy as np
import torch
from cache_visual import encode
from fit_visual import fit, motion, windows
from fit_visual_spatial import correct, motion_cache
from probe_visual import labels
from spatial_visual import probes, projection
from springbok import IMAGES, SPLIT
from springbok.model import pair_frames
from springbok.teacher import sha
from springbok_joint import CACHE, CKPT, OUT, load_joint, read, report
from springbok_visual import CKPT as PRIOR
from springbok_visual import flip
from springbok_visual import read as prior_report
from springbok_visual.model import descriptors
from springbok_visual.spatial import grid_features, load_spatial, road_features
from train_springbok import END, save
from train_teacher import history, scores


def cache(net):
    model = sha(CKPT / "joint.pt")
    assert model == read("model.json")["sha256"]
    path = OUT / "cache.json"
    info = read("cache.json") if path.exists() else dict(model=model, clips={})
    assert model == info["model"]
    start = time.monotonic()
    for n in SPLIT["train"] + SPLIT["val"]:
        f = CACHE / f"{n}.npy"
        if n in info["clips"] and f.exists() and sha(f) == info["clips"][n]:
            continue
        pair = pair_frames(torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()[None])[0]
        feat = torch.stack([encode(net.vision, view) for view in (pair, flip(pair))], 1)
        assert feat.shape == (249, 2, 32, 512) and feat.isfinite().all()
        np.save(f, feat.cpu().numpy())
        info["clips"][n] = sha(f)
        report("cache.json", info)
        print("tokens", len(info["clips"]), round(time.monotonic() - start, 1))


def tokens(names):
    return torch.stack([torch.from_numpy(np.load(CACHE / f"{n}.npy", mmap_mode="c")).cuda() for n in names])


def road(net, names, train):
    p, a, gt, actions = motion(net, names, train)
    m = motion_cache(names).flatten(0, 1)
    ids = windows(names, train)
    feat = torch.cat([road_features(m[history(idx)])[:, -1] for idx in ids.split(128)])
    p, a = correct(p, a, net.road.correct(feat))
    return p, a, gt, actions


def readout(grid, names, train):
    z = torch.cat([torch.zeros_like(grid[:, :1]), grid], 1).flatten(0, 1)
    return torch.cat([descriptors(z[history(idx)])[:, -1] for idx in windows(names, train).split(128)])


@torch.no_grad()
def run():
    net = load_joint()
    cache(net)
    tr, va = SPLIT["train"], SPLIT["val"]
    x = tokens(tr)
    basis, frac = projection(x)
    x_grid = grid_features(x, basis)
    raw = x[:, :, 0].mean(-2).flatten(0, 1)
    eig = torch.linalg.eigvalsh(torch.cov(raw.T)).clamp_min(0)
    weights = eig / eig.sum()
    rank = float((-(weights * weights.clamp_min(1e-10).log()).sum()).exp())
    # Retain the previous frozen movement baseline. Fit the same appearance readout for comparison.
    previous = PRIOR / "spatial.pt"
    assert sha(previous) == prior_report("grid-evaluation.json")["sha256"]
    hybrid = load_spatial(previous)
    p, a, g, b = road(hybrid, tr, True)
    selected = fit(hybrid, readout(x_grid, tr, True), torch.cat([(g - p).flatten(1), b - a], -1))
    hybrid.basis.copy_(basis)
    hybrid.teacher.base.vision.load_state_dict(net.vision.state_dict())
    from springbok.teacher import code_hashes

    file = CKPT / "motion-control.pt"
    save(
        file,
        dict(
            model=hybrid.state_dict(),
            split=SPLIT,
            features=code_hashes(),
            encoder=sha(CKPT / "joint.pt"),
            source=sha(previous),
        ),
    )
    z = tokens(va)
    z_grid = grid_features(z, basis)
    train_y = labels(tr)
    val_y = labels(va)[:, END - 1]
    result = dict(
        model=sha(CKPT / "joint.pt"),
        rank=rank,
        variance=frac,
        selected=selected,
        hybrid_sha=sha(file),
        mean=probes(x.mean(-2), z[:, END - 1].mean(-2), train_y, val_y),
        grid=probes(x_grid, z_grid[:, END - 1], train_y, val_y),
    )
    p, a, g, b = road(hybrid, va, False)
    p, a = correct(p, a, hybrid.correct(readout(z_grid, va, False)))
    arrays = [v.cpu().numpy() for v in (p, a, g, b)]
    assert all(np.isfinite(v).all() for v in arrays)
    result["hybrid"] = scores(*arrays)
    np.savez(
        OUT / "motion-control.npz",
        pred=arrays[0],
        action=arrays[1],
        truth=arrays[2],
        action_truth=arrays[3],
        names=va,
        frame_ids=END * 4,
    )
    print(
        "rank",
        rank,
        "global",
        result["mean"]["single"],
        "grid",
        result["grid"]["single"],
        "hybrid",
        result["hybrid"],
    )
    report("probes.json", result)


if __name__ == "__main__":
    run()
