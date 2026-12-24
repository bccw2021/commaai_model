"""Independent raw camera replay and optional export of training-only plans and actions."""

import argparse
import time

import numpy as np
import torch
from fit_visual_spatial import motion_cache
from springbok import IMAGES
from springbok.model import pair_frames
from springbok_visual import CACHE, CKPT, OUT, SPLIT, read, sha, write
from springbok_visual.spatial import grid_features, load_spatial
from train_springbok import END
from train_teacher import history, scores


def read_frames(n):
    return torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()


@torch.no_grad()
def predict(net, frames):
    if frames.shape[1:] != (11, 2, 6, 128, 256) or frames.dtype != torch.uint8:
        raise ValueError("Expected uint8 [B,11,2,6,128,256] calibrated 5 Hz camera pairs")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(pair_frames(frames))
    return {key: out[key][:, -1].float() for key in ("plan", "action")}


def cached(net, n, meta):
    path = CACHE / f"{n}.tuned.npy"
    assert sha(path) == meta["segments"][n]["tuned"]
    z = grid_features(torch.from_numpy(np.load(path, mmap_mode="c")).cuda(), net.basis)
    return z, motion_cache([n])[0, 1:]


def sequence(net, z, m, ends, **kwargs):
    # Caches start at t=1, so shift the camera indices by one.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = [
            net.policy((z[idx], m[idx]), **kwargs)
            for idx in history(torch.as_tensor(ends, device="cuda") - 1).split(24)
        ]
    return {k: torch.cat([p[k][:, -1] for p in pred]).cpu().numpy() for k in ("plan", "action")}


@torch.no_grad()
def replay(net, model_sha, meta):
    ts = time.monotonic()
    names = SPLIT["val"]
    results = {k: [] for k in ("grid-tuned", "road", "masked")}
    features = {"grid": 0.0, "motion": 0.0}
    for n in names:
        frames = read_frames(n)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            chunks = [net.vision(pair_frames(frames[None, t : t + 81])) for t in range(0, 249, 80)]
        z, m = [torch.cat(chunk, 1)[0] for chunk in zip(*chunks, strict=True)]
        assert z.shape == (249, 2, 512) and m.shape == (249, 692)
        for key, v, ref in zip(features, (z, m), cached(net, n, meta), strict=True):
            features[key] = max(features[key], float((v - ref).abs().max()))
        results["grid-tuned"].append(sequence(net, z, m, END))
        results["road"].append(sequence(net, z, m, END, mask_visual=True))
        results["masked"].append(sequence(net, z, m, END, mask_visual=True, mask_road=True))
        print(n, features, round(time.monotonic() - ts, 2))
    assert features["motion"] == 0.0 and features["grid"] <= 1e-4
    checks = {}
    for key, items in results.items():
        p, a = [np.concatenate([item[k] for item in items]) for k in ("plan", "action")]
        ref = np.load(OUT / f"{key}.npz")
        assert np.array_equal(ref["frame_ids"], END * 4) and ref["names"].tolist() == names
        diff = dict(plan=float(np.abs(p - ref["pred"]).max()), action=float(np.abs(a - ref["action"]).max()))
        print(key, diff)
        assert diff["plan"] < 1e-3 and diff["action"] < 1e-4
        checks[key] = dict(max_abs=diff, metrics=scores(p, a, ref["truth"], ref["action_truth"]))
    x = frames[None, 50:61]
    bad = x.clone()
    bad[:, 6:] = 255 - bad[:, 6:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = net(pair_frames(x))
        changed = net(pair_frames(bad))
    early = max(float((original[k][:, :5] - changed[k][:, :5]).abs().max()) for k in original)
    late = float((original["plan"][:, 5:] - changed["plan"][:, 5:]).abs().max())
    assert early == 0 and late > 0
    write(
        "replay.json",
        dict(
            sha256=model_sha,
            clips=names,
            pairs=249 * len(names),
            windows=len(names) * len(END),
            max_abs=features,
            results=checks,
            early=early,
            late=late,
            seconds=time.monotonic() - ts,
        ),
    )


@torch.no_grad()
def export(net, model_sha, meta):
    names = SPLIT["train"]
    assert not set(names) & set(SPLIT["val"])
    ids = np.arange(10, 250)
    pred = [sequence(net, *cached(net, n, meta), ids) for n in names]
    arrays = {k: np.stack([p[k] for p in pred]) for k in pred[0]}
    assert all(np.isfinite(a).all() for a in arrays.values())
    direct = predict(net, read_frames(names[0])[None, :11])
    diff = {k: float(np.abs(p.cpu().numpy() - arrays[k][0, :1]).max()) for k, p in direct.items()}
    print("single-window vs cache", diff)
    assert diff["plan"] < 0.1 and diff["action"] < 0.01
    path = OUT / "training-targets.npz"
    np.savez(path, **arrays, names=names, indices=ids, lag=[0.3, 0.5], teacher_sha=model_sha)
    write(
        "export.json",
        dict(
            names=names,
            windows=len(names) * len(ids),
            lag=[0.3, 0.5],
            model=model_sha,
            shapes={k: list(v.shape) for k, v in arrays.items()},
            single_max_abs=diff,
            sha256=sha(path),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    model_sha = sha(CKPT / "spatial.pt")
    assert model_sha == read("grid-evaluation.json")["sha256"]
    net = load_spatial()
    n = SPLIT["val"][0]
    out = predict(net, read_frames(n)[None, 50:61])
    print(
        "clip", n, "5Hz index", 60, "speed", float(out["plan"][0, 0, 3]), "action", out["action"][0].tolist()
    )
    if args.replay or args.export:
        meta = read("encoded.json")
        assert meta["sha256"] == read("grid-evaluation.json")["encoder"] and meta["split"] == SPLIT
        if args.replay:
            replay(net, model_sha, meta)
        if args.export:
            export(net, model_sha, meta)


if __name__ == "__main__":
    main()
