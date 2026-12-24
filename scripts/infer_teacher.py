"""Offline teacher inference. Export training-only targets at the fixed evaluation lag on request."""

import argparse
import json

import numpy as np
import torch
from springbok import IMAGES, LABELS, SPLIT
from springbok.model import pair_frames
from springbok.teacher import (
    CACHE,
    CKPT,
    OUT,
    code_hashes,
    load_teacher,
    packed_features,
    report,
    sha,
)


@torch.no_grad()
def predict(net, frames):
    if frames.dtype != torch.uint8 or frames.shape[1:] != (11, 2, 6, 128, 256):
        raise ValueError("Expected calibrated uint8 cameras in [B,11,2,6,128,256]")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = net(pair_frames(frames))
    return {k: pred[k][:, -1].float() for k in ("plan", "action", "plan_logb", "action_logb")}


@torch.no_grad()
def export(net, model_sha):
    # Frozen encoder cache, never load ground-truth plans or use validation segments for targets.
    source = json.loads((OUT / "selection.json").read_text())["source"]
    assert json.loads((LABELS / "token_source.json").read_text()) == dict(split=SPLIT, base_sha256=source)
    for filename, key in (("features", "springbok.motion"), ("sweep", "springbok.sweep")):
        assert json.loads((CACHE / (filename + ".json")).read_text()) == dict(
            split=SPLIT, sha=code_hashes()[key]
        )
    names = SPLIT["train"]
    assert not set(names) & set(SPLIT["val"])
    ids = torch.arange(10, 250, device="cuda")
    ix = ids[:, None] + torch.arange(-9, 1, device="cuda")
    records = {k: [] for k in ("plan", "action", "plan_logb", "action_logb")}
    for n in names:
        v = torch.from_numpy(np.load(LABELS / f"{n}.tokens.npy")).cuda()
        m = np.load(CACHE / f"{n}.npy")
        sw = np.load(CACHE / f"{n}.sweep.npy").reshape(250, -1)
        f = packed_features(v, torch.from_numpy(np.concatenate([m, sw], axis=1)).cuda())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predictions = [net.policy(f[step]) for step in ix.split(24)]
        for k in records:
            records[k].append(torch.cat([o[k][:, -1].float() for o in predictions]).cpu().numpy())
    arrays = {k: np.stack(v) for k, v in records.items()}
    assert all(np.isfinite(a).all() for a in arrays.values())
    # Match a batch from raw pixels to the same cached batch, including both camera views.
    raw = torch.from_numpy(np.load(IMAGES / (names[0] + ".npy"), mmap_mode="c")[:81]).cuda()
    windows = raw[torch.arange(24, device="cuda")[:, None] + torch.arange(11, device="cuda")]
    direct = predict(net, windows)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        aligned = net.vision(pair_frames(raw[None]))[0]
        checked = net.policy(aligned[ix[:24] - 1])
    exact = {}
    deltas = {}
    for k, values in arrays.items():
        exact[k] = float(abs(checked[k][:, -1].float().cpu().numpy() - values[0, :24]).max())
        deltas[k] = float(abs(direct[k].cpu().numpy() - values[0, :24]).max())
    print("camera vs cache", deltas)
    print("matched batch sizes", exact)
    assert max(exact.values()) == 0.0
    from train_pilot import metrics

    size_diff = metrics(direct["plan"].cpu().numpy()[..., :2], arrays["plan"][0, :24, :, :2])
    assert np.isfinite(list(deltas.values())).all() and size_diff["ade5_m"] < 0.05 and deltas["action"] < 0.01
    dest = OUT / "training-targets.npz"
    np.savez(dest, **arrays, names=names, indices=ids.cpu().numpy(), lag=[0.3, 0.5], teacher_sha=model_sha)
    report(
        "export.json",
        dict(
            names=names,
            windows=len(names) * len(ids),
            lag=[0.3, 0.5],
            teacher_sha=model_sha,
            arrays={k: list(a.shape) for k, a in arrays.items()},
            aligned_max_abs=exact,
            window_max_abs=deltas,
            window_path_delta=size_diff,
            sha256=sha(dest),
        ),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    h = sha(CKPT / "best.pt")
    assert h == json.loads((OUT / "evaluation.json").read_text())["sha256"]["motion"]
    net, _ = load_teacher()
    n = SPLIT["val"][0]
    x = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")[50:61]).cuda()
    pred = predict(net, x[None])
    print(
        "segment",
        n,
        "5 Hz index",
        60,
        "speed",
        pred["plan"][0, 0, 3].item(),
        "command",
        pred["action"][0].tolist(),
    )
    if args.export:
        export(net, h)


if __name__ == "__main__":
    main()
