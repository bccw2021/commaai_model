"""Audit the saved V3 run and verify a raw replay, including the causal window boundary."""

from itertools import chain
from pathlib import Path

import numpy as np
import torch
from evaluate_v3 import summarize
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import IMAGES, LABELS, SPLIT
from springbok_match import CACHE as PREV_CACHE
from springbok_match import CKPT as PRIOR
from springbok_match import OUT as PRIOR_OUT
from springbok_match import cost
from springbok_match import read as old
from springbok_v3 import CACHE, CKPT, OUT, motion, observations, read, sha, write
from springbok_v3.policy import head, load
from train_springbok import END
from train_v3 import DURATIONS


def audit():
    cache, windows, tr, meta, ev = [
        read(name + ".json") for name in ("cache", "windows", "training", "model", "evaluation")
    ]
    names, val = SPLIT["train"], SPLIT["val"]
    assert cache["train"] == windows["train"] == tr["train"] == meta["train"] == names
    assert set(cache["clips"]) == set(names) and ev["validation"] == val
    assert len(set(names + val)) == 39 and len(names) == 31 and len(val) == 8
    assert len(tr["folds"]) == 5 and sorted(chain.from_iterable(tr["folds"])) == sorted(names)
    assert windows["sha"] == tr["windows"] == sha(CACHE / "windows.pt")
    assert cache["code"] == sha(Path(observations.__file__)) and cache["cost"] == sha(Path(cost.__file__))
    assert windows["code"] == sha(Path(motion.__file__))
    assert tr["train_code"] == sha(Path(__file__).with_name("train_v3.py"))
    assert meta["parent"] == old("checks.json")["sha"] == sha(PRIOR / "match.pt")
    assert old("checks.json")["history"] == sha(PRIOR / "history.pt")
    assert cache["source"] == sha(DEFAULT_WEIGHTS) and cache["graph"] == meta["graph"] == sha(
        Path(graph.__file__)
    )
    assert ev["model"] == meta["sha"] == sha(CKPT / "Springbok-V3.pt")
    assert sha(PRIOR_OUT / "history.npz") == old("checks.json")["files"]["history"]
    for n, row in cache["clips"].items():
        assert row["images"] == sha(IMAGES / f"{n}.npy") and row["labels"] == sha(LABELS / f"{n}.npz")
        assert row["adjacent"] == sha(PREV_CACHE / f"{n}.cost.npy") and row["extra"] == sha(
            CACHE / f"{n}.npz"
        )
    scores = {}
    for mode in motion.MODES:
        info = tr["modes"][mode]
        assert info["sha"] == sha(CKPT / f"{mode}.pt")
        assert len(info["runs"]) == 5
        for fit in [*info["runs"], info["fit"]]:
            assert fit["first_grad_norm"] > 0 and min(fit["delta"].values()) > 0
        assert info["selected"] == min(DURATIONS, key=lambda k: info["oof"][str(k)]["score"])
        assert len(info["fit"]["epochs"]) == info["selected"]
        scores[mode] = info["oof"][str(info["selected"])]["score"]
        np.testing.assert_allclose(np.mean(info["oof_clips"], axis=0)[-1], scores[mode], rtol=1e-5)
    assert min(scores, key=scores.get) == tr["selected"] == meta["mode"] == ev["mode"]
    assert meta["motion"] == tr["modes"][tr["selected"]]["sha"]
    assert ev["predictions"] == sha(OUT / "predictions.npz")
    with np.load(OUT / "predictions.npz") as z:
        assert z["names"].tolist() == val and np.array_equal(z["frame_ids"], 4 * END)
        assert ev["windows"] == 384 and z["v3_plan"].shape == (384, 33, 15)
        np.testing.assert_array_equal(
            z["truth"], np.concatenate([np.load(LABELS / f"{n}.npz")["plan"][END] for n in val])
        )
        for key, row in ev["scores"].items():
            x = summarize(z[key + "_plan"], z[key + "_action"], z["truth"], z["action_truth"])
            for metric in ("speed_mae_mps", "ade5_m", "fde5_m", "accel_mae", "yaw_mae", "action_mae"):
                np.testing.assert_allclose(row[metric], x[metric], atol=1e-6)
        np.testing.assert_allclose(z["raw_plan"][:, 0, 3], z["speed_swap_plan"][:, 0, 3], atol=1e-6)
        for field in ("plan", "action", "speed_scale"):
            np.testing.assert_allclose(z["v3_" + field], z[meta["mode"] + "_" + field], atol=1e-4, rtol=0)
    return meta


@torch.inference_mode()
def test():
    n = SPLIT["train"][0]
    x = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")[50:61]).cuda()[None]
    net = load()
    assert not net.training and all(not p.requires_grad for p in net.parameters())
    z = net(x)
    changed = x.clone()
    changed[:, 6:] = 255 - changed[:, 6:]
    other = net(changed)
    early = max(float((z[k][:, :5] - other[k][:, :5]).abs().max()) for k in z)
    late = float((z["plan"][:, 5:] - other["plan"][:, 5:]).abs().max())
    assert early == 0 and late > 0
    assert all(v.isfinite().all() for v in net(torch.zeros_like(x)).values())
    try:
        net(x[:, :-1])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid window accepted")
    prior = observations.Pose().cuda().eval()
    c = cost.sequence(x)
    extra = observations.multigap(x, c)
    p = prior(x)
    ref = motion.features(c, extra, p)
    # Invalid long-baseline prefixes may contain data from before the current training window.
    extra[:, :1, 0] = 100
    extra[:, :2, 1] = -100
    torch.testing.assert_close(ref, motion.features(c, extra, p), atol=0, rtol=0)
    saved = torch.load(CACHE / "windows.pt", map_location="cpu", weights_only=True)["x"][0, 50]
    error = float((saved - ref[0].cpu()).abs().max())
    # The training pose extractor groups 48 frames together. Match that grouping first,
    # then quantify batch sensitivity separately at the exported speed output.
    full = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()[None]
    same = prior(full)
    with np.load(CACHE / f"{n}.npz") as raw:
        torch.testing.assert_close(same[0].cpu(), torch.from_numpy(raw["pose"]), atol=1e-5, rtol=1e-5)
    aligned = motion.features(c, extra, same[:, 50:60])
    torch.testing.assert_close(saved, aligned[0].cpu(), atol=1e-4, rtol=1e-5)
    aligned_error = float((saved - aligned[0].cpu()).abs().max())
    assert net.estimator.mode == "pose"
    single = []
    for name in SPLIT["val"]:
        frames = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        for end in END:
            # Speed is copied directly into the t=0 plan knot by drive().
            po = net.pose(frames[None, end - 10 : end + 1])
            single.append(net.estimator(motion.pose_features(po))["speed"][0, -1])
    with np.load(OUT / "predictions.npz") as z:
        delta = np.abs(torch.stack(single).cpu().numpy() - z["v3_plan"][:, 0, 3])
        single_mae = float(np.abs(torch.stack(single).cpu().numpy() - z["truth"][:, 0, 3]).mean())
    assert float(delta.mean()) < 0.02 and float(delta.max()) < 0.10
    for mode in motion.MODES:
        model = head(mode).cuda()
        inp = motion.inputs(ref, mode)
        alt = inp.clone()
        alt[:, 5:] += 3
        a, b = model(inp), model(alt)
        assert all(torch.equal(a[k][:, :5], b[k][:, :5]) for k in a)
    return {
        "early": early,
        "late": late,
        "invalid_input_rejected": True,
        "blank_finite": True,
        "prefix_mask": True,
        "single_feature_diff": error,
        "aligned_feature_diff": aligned_error,
        "batch_speed_max": float(delta.max()),
        "batch_speed_mean": float(delta.mean()),
        "single_window_speed_mae": single_mae,
        "all_heads_causal": True,
    }


if __name__ == "__main__":
    model = audit()
    result = test()
    checks = dict(
        model=model["sha"],
        split=[31, 8],
        fit_windows=7440,
        validation_windows=384,
        hashes_verified=True,
        metrics_recomputed=True,
        grouped_selection=True,
        **result,
    )
    print(checks)
    write("checks.json", checks)
