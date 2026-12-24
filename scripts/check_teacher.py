"""CPU-only checks of the fitted model, held-out predictions, and teacher target provenance."""

import json

import numpy as np
import torch
from springbok import SPLIT
from springbok.teacher import BASE, CKPT, OUT, code_hashes, report, sha
from train_springbok import END
from train_teacher import metrics, scores


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def state(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    sel, ev, abl, exp = map(read, ["selection", "evaluation", "ablation", "export"])
    assert not set(sel["dev"]) & set(sel["fit"]) and sorted(sel["dev"] + sel["fit"]) == sorted(SPLIT["train"])
    assert sha(BASE / "best.pt") == sel["source"]
    base = state(BASE / "best.pt")["model"]
    for key, filename in (("visual", "visual.pt"), ("motion", "best.pt")):
        log = read(key + "-tune")
        winner = min(log["history"], key=lambda row: row["ade5_m"])
        assert log["train"] == sel["fit"] and log["dev"] == sel["dev"]
        assert sel["epochs"][key] == winner["epoch"]
        assert sha(CKPT / filename) == ev["sha256"][key]
        net = state(CKPT / filename)
        assert net["split"] == SPLIT and net["base"] == sel["source"] and net["features"] == code_hashes()
        fit = net["summary"]
        assert fit == read(key + "-refit") and fit["train"] == SPLIT["train"] and not fit["dev"]
        assert len(fit["history"]) == winner["epoch"] and min(fit["gradients"].values()) > 0
    assert all(torch.equal(v, net["model"]["base." + k]) for k, v in base.items() if k.startswith("vision."))
    for k in ("temporal.spatial", "plan_head.2.weight", "action_head.2.weight"):
        assert not torch.equal(base[k], net["model"]["base." + k])
    assert abl["steps"] == fit["steps_per_epoch"] * len(fit["history"])
    replay = ev["replay"]
    assert replay["raw_motion_exact"] and replay["raw_visual_exact"] and replay["pairs"] == 8 * 249
    assert replay["future_perturbation_early"] == 0 and replay["future_perturbation_late"] > 0
    for key in ("visual", "kinematic", "motion"):
        z = np.load(OUT / (key + ".npz"))
        assert list(z["names"]) == SPLIT["val"] and np.array_equal(z["frame_ids"], END * 4)
        stats = scores(z["pred"], z["action"], z["truth"], z["action_truth"])
        for k, v in stats.items():
            np.testing.assert_allclose(v, ev["scores"][key][k])
    y = z["truth"]
    pred = z["pred"]
    groups = {}
    for tag, mask in [
        ("below_2", y[:, 0, 3] < 2),
        ("2_to_15", (y[:, 0, 3] >= 2) & (y[:, 0, 3] < 15)),
        ("above_15", y[:, 0, 3] >= 15),
    ]:
        if mask.any():
            result = metrics(pred[mask, :, :2], y[mask, :, :2])
            groups[tag] = dict(
                windows=int(mask.sum()),
                speed_mae_mps=float(np.abs(y[mask, 0, 3] - pred[mask, 0, 3]).mean()),
                ade5_m=result["ade5_m"],
            )
    dest = OUT / "training-targets.npz"
    assert sha(dest) == exp["sha256"] and max(exp["aligned_max_abs"].values()) == 0
    with np.load(dest) as x:
        assert list(x["names"]) == exp["names"] == SPLIT["train"] and not set(x["names"]) & set(z["names"])
        assert str(x["teacher_sha"]) == exp["teacher_sha"] == ev["sha256"]["motion"]
        assert np.array_equal(x["indices"], np.arange(10, 250)) and list(x["lag"]) == exp["lag"]
        for k, shape in exp["arrays"].items():
            assert list(x[k].shape) == shape and np.isfinite(x[k]).all()
        assert x["plan"].shape == (31, 240, 33, 15) and x["action"].shape == (31, 240, 2)
    summary = dict(
        encoder_unchanged=True,
        policy_updated=True,
        steps=abl["steps"],
        heldout_windows=len(pred),
        targets=exp["windows"],
        teacher=exp["teacher_sha"],
        groups_mps=groups,
    )
    report("checks.json", summary)
    print("OK", summary)


if __name__ == "__main__":
    main()
