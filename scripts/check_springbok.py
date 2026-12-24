"""Validate saved checkpoints, split integrity, frames and reward alignment after both stages."""

import hashlib
import json

import numpy as np
import torch
from posttrain_springbok import reference
from springbok import CKPT, OUT, SPLIT
from train_springbok import metrics


def read(path):
    return json.loads((OUT / path).read_text())


def main():
    report = read("reload.json")
    summary = read("posttrain/summary.json")
    paths = {}
    for path in sorted(CKPT.glob("*.pt")):
        with path.open("rb") as file:
            paths[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
    assert paths["best.pt"] == report["sha256"] == summary["base_sha256"]
    assert report["early_max_abs"] == 0 and report["late_max_abs"] > 0
    assert max(report["reload_max_abs"].values()) < 1e-5
    for name in ("best.pt", "last.pt", "temporal-control.pt", "residual-td3.pt"):
        data = torch.load(CKPT / name, weights_only=True, map_location="cpu", mmap=True)
        if "model" in data:
            assert data["split"] == SPLIT and data["epoch"] == 2
            assert all(torch.isfinite(t).all() for t in data["model"].values())
        else:
            assert data["base_sha256"] == paths["best.pt"]
    assert data["train_segments"] == [r["segment"] for r in summary["episodes"][:2]]
    assert summary["critic_updates"] == 24 and summary["actor_updates"] == 12
    assert len(data["history"]) == 24 and all(torch.isfinite(p).all() for p in data["actor"].values())
    for epoch in (1, 2):
        steps = read(f"steps-{epoch}.json")
        assert len(steps) == 93 and np.isfinite([list(r.values()) for r in steps]).all()
        assert min(read(f"gradients-{epoch}.json").values()) > 0
    for key, ref in [
        ("predictions.npz", report["scores"]),
        ("temporal-predictions.npz", read("temporal-reload.json")["metrics"]),
    ]:
        with np.load(OUT / key) as p:
            assert list(p["names"]) == SPLIT["val"] and p["pred"].shape == (384, 33, 15)
            scores = metrics(p["pred"][..., :2], p["truth"][..., :2])
            assert abs(scores["ade5_m"] - ref["ade5_m"]) < 1e-6
    total = 0
    for r in summary["episodes"]:
        tag = r["tag"]
        episode = read(f"posttrain/{tag}.json")
        with np.load(OUT / "posttrain" / f"{tag}.npz") as file:
            images = file["generated"]
            plans = file["plans"]
        n = episode["frames"]
        assert images.shape == (n, 6, 128, 256) and images.dtype == np.uint8
        assert plans.shape == (n, 33, 15) and np.isfinite(plans).all()
        assert r["segment"] in SPLIT["train" if r["explore"] else "val"]
        assert abs(images.astype(float).std(axis=(2, 3))).min() > 1
        rewards = []
        for i, step in enumerate(episode["steps"]):
            if i < 3:
                assert step["reward"] is None
                continue
            target = reference(plans[i - 3])
            np.testing.assert_allclose(target, step["target"])
            rewards.append(max(0.0, 3.0 - abs(np.asarray(step["achieved"]) - target).sum()))
        assert abs(float(np.mean(rewards)) - r["mean_reward"]) < 1e-6
        total += n
    a, b = summary["episodes"][-2:]
    assert a["segment"] == b["segment"] and a["seed"] == b["seed"]
    result = dict(
        passed=True,
        sha256=paths,
        pretrain_updates=186,
        matched_windows=384,
        generated_frames=total,
        layout="NCHW",
        verified_rewards=total - 12,
        paired_reward_difference=b["mean_reward"] - a["mean_reward"],
    )
    print(result)
    (OUT / "checks.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
