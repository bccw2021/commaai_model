"""CPU-only audit of the saved checkpoints, split, reward history and paired comparisons."""

import json

import numpy as np
import torch
from comma_repro import CKPT, LABELS, OUT, PACKAGE, SHA, SPLIT, digest, report
from posttrain_springbok import reference
from springbok import CKPT as LARGE
from springbok import OUT as LARGE_OUT
from train_pilot import metrics


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def main():
    if not __debug__:
        raise RuntimeError("Run verification with Python assertions enabled")
    enc, training, exp = map(read, ["encoded", "world-training", "world-export"])
    gt, kd, rl, ev = map(read, ["scarab-control", "scarab-stages", "rollouts", "evaluation"])
    files = {p.name: digest(p) for p in sorted(CKPT.glob("*.pt"))}
    assert digest(PACKAGE) == training["source"] == exp["source"] == SHA
    assert files["world4b.pt"] == exp["trained_sha"]
    assert files["world4b-quantized.pt"] == exp["quantized_sha"] == rl["world"] == ev["world"]
    assert exp["history_delta"] == 0 and exp["current_delta"] > 0 and exp["max_reload_delta"] < 1e-4
    assert exp["quantization"]["NVFP4Tensor"] == exp["quantization"]["Float8Tensor"] == 112
    assert enc["split"] == training["split"] == SPLIT and enc["frames"] == 9750
    assert training["history"] == ["bidirectional", "block_causal"]
    for stage in training["history"]:
        steps = [r for r in training["steps"] if r["stage"] == stage]
        assert sorted(r["name"] for r in steps) == sorted(SPLIT["train"])
        test = training[stage + "_test"]
        assert test["grad_tensors"] == 688 and test["active_blocks"] == 56 and test["weight_delta"] > 0
    assert gt["teacher_sha"] == kd["teacher_sha"] == rl["base"]["springbok"] == digest(LARGE / "best.pt")
    assert gt["teacher_sha"] == json.loads((LARGE_OUT / "reload.json").read_text())["sha256"]
    assert gt["branch_sha"] == kd["branch_sha"] == files["scarab-supervised.pt"]
    assert files["scarab-mid.pt"] == rl["base"]["scarab"] == ev["source"]["base_sha256"]
    assert files["scarab-final.pt"] == ev["source"]["actor_sha256"]
    assert len(kd["train"]["supervised"]) == len(kd["train"]["mid"]) == 93
    for a, b in zip(gt["train"]["mid"], kd["train"]["mid"], strict=True):
        assert a["ids"] == b["ids"] and a["lag"] == b["lag"] and a["kd"] == 0 and b["kd"] > 0
    assert len(rl["train"]) == 4 and len(rl["val"]) == 5
    assert len({(r["segment"], r["seed"], tuple(r["lag"])) for r in rl["val"]}) == 1
    frames = scored = 0
    for split in ("train", "val"):
        for row in rl[split]:
            tag = "sim/" + row["tag"]
            log = read(tag)
            steps = log.pop("steps")
            assert log == row and row["explore"] == (split == "train") and row["segment"] in SPLIT[split]
            with np.load(OUT / (tag + ".npz")) as data:
                rgb, plans = data["generated"], data["plans"]
            assert (
                rgb.shape == (len(steps), 6, 128, 256)
                and rgb.dtype == np.uint8
                and len(steps) == row["frames"]
            )
            assert plans.shape == (len(steps), 33, 15) and np.isfinite(plans).all()
            rewards = []
            for i, s in enumerate(steps):
                if i < 3:
                    assert s["reward"] is None
                    continue
                target = reference(plans[i - 3])
                np.testing.assert_allclose(target, s["target"])
                rewards.append(max(0.0, 3.0 - abs(target - s["achieved"]).sum()))
                np.testing.assert_allclose(rewards[-1], s["reward"])
            np.testing.assert_allclose(np.mean(rewards), row["mean_reward"])
            frames += len(steps)
            scored += len(rewards)
    for name in ("springbok", "scarab"):
        td = rl[name]
        assert td["critic_updates"] == 24 and td["actor_updates"] == 12 and td["replay"] == 22
        weights = torch.load(CKPT / (name + "-td3.pt"), weights_only=True, map_location="cpu", mmap=True)
        assert weights["base"] == rl["base"][name] and weights["source"] == rl["world"]
        assert weights["log"] == td
    assert rl["final_kd"]["windows"] == sum(r["frames"] for r in rl["train"])
    assert len(rl["final_kd"]["steps"]) == 24
    for k, h in ev["sha256"].items():
        f = k + ".safetensors"
        files[f] = digest(CKPT / f)
        assert files[f] == h
    pred = np.load(OUT / "evaluation.npz")
    assert list(pred["names"]) == SPLIT["val"] and ev["windows"] == len(pred["truth"]) == 384
    for k, values in ev["scores"].items():
        s = metrics(pred[k + "_plan"][..., :2], pred["truth"][..., :2])
        for name, value in s.items():
            np.testing.assert_allclose(values[name], value)
        np.testing.assert_allclose(
            abs(pred[k + "_action"] - pred["action_target"]).mean(0), values["action_mae"]
        )
    bench = read("bench")
    assert bench["names"] == SPLIT["val"] and bench["original"]["source"] == SHA
    assert bench["continued"]["source"] == rl["world"] and bench["steps"] == 30 and bench["cfg"] == 2
    labels = np.stack([np.load(LABELS / (name + ".npz"))["plan"][bench["target"]] for name in SPLIT["val"]])
    with np.load(OUT / "bench.npz") as b:
        for tag in ("original", "continued"):
            assert b[tag].shape == b["recorded"].shape == (8, 128, 256, 6)
            error = np.linalg.norm(b[tag + "_plans"][..., :2] - labels[..., :2], axis=-1).mean()
            np.testing.assert_allclose(error, bench[tag]["plan_xy_33_knots_m"], atol=1e-5)
            time = np.array(bench[tag]["sampling_decode_total_s"])
            np.testing.assert_allclose(time[:, :2].sum(1), time[:, 2])
            np.testing.assert_allclose(time[:, 2].mean(), bench[tag]["mean_s"])
    control = read("roundtrip")
    assert control["continued_sha"] == rl["world"] and control["quant_control"]["source"] == SHA
    with np.load(OUT / "roundtrip.npz") as c, np.load(OUT / "bench.npz") as b:
        error = np.linalg.norm(c["plans"][..., :2] - labels[..., :2], axis=-1).mean()
        np.testing.assert_allclose(error, control["quant_control"]["plan_xy_33_knots_m"], atol=1e-5)
        for tag in ("original", "continued"):
            diff = float(abs(c["images"].astype(float) - b[tag]).mean())
            np.testing.assert_allclose(diff, control["distances"][tag]["pixel_mae"])
    demo = read("inference")
    assert (
        demo["segment"] == rl["val"][0]["segment"]
        and demo["world_pixel_mae"] < 1
        and demo["world_plan_max_abs"] < 0.1
    )
    delta = np.array(
        [
            ev["by_segment"]["final_fp16"][n]["ade5_m"] - ev["by_segment"]["onnx"][n]["ade5_m"]
            for n in SPLIT["val"]
        ]
    )
    without = (delta.sum() - delta) / (len(delta) - 1)
    outcome = dict(
        sha256=files,
        world_steps=len(training["steps"]),
        same_batch_kd_steps=len(gt["train"]["mid"]),
        simulated_frames=frames,
        recomputed_rewards=scored,
        heldout_stream_frames=ev["frames_per_model"],
        heldout_windows=ev["windows"],
        closed_loop={r["tag"]: r["mean_reward"] for r in rl["val"]},
        ade5_m={k: v["ade5_m"] for k, v in ev["scores"].items()},
        final_minus_onnx_ade5_m=dict(
            by_segment=dict(zip(SPLIT["val"], delta.tolist(), strict=True)),
            improved_segments=int((delta < 0).sum()),
            mean=float(delta.mean()),
            leave_one_out=dict(zip(SPLIT["val"], without.tolist(), strict=True)),
        ),
        world_seconds_per_pair=dict(
            original=bench["original"]["mean_s"],
            continued=bench["continued"]["mean_s"],
            quant_control=control["quant_control"]["mean_s"],
        ),
    )
    report("checks.json", outcome)
    print("OK", {k: v for k, v in outcome.items() if k not in ("sha256", "final_minus_onnx_ade5_m")})


if __name__ == "__main__":
    main()
