"""Independent provenance, repeated fit, reference alignment and pixel replay checks."""

from itertools import chain
from pathlib import Path

import numpy as np
import torch
from evaluate_future import events_score, forecast_stats
from infer_future import predict
from scarab_v2 import DEFAULT_WEIGHTS, graph
from springbok import IMAGES, LABELS, SPLIT
from springbok_future import (
    CACHE,
    CKPT,
    OUT,
    PARENT,
    PRIOR,
    SEED,
    behavior,
    read,
    sha,
    vision,
    write,
)
from springbok_future.behavior import EVENTS, VARIANTS, targets, uniform
from springbok_future.policy import WEIGHTS, head, load
from train_future import dataset, fit
from train_pilot import metrics
from train_springbok import END


def audit():
    cache, training, model, ev, probe = [
        read(k + ".json") for k in ("cache", "training", "model", "evaluation", "probes")
    ]
    train, val = SPLIT["train"], SPLIT["val"]
    assert len(set(train + val)) == 39 and len(train) == 31 and len(val) == 8
    assert cache["train"] == training["train"] == model["train"] == probe["train"] == train
    assert sorted(chain.from_iterable(training["folds"])) == sorted(train)
    assert training["folds"] == [train[i::5] for i in range(5)] and set(cache["files"]) == set(train)
    assert ev["validation"] == probe["validation"] == val and ev["windows"] == 384
    assert ev["model"] == model["sha"] == sha(WEIGHTS)
    assert cache["code"] == sha(Path(vision.__file__)) and training["model_code"] == sha(
        Path(behavior.__file__)
    )
    assert training["code"] == sha(Path(__file__).with_name("train_future.py"))
    assert cache["parent"] == model["parent"] == read("checks.json", PRIOR)["model"] == sha(PARENT)
    assert (
        cache["graph"] == model["graph"] == sha(Path(graph.__file__))
        and sha(DEFAULT_WEIGHTS) == cache["visual_source"]
    )
    assert training["cache"] == sha(OUT / "cache.json") and model["training"] == sha(OUT / "training.json")
    for n, row in cache["files"].items():
        assert sha(IMAGES / f"{n}.npy") == row["image"] and sha(LABELS / f"{n}.npz") == row["label"]
        assert sha(CACHE / f"{n}.pt") == row["cache"]
    for key, record in training["variants"].items():
        assert record["sha"] == sha(CKPT / (key + ".pt"))
        assert len(record["folds"]) == 5 and len(record["oof"]) == 31
        rows = record["selection"]
        assert record["epoch"] == int(min(rows, key=lambda epoch: rows[epoch]["score"]))
        assert abs(record["score"] - np.mean(record["oof"], axis=0)[-1]) < 1e-5
        for run in [*record["folds"], record["refit"]]:
            assert all(
                x > 0 or (key == "no_forecast" and name.startswith("forecast."))
                for name, x in run["gradient"].items()
            )
    kind = training["selected"]
    assert kind == ev["mode"] == model["variant"] == probe["model"]
    assert kind == min(
        [k for k in VARIANTS if k != "no_forecast"], key=lambda k: training["variants"][k]["score"]
    )
    assert ev["predictions"] == sha(OUT / "predictions.npz")
    with np.load(OUT / "predictions.npz") as z:
        assert z["names"].tolist() == val and np.array_equal(z["frame_ids"], 4 * END)
        truth = np.concatenate([np.load(LABELS / f"{n}.npz")["plan"][END] for n in val])
        np.testing.assert_array_equal(truth, z["truth"])
        np.testing.assert_array_equal(targets(torch.from_numpy(truth)).numpy(), z["events"])
        with np.load(PRIOR / "predictions.npz") as prior:
            np.testing.assert_allclose(prior["v3_plan"], z["stage1_plan"], rtol=0, atol=1e-4)
            np.testing.assert_allclose(prior["v3_action"], z["action"], rtol=0, atol=1e-5)
        for k, entry in ev["scores"].items():
            p = z[k + "_plan"]
            np.testing.assert_array_equal(p[:, 0], z["stage1_plan"][:, 0])
            for metric, v in metrics(p[:, :, :2], truth[:, :, :2]).items():
                np.testing.assert_allclose(v, entry[metric], atol=1e-6)
            if k != "stage1":
                np.testing.assert_allclose(
                    events_score(z[k + "_prob"], z["events"])["brier"], ev["events"][k]["brier"]
                )
        sd = head(kind).future_std.numpy()
        forecast = forecast_stats(z["summary"], z["stage2_delta"], sd)
        assert forecast["windows"] == 376
        np.testing.assert_allclose(forecast["mse"], ev["forecast"]["stage2"]["mse"])
    return kind, training["variants"][kind]["epoch"]


def repeat(kind, epoch):
    train = dataset()
    model, _, rec = fit(kind, train, torch.arange(len(train["motion"]), device="cuda"), None, epoch, SEED + 5)
    original = head(kind).state_dict()
    error = max(float((v.cpu() - original[k]).abs().max()) for k, v in model.state_dict().items())
    assert error < 1e-4
    return {"repeat_refit_max_abs": error, "refit_steps": rec["steps"]}


@torch.inference_mode()
def replay():
    model = load()
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert not any("temporal_hydra" in k or "on_policy" in k for k in model.visual.state_dict())
    maximum = {k: 0.0 for k in ("plan", "prob", "delta", "action")}
    single = []
    with np.load(OUT / "predictions.npz") as z:
        refs = {k: z["stage2_" + k] if k != "action" else z[k] for k in maximum}
    for i, n in enumerate(SPLIT["val"]):
        pixels = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        for j, batch in enumerate(END.reshape(-1, 8)):
            ix = torch.as_tensor(batch, device="cuda")[:, None] + torch.arange(-10, 1, device="cuda")
            x = pixels[ix]
            output = predict(model, x)
            start = i * 48 + j * 8
            for k, previous in maximum.items():
                maximum[k] = max(
                    previous, float(abs(output[k].cpu().numpy() - refs[k][start : start + 8]).max())
                )
            if j == 0:
                separate = predict(model, x[:1])
                single.append({k: float((output[k][0] - separate[k][0]).abs().max()) for k in maximum})
    assert max(maximum.values()) < 1e-4
    try:
        predict(model, pixels[None, :12])
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted invalid window")
    assert torch.isfinite(predict(model, torch.zeros_like(x[:1]))["plan"]).all()
    data = model.observe(x)
    original = model.future.decode(data)
    poisoned = dict(
        data,
        truth=torch.full_like(data["plan"], float("nan")),
        future=torch.full_like(data["summary"], float("nan")),
    )
    again = model.future.decode(poisoned)
    assert all(torch.equal(original[k], again[k]) for k in original)
    # Future visual label windows must be separated by 5 input steps without crossing a clip boundary.
    assert len(END) == 48 and (np.diff(END) == 5).all()
    return {
        "raw_replay_max_abs": maximum,
        "single_vs_batch_8_samples": single,
        "rejected_12_frames": True,
        "label_poison_test": True,
        "finite_blank": True,
    }


def classification():
    with np.load(OUT / "predictions.npz") as z:
        truth = z["events"].astype(bool)
        rows = {}
        for kind in ("stage1", "stage2", "event_head"):
            if kind == "event_head":
                pred = z["stage2_prob"] >= 0.5
            else:
                pred = targets(torch.from_numpy(z[kind + "_plan"])).numpy().astype(bool)
            counts = {}
            for j, k in enumerate(EVENTS):
                tp = int((truth[:, j] & pred[:, j]).sum())
                fp = int((~truth[:, j] & pred[:, j]).sum())
                fn = int((truth[:, j] & ~pred[:, j]).sum())
                counts[k] = {"tp": tp, "fp": fp, "fn": fn, "f1": 2 * tp / max(2 * tp + fp + fn, 1)}
            rows[kind] = counts
        window_ade = {}
        for tag in ("stage1", "stage2"):
            delta = uniform(torch.from_numpy(z[tag + "_plan"] - z["truth"]))[:, :, :2]
            window_ade[tag] = delta.norm(dim=-1).mean(1).numpy()
        gain = window_ade["stage1"] - window_ade["stage2"]
        clips = gain.reshape(8, 48).mean(1)
        regress = []
        for i in np.argsort(gain)[:10]:
            regress.append(
                {
                    "clip": str(z["names"][i // 48]),
                    "second": int(z["frame_ids"][i % 48] // 20),
                    "before": float(window_ade["stage1"][i]),
                    "after": float(window_ade["stage2"][i]),
                }
            )
        return {
            "events": rows,
            "worst_regressions": regress,
            "without_two_largest_gains": float(np.sort(clips)[:6].mean()),
        }


if __name__ == "__main__":
    name, epochs = audit()
    print("lineage, splits and metrics verified", name, epochs)
    checks = repeat(name, epochs)
    print(checks)
    checks.update(replay())
    print(checks["raw_replay_max_abs"])
    write("diagnostics.json", classification())
    write(
        "checks.json",
        {
            "model": sha(WEIGHTS),
            "split": [31, 8],
            "sha_verified": True,
            "metrics_recomputed": True,
            "folds": 5,
            "windows": 384,
            **checks,
        },
    )
