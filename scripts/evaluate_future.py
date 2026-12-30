"""Raw 5 Hz image replay with locked readouts. Read references only after inference."""

import time

import numpy as np
import torch
from check_visual import contrast
from evaluate_v3 import summarize
from springbok import IMAGES, LABELS, ROOT, SPLIT
from springbok_future import OUT, PRIOR, read, sha, write
from springbok_future.behavior import EVENTS, VARIANTS, targets, uniform
from springbok_future.policy import WEIGHTS, head, load
from train_springbok import END


def lead_proxy(names):
    # Prior frozen dense replay provides an evaluation subgroup only.
    with np.load(ROOT / "evidence/scarab-v2/streams.npz") as z:
        assert z["names"].tolist() == names
        col = read("build.json", ROOT / "evidence/scarab-v2")["slices"]["lead_prob"][0]
        logits = z["scarab_v2"][:, 4 * END, col].reshape(-1)
    return logits >= 0


def events_score(prob, labels):
    brier = np.square(prob - labels).mean(0)
    result = {"brier": float(brier.mean())}
    for j, name in enumerate(EVENTS):
        target = labels[:, j]
        rank = np.argsort(-prob[:, j], kind="stable")
        # Average precision with tied scores treated as a single threshold.
        boundary = np.r_[prob[rank[:-1], j] != prob[rank[1:], j], True]
        hits = np.cumsum(target[rank])[boundary]
        precision = hits / (np.flatnonzero(boundary) + 1)
        ap = (np.diff(np.r_[0, hits]) * precision).sum() / max(1, hits[-1])
        result[name] = {
            "brier": float(brier[j]),
            "ap": float(ap),
            "positive": int(target.sum()),
            "mean_prob": float(prob[:, j].mean()),
        }
    return result


def score(plan, action, y, cmd, groups):
    row = summarize(plan, action, y, cmd)
    p = uniform(torch.from_numpy(plan)).numpy()
    t = uniform(torch.from_numpy(y)).numpy()
    ade = np.linalg.norm(p[:, :, :2] - t[:, :, :2], axis=-1).mean(1)
    speed = abs(np.linalg.norm(p[:, :, 3:5], axis=2) - np.linalg.norm(t[:, :, 3:5], axis=2))
    row.update(
        future_speed_mae=float(speed.mean()),
        speed_5s=float(speed[:, -1].mean()),
        yaw_5s=float(abs(p[:, -1, 11] - t[:, -1, 11]).mean()),
        p90=float(np.quantile(ade, 0.9)),
        xy_mae=abs(p[:, :, :2] - t[:, :, :2]).mean((0, 1)).tolist(),
    )
    row["groups"] = {
        k: {
            "n": int(m.sum()),
            "clips": int(m.reshape(8, 48).any(1).sum()),
            "ade": float(ade[m].mean()),
            "speed5": float(speed[m, -1].mean()),
        }
        for k, m in groups.items()
        if m.any()
    }
    return row


def forecast_stats(z, delta, sd):
    # Windows are 1 s apart. The last window of each clip has no successor.
    a = z.reshape(8, 48, 2, 512)
    e = (a[:, 1:] - a[:, :-1] - delta.reshape(8, 48, 2, 512)[:, :-1]) / sd
    by = np.square(e).mean((1, 2, 3))
    return {"mse": float(by.mean()), "clips": by.tolist(), "windows": 8 * 47}


@torch.inference_mode()
def main():
    tic = time.monotonic()
    meta = read("model.json")
    kind = meta["variant"]
    assert sha(WEIGHTS) == meta["sha"] and meta["training"] == sha(OUT / "training.json")
    nets = {k: head(k).cuda() for k in VARIANTS}
    net = load()
    variants = [*nets, "stage2", "hide_visual"]
    if "conv" in net.future.branches:
        variants.append("hide_conv")
    if "summary" in net.future.branches:
        variants.append("hide_summary")
    chunks = {}

    def add(key, tensor):
        chunks.setdefault(key, []).append(tensor.float().cpu())

    names = SPLIT["val"]
    for n in names:
        frames = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        for batch in END.reshape(-1, 8):
            x = frames[torch.as_tensor(batch, device="cuda")[:, None] + torch.arange(-10, 1, device="cuda")]
            data = net.observe(x, controls=True)
            for k in ("conv", "point", "summary", "motion"):
                add(k, data[k])
            add("stage1_plan", data["plan"])
            add("action", data["action"])
            for key in variants:
                hide = key[5:] if key.startswith("hide_") else None
                module = nets.get(key, net.future)
                out = module.decode(data, hidden=hide)
                for field in ("plan", "prob", "delta", "repr"):
                    add(key + "_" + field, out[field])
        print(n[:8], round(time.monotonic() - tic, 1), "s")
    result = {k: torch.cat(v).numpy() for k, v in chunks.items()}
    assert all(len(x) == 384 and np.isfinite(x).all() for x in result.values())
    for key in ("plan", "prob", "delta", "repr"):
        np.testing.assert_array_equal(result["stage2_" + key], result[kind + "_" + key])
    # Labels now enter the scorer. Never passed to any forward method.
    truth = np.concatenate([np.load(LABELS / f"{n}.npz")["plan"][END] for n in names])
    assert sha(PRIOR / "predictions.npz") == read("evaluation.json", PRIOR)["predictions"]
    with np.load(PRIOR / "predictions.npz") as r:
        assert names == r["names"].tolist() and np.array_equal(4 * END, r["frame_ids"])
        np.testing.assert_array_equal(truth, r["truth"])
        cmd = r["action_truth"]
        base_diff = float(abs(r["v3_plan"] - result["stage1_plan"]).max())
        np.testing.assert_allclose(r["v3_plan"], result["stage1_plan"], atol=1e-4, rtol=0)
        np.testing.assert_allclose(r["v3_action"], result["action"], atol=1e-5, rtol=0)
    labels = targets(torch.from_numpy(truth)).numpy()
    groups = {k: labels[:, i].astype(bool) for i, k in enumerate(EVENTS)}
    groups["lead_slow"] = groups["slow"] & lead_proxy(names)
    scores = {}
    events = {
        "train_prior": events_score(np.broadcast_to(net.future.prior.cpu().numpy(), labels.shape), labels)
    }
    sd = net.future.future_std.cpu().numpy()
    forecast = {"copy": forecast_stats(result["summary"], np.zeros_like(result["summary"]), sd)}
    for key in ["stage1", *variants]:
        scores[key] = score(result[key + "_plan"], result["action"], truth, cmd, groups)
        if key != "stage1":
            np.testing.assert_array_equal(result[key + "_plan"][:, 0], result["stage1_plan"][:, 0])
            events[key] = events_score(result[key + "_prob"], labels)
            forecast[key] = forecast_stats(result["summary"], result[key + "_delta"], sd)
        print(
            key,
            "ADE",
            round(scores[key]["ade5_m"], 4),
            "FDE",
            round(scores[key]["fde5_m"], 4),
            "Brier" if key != "stage1" else "train-prior Brier",
            round(events.get(key, events["train_prior"])["brier"], 5),
            "MSE" if key != "stage1" else "copy MSE",
            round(forecast.get(key, forecast["copy"])["mse"], 4),
        )
    gains = {}
    for k in scores:
        if k != "stage2":
            gains[k] = {
                m: contrast(*[[v[m] for v in scores[tag]["clips"]] for tag in (k, "stage2")])
                for m in ("ade5_m", "fde5_m", "lateral5_mae_m")
            }
    gains["forecast"] = contrast(forecast["copy"]["clips"], forecast["stage2"]["clips"])
    path = OUT / "predictions.npz"
    np.savez(
        path,
        **result,
        truth=truth,
        action_truth=cmd,
        names=names,
        frame_ids=END * 4,
        events=labels,
        lead_slow=groups["lead_slow"],
    )
    write(
        "evaluation.json",
        {
            "validation": names,
            "mode": kind,
            "windows": len(truth),
            "model": meta["sha"],
            "predictions": sha(path),
            "stage1_max_abs": base_diff,
            "scores": scores,
            "events": events,
            "forecast": forecast,
            "gains": gains,
            "seconds": time.monotonic() - tic,
        },
    )


if __name__ == "__main__":
    main()
