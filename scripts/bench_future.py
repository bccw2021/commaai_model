"""Measure independent 11-frame window inference. No image decoding or host transfers in timing."""

import time

import numpy as np
import torch
from evaluate_future import events_score
from springbok import IMAGES, SPLIT
from springbok_future import OUT, read, sha, write
from springbok_future.behavior import uniform
from springbok_future.policy import WEIGHTS, load
from train_pilot import metrics
from train_springbok import END


@torch.inference_mode()
def main():
    ev = read("evaluation.json")
    assert sha(WEIGHTS) == ev["model"] and sha(OUT / "predictions.npz") == ev["predictions"]
    model = load()
    rows = []
    times = []
    for i, n in enumerate(SPLIT["val"]):
        frames = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        if i == 0:
            for _ in range(5):
                model(frames[None, :11])
        for end in END:
            x = frames[None, end - 10 : end + 1]
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = model(x)
            torch.cuda.synchronize()
            times.append(1000 * (time.perf_counter() - start))
            rows.append({k: out[k][0].cpu() for k in ("plan", "prob")})
        print(n[:8], "complete", len(times))
    plan = torch.stack([r["plan"] for r in rows])
    prob = torch.stack([r["prob"] for r in rows])
    assert plan.isfinite().all() and prob.isfinite().all()
    with np.load(OUT / "predictions.npz") as z:
        d = uniform(plan - torch.from_numpy(z["stage2_plan"]))[:, :, :2].norm(dim=-1)
        result = {
            "model": ev["model"],
            "device": torch.cuda.get_device_name(),
            "windows": len(times),
            "batch": 1,
            "warmups": 5,
            "timing_ms": {
                "p50": float(np.median(times)),
                "p95": float(np.quantile(times, 0.95)),
                "mean": float(np.mean(times)),
            },
            "metrics": metrics(plan.numpy()[:, :, :2], z["truth"][:, :, :2]),
            "events": events_score(prob.numpy(), z["events"]),
            "vs_batch8": {
                "mean_position_m": float(d.mean()),
                "max_position_m": float(d.max()),
                "max_probability": float(abs(prob.numpy() - z["stage2_prob"]).max()),
            },
        }
    assert len(times) == 384
    print(result)
    write("single.json", result)


if __name__ == "__main__":
    main()
