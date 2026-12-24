"""Check replay reproducibility, WM timing traces, and complete H.264 decoding."""

import json
from pathlib import Path

import av
import numpy as np

e = Path(__file__).resolve().parents[1] / "evidence"
summary = {}
for name in ("drive", "drive2"):
    a = np.load(e / name / "plans.npz")
    assert a["plan"].shape == (960, 33, 15) and a["reference"].shape == (960, 33, 3)
    assert all(np.isfinite(a[k]).all() for k in a.files)
    info = json.loads((e / name / "inference.json").read_text())
    assert info["providers"][0] == "CUDAExecutionProvider"
    assert np.isclose(info["ort_ms_mean"], a["latency_ms"][132:].mean())
    summary[name] = info
a = np.load(e / "drive/plans.npz")
repeat = np.load(e / "repeat/plans.npz")
for key in ("plan", "action"):
    delta = float(np.max(abs(a[key][:160] - repeat[key])))
    summary["repeat_max_abs_" + key] = delta
    assert delta < 1.0e-4, (key, delta)
for steps in (30, 15, 5):
    path = e / f"wm-compiled-{steps}"
    outputs = np.load(path / "outputs.npz")
    assert outputs["images"].shape == (36, 128, 256, 6)
    assert outputs["plans"].shape == (36, 33, 15) and np.isfinite(outputs["plans"]).all()
    assert np.all(outputs["images"].std(axis=(1, 2)) > 1)
    bench = json.loads((path / "benchmark.json").read_text())
    ts = np.array(bench.pop("timings_s"))[bench["warmup"] :]
    assert len(ts) == 34 and np.isclose(bench["fps"], 1 / ts[:, 2].mean())
    summary[f"world_{steps}"] = bench
for file, frames in [("trajectories.mp4", 1640), ("world.mp4", 36)]:
    with av.open(str(e / file)) as movie:
        assert sum(1 for _ in movie.decode(video=0)) == frames
        summary[file] = {"frames": frames, "fps": float(movie.streams.video[0].average_rate)}
summary["environment"] = json.loads((e / "environment.json").read_text())
summary["training"] = json.loads((e / "fastvit_train.json").read_text())
assert summary["training"]["loss"][-1] < summary["training"]["loss"][0]
(e / "summary.json").write_text(json.dumps(summary, indent=2))
print("Verified both replays, 160 repeated frames, all three WM runs, training losses and videos.")
