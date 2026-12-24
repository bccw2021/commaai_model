"""Independently reload the pilot, check checkpoint fidelity and export 5 Hz validation trajectories."""

import json

import numpy as np
import torch
from segment import TIMES
from train_pilot import (
    BATCH,
    CKPT,
    DEVICE,
    OUT,
    SPEC,
    VAL_END,
    Cache,
    N,
    make_model,
    metrics,
)


@torch.inference_mode()
def main():
    val = Cache(SPEC["val"])
    state = torch.load(CKPT / "best.pt", map_location="cpu", weights_only=True)
    assert state["split"] == SPEC
    history = json.loads((OUT / "history.json").read_text())
    assert state["epoch"] == min(history[1:], key=lambda v: v["ade5_m"])["epoch"]
    model = make_model()
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    frames = np.arange(10, 246)

    def predict(idx):
        ends = np.concatenate([i * N + idx for i in range(len(val.names))])
        chunks = []
        for start in range(0, len(ends), BATCH):
            x, _ = val.batch(ends[start : start + BATCH])
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                chunks.append(model(x)[:, -1])
        return torch.cat(chunks).cpu().numpy()

    old = np.load(OUT / "best-online.npz")
    repeat = predict(VAL_END)
    delta = float(np.max(abs(repeat - old["xy"])))
    assert delta < 1e-4, delta
    pred = predict(frames).reshape(len(val.names), len(frames), 33, 2)
    gt = val.y.cpu().numpy().reshape(len(val.names), N, 33, 2)[:, frames]
    assert np.array_equal(gt[:, ::5].reshape(-1, 33, 2), old["gt"])
    assert np.isfinite(pred).all()
    pred[:, ::5] = repeat.reshape(len(val.names), -1, 33, 2)
    np.savez_compressed(
        OUT / "predictions.npz", names=val.names, pred=pred, truth=gt, frame_ids=frames * 4, times=TIMES
    )
    report = dict(
        epoch=state["epoch"],
        max_reload_difference=delta,
        validation_windows=len(repeat),
        pilot=metrics(repeat, old["gt"]),
        params=sum(p.numel() for p in model.parameters()),
    )
    (OUT / "reload.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
