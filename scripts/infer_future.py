"""Camera-only stage 2 inference on a single 5 Hz window."""

import argparse

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok_future.behavior import EVENTS
from springbok_future.policy import export, load


@torch.inference_mode()
def predict(model, frames):
    out = model(frames)
    if not all(torch.isfinite(x).all() for x in out.values()):
        raise ValueError("Non-finite model output")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    if ap.parse_args().export:
        export()
    net = load()
    clip = SPLIT["train"][0]
    x = torch.from_numpy(np.load(IMAGES / f"{clip}.npy", mmap_mode="c")[50:61]).cuda()[None]
    pred = predict(net, x)
    print("clip", clip[:8], "frame", 60, "speed", float(pred["plan"][0, 0, 3]))
    print("events", dict(zip(EVENTS, pred["prob"][0].tolist(), strict=True)))
    print({k: list(v.shape) for k, v in pred.items()})
