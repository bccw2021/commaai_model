"""Export or run the selected camera-only V3 checkpoint."""

import argparse

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok_v3.policy import load, package


@torch.inference_mode()
def predict(net, images):
    return {k: v[:, -1] for k, v in net(images).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()
    if args.export:
        package()
    net = load()
    name = SPLIT["train"][0]
    x = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")[50:61]).cuda()[None]
    out = predict(net, x)
    assert all(v.isfinite().all() for v in out.values())
    print(
        name[:8],
        "frame 60",
        "speed",
        float(out["plan"][0, 0, 3]),
        "m/s",
        "scale",
        out["speed_scale"].tolist(),
        "actions",
        out["action"].tolist(),
    )
    print({k: list(v.shape) for k, v in out.items()})


if __name__ == "__main__":
    main()
