"""Standalone image-only inference from one calibrated window. No training data required for predict()."""

import argparse

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok_joint import load_joint


@torch.inference_mode()
def predict(net, frames):
    if frames.dtype != torch.uint8 or frames.shape[1:] != (11, 2, 6, 128, 256):
        raise ValueError("Expected uint8 [B,11,2,6,128,256] in camera order at 5 Hz")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=frames.is_cuda):
        out = net(frames)
    geo = out["geometry"][:, -1].reshape(-1, 6, 33, 2)
    return dict(
        plan=out["plan"][:, -1],
        action=out["action"][:, -1],
        ego=out["ego"][:, -1],
        lanes=geo[:, :4],
        edges=geo[:, 4:],
        lane_prob=out["lane_logits"][:, -1, 1::2].sigmoid(),
        lead=out["lead"][:, -1].reshape(-1, 3, 6, 4),
        lead_prob=out["lead_logits"][:, -1].sigmoid(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrated", action="store_true")
    args = parser.parse_args()
    if args.calibrated:
        from joint_calibration import load_calibrated

        net = load_calibrated()
    else:
        net = load_joint()
    name = SPLIT["val"][0]
    images = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")[50:61]).cuda()
    result = predict(net, images[None])
    assert all(v.isfinite().all() for v in result.values())
    print(
        "segment",
        name,
        "index",
        60,
        "speed",
        float(result["plan"][0, 0, 3]),
        "actions",
        result["action"][0].tolist(),
    )
    print({k: list(v.shape) for k, v in result.items()})


if __name__ == "__main__":
    main()
