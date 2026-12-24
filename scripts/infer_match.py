"""Single-window raw image API. No reference-model or motion-feature file inputs."""

import argparse

import numpy as np
import torch
from springbok import IMAGES, SPLIT
from springbok_match.model import load_match


@torch.inference_mode()
def predict(net, x):
    if x.dtype != torch.uint8 or x.shape[1:] != (11, 2, 6, 128, 256):
        raise ValueError("Expected B x 11 x 2 x 6 x 128 x 256 uint8 calibrated cameras at 5 Hz")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        out = net(x)
    g = out["geometry"][:, -1].reshape(-1, 6, 33, 2)
    return dict(
        plan=out["plan"][:, -1],
        action=out["action"][:, -1],
        lanes=g[:, :4],
        edges=g[:, 4:],
        lane_prob=out["lane_logits"][:, -1, 1::2].sigmoid(),
        lead=out["lead"][:, -1].reshape(-1, 3, 6, 4),
        lead_prob=out["lead_logits"][:, -1].sigmoid(),
        future_features=out["future"][:, -1],
    )


def main():
    name = SPLIT["val"][0]
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    if args.history:
        from springbok_match.history import load_history

        net = load_history()
    else:
        net = load_match()
    x = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")[50:61]).cuda()
    pred = predict(net, x[None])
    assert all(t.isfinite().all() for t in pred.values())
    print(
        "clip",
        name,
        "5Hz index",
        60,
        "speed",
        float(pred["plan"][0, 0, 3]),
        "action",
        pred["action"][0].tolist(),
    )
    print({k: list(v.shape) for k, v in pred.items()})


if __name__ == "__main__":
    main()
