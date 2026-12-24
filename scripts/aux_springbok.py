"""Offline weak labels for lane geometry and leads on training segments only."""

import json

import numpy as np
import torch
from springbok import LABELS, OUT, SPLIT
from train_scarab_v2 import collect, load_verified


@torch.no_grad()
def main():
    model = load_verified().cuda()
    train = SPLIT["train"]
    _, raw, _ = collect(model, train, [np.arange(250) for _ in train])
    assert raw.shape == (7750, 2580) and torch.isfinite(raw).all()
    weak = {
        k: raw[:, model.slices[k]].cpu().numpy().reshape(31, 250, -1)
        for k in ("lane_lines", "lane_lines_prob", "road_edges", "lead", "lead_prob")
    }
    for j, n in enumerate(train):
        np.savez(LABELS / f"{n}-aux.npz", **{k: v[j] for k, v in weak.items()})
    summary = dict(
        source=model.spec["model_checkpoint"],
        training_only=True,
        fields={k: v.shape for k, v in weak.items()},
    )
    (OUT / "aux.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
