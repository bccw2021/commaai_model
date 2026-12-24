"""Evaluate linear readouts of the original and updated frozen representations. No motion measurements."""

import numpy as np
import torch
from springbok import LABELS
from springbok_visual import CACHE, SPLIT, read, sha, write
from train_springbok import END


def features(names, tag):
    stack = []
    for n in names:
        f = np.load(CACHE / f"{n}.{tag}.npy", mmap_mode="c")
        stack.append(torch.from_numpy(f).cuda().mean(2))
    return torch.stack(stack)


def fit(x, y, alpha=0.01):
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.0001)
    x = (x - mean) / scale
    intercept = y.mean(0)
    matrix = x.T @ x
    matrix.diagonal().add_(matrix.diag().sum() * alpha)
    weights = torch.linalg.solve(matrix, x.T @ (y - intercept))
    return mean, scale, weights, intercept


def apply(x, params):
    m, s, w, c = params
    return (x - m) / s @ w + c


def labels(names):
    gt = torch.from_numpy(np.stack([np.load(LABELS / f"{n}.npz")["plan"][1:] for n in names])).cuda()
    return torch.stack(
        [
            gt[:, :, 0, 3],
            gt[:, :, 0, 14],
            gt[:, :, 0, 6],
            gt[:, :, 16, 1],
            gt[:, :, 16, 3] - gt[:, :, 0, 3],
            gt[:, :, 22, 1],
        ],
        -1,
    )


def score(pred, y):
    keys = ["speed", "yaw_rate", "acceleration", "lateral_2_5s", "delta_speed_2_5s", "lateral_4_73s"]
    y = y.reshape(-1, len(keys))
    pred = pred.reshape_as(y)
    return {
        k: dict(mae=float((a - b).abs().mean()), corr=float(torch.corrcoef(torch.stack([a, b]))[0, 1]))
        for k, a, b in zip(keys, pred.T, y.T, strict=True)
    }


@torch.no_grad()
def main():
    meta = read("encoded.json")
    assert meta["split"] == SPLIT
    train = labels(SPLIT["train"])
    val = labels(SPLIT["val"])[:, END - 1]
    report = dict(train=len(train) * 249, val=len(val) * len(END), alpha=0.01)
    for tag in ["base", "tuned"]:
        assert all(
            sha(CACHE / f"{n}.{tag}.npy") == meta["segments"][n][tag] for n in SPLIT["train"] + SPLIT["val"]
        )
        x = features(SPLIT["train"], tag)
        z = features(SPLIT["val"], tag)[:, END - 1]
        coords = x[:, :, 0].flatten(0, 1)
        labels_flat = train.flatten(0, 1)
        original = fit(coords, labels_flat)
        single = score(apply(z[:, :, 0], original), val)
        sign = train.new_tensor([1, -1, 1, -1, 1, -1])
        reg = fit(x.flatten(0, 2), torch.stack([train, train * sign], dim=2).flatten(0, 2))
        avg = (apply(z[:, :, 0], reg) + apply(z[:, :, 1], reg) * sign) * 0.5
        ev = torch.linalg.eigvalsh(torch.cov(coords.T)).clamp_min(0.0)
        p = ev / ev.sum()
        report[tag] = dict(
            single=single,
            reflected=score(avg, val),
            effective_rank=float((-(p * torch.log(p.clamp_min(1e-10))).sum()).exp()),
            independent_direction_std=float(coords.std(0).mean()),
        )
        print(tag, report[tag])
    write("probes.json", report)


if __name__ == "__main__":
    main()
