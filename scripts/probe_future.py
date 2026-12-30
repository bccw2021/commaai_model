"""Linear probes for future behavior. Fixed regularization, no tuning on the 8 evaluation clips."""

import numpy as np
import torch
from check_visual import contrast
from springbok import SPLIT
from springbok_future import OUT, read, sha, write
from springbok_future.behavior import uniform
from springbok_future.policy import head
from train_future import dataset

FIELDS = ("dv2_5", "dv5", "yaw5", "lateral2_5", "lateral5")


def labels(plan):
    tm = uniform(plan)[:, [24, 49]]
    dv = tm[:, :, 3:5].norm(dim=-1) - plan[:, 0, 3, None]
    return torch.cat([dv, tm[:, 1, 11, None], tm[:, :, 1]], 1)


def views(data, adapter):
    both = {k: data[k].flatten(1) for k in ("motion", "conv", "point", "summary")}
    both["visual"] = adapter.encode(data, hidden="motion").flatten(1)
    both["full"] = adapter.encode(data).flatten(1)
    return both


def probe(x, y, q):
    # Standardize only on fitting clips. The same ridge / trace ratio for every representation.
    mean = x.mean(0)
    sd = x.std(0).clamp_min(1e-4)
    u = ((x - mean) / sd).clamp(-6, 6)
    v = ((q - mean) / sd).clamp(-6, 6)
    gram = u.T @ u
    gram.diagonal().add_(gram.trace() * 0.01)
    beta = torch.cholesky_solve(u.T @ (y - y.mean(0)), torch.linalg.cholesky(gram))
    return v @ beta + y.mean(0)


@torch.no_grad()
def main():
    kind = read("model.json")["variant"]
    path = OUT / "predictions.npz"
    assert sha(path) == read("evaluation.json")["predictions"]
    train = dataset()
    model = head(kind).cuda()
    fit = views(train, model)
    y = labels(train["truth"])
    with np.load(path) as z:
        assert z["names"].tolist() == SPLIT["val"]
        val = {k: torch.from_numpy(z[k]).cuda() for k in ("motion", "conv", "point", "summary")}
        test = views(val, model)
        torch.testing.assert_close(
            test["full"], torch.from_numpy(z["stage2_repr"]).cuda().flatten(1), atol=1e-4, rtol=1e-4
        )
        truth = labels(torch.from_numpy(z["truth"]).cuda())
    results = {}
    for key in ("median", *fit):
        pred = y.median(0).values.expand_as(truth) if key == "median" else probe(fit[key], y, test[key])
        err = (truth - pred).abs().view(8, 48, -1).mean(1)
        result = {
            "width": 0 if key == "median" else fit[key].shape[-1],
            "mae": dict(zip(FIELDS, err.mean(0).tolist(), strict=True)),
            "clips": dict(zip(FIELDS, err.T.tolist(), strict=True)),
        }
        results[key] = result
        print(key, result["mae"])
    comps = {k: contrast(results["summary"]["clips"][k], results["visual"]["clips"][k]) for k in FIELDS}
    write(
        "probes.json",
        {
            "train": SPLIT["train"],
            "validation": SPLIT["val"],
            "model": kind,
            "ridge_ratio": 0.01,
            "scores": results,
            "visual_vs_summary": comps,
        },
    )


if __name__ == "__main__":
    main()
