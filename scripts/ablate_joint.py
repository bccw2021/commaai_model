"""Pretraining-only comparison using identical readouts and a repeated-pair intervention."""

import numpy as np
import torch
from calibrate_joint import fit_heads
from check_visual import contrast
from evaluate_joint import policy_arrays, score_policy, stack, targets
from joint_calibration import Calibrated, load_calibrated
from probe_joint import tokens
from spatial_visual import tiles
from springbok import SPLIT
from springbok_joint import OUT, SEED, read, report
from train_joint import init
from train_springbok import END, Data
from train_teacher import history


def evaluate(net, f, base, repeat=False):
    ids = torch.cat([i * 249 + torch.tensor(END, device="cuda") - 1 for i in range(len(f))])
    parts = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for idx in history(ids).split(24):
            window = f.flatten(0, 1)[idx]
            if repeat:
                window = window[:, -1:].expand_as(window)
            parts.append(policy_arrays(net.predict_tokens(window)))
    values = stack(parts)
    return score_policy(values, base["truth"], base["action_truth"]), values


@torch.no_grad()
def main():
    torch.manual_seed(SEED)
    raw, source = init(Data("train"))
    assert source == read("train.json")["spec"]["sources"]
    net = Calibrated(raw).cuda().eval()
    tr, va = SPLIT["train"], SPLIT["val"]
    selected, _ = fit_heads(net, tiles(tr, "tuned"), tr)
    with np.load(OUT / "calibrated.npz") as b:
        assert va == b["names"].tolist()
        previous, values = evaluate(net, tiles(va, "tuned"), b)
        np.savez(
            OUT / "before-calibrated.npz",
            **{k: v.numpy() for k, v in values.items()},
            truth=b["truth"],
            action_truth=b["action_truth"],
            names=va,
            frame_ids=END * 4,
        )
        trained = load_calibrated()
        f = tokens(va)
        joint, cache = evaluate(trained, f, b)
        repeat, _ = evaluate(trained, f, b, True)
        cached_diff = float((cache["pred"] - torch.from_numpy(b["pred"])).abs().max())
    ref = read("calibrated.json")["policy"]
    pairs = contrast(previous["clips"], joint["clips"])
    print(
        "prior",
        previous["ade5_m"],
        "joint",
        joint["ade5_m"],
        "repeat",
        repeat["ade5_m"],
        "max diff",
        cached_diff,
    )
    print(pairs)
    # Robust constant conditional reference, not the unconditional mean of all lead candidates.
    from calibrate_joint import arrays

    _, d, valid = arrays(tr)
    train_median = float(d[valid[:, 0], 0].median())
    target = targets()
    median_error = float((target["lead"][target["prob"][:, 0] >= 0.5, 0] - train_median).abs().mean())
    report(
        "matched.json",
        dict(
            train=tr,
            selected=selected,
            previous=previous,
            joint=joint,
            repeat=repeat,
            clips=pairs,
            raw_vs_cache_max=cached_diff,
            raw_vs_cache_ade=abs(joint["ade5_m"] - ref["ade5_m"]),
            lead_median=train_median,
            lead_median_mae=median_error,
        ),
    )


if __name__ == "__main__":
    main()
