"""Replay the causal multiframe model without cached inference inputs."""

import numpy as np
import torch
from check_visual import contrast
from evaluate_joint import (
    parse,
    perception,
    policy_arrays,
    score_policy,
    stack,
    targets,
)
from evaluate_match import feature_metrics, projected_targets
from springbok_match import CKPT, OUT, read, sha, write
from springbok_match.history import load_history
from train_springbok import END, Data


@torch.no_grad()
def main():
    info = read("history-fit.json")
    assert info["sha"] == sha(CKPT / "history.pt") and info["model"] == sha(CKPT / "match.pt")
    net = load_history()
    ds = Data("val")
    ids = np.concatenate([j * 250 + END for j in range(len(ds.names))])
    pieces = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, batch in enumerate(ids.reshape(-1, 8)):
            x = ds.batch(batch)[0]
            out = net(x)
            pieces.append({**policy_arrays(out), **parse(out), "future": out["future"][:, -1]})
            if i % 12 == 0:
                print("windows", i * 8 + 8)
        altered = x.clone()
        altered[:, 6:] = 255 - altered[:, 6:]
        new = net(altered)
        early = max(float((new[k][:, :5] - out[k][:, :5]).abs().max()) for k in out)
        late = float((new["plan"][:, 5:] - out["plan"][:, 5:]).abs().max())
    assert early == 0.0 and late > 0
    result = stack(pieces)
    assert all(t.isfinite().all() for t in result.values())
    ref = np.load(OUT / "full.npz")
    y, a = ref["truth"], ref["action_truth"]
    np.testing.assert_array_equal(ds.plan[ids].cpu().numpy(), y)
    np.savez(
        OUT / "history.npz",
        **{k: v.numpy() for k, v in result.items()},
        truth=y,
        action_truth=a,
        names=ds.names,
        frame_ids=END * 4,
    )
    score = score_policy(result, y, a)
    current, target = projected_targets(net.base)
    forecast = feature_metrics(result["future"], target)
    aux = perception(result, targets())
    print(score, forecast, aux)
    compare = {
        k: contrast(row["clips"], score["clips"]) for k, row in read("evaluation.json")["scores"].items()
    }
    act = result["action"].std(0)
    assert (act > 1e-5).all()
    write(
        "history-eval.json",
        dict(
            model=info["sha"],
            validation=ds.names,
            windows=len(ids),
            scores=score,
            forecast=forecast,
            perception=aux,
            contrasts=compare,
            action_std=act.tolist(),
            early=early,
            late=late,
        ),
    )


if __name__ == "__main__":
    main()
