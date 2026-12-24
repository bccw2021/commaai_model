"""Interventions on the final checkpoint. No training or coefficient selection."""

import numpy as np
import torch
from check_visual import contrast
from evaluate_joint import policy_arrays, score_policy, stack
from springbok.model import pair_frames
from springbok_match import CKPT, OUT, read, sha, write
from springbok_match.cost import sequence
from springbok_match.history import load_history
from springbok_match.model import rollout
from train_springbok import END, Data


@torch.no_grad()
def run():
    net = load_history()
    ds = Data("val")
    ids = np.concatenate([n * 250 + END for n in range(len(ds.names))])
    groups = {n: [] for n in ("normal", "hidden", "rollout", "repeat")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for idx in ids.reshape(-1, 8):
            x = ds.batch(idx)[0]
            features = net.base.vision(pair_frames(x))
            c = sequence(x)
            m = net.estimate(c, net.base.match(c))
            groups["normal"].append(policy_arrays(net.base.fuse(features, m)))
            groups["hidden"].append(policy_arrays(net.base.fuse(features, m, hide_image=True)))
            p, a = rollout(m, net.base.times)
            groups["rollout"].append(dict(pred=p[:, -1], action=a[:, -1]))
            groups["repeat"].append(
                policy_arrays(net.from_features(features[:, -1:].expand_as(features), c[:, -1:].expand_as(c)))
            )
    values = {k: stack(v) for k, v in groups.items()}
    ref = np.load(OUT / "history.npz")
    assert np.array_equal(ds.plan[ids].cpu().numpy(), ref["truth"])
    for k in ("pred", "action"):
        np.testing.assert_allclose(values["normal"][k].numpy(), ref[k], rtol=0, atol=1e-5)
    scores = {k: score_policy(v, ref["truth"], ref["action_truth"]) for k, v in values.items()}
    results = {k: contrast(s["clips"], scores["normal"]["clips"]) for k, s in scores.items() if k != "normal"}
    h = sha(CKPT / "history.pt")
    assert read("history-eval.json")["model"] == h
    print({k: v["ade5_m"] for k, v in scores.items()})
    write("interventions.json", dict(model=h, scores=scores, comparisons=results))


if __name__ == "__main__":
    run()
