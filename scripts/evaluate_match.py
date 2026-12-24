"""Independent raw-pixel replay with fixed, learned and ablated temporal match controls."""

import numpy as np
import torch
import torch.nn.functional as F
from check_visual import contrast
from evaluate_joint import (
    baseline,
    parse,
    perception,
    policy_arrays,
    score_policy,
    stack,
    targets,
)
from infer_match import predict
from springbok import SPLIT
from springbok.loss import action_target
from springbok.model import pair_frames, rgb_target
from springbok_joint import CACHE as PRIOR_CACHE
from springbok_joint import read as previous
from springbok_match import CKPT, OUT, read, sha, write
from springbok_match.cost import sequence
from springbok_match.matcher import Matcher
from springbok_match.model import load_match, rollout
from train_springbok import END, Data


def projected_targets(net):
    # Input and target indices differ by three 5 Hz frames. Only used after replay for scoring.
    cache = previous("cache.json")
    assert cache["model"] == read("train.json")["base"]
    parts = []
    for name in SPLIT["val"]:
        file = PRIOR_CACHE / f"{name}.npy"
        assert sha(file) == cache["clips"][name]
        assert max(END + 3) < 250
        values = torch.from_numpy(np.load(file, mmap_mode="c")[np.stack([END - 1, END + 2], 1), 0]).cuda()
        parts.append(net.target(values).cpu())
    return torch.cat(parts).unbind(1)


def feature_metrics(pred, gt):
    assert pred.shape == gt.shape == (384, 32, 16)
    return dict(
        mse=float((gt - pred).square().mean()),
        mae=float((gt - pred).abs().mean()),
        cosine=float(F.cosine_similarity(pred.flatten(1), gt.flatten(1)).mean()),
    )


@torch.no_grad()
def main():
    h = sha(CKPT / "match.pt")
    assert h == read("model.json")["sha"]
    net = load_match()
    warm = Matcher().cuda().eval()
    warm.load_state_dict(torch.load(CKPT / "warm.pt", map_location="cpu", weights_only=True)["model"])
    ds = Data("val")
    ids = np.concatenate([j * 250 + END for j in range(len(ds.names))])
    y = ds.plan[ids]
    a = action_target(y, net.times.new_tensor([0.3, 0.5]).expand(len(y), 2), net.times).cpu().numpy()
    y = y.cpu().numpy()
    groups = {k: [] for k in ["fixed", "warm", "learned", "hidden", "no_learning", "full", "repeat"]}
    rgb = []
    for step, batch in enumerate(ids.reshape(-1, 8)):
        frames = ds.batch(batch)[0]
        cost = sequence(frames)
        fixed = net.match(cost, fixed=True)
        learned = net.match(cost)
        for key, m in (("fixed", fixed), ("warm", warm(cost)), ("learned", learned)):
            p, cmd = rollout(m, net.times)
            groups[key].append(dict(pred=p[:, -1], action=cmd[:, -1]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = net.vision(pair_frames(frames))
            out = net.fuse(f, learned, reconstruct=True)
            groups["hidden"].append(policy_arrays(net.fuse(f, learned, hide_image=True)))
            groups["no_learning"].append(policy_arrays(net.fuse(f, fixed)))
            m_repeat = net.match(cost[:, -1:].expand_as(cost))
            groups["repeat"].append(policy_arrays(net.fuse(f[:, -1:].expand_as(f), m_repeat)))
        rgb.append(F.mse_loss(out["rgb"].float(), rgb_target(frames[:, -1])))
        groups["full"].append({**policy_arrays(out), **parse(out), "future": out["future"][:, -1]})
        if step % 12 == 0:
            print("replay", step * 8 + 8)
    groups = {k: stack(rows) for k, rows in groups.items()}
    variants = list(groups)
    for key, prev in (
        ("joint", "springbok-joint/joint"),
        ("calibrated", "springbok-joint/calibrated"),
        ("previous", "springbok-visual/grid-tuned"),
    ):
        groups[key] = baseline(prev, y, a)
    for k in variants:
        assert all(t.isfinite().all() for t in groups[k].values())
        np.savez(
            OUT / f"{k}.npz",
            **{key: v.numpy() for key, v in groups[k].items()},
            truth=y,
            action_truth=a,
            names=ds.names,
            frame_ids=4 * END,
        )
    scores = {k: score_policy(v, y, a) for k, v in groups.items()}
    for key, r in scores.items():
        print(key, r["ade5_m"], r["speed_mae_mps"], r["yaw_mae_rad_s"], r["action_mae"])
    stats = {k: contrast(r["clips"], scores["full"]["clips"]) for k, r in scores.items() if k != "full"}
    weak = targets()
    aux = perception(groups["full"], weak)
    current, future = projected_targets(net)
    prediction = groups["full"]["future"]
    forecast = {
        key: feature_metrics(v, future)
        for key, v in (("predicted", prediction), ("persist", current), ("center", torch.zeros_like(current)))
    }
    print("perception", aux, "forecast", forecast)
    frames = ds.batch(ids[:8])[0]
    served = predict(net, frames)
    diff = {
        k: float((served[k].cpu() - groups["full"][target][:8]).abs().max())
        for k, target in (("plan", "pred"), ("action", "action"), ("future_features", "future"))
    }
    assert max(diff.values()) < 1e-4
    changed = frames.clone()
    changed[:, 6:] = 255 - changed[:, 6:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native = net(frames)
        altered = net(changed)
    early = max(float((native[k][:, :5] - altered[k][:, :5]).abs().max()) for k in native)
    late = float((native["plan"][:, 5:] - altered["plan"][:, 5:]).abs().max())
    print("replay", diff, early, late)
    assert early == 0 and late > 0
    action_std = groups["full"]["action"].std(0)
    assert (action_std > 1e-5).all()
    write(
        "evaluation.json",
        dict(
            model=h,
            validation=ds.names,
            windows=len(ids),
            scores=scores,
            contrasts=stats,
            perception=aux,
            forecast=forecast,
            rgb=float(torch.stack(rgb).mean()),
            action_std=action_std.tolist(),
            early=early,
            late=late,
            raw_diff=diff,
        ),
    )


if __name__ == "__main__":
    main()
