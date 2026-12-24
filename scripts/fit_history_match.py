"""Fit speed corrections and choose forecast shrinkage on training clips only."""

import numpy as np
import torch
from fit_visual import ALPHAS, solve
from spatial_visual import projection
from springbok import SPLIT
from springbok_joint import CACHE as EARLIER
from springbok_joint import read as previous
from springbok_match import CACHE, CKPT, read, sha, write
from springbok_match.history import HistoryPolicy, speed_features
from springbok_match.model import load_match
from train_springbok import save
from train_teacher import history
from warm_match import data


def robust(x, y):
    beta = torch.zeros(x.shape[1], device=x.device)
    for _ in range(12):
        wt = (x @ beta - y).abs().clamp_min(0.3).reciprocal()
        a = x.T * wt
        beta = torch.linalg.solve(a @ x + torch.eye(x.shape[1], device=x.device) * 75, a @ y)
    return beta


@torch.no_grad()
def run():
    names = SPLIT["train"]
    meta = read("embed.json")
    assert meta["model"] == sha(CKPT / "match.pt") and list(meta["files"]) == names
    net = HistoryPolicy(load_match()).cuda().eval()
    obs, y = data()
    idx = torch.cat([i * 249 + torch.arange(9, 246, device="cuda") for i in range(len(names))])
    assert (idx % 249 >= 9).all() and (idx % 249 + 3 < 249).all()
    feat = []
    for batch in history(idx).split(128):
        c = obs[batch]
        feat.append(speed_features(c, net.base.match(c))[:, -1])
    design = torch.cat(feat)
    speed = y[idx, 0, 3]
    v = design[:, 0] * 15
    beta = robust(design, speed - v)
    net.speed_weight.copy_(beta)
    stats = dict(
        model=meta["model"],
        train=names,
        frames=len(idx),
        coefficients=beta.tolist(),
        before=float((v - speed).abs().mean()),
        after=float((v + (design @ beta).clamp(-2.5, 2.5) - speed).abs().mean()),
    )
    print(stats["coefficients"], stats["before"], stats["after"])
    x, guide = [], []
    cache = previous("cache.json")
    assert cache["model"] == read("train.json")["base"]
    for n in names:
        current = CACHE / f"{n}.tokens.npy"
        past = EARLIER / f"{n}.npy"
        assert sha(current) == meta["files"][n] and sha(past) == cache["clips"][n]
        x.append(torch.from_numpy(np.load(current, mmap_mode="c")).cuda())
        g = torch.from_numpy(np.load(past, mmap_mode="c")[:, 0]).cuda()
        guide.append(net.base.target(g))
    f = torch.stack(x)
    net.basis.copy_(projection(f.unsqueeze(2))[0])
    f = f.flatten(0, 1)
    target = torch.cat(guide)[idx + 3].flatten(-2)
    preds = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in history(idx).split(32):
            c = obs[j]
            match = net.estimate(c, net.base.match(c))
            out = net.base.fuse(f[j], match)
            preds.append(net.predictors(f[j], out["future"])[:, -1])
    features = torch.cat(preds)
    folds = (idx // 249) % 5
    errors = []
    for fold in range(5):
        train = folds != fold
        intercept = target[train].mean(0)
        mu, sd, ws = solve(features[train], target[train] - intercept, True)
        pred = ((features[~train] - mu) / sd).clamp(-6, 6) @ ws + intercept
        errors.append((pred - target[~train]).square().mean(-1))
    mse = torch.cat(errors, -1).mean(1)
    choice = int(mse.argmin())
    net.bias.copy_(target.mean(0))
    mu, sd, ws = solve(features, target - net.bias, True)
    net.mean.copy_(mu)
    net.std.copy_(sd)
    net.future_weight.copy_(ws[choice])
    path = CKPT / "history.pt"
    save(path, dict(model=net.state_dict(), split=SPLIT, source=meta["model"]))
    stats.update(alpha=ALPHAS[choice], mse=mse.tolist(), sha=sha(path))
    write("history-fit.json", stats)
    print("forecast OOF", mse.tolist(), ALPHAS[choice])


if __name__ == "__main__":
    run()
