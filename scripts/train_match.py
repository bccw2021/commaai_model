"""Train on 31 clips. No validation samples, target-only future information or previous policy at inference."""

import time

import numpy as np
import torch
from springbok import LABELS, SPLIT
from springbok.model import count, pair_frames
from springbok_joint import CACHE as SOURCE
from springbok_joint import CKPT as BASE
from springbok_joint import read as previous
from springbok_match import CKPT, SEED, read, sha, write
from springbok_match.matcher import reflection, supervision
from springbok_match.model import MatchPolicy
from torch.nn import functional as F
from train_joint import huber, mirror, mirror_images, objective, weak_targets
from train_springbok import Data, save
from warm_match import data

EPOCHS = 4
BATCH = 6
LR = [1.8e-5, 9e-5, 3e-4, 0.00055]


@torch.no_grad()
def initialize(ds):
    state = torch.load(BASE / "joint.pt", weights_only=True, map_location="cpu", mmap=True)
    assert state["split"] == SPLIT and sha(BASE / "joint.pt") == read("cache.json")["joint"]
    assert state["info"]["spec"]["sources"]["weak"] == {n: sha(LABELS / f"{n}-aux.npz") for n in ds.names}
    net = MatchPolicy()
    init = net.load_state_dict(state["model"], strict=False)
    assert not init.unexpected_keys and all(
        k.split(".")[0]
        in {
            "times",
            "lead_prior",
            "residual",
            "future_basis",
            "future_center",
            "future_scale",
            "match",
            "motion",
            "future",
            "context",
            "range_head",
        }
        for k in init.missing_keys
    )
    warm = torch.load(CKPT / "warm.pt", weights_only=True, map_location="cpu")
    assert warm["train"] == ds.names and sha(CKPT / "warm.pt") == read("warm.json")["sha"]
    net.match.load_state_dict(warm["model"])
    for layer in (net.range_head[-1], net.plan_head[-1], net.action_head[-1]):
        torch.nn.init.normal_(layer.weight, std=0.0008)
        layer.bias.zero_()
    net.cuda()
    net.vision.to(memory_format=torch.channels_last)
    # Robust conditional headway fit, training-set only. The learned range head adds a bounded correction.
    v = ds.plan[:, 0, 3]
    for j in range(3):
        ok = (ds.weak["lead_prob"][:, j] >= 0) & (torch.arange(len(v), device=v.device) % 250 >= 10)
        x = v[ok]
        d = ds.weak["lead"][ok, 24 * j]
        slopes = torch.linspace(0, 3, 61, device=v.device)
        residual = d[:, None] - x[:, None] * slopes
        off = residual.median(0).values
        best = (residual - off).abs().mean(0).argmin()
        net.lead_prior[0, j] = off[best]
        net.lead_prior[1, j] = slopes[best]
    cache = previous("cache.json")
    assert cache["model"] == read("cache.json")["joint"]
    tiles = []
    for n in ds.names:
        file = SOURCE / f"{n}.npy"
        assert sha(file) == cache["clips"][n]
        tiles.append(torch.from_numpy(np.load(file, mmap_mode="c")).cuda())
    x = torch.stack(tiles)
    flat = (x - x.mean((0, 1, 2))).flatten(0, -2)
    _, vec = torch.linalg.eigh(flat.T @ flat / len(flat))
    net.future_basis.copy_(vec[:, -16:])
    teacher = x @ net.future_basis
    sd, mean = torch.std_mean(teacher, dim=(0, 1, 2))
    net.future_center.copy_(mean)
    net.future_scale.copy_(sd.clamp_min(0.015))
    tgt = net.target(x)
    return net, torch.cat([tgt[:, :1], tgt], 1).flatten(0, 1)


def vicreg(x, y):
    # Penalize collapse directly on pooled visual features. Group channels for the small batch.
    x, y = [v.float().mean(-2).flatten(0, 1) / 0.4 for v in (x, y)]
    similarity = F.mse_loss(x, y)

    def stats(z):
        centered = z - z.mean(0)
        group = centered.reshape(len(z), 8, 64).transpose(0, 1)
        cov = group.transpose(1, 2) @ group / (len(z) - 1)
        diag = cov.diagonal(dim1=1, dim2=2)
        var = F.relu(1 - (diag + 1e-4).sqrt()).mean()
        off = (cov - torch.diag_embed(diag)).square().sum() / 512
        return var, off

    a, b = stats(x)
    c, d = stats(y)
    return similarity, (a + c) / 2, (b + d) / 2


def geometry(out, w):
    gt = w["geometry"].unflatten(-1, (6, 33, 2))[..., :17, 0]
    pred = out["geometry"].unflatten(-1, (6, 33, 2))[..., :17, 0]

    # Road shape, lane width and centreline at 17 longitudinal samples up to 48 m.
    def facts(g):
        left, right = g[..., 1, :], g[..., 2, :]
        return torch.cat([(left + right) * 0.5, right - left, g[..., 4, :] * 0.3, g[..., 5, :] * 0.3], -1)

    path = huber(facts(gt) - facts(pred)).mean()
    slope = huber((gt.diff(dim=-1) - pred.diff(dim=-1)) * 3).mean()
    d = out["lead"][..., ::24]
    target = w["lead"][..., ::24]
    confidence = w["prob"].square()
    lead = (huber((d - target) / 12.0) * confidence).sum() / confidence.sum().clamp_min(1)
    return path + 0.25 * slope, lead


def lighting(x):
    contrast = 0.85 + torch.rand(len(x), 1, 2, 1, 1, 1, device=x.device) * 0.3
    offset = (torch.rand_like(contrast) - 0.5) * 30
    result = (x.float() - 128) * contrast + 128
    result[:, :, :, :4] += offset
    return result.clamp(0, 255)


def batch_data(ds, cost, teacher, ids):
    x, y, _, weak = ds.batch(ids)
    w = weak_targets(weak)
    idx = torch.as_tensor(ids, device="cuda")[:, None] + ds.delta[1:]
    c = cost[idx]
    m = torch.randint(2, (len(x),), device="cuda")

    def choose(a, b):
        return torch.where(m.view(-1, *([1] * (a.ndim - 1))).bool(), b, a)

    ym, wm, _ = mirror(y, w, y[..., 0, :2])
    return (
        choose(x, mirror_images(x)),
        choose(y, ym),
        {k: choose(t, wm[k]) for k, t in w.items()},
        choose(c, reflection(c)),
        teacher[idx, m[:, None]],
    )


def train():
    path = CKPT / "match.pt"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(SEED)
    ds = Data("train")
    assert ds.names == SPLIT["train"] and not set(ds.names) & set(SPLIT["val"])
    cost, _ = data()
    cost = cost.unflatten(0, (-1, 249))
    cost = torch.cat([cost[:, :1], cost], 1).flatten(0, 1)
    net, teacher = initialize(ds)
    groups = [[], [], [], []]
    for name, p in net.named_parameters():
        k = (
            0
            if name.startswith("vision.encoder.")
            else 1
            if name.startswith(("vision.project.", "temporal.", "unvision."))
            else 3
            if name.startswith("match.")
            else 2
        )
        groups[k].append(p)
    opt = torch.optim.AdamW([dict(params=p) for p in groups], weight_decay=0.03, fused=True)
    steps = 31 * 12 // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=steps * EPOCHS, pct_start=0.12, div_factor=10, final_div_factor=5
    )
    info = dict(
        train=ds.names,
        epochs=EPOCHS,
        steps=steps,
        batch=BATCH,
        lr=LR,
        device=torch.cuda.get_device_name(),
        seed=SEED,
        params=count(net),
        base=read("cache.json")["joint"],
        warm=read("warm.json")["sha"],
        lead_prior=net.lead_prior.tolist(),
        history=[],
    )
    watches = [
        "vision.encoder.stem.0.weight",
        "vision.project.weight",
        "geometry.1.weight",
        "range_head.2.weight",
        "match.shifts.0.weight",
        "match.reliable.0.weight",
        "match.filter.0.weight",
        "future.1.weight",
        "motion.0.weight",
        "plan_head.2.weight",
        "action_head.2.weight",
    ] + [f"temporal.blocks.{i}.qkv.weight" for i in range(4)]
    before = {n: net.get_parameter(n).detach().clone() for n in watches}
    print("parameters", sum(info["params"].values()), "prior", info["lead_prior"])
    start = time.monotonic()
    net.train()
    for ep in range(1, EPOCHS + 1):
        rng = np.random.default_rng(SEED + ep)
        ends = np.concatenate(
            [i * 250 + np.arange(10, 250, 20) + rng.integers(20, size=12) for i in range(len(ds.names))]
        )
        rng.shuffle(ends)
        log = []
        for step, ids in enumerate(ends.reshape(-1, BATCH), 1):
            x, y, w, c, target = batch_data(ds, cost, teacher, ids)
            opt.zero_grad(set_to_none=True)
            obs = net.match(c)
            first = lighting(x)
            other = lighting(x)
            views = pair_frames(other)[:, 1::2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                maps = net.vision(torch.cat([pair_frames(first), views], 1))
                f = maps[:, :10]
                out = net.fuse(f, obs, reconstruct=True)
            pseudo = torch.stack([obs["speed"], obs["yaw"]], -1).detach()
            main, drive, parts = objective(
                net, out, first, y, w, pseudo, y.new_tensor([0.3, 0.5]).expand(BATCH, 10, 2), net.times
            )
            inv, var, cov = vicreg(f[:, 1::2], maps[:, 10:])
            future = huber(out["future"][:, :-3] - target[:, 3:]).mean()
            road, distance = geometry(out, w)
            match = supervision(obs, y)
            total = (
                main
                + 0.18 * match
                + 0.32 * future
                + 0.45 * road
                + 0.45 * distance
                + 0.6 * inv
                + 0.5 * var
                + 0.006 * cov
            )
            if step == ep == 1:
                keys = [
                    "vision.encoder.stem.0.weight",
                    "temporal.blocks.0.qkv.weight",
                    "match.shifts.0.weight",
                    "match.reliable.0.weight",
                ]
                grads = torch.autograd.grad(drive, [net.get_parameter(n) for n in keys], retain_graph=True)
                info["drive_grad"] = {k: float(g.norm()) for k, g in zip(keys, grads, strict=True)}
                assert min(info["drive_grad"].values()) > 0
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            if step == 1:
                assert all(p.grad is not None for p in net.parameters())
                info["grad"] = {n: float(net.get_parameter(n).grad.norm()) for n in watches}
                assert min(info["grad"].values()) > 0
            opt.step()
            sched.step()
            vals = dict(
                total=total,
                drive=drive,
                match=match,
                future=future,
                road=road,
                range=distance,
                invariance=inv,
                variance=var,
                covariance=cov,
                norm=norm,
                **parts,
            )
            log.append(torch.stack([v.detach() for v in vals.values()]))
            if step in (1, steps) or step % 20 == 0:
                print(
                    ep,
                    step,
                    torch.stack(log).mean(0)[:9].tolist(),
                    "elapsed",
                    round(time.monotonic() - start, 1),
                )
        info["history"].append(
            dict(
                epoch=ep,
                elapsed=time.monotonic() - start,
                **dict(zip(vals, torch.stack(log).mean(0).tolist(), strict=True)),
            )
        )
        info["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        info["delta"] = {k: float((net.get_parameter(k).detach() - v).abs().max()) for k, v in before.items()}
        assert min(info["delta"].values()) > 0
        write("train.json", info)
    save(path, dict(model=net.state_dict(), info=info, split=SPLIT))
    write("model.json", dict(sha=sha(path), epoch=EPOCHS))
    print("saved", path)


if __name__ == "__main__":
    train()
