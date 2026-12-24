"""Optimize a local camera-only teacher. Select duration on 6 training clips, then refit on 31."""

import json
import time

import numpy as np
import torch
from springbok import LABELS, SPLIT, motion, sweep
from springbok.loss import action_target, laplace
from springbok.teacher import (
    BASE,
    CACHE,
    CKPT,
    Teacher,
    code_hashes,
    estimate,
    packed_features,
    prior,
    report,
    sha,
)
from torch.nn import functional as F
from train_springbok import END, SEED, metrics, restore, save

DEV = SPLIT["train"][::6]
FIT = [n for n in SPLIT["train"] if n not in DEV]
EPOCHS = 14
BATCH = 24
LR = 1.2e-4


def data(names):
    def array(folder, ext, key=None):
        rows = []
        for n in names:
            x = np.load(folder / (n + ext))
            rows.append(x if key is None else x[key])
        return torch.from_numpy(np.stack(rows)).cuda()

    f = array(LABELS, ".tokens.npy")
    m = torch.cat([array(CACHE, ".npy"), array(CACHE, ".sweep.npy").flatten(2)], -1)
    y = array(LABELS, ".npz", "plan")
    return packed_features(f, m).flatten(0, 1), y.flatten(0, 1)


def scores(p, a, y, b):
    v = p[:, 0, 3]
    ref = y[:, 0, 3]
    return dict(
        **metrics(p[..., :2], y[..., :2]),
        speed_mae_mps=float(np.abs(v - ref).mean()),
        speed_std=float(v.std()),
        true_speed_std=float(ref.std()),
        speed_corr=float(np.corrcoef(v, ref)[0, 1]),
        action_mae=np.abs(a - b).mean(0).tolist(),
    )


def ids_for(names):
    return torch.as_tensor(np.concatenate([i * 250 + END for i in range(len(names))]), device="cuda")


def history(ix):
    return ix[:, None] + torch.arange(-9, 1, device=ix.device)


@torch.no_grad()
def evaluate(model, ds, names, only_prior=False):
    f, y = ds
    model.eval()
    ids = ids_for(names)
    pp = []
    aa = []
    for i in ids.split(24):
        x = f[history(i)]
        if only_prior:
            v, w, _ = estimate(x[:, :, 32:].flatten(-2)[..., :692])
            p, a = prior(v, w, model.times)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.policy(x)
            p, a = out["plan"], out["action"]
        pp.append(p[:, -1])
        aa.append(a[:, -1])
    g = y[ids]
    b = action_target(g, g.new_tensor([0.3, 0.5]).expand(len(g), 2), model.times)
    arrays = [t.cpu().numpy() for t in [torch.cat(pp), torch.cat(aa), g, b]]
    return scores(*arrays), dict(
        zip(("pred", "action", "truth", "action_truth"), arrays, strict=True), names=names, frame_ids=END * 4
    )


def init(mode, ds):
    torch.manual_seed(SEED)
    net, _ = restore(BASE / "best.pt")
    net.requires_grad_(False)
    model = Teacher(net, mode).cuda()
    for head in (net.plan_head, net.action_head):
        torch.nn.init.zeros_(head[-1].weight)
        torch.nn.init.zeros_(head[-1].bias)
    for sub in (net.temporal, net.plan_head, net.action_head):
        sub.requires_grad_(True)
    if mode == "visual":
        model.speed_proj.requires_grad_(False)
        model.motion_proj.requires_grad_(False)
    f = ds[0].view(-1, 250, 34, 512)[:, 1:]
    std, mean = torch.std_mean(f[:, :, :32], dim=(0, 1))
    model.fmean.copy_(mean)
    model.fstd.copy_(std.clamp_min(0.01))
    std, mean = torch.std_mean(f[:, :, 32, :108], dim=(0, 1))
    model.mmean.copy_(mean)
    model.mstd.copy_(std.clamp_min(0.0001))
    return model


def objective(net, out, y, lag):
    target = action_target(y, lag, net.times)
    diff = out["plan"] - y
    normalized = diff / net.base.scale

    def huber(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=0.35)

    xy = normalized[..., :24, :2]
    velocity = diff[..., 0, 3] / 2
    action = out["action"] - target
    # Retain supervision on all heads and uncertainty. Emphasize observed speed and near-term trajectory.
    nll = laplace(y, out["plan"], out["plan_logb"]).mean()
    anll = laplace(target, out["action"], out["action_logb"]).mean()
    return (
        huber(velocity)
        + 1.2 * huber(xy)
        + 0.7 * huber(diff[..., :24, 3] / 3)
        + 0.4 * huber(action)
        + 0.3 * huber(normalized)
        + 0.12 * nll
        + 0.1 * anll
    )


def run(mode, names, ds, dev, epochs, *, log_name=None):
    net = init(mode, ds)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.04, fused=True)
    steps = len(names) * 24 // BATCH
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * steps, pct_start=0.12, div_factor=10
    )
    f, y = ds
    log = []
    started = time.monotonic()
    cfg = dict(
        mode=mode,
        total=sum(t.numel() for t in net.parameters()),
        trainable=sum(t.numel() for t in params),
        steps_per_epoch=steps,
        lr=LR,
        seed=SEED,
        batch=BATCH,
        train=names,
        dev=DEV if dev else [],
        max_epochs=EPOCHS,
    )
    print(mode, "fit", len(names), cfg["trainable"])
    if dev:
        stats, _ = evaluate(net, dev, DEV, True)
        cfg["kinematic"] = stats
        print("prior", stats)
    for epoch in range(1, epochs + 1):
        rng = np.random.default_rng(SEED + epoch)
        ends = np.concatenate(
            [i * 250 + np.arange(10, 250, 10) + rng.integers(0, 10) for i in range(len(names))]
        )
        rng.shuffle(ends)
        net.train()
        net.base.vision.eval()
        losses = []
        for ids in ends.reshape(-1, BATCH):
            idx = history(torch.as_tensor(ids, device="cuda"))
            assert np.all(ids % 250 >= 10)
            lag = (
                torch.rand(BATCH, 1, 2, device="cuda") * f.new_tensor([0.35, 0.50])
                + f.new_tensor([0.15, 0.25])
            ).expand(-1, 10, -1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = net.policy(f[idx], lag)
            loss = objective(net, result, y[idx], lag)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            if not log and not losses:
                groups = {
                    "temporal": net.base.temporal,
                    "plan": net.base.plan_head,
                    "action": net.base.action_head,
                }
                if mode != "visual":
                    groups.update(motion=net.motion_proj, speed=net.speed_proj)
                assert all(p.grad is not None for p in params)
            if not log and len(losses) == 2:
                cfg["gradients"] = {
                    k: torch.stack(torch._foreach_norm([p.grad for p in m.parameters()])).norm().item()
                    for k, m in groups.items()
                }
                assert min(cfg["gradients"].values()) > 0
            opt.step()
            sched.step()
            losses.append(loss.item())
        row = dict(
            epoch=epoch, loss=float(np.mean(losses)), grad=norm.item(), elapsed_s=time.monotonic() - started
        )
        if dev:
            stats, _ = evaluate(net, dev, DEV)
            row.update(stats)
        print(
            mode,
            epoch,
            *[
                round(row[k], 4)
                for k in ("loss", "elapsed_s", "ade5_m", "speed_mae_mps", "lateral5_mae_m")
                if k in row
            ],
        )
        log.append(row)
        cfg.update(history=log, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        report((log_name or mode) + ("-tune.json" if dev else "-refit.json"), cfg)
    return net.eval(), cfg


def main():
    for key, mod in [("features", motion), ("sweep", sweep)]:
        meta = json.loads((CACHE / (key + ".json")).read_text())
        assert meta == dict(split=SPLIT, sha=code_hashes()[mod.__name__])
    source = sha(BASE / "best.pt")
    assert json.loads((LABELS / "token_source.json").read_text()) == dict(split=SPLIT, base_sha256=source)
    assert set(DEV).isdisjoint(FIT) and set(FIT + DEV) == set(SPLIT["train"])
    fit = data(FIT)
    dev = data(DEV)
    best = {}
    for mode in ("motion", "visual"):
        net, cfg = run(mode, FIT, fit, dev, EPOCHS)
        best[mode] = min(cfg["history"], key=lambda r: r["ade5_m"])["epoch"]
        del net
    del fit, dev
    report("selection.json", dict(fit=FIT, dev=DEV, epochs=best, source=source))
    train = data(SPLIT["train"])
    for mode in ("motion", "visual"):
        net, summary = run(mode, SPLIT["train"], train, None, best[mode])
        file = "best.pt" if mode == "motion" else "visual.pt"
        save(
            CKPT / file,
            dict(
                model=net.state_dict(),
                split=SPLIT,
                mode=mode,
                summary=summary,
                base=source,
                features=code_hashes(),
            ),
        )
        print("saved", file)
        del net


if __name__ == "__main__":
    main()
