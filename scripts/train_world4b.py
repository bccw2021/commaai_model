"""Train both directions of the released 56-block DiT on local paired video windows."""

import argparse
import json
import time

import numpy as np
import torch
from comma_repro import CACHE, CKPT, OUT, SEED, SHA, SPLIT, report, save
from comma_repro.world import build, importer, mask, scheduler
from torch.nn import functional as F


def window(name, end, gap):
    # Five clean future anchors, nine past frames and one prediction target.
    indices = np.r_[np.arange(end + gap, end + gap + 5), np.arange(end - 9, end + 1)]
    assert indices.max() < 250 and indices.min() >= 0 and 1 <= gap <= 36
    with np.load(CACHE / f"{name}.npz") as data:
        latents = torch.from_numpy(data["latents"][indices]).cuda()[None]
        motion = torch.from_numpy(data["motion"][indices]).cuda()[None]
        plan = torch.from_numpy(data["plan"][end]).cuda()[None]
    return latents, motion, torch.as_tensor(indices - end + 9, device="cuda")[None], plan


def noisy(net, flow, batch, causal, evaluation=False, drop=False):
    z, motion, idx, gt = batch
    clean = net.scale_latents(z)
    noise = torch.randn_like(clean)
    t = flow.sample_timestep((len(z), 15))
    t[:, :5] = 0.0
    if evaluation:
        t[:, 5:14] = 0.0
        t[:, 14] = 0.5
    elif causal:
        # Occasionally leave history clean. Otherwise slightly corrupt history at different noise levels.
        t[:, 5:14] *= 0.15 * (torch.rand_like(t[:, 5:14]) > 0.35)
    pm = torch.ones_like(idx)
    pm[:, -1] = 0
    if not causal:
        pm[:, 6:] = 0
    if drop:
        pm.fill_(1)
    motion = motion * (1 - pm[:, :, None])
    x = flow.add_noise(clean, noise, t)
    return (x, t, motion[:, :, :3], motion[:, :, 3:], pm, idx), clean - noise, gt


def forward(net, args):
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        pred = net(*args)
    return pred["sample"].float(), pred["plan"].float()


def objective(net, batch, causal):
    args, velocity, gt = batch
    sample, plan = forward(net, args)
    # The package's Euler scheduler advances by +dt*v while noise time runs 1 -> 0.
    start = 14 if causal else 5
    flow_loss = F.mse_loss(sample[:, start:], velocity[:, start:])
    mean, logb = plan.reshape(-1, 2, 33, 15).unbind(1)
    logb = logb.clamp(-5, 5)
    plan_loss = ((gt - mean).abs() * (-logb).exp()).clamp(max=100).add(logb).mean()
    xy = (gt[:, :, :2] - mean[:, :, :2]).norm(dim=-1).mean()
    return flow_loss + 0.02 * plan_loss, torch.stack([flow_loss, plan_loss, xy]).detach()


@torch.no_grad()
def validate(net, flow):
    net.eval()
    net.mask = mask(True)
    vals = []
    with torch.random.fork_rng(devices=[0]):
        torch.cuda.manual_seed(SEED + 400)
        for name in SPLIT["val"]:
            batch = noisy(net, flow, window(name, 60, 12), True, True)
            _, v = objective(net, batch, True)
            vals.append(v)
    v = torch.stack(vals)
    assert torch.isfinite(v).all()
    return dict(
        zip(("target_velocity_mse", "plan_nll", "plan_xy_33_knots_m"), v.mean(0).tolist(), strict=True)
    )


def main(args):
    torch.manual_seed(SEED)
    assert json.loads((OUT / "encoded.json").read_text())["split"] == SPLIT
    pkg = importer()
    name = "world4b.pt"
    path = CKPT / name
    if path.exists() and not args.resume:
        raise FileExistsError("Use --resume to continue the existing experiment")
    net = build(pkg, path if args.resume else None)
    flow = scheduler(pkg)
    optimizer = torch.optim.Adafactor(net.parameters(), lr=5e-5, foreach=False)
    stats = dict(
        source=SHA,
        parameters=sum(p.numel() for p in net.parameters()),
        split=SPLIT,
        optimizer="Adafactor",
        lr=5e-5,
        seed=SEED,
        history=[],
        scores={},
        steps=[],
    )
    if args.resume:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        stats = state["stats"]
        assert stats["split"] == SPLIT
        optimizer.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"])
        del state
    else:
        stats["scores"]["initial"] = validate(net, flow)
        print("initial", stats["scores"]["initial"])
    for stage in ("bidirectional", "block_causal"):
        if stage in stats["history"]:
            continue
        causal = stage == "block_causal"
        net.train()
        net.mask = mask(causal)
        rng = np.random.default_rng(SEED + int(causal))
        tick = time.monotonic()
        for j, n in enumerate(rng.permutation(SPLIT["train"])):
            end = int(rng.integers(20, 201))
            gap = int(rng.integers(2, 32))
            drop = bool(rng.random() < 0.1)
            batch = noisy(net, flow, window(str(n), end, gap), causal, drop=drop)
            optimizer.zero_grad(set_to_none=True)
            loss, values = objective(net, batch, causal)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            if j == 0:
                grads = [p.grad for p in net.parameters()]
                assert all(g is not None for g in grads)
                block_norms = [
                    torch.stack(torch._foreach_norm([p.grad for p in b.parameters()])).norm()
                    for b in net.blocks
                ]
                assert torch.stack(block_norms).min().item() > 0
                before = net.blocks[0]._checkpoint_wrapped_module.attn.c_attn.weight[:16].detach().clone()
            optimizer.step()
            if j == 0:
                delta = (
                    (before - net.blocks[0]._checkpoint_wrapped_module.attn.c_attn.weight[:16])
                    .abs()
                    .max()
                    .item()
                )
                assert delta > 0
                stats[stage + "_test"] = dict(
                    grad_tensors=len(grads), active_blocks=len(block_norms), weight_delta=delta
                )
                del grads, block_norms
            row = dict(
                stage=stage,
                step=j + 1,
                name=str(n),
                end=end,
                gap=gap,
                condition_dropout=drop,
                loss=loss.item(),
                grad_norm=norm.item(),
                velocity_mse=values[0].item(),
                plan_nll=values[1].item(),
                seconds=time.monotonic() - tick,
            )
            stats["steps"].append(row)
            if j == 0 or (j + 1) % 5 == 0 or j == 30:
                report("world-training.json", stats)
                print(row)
        optimizer.zero_grad(set_to_none=True)
        stats["history"].append(stage)
        stats["scores"][stage] = validate(net, flow)
        stats["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        print(stage, stats["scores"][stage], stats["peak_gib"])
        save(
            name,
            dict(
                source=SHA,
                model=net.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=torch.cuda.get_rng_state(),
                stats=stats,
            ),
        )
        report("world-training.json", stats)
        print("saved", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    main(p.parse_args())
