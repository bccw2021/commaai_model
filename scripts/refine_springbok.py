"""Optional speed-collapse diagnostic. Freeze the encoder, standardize its output using train clips only."""

import hashlib
import json

import numpy as np
import torch
from segment import TIMES
from springbok import CKPT, LABELS, OUT, SPLIT
from springbok.loss import action_target, laplace
from springbok.model import HISTORY
from torch import nn
from torch.nn import functional as F
from train_springbok import END, SEED, Data, evaluate, metrics, restore, save


class Standardize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x):
        return ((x.float() - self.mean) / self.std).clamp(-6, 6)


def load_refined():
    state = torch.load(CKPT / "temporal-control.pt", map_location="cpu", weights_only=True)
    with (CKPT / "best.pt").open("rb") as file:
        assert hashlib.file_digest(file, "sha256").hexdigest() == state["base_sha256"]
    net, _ = restore(CKPT / "best.pt")
    for key in ("temporal", "plan_head", "action_head"):
        getattr(net, key).load_state_dict(state[key])
    normalizer = Standardize(state["mean"].cuda(), state["std"].cuda())
    # Use a pre-hook on this experimental instance only. Point tasks and unvision stay frozen.
    net.temporal.register_forward_pre_hook(lambda module, inputs: (normalizer(inputs[0]), *inputs[1:]))
    return net.eval(), state


def dataset(split):
    names = SPLIT[split]
    f = torch.from_numpy(np.stack([np.load(LABELS / f"{n}.tokens.npy") for n in names])).cuda()
    gt = torch.from_numpy(np.stack([np.load(LABELS / f"{n}.npz")["plan"] for n in names])).cuda()
    return f, gt


def train():
    torch.manual_seed(SEED)
    base = CKPT / "best.pt"
    with base.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert json.loads((LABELS / "token_source.json").read_text()) == dict(base_sha256=sha, split=SPLIT)
    net, _ = restore(base)
    net.requires_grad_(False)
    parts = (net.temporal, net.plan_head, net.action_head)
    for m in parts:
        m.requires_grad_(True)
    params = [p for m in parts for p in m.parameters()]
    train_f, y = dataset("train")
    val_f, ref = dataset("val")
    std, mean = torch.std_mean(train_f[:, 1:], dim=(0, 1))
    norm = Standardize(mean, std.clamp_min(0.01))
    train_f = norm(train_f).flatten(0, 1)
    val_f = norm(val_f).flatten(0, 1)
    y = y.flatten(0, 1)
    ref = ref[:, END].flatten(0, 1).cpu().numpy()
    times = torch.tensor(TIMES, dtype=torch.float32, device="cuda")
    offsets = torch.arange(1 - HISTORY, 1, device="cuda")
    val_idx = (
        torch.as_tensor(np.concatenate([END + j * 250 for j in range(8)]), device="cuda")[:, None] + offsets
    )
    cfg = dict(epochs=8, batch=24, lr=1.5e-4, seed=SEED)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.03, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], epochs=8, steps_per_epoch=31, pct_start=0.1
    )
    history = []
    for epoch in range(1, 9):
        rng = np.random.default_rng(SEED + epoch)
        ends = np.concatenate([i * 250 + np.arange(10, 250, 10) + rng.integers(0, 10) for i in range(31)])
        rng.shuffle(ends)
        losses = []
        net.train()
        for ids in ends.reshape(-1, 24):
            idx = torch.as_tensor(ids, device="cuda")[:, None] + offsets
            gt = y[idx]
            lag = (
                torch.rand(len(ids), 1, 2, device="cuda") * times.new_tensor([0.35, 0.5])
                + times.new_tensor([0.15, 0.25])
            ).expand(-1, HISTORY, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net.policy(train_f[idx], lag)
            error = (out["plan"] - gt) / net.scale
            obj = (
                laplace(gt, out["plan"], out["plan_logb"]).mean()
                + 0.25 * laplace(action_target(gt, lag, times), out["action"], out["action_logb"]).mean()
            )
            obj += F.smooth_l1_loss(error[..., :2], torch.zeros_like(error[..., :2]), beta=0.5)
            obj += F.smooth_l1_loss(error[..., 3], torch.zeros_like(error[..., 3]), beta=0.5)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            schedule.step()
            losses.append(obj.item())
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            pred = torch.cat([net.policy(val_f[ix])["plan"][:, -1] for ix in val_idx.split(8)]).cpu().numpy()
        row = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            speed_std=float(pred[:, 0, 3].std()),
            speed_mae=float(abs(pred[:, 0, 3] - ref[:, 0, 3]).mean()),
            **metrics(pred[..., :2], ref[..., :2]),
        )
        print(row)
        if not history or row["ade5_m"] < min(e["ade5_m"] for e in history):
            save(
                CKPT / "temporal-control.pt",
                dict(
                    epoch=epoch,
                    base_sha256=sha,
                    config=cfg,
                    mean=norm.mean,
                    std=norm.std,
                    temporal=net.temporal.state_dict(),
                    plan_head=net.plan_head.state_dict(),
                    action_head=net.action_head.state_dict(),
                ),
            )
        history.append(row)
        (OUT / "temporal-history.json").write_text(json.dumps(history, indent=2))
    # Validate a clean, reloaded model on raw packed cameras, independent of the feature cache.
    del train_f, val_f, net
    restored, state = load_refined()
    scores, outputs = evaluate(restored, Data("val"))
    p = outputs["pred"][:, 0, 3]
    std_report = dict(
        epoch=state["epoch"],
        metrics=scores,
        speed_std=float(p.std()),
        true_std=float(ref[:, 0, 3].std()),
        base_std=float(np.load(OUT / "predictions.npz")["pred"][:, 0, 3].std()),
    )
    print("raw camera replay", std_report)
    np.savez(OUT / "temporal-predictions.npz", **outputs)
    (OUT / "temporal-reload.json").write_text(json.dumps(std_report, indent=2))


if __name__ == "__main__":
    train()
