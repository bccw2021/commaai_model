"""Train the vision-only Scarab-style XY pilot; no teacher or recorded vehicle speed as input."""

import argparse
import json
import time

import numpy as np
import timm
import torch
from prepare_train import OUT, PACKED, N
from segment import ROOT, TIMES
from torch import nn

CKPT = ROOT / "checkpoints/scarab-v1"
SPEC = json.loads((OUT / "split.json").read_text())
VAL_END = np.arange(10, N, 5)
SEED = 20261219
BATCH = 8
DEVICE = "cuda"


class Pilot(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = timm.create_model("fastvit_t12", in_chans=24, num_classes=0, pretrained=False)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.vision.num_features), nn.Linear(self.vision.num_features, 512)
        )
        self.pos = nn.Parameter(torch.randn(1, 10, 512) * 0.02)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    512, 8, 1024, activation="gelu", dropout=0.05, batch_first=True, norm_first=True
                )
                for _ in range(4)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 64))
        nn.init.normal_(self.head[-1].weight, std=0.003)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mask", torch.ones(10, 10, dtype=torch.bool).triu(1))
        self.register_buffer("dt", torch.tensor(np.diff(TIMES), dtype=torch.float32)[:, None])

    def forward(self, frames):
        # 11 images -> 10 adjacent pairs, preserving camera-major order.
        b = frames.shape[0]
        x = (frames.float() - 127.5) / 63.75
        x = torch.cat([x[:, :-1], x[:, 1:]], dim=3).reshape(b * 10, 24, 128, 256)
        f = self.vision(x.contiguous(memory_format=torch.channels_last))
        z = self.proj(f).view(b, 10, -1) + self.pos
        for block in self.blocks:
            z = block(z, src_mask=self.mask, is_causal=True)
        v = self.head(z).view(b, 10, 32, 2).float()
        # Integrated, nonnegative forward speed and signed lateral speed.
        vx = nn.functional.softplus(v[..., 0] + 1.0) * 10.0
        vy = v[..., 1] * 2.0
        xy = (torch.stack([vx, vy], -1) * self.dt).cumsum(-2)
        return nn.functional.pad(xy, (0, 0, 1, 0))


def make_model():
    model = Pilot().to(DEVICE)
    model.vision.to(memory_format=torch.channels_last)
    return model


class Cache:
    def __init__(self, names):
        self.names = names
        self.images = torch.empty((len(names) * N, 2, 6, 128, 256), device=DEVICE, dtype=torch.uint8)
        labels = []
        for j, name in enumerate(names):
            self.images[j * N : (j + 1) * N].copy_(torch.from_numpy(np.load(PACKED / f"{name}.npy")))
            labels.append(np.load(PACKED / f"{name}.xyz.npy")[:, :, :2])
        self.y = torch.from_numpy(np.concatenate(labels)).to(DEVICE)
        self.delta = torch.arange(-10, 1, device=DEVICE)

    def batch(self, ends):
        ids = torch.as_tensor(ends, device=DEVICE)[:, None] + self.delta
        return self.images[ids], self.y[ids[:, 1:]]


def metrics(xy, y):
    d = np.linalg.norm(xy - y, axis=-1)
    # Uniform 0.1s intervals, interpolated between non-uniform trajectory knots.
    times = np.arange(1, 51) / 10.0
    right = np.searchsorted(TIMES, times)
    alpha = ((times - TIMES[right - 1]) / (TIMES[right] - TIMES[right - 1]))[:, None]

    def interp(a):
        return a[:, right - 1] * (1 - alpha) + a[:, right] * alpha

    e = np.linalg.norm(interp(xy) - interp(y), axis=-1)
    return dict(
        ade5_m=float(e.mean()),
        fde5_m=float(e[:, -1].mean()),
        fde2_5_m=float(d[:, 16].mean()),
        fde10_m=float(d[:, -1].mean()),
        lateral5_mae_m=float(abs(interp(xy)[:, -1, 1] - interp(y)[:, -1, 1]).mean()),
    )


@torch.inference_mode()
def evaluate(model, ds):
    model.eval()
    ends = np.concatenate([i * N + VAL_END for i in range(len(ds.names))])
    pred, ref = [], []
    for i in range(0, len(ends), BATCH):
        x, y = ds.batch(ends[i : i + BATCH])
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            pred.append(model(x)[:, -1])
        ref.append(y[:, -1])
    xy, gt = [torch.cat(a).cpu().numpy() for a in (pred, ref)]
    assert np.isfinite(xy).all()
    return xy, gt, metrics(xy, gt)


def save(obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def train(epochs, resume):
    torch.manual_seed(SEED)
    CKPT.mkdir(exist_ok=True, parents=True)
    assert not set(SPEC["train"]).intersection(SPEC["val"])
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=0.03, fused=True)
    trainset = Cache(SPEC["train"])
    val = Cache(SPEC["val"])
    # Use the same number of complete windows each epoch, with jitter up to 1.8 s.
    per_epoch = len(trainset.names) * 24
    assert per_epoch % BATCH == 0
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=2.0e-4,
        total_steps=epochs * per_epoch // BATCH,
        pct_start=0.12,
        div_factor=10.0,
        final_div_factor=5.0,
    )
    scale = torch.tensor(
        np.stack([np.maximum(TIMES * 8.0, 1.0), np.maximum(TIMES * 1.0, 0.25)], -1),
        device=DEVICE,
        dtype=torch.float32,
    )
    print("device", torch.cuda.get_device_name(), "params", sum(p.numel() for p in model.parameters()))
    start = 0
    if resume:
        state = torch.load(CKPT / "last.pt", map_location="cpu", weights_only=True)
        assert state["split"] == SPEC and state["epochs"] == epochs
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        start = state["epoch"]
        del state
    else:
        if (CKPT / "last.pt").exists():
            raise FileExistsError("Existing run. Use --resume or archive the run before retraining.")
        _, gt, init = evaluate(model, val)
        mean_path = trainset.y.mean(0).cpu().numpy()
        base = metrics(np.broadcast_to(mean_path, gt.shape), gt)
        history = [dict(epoch=0, **init)]
        (OUT / "baseline.json").write_text(json.dumps(dict(initial=init, train_mean=base), indent=2))
        print("initial", init, "mean", base)
    best = min((row["ade5_m"] for row in history[1:]), default=float("inf"))
    for epoch in range(start + 1, epochs + 1):
        model.train()
        t = time.monotonic()
        rng = np.random.default_rng(SEED + epoch)
        ends = np.concatenate(
            [i * N + np.arange(10, N, 10) + rng.integers(0, 10) for i in range(len(trainset.names))]
        )
        rng.shuffle(ends)
        total = 0.0
        for step, ids in enumerate(ends.reshape(-1, BATCH), 1):
            x, y = trainset.batch(ids)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, dtype=torch.bfloat16):
                pred = model(x)
                loss = nn.functional.smooth_l1_loss(
                    pred[:, :, 1:] / scale[1:], y[:, :, 1:] / scale[1:], beta=0.25
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += loss.item()
            if step in (1, 30, 60, 93):
                print(epoch, step, round(total / step, 5), round(time.monotonic() - t, 2))
        xy, gt, m = evaluate(model, val)
        row = dict(epoch=epoch, train_loss=total / step, sec=time.monotonic() - t, **m)
        history.append(row)
        print(row)
        core = dict(model=model.state_dict(), epoch=epoch, epochs=epochs, split=SPEC, metrics=m, seed=SEED)
        if m["ade5_m"] < best:
            best = m["ade5_m"]
            save(core, CKPT / "best.pt")
            np.savez_compressed(OUT / "best-online.npz", xy=xy, gt=gt)
        save(
            dict(
                **core,
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                history=history,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),
            ),
            CKPT / "last.pt",
        )
        (OUT / "history.json").write_text(json.dumps(history, indent=2))
    print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    train(args.epochs, args.resume)
