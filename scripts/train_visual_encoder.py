"""Camera-only ConvNeXt-XL fine-tuning. No motion, future imagery, or validation data enter the backbone."""

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from springbok import IMAGES, LABELS
from springbok.model import Vision, pair_frames
from springbok.teacher import CKPT as SOURCE
from springbok_visual import (
    CACHE,
    CKPT,
    PARENT,
    SEED,
    SPLIT,
    V2,
    flip,
    read,
    sha,
    write,
)
from torch import nn
from train_springbok import save

EPOCHS = 6
BATCH = 32
COUNT = 64


def targets(y):
    # Velocity, turn, acceleration, and short-term curvature, all in the reference car frame.
    v = y[:, 0, 3]
    w = y[:, 0, 14]
    return torch.stack(
        [
            (v - 13) / 8,
            (v < 1).float(),
            w / 0.07,
            v * w / 1.0,
            y[:, 0, 6],
            (y[:, 10, 3] - v),
            (y[:, 16, 3] - v) / 2.0,
            (y[:, 22, 3] - v) / 4.0,
            y[:, 10, 11] / 0.07,
            y[:, 16, 11] / 0.14,
            y[:, 22, 11] / 0.22,
            y[:, 10, 1] / 0.7,
            y[:, 16, 1] / 2.5,
            y[:, 22, 1] / 6.0,
        ],
        1,
    ).clamp(-3.5, 3.5)


def task_flip(y):
    sign = y.new_tensor([1, 1, -1, -1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1])
    return y * sign


def augment(x):
    # Same brightness and contrast for both times of a view.
    x = x.float().view(-1, 2, 2, 6, 128, 256)
    g = torch.rand(len(x), 2, 1, 1, 1, 1, device=x.device) * 0.44 + 0.78
    o = (torch.rand_like(g) - 0.5) * 38
    x = (x - 128) * g + 128
    x[:, :, :, :4] += o
    return x.clamp(0, 255).flatten(1, 3)


def dataset(names):
    def load(folder, suffix, key=None):
        def load_clip(n):
            a = np.load(folder / f"{n}{suffix}")
            return a if key is None else a[key]

        return torch.from_numpy(np.stack([load_clip(n) for n in names])).cuda()

    images = load(IMAGES, ".npy")
    y = targets(load(LABELS, ".npz", "plan").flatten(0, 1)).view(len(names), 250, -1)
    target = load(CACHE, ".target.npy")
    return images, y, target


class Pretrain(nn.Module):
    def __init__(self, vision):
        super().__init__()
        self.vision = vision
        self.spatial = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 512))
        self.pooled = nn.Sequential(nn.BatchNorm1d(512), nn.Linear(512, 512))
        self.aux = nn.Sequential(
            nn.BatchNorm1d(1024), nn.Dropout(0.15), nn.Linear(1024, 256), nn.SiLU(), nn.Linear(256, 14)
        )

    def forward(self, x):
        f = self.vision(x[:, None])[:, 0].float()
        p = f.mean(1)
        lr = f.view(-1, 4, 2, 4, 512).mean((1, 3))
        return (
            self.spatial(f).float(),
            self.pooled(p).float(),
            self.aux(torch.cat([p, lr[:, 0] - lr[:, 1]], 1)).float(),
        )


def load_encoder():
    model = Vision()
    source = torch.load(PARENT, weights_only=True, map_location="cpu", mmap=True)
    assert source["split"] == SPLIT
    prefix = "base.vision."
    model.load_state_dict({k[len(prefix) :]: v for k, v in source["model"].items() if k.startswith(prefix)})
    return model.to(device="cuda", memory_format=torch.channels_last)


def main():
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    meta = read("targets.json")
    names = SPLIT["train"]
    assert meta["names"] == names and not set(names) & set(SPLIT["val"]) and meta["source"] == sha(V2)
    assert all(meta["hashes"][n] == sha(CACHE / f"{n}.target.npy") for n in names)
    parent = sha(PARENT)
    assert (
        parent
        == json.loads((SOURCE.parent.parent / "evidence/springbok-teacher/checks.json").read_text())[
            "teacher"
        ]
    )
    ds, y, target = dataset(names)
    ref = target.float()
    sd, avg = torch.std_mean(ref, dim=(0, 1, 2))
    ps, pm = torch.std_mean(ref.mean(3), dim=(0, 1, 2))
    del ref
    net = Pretrain(load_encoder()).cuda().train()
    opt = torch.optim.AdamW(
        [
            {"params": net.vision.encoder.parameters()},
            {"params": net.vision.project.parameters()},
            {"params": [p for k, p in net.named_parameters() if not k.startswith("vision.")]},
        ],
        weight_decay=0.035,
        fused=True,
    )
    steps = COUNT * len(names) // BATCH
    rates = [4e-5, 2.5e-4, 6e-4]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=rates, total_steps=EPOCHS * steps, pct_start=0.12, div_factor=8, final_div_factor=10
    )
    info = dict(
        source=parent,
        guide=meta["source"],
        train=names,
        epochs=EPOCHS,
        seed=SEED,
        batch=BATCH,
        lr=rates,
        params=sum(p.numel() for p in net.vision.parameters()),
        steps_per_epoch=steps,
        history=[],
    )
    print("encoder", info["params"], "steps", steps * EPOCHS)
    checks = {
        k: p
        for k, p in net.vision.named_parameters()
        if k in ["encoder.stem.0.weight", "project.weight"] or (".blocks.0." in k and "conv_dw.weight" in k)
    }
    old = {k: v.detach().clone() for k, v in checks.items()}
    print("tracking", list(checks))
    assert len(checks) >= 6
    start = time.monotonic()
    for ep in range(1, EPOCHS + 1):
        # Stratified sampling without crossing a clip boundary. The temporal order is preserved.
        rng = np.random.default_rng(SEED + ep)
        indices = np.stack([rng.choice(np.arange(1, 250), COUNT, replace=False) for _ in names])
        ids = np.stack([np.repeat(np.arange(len(names)), COUNT), indices.ravel()], axis=1)
        rng.shuffle(ids)
        stats = []
        for it, subset in enumerate(ids.reshape(-1, BATCH, 2)):
            n, t = torch.tensor(subset.T.copy(), device="cuda")
            x = pair_frames(ds[n[:, None], t[:, None] + t.new_tensor([-1, 0])])[:, 0]
            m = torch.randint(2, (BATCH,), device="cuda")
            x = augment(torch.where(m[:, None, None, None].bool(), flip(x), x))
            gt = target[n, m, t - 1].float()
            task = y[n, t]
            task = torch.where(m[:, None].bool(), task_flip(task), task)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                spatial, pooled, aux = net(x)
            loss1 = F.smooth_l1_loss(spatial, (gt - avg) / sd.clamp_min(0.05), beta=0.6)
            loss2 = F.smooth_l1_loss(pooled, (gt.mean(1) - pm) / ps.clamp_min(0.02), beta=0.6)
            task_error = F.smooth_l1_loss(aux, task, reduction="none", beta=0.5)
            loss3 = (
                task_error
                * task.new_tensor([1.4, 1.0, 1.7, 1.5, 0.7, 0.7, 0.7, 0.7, 1.5, 1.5, 1.5, 1.0, 1.0, 1.0])
            ).mean()
            loss = 0.7 * loss1 + loss2 + loss3
            loss.backward()
            grad = nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            if it == 0 and ep == 1:
                assert all(p.grad is not None for p in net.vision.parameters())
                info["gradients"] = {k: float(p.grad.norm()) for k, p in checks.items()}
                assert min(info["gradients"].values()) > 0
            opt.step()
            sched.step()
            stats.append(torch.stack([loss.detach(), loss1.detach(), loss2.detach(), loss3.detach(), grad]))
            if it == 0 or (it + 1) % 16 == 0:
                print(ep, it + 1, torch.stack(stats).mean(0).tolist(), round(time.monotonic() - start, 2))
        means = torch.stack(stats).mean(0).tolist()
        info["history"].append(
            dict(
                epoch=ep,
                loss=means[0],
                spatial=means[1],
                pooled=means[2],
                task=means[3],
                grad=means[4],
                elapsed_s=time.monotonic() - start,
            )
        )
        info["deltas"] = {k: float((v.detach() - old[k]).abs().max()) for k, v in checks.items()}
        info["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        assert min(info["deltas"].values()) > 0
        write("encoder.json", info)
        if ep in (2, EPOCHS):
            save(
                CKPT / f"encoder-{ep}.pt",
                dict(vision=net.vision.state_dict(), aux=net.aux.state_dict(), info=info),
            )
        print("epoch", ep, info["history"][-1], info["peak_gib"])


if __name__ == "__main__":
    main()
