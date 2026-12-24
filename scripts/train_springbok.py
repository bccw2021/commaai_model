"""Full-size Springbok pre-training on fixed local comma5k clips. No network or teacher at run time."""

import argparse
import json
import time

import numpy as np
import torch
from segment import TIMES
from springbok import CKPT, IMAGES, LABELS, OUT, SPLIT
from springbok.loss import action_target, loss
from springbok.model import HISTORY, Springbok, count, pair_frames
from train_pilot import metrics

SEED = 20261219
END = np.arange(10, 246, 5)
AMPTYPE = torch.bfloat16


class Data:
    def __init__(self, split):
        self.names = SPLIT[split]
        self.images = torch.empty((len(self.names) * 250, 2, 6, 128, 256), device="cuda", dtype=torch.uint8)
        plans, calib = [], []
        weak = {}
        for i, n in enumerate(self.names):
            self.images[i * 250 : (i + 1) * 250].copy_(
                torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c"))
            )
            with np.load(LABELS / f"{n}.npz") as d:
                plans.append(d["plan"])
                calib.append(d["calib"])
            if split == "train":
                with np.load(LABELS / f"{n}-aux.npz") as d:
                    for k in d.files:
                        weak.setdefault(k, []).append(d[k])
        self.plan = torch.from_numpy(np.concatenate(plans)).cuda()
        self.calibration = torch.from_numpy(np.stack(calib)).cuda()
        self.weak = {k: torch.from_numpy(np.concatenate(v)).cuda() for k, v in weak.items()}
        self.delta = torch.arange(-HISTORY, 1, device="cuda")

    def batch(self, ends):
        assert np.all(ends % 250 >= HISTORY)
        end = torch.as_tensor(ends, device="cuda")
        idx = end[:, None] + self.delta
        return (
            self.images[idx],
            self.plan[idx[:, 1:]],
            self.calibration[end // 250, None].expand(-1, HISTORY, -1),
            {k: v[idx[:, 1:]] for k, v in self.weak.items()},
        )


def make_model():
    with torch.device("cuda"):
        net = Springbok()
    net.vision.to(memory_format=torch.channels_last)
    with np.load(LABELS / "stats.npz") as d:
        net.center.copy_(torch.from_numpy(d["mean"]))
        net.scale.copy_(torch.from_numpy(d["scale"]))
    return net


def restore(path):
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert state["split"] == SPLIT
    net = make_model()
    net.load_state_dict(state["model"], strict=True)
    return net.eval(), state["epoch"]


@torch.no_grad()
def evaluate(net, ds):
    net.eval()
    idx = np.concatenate([j * 250 + END for j in range(len(ds.names))])
    pred, action, ref, targets = [], [], [], []
    times = torch.as_tensor(TIMES, dtype=torch.float32, device="cuda")
    for start in range(0, len(idx), 8):
        frames, gt, _, _ = ds.batch(idx[start : start + 8])
        with torch.autocast("cuda", dtype=AMPTYPE):
            output = net(pair_frames(frames))
        pred.append(output["plan"][:, -1])
        action.append(output["action"][:, -1])
        targets.append(action_target(gt[:, -1], times.new_tensor([0.3, 0.5]).expand(len(gt), 2), times))
        ref.append(gt[:, -1])
    p, a, y, b = [torch.cat(x).cpu().numpy() for x in (pred, action, ref, targets)]
    assert np.isfinite(p).all() and np.isfinite(a).all()
    scores = metrics(p[..., :2], y[..., :2])
    scores.update(
        action_mae=np.mean(abs(a - b), axis=0).tolist(),
        speed_mae_mps=float(abs(p[:, 0, 3] - y[:, 0, 3]).mean()),
    )
    return scores, dict(pred=p, truth=y, action=a, action_truth=b, names=ds.names, frame_ids=END * 4)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def run(args):
    torch.manual_seed(SEED)
    if (CKPT / "last.pt").exists() and not args.resume:
        raise FileExistsError("Use --resume for the existing run.")
    torch.backends.cuda.matmul.allow_tf32 = True
    tic = time.monotonic()
    net = make_model()
    train = Data("train")
    val = Data("val")
    steps = len(train.names) * 24 // args.batch
    assert steps * args.batch == len(train.names) * 24
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.03, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=1e-4, total_steps=steps * args.epochs, pct_start=0.12, div_factor=15, final_div_factor=5
    )
    spec = dict(
        seed=SEED,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        params=count(net),
        total=sum(count(net).values()),
        epochs=args.epochs,
        batch=args.batch,
        steps_per_epoch=steps,
        train_segments=len(train.names),
        val_segments=len(val.names),
        validation_windows=len(END) * len(val.names),
    )
    print(spec)
    start = 0
    if args.resume:
        state = torch.load(CKPT / "last.pt", weights_only=True, map_location="cpu", mmap=True)
        assert state["spec"] == spec and state["split"] == SPLIT
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        torch.set_rng_state(state["rng"])
        history = state["history"]
        start = state["epoch"]
        del state
    else:
        (OUT / "spec.json").write_text(json.dumps(spec, indent=2))
        initial, pred = evaluate(net, val)
        y = pred["truth"][..., :2]
        np.testing.assert_allclose(
            y,
            np.load(OUT.parent / "scarab-v1/predictions.npz")["truth"][:, ::5].reshape(-1, 33, 2),
            atol=1e-5,
        )
        history = [dict(epoch=0, **initial)]
        print("initial", initial, "sec", round(time.monotonic() - tic, 1))
        (OUT / "baseline.json").write_text(
            json.dumps(
                dict(
                    random=initial,
                    train_mean=metrics(np.broadcast_to(net.center[:, :2].cpu().numpy(), y.shape), y),
                ),
                indent=2,
            )
        )
    best = min([row["ade5_m"] for row in history[1:]], default=float("inf"))
    times = torch.as_tensor(TIMES, dtype=torch.float32, device="cuda")
    for epoch in range(start + 1, args.epochs + 1):
        tic = time.monotonic()
        net.train()
        rng = np.random.default_rng(SEED + epoch)
        ends = np.concatenate(
            [i * 250 + np.arange(10, 250, 10) + rng.integers(0, 10) for i in range(len(train.names))]
        )
        rng.shuffle(ends)
        log = []
        for step, ids in enumerate(ends.reshape(-1, args.batch), 1):
            frames, plan, calib, aux = train.batch(ids)
            lag = torch.rand(len(ids), 1, 2, device="cuda") * times.new_tensor(
                [0.35, 0.5]
            ) + times.new_tensor([0.15, 0.25])
            lag = lag.expand(-1, HISTORY, -1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=AMPTYPE):
                out = net(pair_frames(frames), lag, reconstruct=True)
            total, parts = loss(out, frames, plan, calib, lag, aux, times)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            if step == 1:
                grads = {}
                for k, sub in net.named_children():
                    g = [p.grad for p in sub.parameters()]
                    assert all(v is not None for v in g), k
                    grads[k] = torch.stack(torch._foreach_norm(g)).norm().item()
                assert min(grads.values()) > 0
                print("gradients", grads)
                (OUT / f"gradients-{epoch}.json").write_text(json.dumps(grads, indent=2))
            opt.step()
            sched.step()
            vals = torch.stack([total.detach(), norm, *[z.detach() for z in parts.values()]]).tolist()
            log.append(
                dict(
                    step=step,
                    lr=sched.get_last_lr()[0],
                    **dict(zip(["total", "grad_norm", *parts], vals, strict=True)),
                )
            )
            if step in (1, 5, steps) or step % 15 == 0:
                print(
                    epoch,
                    step,
                    {k: round(v, 4) for k, v in log[-1].items()},
                    "s",
                    round(time.monotonic() - tic, 1),
                )
                (OUT / f"steps-{epoch}.json").write_text(json.dumps(log, indent=2))
        scores, pred = evaluate(net, val)
        row = dict(
            epoch=epoch,
            **scores,
            loss=float(np.mean([r["total"] for r in log])),
            sec=time.monotonic() - tic,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        history.append(row)
        print("validation", row)
        core = dict(epoch=epoch, model=net.state_dict(), split=SPLIT, spec=spec, scores=scores)
        if scores["ade5_m"] < best:
            best = scores["ade5_m"]
            save(CKPT / "best.pt", core)
            np.savez(OUT / "predictions.npz", **pred)
        save(
            CKPT / "last.pt",
            dict(
                **core,
                history=history,
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                cuda_rng=torch.cuda.get_rng_state(),
                rng=torch.get_rng_state(),
            ),
        )
        (OUT / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    run(ap.parse_args())
