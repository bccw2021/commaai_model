"""Select duration by five-fold grouped CV, then refit only the V3 motion heads."""

import time
from pathlib import Path

import torch
from segment import TIMES
from springbok import SPLIT
from springbok_v3 import CACHE, CKPT, SEED, motion, read, sha, write
from springbok_v3.motion import MODES, Odometry, inputs
from torch.nn import functional as F
from train_springbok import save

DURATIONS = (2, 4, 8, 12, 16)
BATCH = 256
LR = 0.003
FOLDS = 5
KEYS = ("speed", "accel", "yaw", "dx", "score")


def displacement(v, a, t):
    # Exact integral of the policy's exponentially decaying forward acceleration.
    return v[..., None] * t + 1.6 * a[..., None] * (t - 1.6 * (1 - torch.exp(-t / 1.6)))


def loss(pred, y, t):
    v, a, w, logb = [pred[k] for k in ("speed", "accel", "yaw", "logb")]
    gt, accel, turn = y[..., :3].unbind(-1)

    def robust(x, beta=0.3):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta)

    dv = torch.diff(v, dim=1)
    curve = displacement(v, a, t)
    speed = robust(v - gt) + 0.5 * robust((v - gt)[:, -1])
    change = robust(dv - torch.diff(gt, dim=1), 0.12)
    consistency = robust(dv - 0.1 * (a[:, :-1] + a[:, 1:]), 0.12)
    distance = robust((curve - y[..., 3:]) / t)
    nll = ((v - gt).abs().detach() * (-logb).exp() + logb).mean()
    value = (
        speed
        + 0.45 * change
        + 0.18 * consistency
        + 0.30 * distance
        + 0.4 * robust(a - accel)
        + 0.55 * robust(35 * (w - turn), 0.12)
        + 0.08 * nll
    )
    if "road" in pred:
        value = value + 0.09 * robust(pred["road"] - gt) + 0.25 * (pred["height"] - 1.35).square().mean()
    return value


@torch.no_grad()
def evaluate(net, x, y, t):
    net.eval()
    out = net(x)
    v, a, w = [out[k][:, -1] for k in ("speed", "accel", "yaw")]
    mae = (torch.stack([v, a, w], -1) - y[:, -1, :3]).abs()
    dx = (displacement(v, a, t) - y[:, -1, 3:]).abs().mean(-1)
    score = mae[:, 0] + 0.25 * mae[:, 1] + 12 * mae[:, 2] + 0.10 * dx
    return torch.cat([mae, dx[:, None], score[:, None]], -1).view(-1, 240, len(KEYS)).mean(1)


def fit(mode, x, y, t, train_ids, dev_ids, epochs, seed):
    torch.manual_seed(seed)
    net = Odometry(mode, x.shape[-1]).cuda()
    train_x, train_y = [z[train_ids].flatten(0, 1) for z in (x, y)]
    if dev_ids:
        dev_x, dev_y = [z[dev_ids].flatten(0, 1) for z in (x, y)]
    net.standardize(train_x)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.025, fused=True)
    curve, scores, steps = [], {}, 0
    start = {k: v.detach().clone() for k, v in net.named_parameters()}
    for epoch in range(1, epochs + 1):
        net.train()
        losses = []
        for idx in torch.randperm(len(train_x), device="cuda").split(BATCH):
            opt.zero_grad(set_to_none=True)
            obj = loss(net(train_x[idx]), train_y[idx], t)
            obj.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            if steps == 0:
                first = float(norm)
            opt.step()
            losses.append(obj.detach() * len(idx))
            steps += 1
        entry = {"epoch": epoch, "loss": float(torch.stack(losses).sum() / len(train_x))}
        if dev_ids and epoch in DURATIONS:
            values = evaluate(net, dev_x, dev_y, t)
            scores[epoch] = values
            entry["held_out"] = dict(zip(KEYS, values.mean(0).tolist(), strict=True))
        curve.append(entry)
    change = {k: float((p.detach() - start[k]).abs().max()) for k, p in net.named_parameters()}
    assert first > 0 and min(change.values()) > 0
    return (
        net.eval(),
        scores,
        {"seed": seed, "steps": steps, "epochs": curve, "first_grad_norm": first, "delta": change},
    )


def main():
    tic = time.monotonic()
    names, meta = SPLIT["train"], read("windows.json")
    assert meta["train"] == names and not set(names) & set(SPLIT["val"])
    assert sha(Path(motion.__file__)) == meta["code"]
    path = CACHE / "windows.pt"
    assert sha(path) == meta["sha"]
    if any((CKPT / f"{mode}.pt").exists() for mode in MODES):
        raise FileExistsError("Use a separate run directory for a new V3 training run.")
    data = torch.load(path, weights_only=True, map_location="cpu")
    assert data["train"] == names
    raw, y = data["x"].cuda(), data["y"].cuda()
    assert raw.shape == (31, 240, 10, 36) and y.shape == (31, 240, 10, 6)
    t = raw.new_tensor(TIMES[[8, 12, 16]])
    folds = [[i for i in range(len(names)) if i % FOLDS == fold] for fold in range(FOLDS)]
    report = {
        "train": names,
        "folds": [[names[i] for i in ids] for ids in folds],
        "seed": SEED,
        "train_code": sha(Path(__file__)),
        "windows": meta["sha"],
        "modes": {},
        "batch": BATCH,
        "lr": LR,
        "selection": "min mean grouped OOF speed + .25 accel + 12 yaw + .10 dx",
        "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(),
        "times": t.tolist(),
    }
    print(report["device"], "train", len(names), "fold sizes", list(map(len, folds)))
    for mode in MODES:
        x = inputs(raw, mode)
        scores = {e: torch.empty(31, len(KEYS), device="cuda") for e in DURATIONS}
        records = []
        for k, dev in enumerate(folds):
            train = [i for i in range(31) if i not in dev]
            _, outputs, run = fit(mode, x, y, t, train, dev, max(DURATIONS), SEED + k)
            for epoch, value in outputs.items():
                scores[epoch][dev] = value
            records.append(run)
            print(mode, "fold", k + 1, "steps", run["steps"], "elapsed", round(time.monotonic() - tic, 1))
        summary = {e: dict(zip(KEYS, z.mean(0).tolist(), strict=True)) for e, z in scores.items()}
        best = min(summary, key=lambda e: summary[e]["score"])
        print(mode, "OOF", best, summary[best])
        net, _, run = fit(mode, x, y, t, list(range(31)), [], best, SEED + FOLDS)
        output = CKPT / f"{mode}.pt"
        save(
            output,
            {"mode": mode, "width": x.shape[-1], "model": net.state_dict(), "train": names, "epoch": best},
        )
        stats = {
            "oof": summary,
            "oof_clips": scores[best].tolist(),
            "runs": records,
            "fit": run,
            "selected": best,
            "sha": sha(output),
            "params": sum(p.numel() for p in net.parameters()),
        }
        report["modes"][mode] = stats
        print(
            mode, "refit", run["steps"], "steps", "loss", run["epochs"][0]["loss"], run["epochs"][-1]["loss"]
        )
    report["selected"] = min(
        MODES, key=lambda m: report["modes"][m]["oof"][report["modes"][m]["selected"]]["score"]
    )
    report["seconds"] = time.monotonic() - tic
    report["peak_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    write("training.json", report)
    print("selected", report["selected"], "seconds", report["seconds"])


if __name__ == "__main__":
    main()
