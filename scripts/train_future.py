"""Five-fold by clip, train only new representation adapters and forecasts. No validation access."""

import time
from pathlib import Path

import numpy as np
import torch
from springbok import LABELS, SPLIT
from springbok_future import CACHE, CKPT, OUT, SEED, behavior, read, sha, vision, write
from springbok_future.behavior import VARIANTS, Future, descriptors, loss, targets
from train_springbok import save

EPOCHS = (1, 2, 4, 6, 8, 12)
BATCH = 256
LR = 0.002
KEYS = ("ade", "fde", "brier", "score")


@torch.no_grad()
def dataset():
    meta = read("cache.json")
    names = SPLIT["train"]
    assert meta["train"] == names and set(meta["files"]) == set(names) and not set(names) & set(SPLIT["val"])
    assert sha(Path(vision.__file__)) == meta["code"]
    items = []
    for name in names:
        f = CACHE / f"{name}.pt"
        labels = LABELS / f"{name}.npz"
        assert meta["files"][name]["cache"] == sha(f) and meta["files"][name]["label"] == sha(labels)
        data = torch.load(f, weights_only=True, map_location="cuda")
        truth = torch.from_numpy(np.load(labels)["plan"][10:]).cuda()
        x = descriptors(data["motion"], data["grid"], data["point"], data["summary"])
        future = torch.zeros_like(x["summary"])
        future[:-5] = x["summary"][5:] - x["summary"][:-5]
        x.update(
            plan=data["plan"],
            action=data["action"],
            truth=truth,
            events=targets(truth),
            valid=(torch.arange(240, device="cuda") < 235).float(),
            future=future,
        )
        items.append(x)
    tensors = {k: torch.cat([a[k] for a in items]) for k in items[0]}
    assert all(v.isfinite().all() and len(v) == 7440 for v in tensors.values())
    return tensors


@torch.no_grad()
def assess(net, data, ids):
    net.eval()
    x = {k: v[ids] for k, v in data.items()}
    out = net(x)
    e = (net.sample @ (out["xy"] - x["truth"][:, :, :2])).norm(dim=-1)
    b = (out["logits"].sigmoid() - x["events"]).square().mean(-1)
    rows = torch.stack([e.mean(1), e[:, -1], b, e.mean(1) + 0.10 * e[:, -1] + 2 * b], 1)
    return rows.view(-1, 240, 4).mean(1)


def fit(kind, data, train, dev, epochs, seed):
    torch.manual_seed(seed)
    model = Future(kind).cuda()
    model.setup(data, train)
    start = {k: v.clone().detach() for k, v in model.named_parameters()}
    names = [*model.branches, "plan", "truth", "events", "future", "valid"]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.03, fused=True)
    logs = []
    oof = {}
    steps = 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for ids in train[torch.randperm(len(train), device=train.device)].split(BATCH):
            x = {k: data[k][ids] for k in names}
            opt.zero_grad(set_to_none=True)
            obj = loss(model, model(x), x)
            obj.backward()
            if steps == 0:
                gradients = {
                    k: float(v.grad.norm()) for k, v in model.named_parameters() if k.endswith("weight")
                }
                assert all(
                    v > 0 or (kind == "no_forecast" and k.startswith("forecast."))
                    for k, v in gradients.items()
                )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
            opt.step()
            steps += 1
            losses.append(obj.detach() * len(ids))
        log = {"epoch": epoch, "loss": float(torch.stack(losses).sum() / len(train))}
        if dev is not None and epoch in EPOCHS:
            oof[epoch] = assess(model, data, dev)
            log["held_out"] = dict(zip(KEYS, oof[epoch].mean(0).tolist(), strict=True))
        logs.append(log)
    delta = {k: float((v.detach() - start[k]).abs().amax()) for k, v in model.named_parameters()}
    assert all(v > 0 or (kind == "no_forecast" and k.startswith("forecast.")) for k, v in delta.items())
    return (
        model.eval(),
        oof,
        {"steps": steps, "seed": seed, "history": logs, "gradient": gradients, "max_change": delta},
    )


def main():
    tic = time.monotonic()
    if any((CKPT / f"{k}.pt").exists() for k in VARIANTS):
        raise FileExistsError("Choose a fresh SPRINGBOK_FUTURE_RUN.")
    data = dataset()
    all_ids = torch.arange(7440, device="cuda")
    segments = torch.arange(31, device="cuda")
    baseline = Future("motion").cuda()
    errors = (baseline.sample @ (data["plan"] - data["truth"])[..., :2]).norm(dim=-1)
    names = SPLIT["train"]
    meta = {
        "train": names,
        "config": {"lr": LR, "batch": BATCH, "epochs": EPOCHS, "seed": SEED, "weight_decay": 0.03},
        "folds": [names[i::5] for i in range(5)],
        "clip_windows": 240,
        "forecast_windows": 31 * 235,
        "code": sha(Path(__file__)),
        "model_code": sha(Path(behavior.__file__)),
        "cache": sha(OUT / "cache.json"),
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "prior_ade": float(errors.mean()),
        "prior_fde": float(errors[:, -1].mean()),
        "events": data["events"].sum(0).tolist(),
        "variants": {},
        "selection": "mean clip ADE + 0.10 FDE + 2 mean event Brier",
    }
    print(meta["device"], "Stage 1 train ADE", meta["prior_ade"], "event counts", meta["events"])
    for kind in VARIANTS:
        folds = []
        oof = {ep: torch.empty(31, len(KEYS), device="cuda") for ep in EPOCHS}
        for k in range(5):
            valid = all_ids // 240 % 5 == k
            _, scores, record = fit(kind, data, all_ids[~valid], all_ids[valid], max(EPOCHS), SEED + k)
            for ep, x in scores.items():
                oof[ep][segments % 5 == k] = x
            folds.append(record)
            print(kind, k + 1, "fold", round(time.monotonic() - tic, 1), "s")
        means = {ep: dict(zip(KEYS, x.mean(0).tolist(), strict=True)) for ep, x in oof.items()}
        epoch = min(EPOCHS, key=lambda ep: means[ep]["score"])
        net, _, fitlog = fit(kind, data, all_ids, None, epoch, SEED + 5)
        path = CKPT / f"{kind}.pt"
        save(path, {"state": net.state_dict(), "variant": kind, "train": names, "epoch": epoch})
        meta["variants"][kind] = {
            "selection": means,
            "epoch": epoch,
            "oof": oof[epoch].tolist(),
            "score": means[epoch]["score"],
            "folds": folds,
            "refit": fitlog,
            "sha": sha(path),
            "params": sum(p.numel() for p in net.parameters()),
        }
        print(kind, epoch, means[epoch], "refit", fitlog["steps"])
    meta["selected"] = min(
        [k for k in VARIANTS if k != "no_forecast"], key=lambda key: meta["variants"][key]["score"]
    )
    meta.update(seconds=time.monotonic() - tic, peak_gib=torch.cuda.max_memory_allocated() / 2**30)
    write("training.json", meta)
    print("selected", meta["selected"], "seconds", meta["seconds"])


if __name__ == "__main__":
    main()
