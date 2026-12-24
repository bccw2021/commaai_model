"""Joint pixel-to-trajectory training on 31 clips. Validation labels and videos stay out of this program."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from fit_visual_spatial import motion_cache
from segment import TIMES
from springbok import CKPT as BASE
from springbok import LABELS, SPLIT
from springbok.loss import action_target, laplace
from springbok.model import count, rgb_target
from springbok.teacher import estimate, sha
from springbok_joint import CKPT, SEED, Joint, report
from springbok_visual import CACHE as OLD_CACHE
from springbok_visual import CKPT as OLD_CKPT
from springbok_visual import V2
from springbok_visual import read as old_report
from springbok_visual.model import PARITY
from train_springbok import Data, save

EPOCHS = 4
BATCH = 6
PER_CLIP = 12
LR = [2.5e-5, 1.4e-4, 4e-4]
FLOOR = 0.04


def weak_targets(weak):
    return dict(
        geometry=torch.cat([weak["lane_lines"][..., :264], weak["road_edges"][..., :132]], -1).float(),
        lane=weak["lane_lines_prob"].float().sigmoid(),
        lead=weak["lead"][..., :72].float(),
        prob=weak["lead_prob"].float().sigmoid(),
    )


def mirror(y, w, m):
    geo = w["geometry"].unflatten(-1, (6, 33, 2))
    geo = geo[:, :, [3, 2, 1, 0, 5, 4]] * geo.new_tensor([-1, 1])
    lead = w["lead"].unflatten(-1, (18, 4))
    lead = lead * lead.new_tensor([1, -1, 1, 1])
    return (
        y * y.new_tensor(PARITY[:15]),
        dict(
            geometry=geo.flatten(-3),
            lane=w["lane"].unflatten(-1, (4, 2)).flip(-2).flatten(-2),
            lead=lead.flatten(-2),
            prob=w["prob"],
        ),
        m * m.new_tensor([1, -1]),
    )


def mirror_images(x):
    idx = torch.tensor([2, 3, 0, 1, 4, 5], device=x.device)
    return x.index_select(3, idx).flip(-1)


def augment(x, y, w, m):
    # Same transform across the entire history, consistent geometric labels.
    change = torch.rand(len(x), device=x.device) < 0.5

    def choose(a, b):
        return torch.where(change.view(len(x), *([1] * (a.ndim - 1))), b, a)

    ym, wm, mm = mirror(y, w, m)
    x = choose(x, mirror_images(x)).float()
    contrast = torch.rand(len(x), 1, 2, 1, 1, 1, device=x.device) * 0.26 + 0.87
    offset = (torch.rand_like(contrast) - 0.5) * 26
    x = (x - 128) * contrast + 128
    x[:, :, :, :4] += offset
    return x.clamp(0, 255), choose(y, ym), {k: choose(v, wm[k]) for k, v in w.items()}, choose(m, mm)


def huber(x, beta=0.5):
    return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction="none")


def uncertain(x, logb):
    return huber(x) + 0.075 * laplace(x, torch.zeros_like(x), logb)


def objective(net, p, x, y, w, flow, lag, times):
    a = action_target(y, lag, times)
    delta = (p["plan"] - y) / net.scale
    full = uncertain(delta, p["plan_logb"] - net.scale.log())
    vel = p["plan"][..., 0, 3]
    speed = y[..., 0, 3]
    turn = y[..., 0, 14]
    # Increase weight on XY within five seconds, speed, yaw and actions.
    terms = {}
    terms["plan"] = full.mean() + 1.5 * full[..., 1:24, :2].mean()
    terms["speed"] = huber((vel - speed) / 4).mean()
    terms["turn"] = huber((p["plan"][..., 0, 14] - turn) / 0.05).mean()
    terms["commands"] = uncertain(p["action"] - a, p["action_logb"]).mean()
    ego = torch.cat([y[..., 0, 3:6], y[..., 0, 12:15], y[..., 0, 6:9]], -1)
    terms["ego"] = uncertain((p["ego"] - ego) / net.ego_scale, p["ego_logb"]).mean()
    # Optical estimates supervise the visual representation only. No such input enters Joint.
    motion = p["ego"][..., [0, 5]] - flow
    terms["motion"] = huber(motion / flow.new_tensor([5.0, 0.06])).mean()
    geo = uncertain((p["geometry"] - w["geometry"]) / net.geo_scale, p["geo_logb"]).unflatten(-1, (6, 33, 2))
    lane = geo[..., :4, :, :] * (0.1 + 0.9 * w["lane"][..., 1::2])[..., None, None]
    terms["lanes"] = lane.mean() + lane[..., 1:3, :17, 0].mean()
    edge = geo[..., 4:, :, :]
    terms["edges"] = edge.mean() + edge[..., :17, 0].mean()
    terms["prob"] = F.binary_cross_entropy_with_logits(
        p["lane_logits"], w["lane"]
    ) + F.binary_cross_entropy_with_logits(p["lead_logits"], w["prob"])
    lead = uncertain((p["lead"] - w["lead"]) / net.lead_scale, p["lead_logb"]).unflatten(-1, (3, 6, 4))
    terms["lead"] = (lead * w["prob"][..., None, None]).mean()
    terms["rgb"] = F.mse_loss(p["rgb"], rgb_target(x[:, -1]))
    driving = terms["plan"] + 0.8 * terms["speed"] + 0.5 * terms["turn"] + 0.6 * terms["commands"]
    total = (
        driving
        + 0.45 * terms["ego"]
        + 0.25 * terms["motion"]
        + 0.55 * terms["lanes"]
        + 0.32 * terms["edges"]
        + 0.5 * terms["prob"]
        + 0.6 * terms["lead"]
        + 1.4 * terms["rgb"]
    )
    return total, driving, terms


@torch.no_grad()
def init(ds):
    base = BASE / "best.pt"
    enc = OLD_CKPT / "encoder-6.pt"
    meta = old_report("encoded.json")
    assert meta["split"] == SPLIT and meta["sha256"] == sha(enc)
    assert sha(V2) == old_report("encoder.json")["guide"]
    state = torch.load(base, weights_only=True, mmap=True, map_location="cpu")
    assert state["split"] == SPLIT
    net = Joint()
    loaded = net.load_state_dict(state["model"], strict=False)
    assert not loaded.unexpected_keys and all(
        k.split(".")[0]
        in {
            "token_norm",
            "spatial",
            "offset",
            "geo_scale",
            "geo_center",
            "lead_scale",
            "lead_center",
            "ego_scale",
            "ego_center",
        }
        for k in loaded.missing_keys
    )
    image = torch.load(enc, map_location="cpu", weights_only=True, mmap=True)
    net.vision.load_state_dict(image["vision"])
    net.cuda()
    net.vision.to(memory_format=torch.channels_last)
    # New head conventions for normalized geometry, lead and ego rather than raw scaled outputs.
    for layer in (
        net.geometry[-1],
        net.pose_head[-1],
        net.lead_head[-1],
        net.lane_prob[-1],
        net.lead_prob[-1],
    ):
        torch.nn.init.normal_(layer.weight, std=0.001)
        layer.bias.zero_()
    means = []
    for n in ds.names:
        f = OLD_CACHE / f"{n}.tuned.npy"
        assert sha(f) == meta["segments"][n]["tuned"]
        means.append(torch.from_numpy(np.load(f, mmap_mode="c")).cuda().mean((0, 1)))
    net.offset.copy_(torch.stack(means).mean(0))
    w = weak_targets(ds.weak)
    assert all(v.isfinite().all() for v in w.values())
    # Include reflected examples when estimating scales. Exclude the first invalid pair.
    valid = torch.arange(250 * len(ds.names), device="cuda") % 250 != 0
    w = {k: v[valid][None] for k, v in w.items()}
    _, mirrored, _ = mirror(ds.plan[:1][None], w, ds.plan.new_zeros(1, 1, 2))
    for key, prefix in [("geometry", "geo"), ("lead", "lead")]:
        data = torch.cat([w[key], mirrored[key]], 1)[0]
        sd, mean = torch.std_mean(data, 0)
        getattr(net, prefix + "_center").copy_(mean)
        getattr(net, prefix + "_scale").copy_(sd.clamp_min(FLOOR))
    return net, dict(
        base=sha(base),
        encoder=meta["sha256"],
        reference=sha(V2),
        weak={n: sha(LABELS / f"{n}-aux.npz") for n in ds.names},
    )


def train():
    if (CKPT / "joint.pt").exists():
        raise FileExistsError("Existing joint.pt would be replaced")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = True
    ds = Data("train")
    assert ds.names == SPLIT["train"] and not set(ds.names) & set(SPLIT["val"])
    net, sources = init(ds)
    v, w, _ = estimate(motion_cache(ds.names))
    motion = torch.stack([v, w], -1).flatten(0, 1)
    times = torch.tensor(TIMES, device="cuda", dtype=torch.float32)
    groups = [[], [], []]
    for k, p in net.named_parameters():
        i = (
            0
            if k.startswith("vision.encoder.")
            else 1
            if k.startswith(("vision.project.", "temporal.", "unvision."))
            else 2
        )
        groups[i].append(p)
    steps = len(ds.names) * PER_CLIP // BATCH
    assert steps * BATCH == len(ds.names) * PER_CLIP
    opt = torch.optim.AdamW([dict(params=params) for params in groups], weight_decay=0.035, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=steps * EPOCHS, pct_start=0.12, div_factor=10, final_div_factor=5
    )
    spec = dict(
        seed=SEED,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        epochs=EPOCHS,
        steps=steps,
        batch=BATCH,
        lr=LR,
        train=ds.names,
        params=count(net),
        sources=sources,
    )
    info = dict(spec=spec, history=[])
    print("parameters", sum(spec["params"].values()), "steps", EPOCHS * steps)
    start = time.monotonic()
    track = [
        "vision.encoder.stem.0.weight",
        "vision.project.weight",
        "spatial.0.weight",
        "plan_head.2.weight",
        "action_head.2.weight",
        "pose_head.2.weight",
        "geometry.1.weight",
        "lead_head.2.weight",
        "lane_prob.2.weight",
        "lead_prob.2.weight",
        "unvision.network.0.weight",
    ]
    track += [f"temporal.blocks.{i}.qkv.weight" for i in range(4)]
    track += [f"vision.encoder.stages.{i}.blocks.0.conv_dw.weight" for i in range(4)]
    initial = {k: net.get_parameter(k).detach().clone() for k in track}
    net.train()
    for ep in range(1, EPOCHS + 1):
        rng = np.random.default_rng(SEED + ep)
        ids = np.concatenate(
            [i * 250 + np.arange(10, 250, 20) + rng.integers(20, size=PER_CLIP) for i in range(len(ds.names))]
        )
        rng.shuffle(ids)
        log = []
        for step, batch in enumerate(ids.reshape(steps, BATCH), 1):
            frames, y, _, weak = ds.batch(batch)
            idx = torch.as_tensor(batch, device="cuda")[:, None] + ds.delta[1:]
            x, y, w, m = augment(frames, y, weak_targets(weak), motion[idx])
            lag = torch.rand(BATCH, 1, 2, device="cuda") * times.new_tensor([0.3, 0.4]) + times.new_tensor(
                [0.15, 0.30]
            )
            lag = lag.expand(-1, 10, -1)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x, lag, reconstruct=True)
            total, driving, parts = objective(net, out, x, y, w, m, lag, times)
            if ep == 1 and step == 1:
                # Certify the driving loss alone reaches both the stem and all four temporal blocks.
                watch = [k for k in track if k.startswith(("vision.", "temporal.", "spatial."))]
                grads = torch.autograd.grad(driving, [net.get_parameter(k) for k in watch], retain_graph=True)
                info["driving_grad"] = {k: float(g.norm()) for k, g in zip(watch, grads, strict=True)}
                assert min(info["driving_grad"].values()) > 0
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            if step == 1:
                assert all(p.grad is not None for p in net.parameters())
                info["grad"] = {k: float(net.get_parameter(k).grad.norm()) for k in track}
                assert min(info["grad"].values()) > 0
            opt.step()
            sched.step()
            log.append(torch.stack([total.detach(), norm, *[a.detach() for a in parts.values()]]))
            if step == 1 or step % 15 == 0 or step == steps:
                print(
                    "epoch",
                    ep,
                    step,
                    torch.stack(log).mean(0)[:3].tolist(),
                    "s",
                    round(time.monotonic() - start, 1),
                )
        means = torch.stack(log).mean(0).tolist()
        info["history"].append(
            dict(
                epoch=ep,
                elapsed_s=time.monotonic() - start,
                **dict(zip(["total", "norm", *parts], means, strict=True)),
            )
        )
        info["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        info["delta"] = {
            k: float((net.get_parameter(k).detach() - u).abs().max()) for k, u in initial.items()
        }
        assert min(info["delta"].values()) > 0
        report("train.json", info)
        print(info["history"][-1])
        if ep == EPOCHS:
            path = CKPT / "joint.pt"
            save(path, dict(model=net.state_dict(), split=SPLIT, info=info))
            report("model.json", dict(sha256=sha(path), epoch=ep))
            print("saved", path, info["peak_gib"])


if __name__ == "__main__":
    train()
