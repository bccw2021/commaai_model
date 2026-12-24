"""Post-training evaluation against localization and frozen V2 perception pseudo-labels."""

import numpy as np
import torch
import torch.nn.functional as F
from check_visual import contrast
from infer_joint import predict
from scarab_v2 import ScarabV2
from segment import TIMES
from springbok import CKPT as BASE
from springbok import LABELS, ROOT, SPLIT
from springbok.loss import action_target
from springbok.model import pair_frames, rgb_target
from springbok.teacher import sha
from springbok_joint import CKPT, OUT, load_joint, read, report
from train_joint import weak_targets
from train_pilot import metrics
from train_springbok import END, Data, restore
from train_teacher import scores


def targets():
    # Recorded dense 20 Hz official-weight replay. Match exactly the original 5 Hz endpoints.
    path = ROOT / "evidence/scarab-v2/streams.npz"
    with np.load(path) as a:
        assert a["names"].tolist() == SPLIT["val"]
        raw = torch.from_numpy(a["scarab_v2"][:, 4 * END]).float().flatten(0, 1)
    v2 = ScarabV2()
    fields = ["lane_lines", "lane_lines_prob", "road_edges", "lead", "lead_prob"]
    assert raw.shape == (384, 2580) and raw.isfinite().all()
    return weak_targets({k: raw[:, v2.slices[k]] for k in fields})


def perception(pred, weak):
    geo = (pred["geometry"] - weak["geometry"]).abs().reshape(-1, 6, 33, 2)
    pp = weak["prob"][:, 0]
    valid = pp >= 0.5
    lead_err = (pred["lead"][:, 0] - weak["lead"][:, 0]).abs()
    return dict(
        lanes_y_mae_m=geo[:, 1:3, :17, 0].mean().item(),
        edges_y_mae_m=geo[:, 4:, :17, 0].mean().item(),
        lane_prob_mae=(pred["lane"][:, 1::2] - weak["lane"][:, 1::2]).abs().mean().item(),
        lead_prob_mae=(pred["prob"] - weak["prob"]).abs().mean().item(),
        lead_count=int(valid.sum()),
        lead_x_mae_m=lead_err[valid].mean().item(),
    )


def parse(out, old=False):
    def last(key):
        return out[key][:, -1].float()

    if old:
        geo = last("geometry")[:, :396] * last("geometry").new_tensor([5.0, 1.0] * 132 + [10.0, 1.0] * 66)
        lead = last("lead")[:, :72] * last("lead").new_tensor([80.0, 3.0, 20.0, 2.0] * 18)
        return dict(
            geometry=geo, lead=lead, prob=last("lead_prob").sigmoid(), lane=last("lane_prob").sigmoid()
        )
    return dict(
        geometry=last("geometry"),
        lead=last("lead"),
        prob=last("lead_logits").sigmoid(),
        lane=last("lane_logits").sigmoid(),
        ego=last("ego"),
    )


def policy_arrays(out):
    return dict(pred=out["plan"][:, -1].float(), action=out["action"][:, -1].float())


def stack(items):
    return {k: torch.cat([x[k] for x in items]).cpu() for k in items[0]}


def baseline(name, truth, actions):
    with np.load(ROOT / "evidence" / (name + ".npz")) as data:
        assert data["names"].tolist() == SPLIT["val"] and np.array_equal(data["frame_ids"], 4 * END)
        np.testing.assert_array_equal(data["truth"], truth)
        np.testing.assert_allclose(data["action_truth"], actions, atol=1e-6)
        return {k: torch.from_numpy(data[k]) for k in ("pred", "action")}


def score_policy(values, y, a):
    args = values["pred"].numpy(), values["action"].numpy(), y, a
    with np.errstate(invalid="ignore", divide="ignore"):
        s = scores(*args)
    if np.ptp(args[0][:, 0, 3]) < 1e-5:
        s["speed_corr"] = None
    s["yaw_mae_rad_s"] = float(abs(args[0][:, 0, 14] - y[:, 0, 14]).mean())
    s["clips"] = [
        metrics(args[0][i : i + 48, :, :2], y[i : i + 48, :, :2])["ade5_m"] for i in range(0, len(y), 48)
    ]
    return s


@torch.no_grad()
def run():
    h = sha(CKPT / "joint.pt")
    assert read("model.json")["sha256"] == h
    net = load_joint()
    old, _ = restore(BASE / "best.pt")
    net.eval()
    data = Data("val")
    ix = np.concatenate([j * 250 + END for j in range(len(data.names))])
    truth = data.plan[ix]
    actions = action_target(truth, truth.new_tensor([0.3, 0.5]).expand(len(ix), 2), truth.new_tensor(TIMES))
    y, a = truth.cpu().numpy(), actions.cpu().numpy()
    groups = {key: [] for key in ("joint", "repeat_pair", "masked", "original")}
    rgb = {"original": [], "joint": []}
    for step, batch in enumerate(ix.reshape(-1, 8)):
        x = data.batch(batch)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pairs = pair_frames(x)
            f = net.vision(pairs)
            joint = net.predict_tokens(f, reconstruct=True)
            repeated = net.predict_tokens(f[:, -1:].expand_as(f))
            masked = net.predict_tokens(net.offset.expand_as(f))
            original = old(pairs, reconstruct=True)
        for key, p in [("joint", joint), ("original", original)]:
            groups[key].append({**policy_arrays(p), **parse(p, key == "original")})
            rgb[key].append(F.mse_loss(p["rgb"].float(), rgb_target(x[:, -1])))
        groups["repeat_pair"].append(policy_arrays(repeated))
        groups["masked"].append(policy_arrays(masked))
        if step % 12 == 0:
            print("evaluated windows", step * 8 + 8)
    groups = {key: stack(v) for key, v in groups.items()}
    for key, path in [
        ("road", "springbok-visual/road"),
        ("previous", "springbok-visual/grid-tuned"),
        ("saved_original", "springbok/predictions"),
    ]:
        groups[key] = baseline(path, y, a)
    for v in groups.values():
        assert all(t.isfinite().all() for t in v.values())
    max_diff = float((groups["original"]["pred"] - groups["saved_original"]["pred"]).abs().max())
    assert max_diff < 1e-3
    stats = {key: score_policy(v, y, a) for key, v in groups.items()}
    for key in ("joint", "original", "repeat_pair", "road", "previous"):
        print(key, stats[key]["ade5_m"], stats[key]["speed_mae_mps"], stats[key]["action_mae"])
    for key in ("joint", "original", "repeat_pair", "masked"):
        np.savez(
            OUT / f"{key}.npz",
            **{k: t.numpy() for k, t in groups[key].items()},
            truth=y,
            action_truth=a,
            names=data.names,
            frame_ids=4 * END,
        )
    weak = targets()
    aux = {k: perception(groups[k], weak) for k in ("original", "joint")}
    refs = []
    for name in SPLIT["train"]:
        with np.load(LABELS / f"{name}-aux.npz") as src:
            refs.append(weak_targets({k: torch.from_numpy(src[k][1:]) for k in src}))
    const = {k: torch.cat([r[k] for r in refs]).mean(0, keepdim=True).expand_as(v) for k, v in weak.items()}
    aux["mean"] = perception(const, weak)
    print("perception", aux)
    ego = groups["joint"]["ego"].numpy()
    result = dict(
        sha256=h,
        windows=len(ix),
        val=SPLIT["val"],
        policy=stats,
        perception=aux,
        reference_max_diff=max_diff,
        rgb_mse={k: float(torch.stack(v).mean()) for k, v in rgb.items()},
        ego_speed=float(abs(ego[:, 0] - y[:, 0, 3]).mean()),
        ego_yaw=float(abs(ego[:, 5] - y[:, 0, 14]).mean()),
        comparisons={
            k: contrast(stats[k]["clips"], stats["joint"]["clips"])
            for k in ("original", "previous", "repeat_pair")
        },
    )
    # Execute the actual frame API and perturb only future images.
    x = data.batch(ix[:8])[0]
    direct = predict(net, x)
    err = float(abs(direct["plan"].cpu() - groups["joint"]["pred"][:8]).max())
    assert err == 0.0
    changed = x.clone()
    changed[:, 6:] = 255 - changed[:, 6:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        original = net(x)
        modified = net(changed)
    early = max(float((original[k][:, :5] - modified[k][:, :5]).abs().max()) for k in original)
    late = float((original["plan"][:, 5:] - modified["plan"][:, 5:]).abs().max())
    assert early == 0 and late > 0
    result.update(early=early, late=late, reload_max=err)
    report("evaluation.json", result)


if __name__ == "__main__":
    run()
