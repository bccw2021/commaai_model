"""Locked replay, after CV. All variants see the same 11 frames at 5 Hz."""

import time

import numpy as np
import torch
from check_visual import contrast
from infer_v3 import predict
from springbok import IMAGES, LABELS, SPLIT
from springbok.loss import action_target
from springbok.model import pair_frames
from springbok.teacher import past
from springbok_match import OUT as PRIOR
from springbok_match import cost
from springbok_match import read as old
from springbok_v3 import CKPT, OUT, read, sha, write
from springbok_v3.motion import MODES, features, inputs
from springbok_v3.observations import Pose, multigap
from springbok_v3.policy import drive, head, load
from train_springbok import END
from train_teacher import scores


def metrics(plan, action, truth, cmd):
    row = scores(plan, action, truth, cmd)
    err = plan[:, 0, 3] - truth[:, 0, 3]
    row.update(
        speed_bias=float(err.mean()),
        speed_p90=float(np.quantile(abs(err), 0.9)),
        speed_over_2=int((abs(err) > 2).sum()),
        accel_mae=float(abs(plan[:, 0, 6] - truth[:, 0, 6]).mean()),
        yaw_mae=float(abs(plan[:, 0, 14] - truth[:, 0, 14]).mean()),
    )
    return row


def summarize(plan, action, truth, cmd):
    stats = metrics(plan, action, truth, cmd)
    clips = [metrics(*[a[s : s + 48] for a in (plan, action, truth, cmd)]) for s in range(0, len(plan), 48)]
    stats["clips"] = clips
    return stats


def select(out):
    return {k: v[:, -1] for k, v in out.items()}


@torch.inference_mode()
def main():
    tic = time.monotonic()
    meta = read("model.json")
    mode = meta["mode"]
    assert mode == read("training.json")["selected"] and meta["sha"] == sha(CKPT / "Springbok-V3.pt")
    model = load()
    heads = {m: head(m).cuda() for m in MODES}
    pose = Pose().cuda().eval()
    names = SPLIT["val"]
    groups = {m: [] for m in (*MODES, "raw", "speed_swap", "hidden", "v3")}
    assert END.tolist() == list(range(10, 246, 5))
    for name in names:
        images = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        for ends in END.reshape(-1, 8):
            x = images[torch.as_tensor(ends, device="cuda")[:, None] + torch.arange(-10, 1, device="cuda")]
            groups["v3"].append(predict(model, x))
            adj = cost.sequence(x)
            p = pose(x)
            raw = features(adj, multigap(x, adj), p)
            estimates = {m: h(inputs(raw, m)) for m, h in heads.items()}
            v = p[..., 0].clamp(0, 46)
            # Direct pose and a finite difference over the last 0.8 s. No labels.
            estimates["raw"] = {
                "speed": v,
                "yaw": p[..., 5],
                "accel": ((v - past(v, 4)) / 0.8).clamp(-4, 4),
                "logb": p[..., 6].clamp(-3, 2),
            }
            estimates["speed_swap"] = dict(estimates[mode], speed=v)
            estimates["hidden"] = estimates[mode]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                vision = model.base.vision(pair_frames(x))
                for key, obs in estimates.items():
                    groups[key].append(select(drive(model.base, vision, obs, hide=key == "hidden")))
        print(name[:8], round(time.monotonic() - tic, 1), "s")
    # Only now load localization references.
    y = np.concatenate([np.load(LABELS / f"{n}.npz")["plan"][END] for n in names])
    lag = model.base.times.new_tensor([0.3, 0.5]).expand(len(y), 2)
    cmd = action_target(torch.from_numpy(y).cuda(), lag, model.base.times).cpu().numpy()
    assert sha(PRIOR / "history.npz") == old("checks.json")["files"]["history"]
    with np.load(PRIOR / "history.npz") as ref:
        assert ref["names"].tolist() == names and np.array_equal(ref["frame_ids"], END * 4)
        np.testing.assert_array_equal(ref["truth"], y)
        np.testing.assert_allclose(ref["action_truth"], cmd, atol=1e-6)
        saved = {"old_plan": ref["pred"], "old_action": ref["action"]}
    rows = {"old": summarize(saved["old_plan"], saved["old_action"], y, cmd)}
    for key, chunks in groups.items():
        data = {k: torch.cat([item[k] for item in chunks]).cpu().numpy() for k in chunks[0]}
        assert all(np.isfinite(a).all() for a in data.values())
        saved.update({f"{key}_{k}": v for k, v in data.items()})
        row = summarize(data["plan"], data["action"], y, cmd)
        err = abs(data["plan"][:, 0, 3] - y[:, 0, 3])
        b = data["speed_scale"]
        row.update(mean_scale=float(b.mean()), coverage90=float((err < np.log(10) * b).mean()))
        rows[key] = row
    for m, row in rows.items():
        print(m, {k: round(row[k], 5) for k in ("speed_mae_mps", "ade5_m", "fde5_m", "accel_mae", "yaw_mae")})
    deltas = {}
    for k in ("plan", "action", "speed_scale"):
        deltas[k] = float(abs(saved[f"v3_{k}"] - saved[f"{mode}_{k}"]).max())
        assert deltas[k] < 1e-4
    diffs = {}
    for key in rows:
        if key == "v3":
            continue
        diffs[key] = {}
        for metric in ("speed_mae_mps", "ade5_m", "fde5_m"):
            diffs[key][metric] = contrast(*[[v[metric] for v in rows[k]["clips"]] for k in (key, "v3")])
    path = OUT / "predictions.npz"
    np.savez(path, **saved, names=names, truth=y, action_truth=cmd, frame_ids=4 * END)
    write(
        "evaluation.json",
        {
            "validation": names,
            "model": meta["sha"],
            "mode": mode,
            "predictions": sha(path),
            "windows": len(y),
            "scores": rows,
            "gains": diffs,
            "reload": deltas,
            "seconds": time.monotonic() - tic,
        },
    )


if __name__ == "__main__":
    main()
