"""Raw-pixel validation after calibration plus a separate motion-control smoke test."""

import numpy as np
import torch
from check_visual import contrast
from evaluate_joint import (
    parse,
    perception,
    policy_arrays,
    score_policy,
    stack,
    targets,
)
from joint_calibration import load_calibrated
from springbok.model import pair_frames
from springbok.teacher import sha
from springbok_joint import CKPT, OUT, read, report
from springbok_visual.spatial import load_spatial
from train_springbok import END, Data


@torch.no_grad()
def main():
    cal = read("calibration.json")
    assert sha(CKPT / "calibrated.pt") == cal["sha256"]
    net = load_calibrated()
    ds = Data("val")
    idx = np.concatenate([i * 250 + END for i in range(len(ds.names))])
    results = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for step, batch in enumerate(idx.reshape(-1, 8)):
            x = ds.batch(batch)[0]
            p = net(x)
            results.append({**policy_arrays(p), **parse(p)})
            if step % 12 == 0:
                print("windows", step * 8 + 8)
        fake = x.clone()
        fake[:, 6:] = 255 - fake[:, 6:]
        alternate = net(fake)
        early = max(float((p[k][:, :5] - alternate[k][:, :5]).abs().max()) for k in p)
        late = float((p["plan"][:, 5:] - alternate["plan"][:, 5:]).abs().max())
    assert early == 0 and late > 0
    values = stack(results)
    assert all(v.isfinite().all() for v in values.values())
    base = np.load(OUT / "joint.npz")
    y, a = base["truth"], base["action_truth"]
    action_std = values["action"].std(dim=0)
    assert (action_std > 1e-5).all()
    unfitted = ~net.weight.ne(0).any(dim=(0, 1))[-2:].cpu().numpy()
    np.testing.assert_allclose(values["action"].numpy()[:, unfitted], base["action"][:, unfitted], atol=1e-5)
    np.testing.assert_array_equal(y, ds.plan[idx].cpu().numpy())
    np.savez(
        OUT / "calibrated.npz",
        **{k: v.numpy() for k, v in values.items()},
        truth=y,
        action_truth=a,
        names=ds.names,
        frame_ids=END * 4,
    )
    score = score_policy(values, y, a)
    aux = perception(values, targets())
    print("policy", score, "aux", aux)
    old = read("evaluation.json")["policy"]
    report(
        "calibrated.json",
        dict(
            model=cal["sha256"],
            action_std=action_std.tolist(),
            native_action=unfitted.tolist(),
            policy=score,
            perception=aux,
            early=early,
            late=late,
            comparisons={
                k: contrast(old[k]["clips"], score["clips"]) for k in ("original", "joint", "previous")
            },
        ),
    )
    path = CKPT / "motion-control.pt"
    assert sha(path) == read("probes.json")["hybrid_sha"]
    hybrid = load_spatial(path)
    cam = ds.batch(idx[:8])[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = hybrid(pair_frames(cam))
    ref = np.load(OUT / "motion-control.npz")
    diffs = {
        k: float(np.abs(out[k][:, -1].cpu().numpy() - ref[v][:8]).max())
        for k, v in (("plan", "pred"), ("action", "action"))
    }
    print("control check", diffs)
    assert diffs["plan"] < 0.1 and diffs["action"] < 0.01
    report("control-reload.json", dict(sha256=sha(path), windows=8, diff=diffs))


if __name__ == "__main__":
    main()
