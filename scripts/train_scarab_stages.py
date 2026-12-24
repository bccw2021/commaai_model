"""Small-data GT and GT+KD stages on a copy of the converted deployment student."""

import argparse

import numpy as np
import torch
from comma_repro import CKPT, LABELS, OUT, SEED, SPLIT, digest, report, save
from comma_repro.student import OnPolicy, Student, losses
from segment import TIMES
from springbok import CKPT as TEACHER
from springbok.loss import action_target
from springbok.model import pair_frames
from torch.nn import functional as F
from train_springbok import END, Data, metrics, restore


def actor_state(f, action, lag):
    return dict(features=f, lag=lag, base=action)


@torch.no_grad()
def evaluate_small(net, ds, actor=None):
    net.eval()
    preds, actions, y, targets = [], [], [], []
    times = torch.tensor(TIMES, device="cuda", dtype=torch.float32)
    for ids in np.concatenate([i * 250 + END for i in range(len(ds.names))]).reshape(-1, 8):
        frames, gt, _, _ = ds.batch(ids)
        lag = times.new_tensor([0.3, 0.5]).expand(len(ids), 2)
        f = net.vision(pair_frames(frames)[:, -9:])
        out = net.policy(f, lag)
        a = out["action"][:, 0]
        if actor is not None:
            a = actor(actor_state(f, a, lag))
        preds.append(out["plan"])
        actions.append(a)
        y.append(gt[:, -1])
        targets.append(action_target(gt[:, -1], lag, times))
    p, a, gt, b = [torch.cat(z).cpu().numpy() for z in (preds, actions, y, targets)]
    assert np.isfinite(p).all() and np.isfinite(a).all()
    return dict(
        **metrics(p[..., :2], gt[..., :2]),
        action_mae=np.abs(a - b).mean(0).tolist(),
        speed_mae=float(abs(p[:, 0, 3] - gt[:, 0, 3]).mean()),
    ), dict(plan=p, action=a, truth=gt, action_target=b, names=ds.names, ids=4 * END)


@torch.no_grad()
def parity(net, frames):
    # 9 feature tokens require 10 images. Supply exactly the same f-4 history via the public forward.
    lag = torch.tensor([[0.3, 0.5]], device="cuda")
    x = net.base.inputs()
    for i, img in enumerate(frames[0]):
        if i:
            x["state_img_q"][:, 1].copy_(frames[0, i - 1])
        x["new_img"] = img
        y = net.base(**x)
        x["state_feat_q"] = torch.roll(x["state_feat_q"], -4, 0)
        x["state_feat_q"][-4] = y["next_state_feat_q"][-1]
    f = net.vision(pair_frames(frames[:1])[:, -9:])
    out = net.policy(f, lag)
    cmd = OnPolicy(net).cuda()(actor_state(f, out["action"][:, 0], lag))
    ref = y["outputs"]
    a = net.base.plan(ref)
    b = ref[:, 2062:2064]
    torch.testing.assert_close(out["plan"], a, rtol=0.002, atol=0.001)
    torch.testing.assert_close(cmd, b, rtol=0.002, atol=0.001)
    return dict(
        plan_max_abs=float((out["plan"] - a).abs().max()), action_max_abs=float((cmd - b).abs().max())
    )


def main(control=False):
    torch.manual_seed(SEED)
    net = Student().cuda()
    net.base.on_policy.requires_grad_(False)
    train, val = Data("train"), Data("val")
    teacher, _ = restore(TEACHER / "best.pt")
    teacher.requires_grad_(False)
    features = (
        torch.from_numpy(np.stack([np.load(LABELS / f"{n}.tokens.npy") for n in train.names]))
        .cuda()
        .flatten(0, 1)
    )
    import json

    sha = digest(TEACHER / "best.pt")
    assert json.loads((LABELS / "token_source.json").read_text()) == dict(base_sha256=sha, split=SPLIT)
    par = parity(net, train.batch(np.array([60]))[0])
    print("window check", par)
    summary = dict(
        teacher_sha=sha,
        params=sum(p.numel() for p in net.base.parameters() if p.requires_grad),
        decoder_params=sum(p.numel() for p in net.decoder.parameters()),
        parity=par,
        val={},
        train={},
        lr=2e-7,
        batch=8,
    )
    summary["val"]["initial_no_residual"], _ = evaluate_small(net, val)
    print("initial", summary["val"])
    # A small learning rate limits damage when the local teacher is weaker than the public student.
    trainable = [p for p in net.base.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [dict(params=trainable, lr=2e-7), dict(params=net.decoder.parameters(), lr=2e-4)],
        weight_decay=0.0,
        fused=True,
    )
    times = torch.as_tensor(TIMES, device="cuda", dtype=torch.float32)
    for stage in ("supervised", "mid"):
        if stage == "supervised" and control:
            continue
        if stage == "mid":
            shared = CKPT / "scarab-supervised.pt"
            state = torch.load(shared, weights_only=True, map_location="cpu", mmap=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            torch.cuda.set_rng_state(state["rng"])
            summary["branch_sha"] = digest(shared)
            del state
        net.train()
        rng = np.random.default_rng(SEED + int(stage == "mid"))
        ends = np.concatenate(
            [j * 250 + np.arange(10, 250, 10) + rng.integers(0, 10) for j in range(len(train.names))]
        )
        rng.shuffle(ends)
        rows = []
        for step, ids in enumerate(ends.reshape(-1, 8), 1):
            frames, gt, calib, w = train.batch(ids)
            lag = torch.rand(len(ids), 2, device="cuda") * times.new_tensor([0.35, 0.5]) + times.new_tensor(
                [0.15, 0.25]
            )
            opt.zero_grad(set_to_none=True)
            out = net(frames, lag)
            direct = losses(
                net, out, frames, gt[:, -1], calib[:, -1], {k: v[:, -1] for k, v in w.items()}, lag, times
            )
            kd = direct.new_zeros(())
            if stage == "mid" and not control:
                with torch.no_grad():
                    ix = torch.as_tensor(ids, device="cuda")[:, None] + train.delta[1:]
                    ref = teacher.policy(features[ix], lag[:, None].expand(-1, 10, 2))
                kd = F.smooth_l1_loss(
                    (out["plan"] - ref["plan"][:, -1]) / net.std, torch.zeros_like(out["plan"])
                )
                kd = kd + F.smooth_l1_loss(out["action"][:, 0], ref["action"][:, -1])
            total = direct + kd
            total.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            rows.append(
                dict(
                    step=step,
                    gt=direct.item(),
                    kd=kd.item(),
                    norm=grad.item(),
                    ids=ids.tolist(),
                    lag=lag.tolist(),
                )
            )
            if step in (1, 31, 62, 93):
                print(stage, rows[-1])
        scores, pred = evaluate_small(net, val)
        print(stage, scores)
        summary["train"][stage] = rows
        summary["val"][stage] = scores
        if control:
            stage = "control"
        np.savez(OUT / f"scarab-{stage}.npz", **pred)
        save(
            f"scarab-{stage}.pt",
            dict(
                model=net.state_dict(),
                stage=stage,
                split=SPLIT,
                teacher=sha,
                scores=scores,
                optimizer=opt.state_dict(),
                rng=torch.cuda.get_rng_state(),
            ),
        )
        report("scarab-control.json" if control else "scarab-stages.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    control = parser.parse_args().control
    main(control)
    if not control:
        main(True)
