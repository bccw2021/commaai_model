"""Fit and select residual readouts using only the 31 training clips, then evaluate the locked model."""

import numpy as np
import torch
from probe_visual import features
from springbok import SPLIT
from springbok.loss import action_target
from springbok.teacher import DEPTH, code_hashes, load_teacher
from springbok_visual import CKPT, OUT, PARENT, read, sha, write
from springbok_visual.model import PARITY, VisualTeacher, descriptors
from train_springbok import END, save
from train_teacher import data, history, scores
from train_visual_encoder import EPOCHS

ALPHAS = (0.0003, 0.003, 0.03, 0.3)
GAINS = (0.0, 0.25, 0.5, 0.75, 1.0)


def windows(names, train):
    frames = np.arange(10, 250) if train else END
    return torch.as_tensor(np.concatenate([i * 250 + frames for i in range(len(names))]), device="cuda")


def cached(names, tag):
    f = features(names, tag)
    return torch.cat([torch.zeros_like(f[:, :1]), f], 1).flatten(0, 1)


def motion(net, names, train):
    combined, y = data(names)
    m = combined[:, 32:].flatten(-2)[:, :DEPTH].contiguous()
    ids = windows(names, train)
    p, a = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in ids.split(24):
            out = net.motion_policy(m[history(i)])
            p.append(out["plan"][:, -1])
            a.append(out["action"][:, -1])
    gt = y[ids]
    target = action_target(gt, gt.new_tensor([0.3, 0.5]).expand(len(gt), 2), net.teacher.times)
    return torch.cat(p), torch.cat(a), gt, target


def inputs(names, tag, train):
    ids = windows(names, train)
    z = cached(names, tag)
    return torch.cat([descriptors(z[history(i)])[:, -1] for i in ids.split(128)])


def solve(x, y, even):
    mean = x.mean(0) if even else torch.zeros_like(x[0])
    scale = (x - mean).square().mean(0).sqrt().clamp_min(0.0001)
    x = ((x - mean) / scale).clamp(-6, 6)
    m = x.T @ x
    b = x.T @ y
    damping = m.diagonal().sum() * x.new_tensor(ALPHAS)
    eye = torch.eye(len(m), device=x.device)
    system = m[None] + eye[None] * damping[:, None, None]
    w = torch.cholesky_solve(b.expand(len(ALPHAS), -1, -1), torch.linalg.cholesky(system))
    return mean, scale, w


def fit(net, x, residual):
    # Five folds by clip, never by overlapping window. These tune the readout only.
    # The visual encoder was already trained on all 31 clips.
    group = torch.arange(len(x), device="cuda") // 240 % 5
    parity = x.new_tensor(PARITY)
    channels = torch.cat(
        [torch.arange(15, device=x.device).repeat(33), torch.tensor([15, 16], device=x.device)]
    )
    chosen = {}
    for branch in (0, 1):
        even = branch == 0
        mask = parity == (1 if even else -1)
        xx, yy = x[:, branch], residual[:, mask]
        oof = yy.new_empty(len(ALPHAS), *yy.shape)
        for fold in range(5):
            tr = group != fold
            m, s, w = solve(xx[tr], yy[tr], even)
            oof[:, ~tr] = ((xx[~tr] - m) / s).clamp(-6, 6) @ w
        m, s, w = solve(xx, yy, even)
        net.mean[branch].copy_(m)
        net.scale[branch].copy_(s)
        full = w.new_zeros(w.shape[1:])
        for channel in channels[mask].unique().tolist():
            cols = channels[mask] == channel
            # Tune in physical units up to 5 s, do not let 10 s errors dominate.
            focus = cols.clone()
            if channel < 15:
                focus &= (torch.arange(len(PARITY), device=x.device)[mask] // 15) <= 23
            truth = yy[:, focus]
            options = torch.stack([(oof[:, :, focus] * k - truth).abs().mean((1, 2)) for k in GAINS])
            gain, alpha = divmod(int(options.argmin()), len(ALPHAS))
            full[:, cols] = w[alpha][:, cols] * GAINS[gain]
            chosen[channel] = dict(
                gain=GAINS[gain],
                alpha=ALPHAS[alpha],
                mae=float(options[gain, alpha]),
                zero=float(truth.abs().mean()),
            )
        net.weight[branch, :, mask] = full
    return chosen


def measure(p, a, gt, y, key):
    arrays = [v.cpu().numpy() for v in (p, a, gt, y)]
    assert all(np.isfinite(v).all() for v in arrays)
    result = scores(*arrays)
    np.savez(
        OUT / f"{key}.npz",
        pred=arrays[0],
        action=arrays[1],
        truth=arrays[2],
        action_truth=arrays[3],
        names=SPLIT["val"],
        frame_ids=END * 4,
    )
    return result


@torch.no_grad()
def main():
    encoded = read("encoded.json")
    assert encoded["source"] == sha(PARENT) and encoded["split"] == SPLIT
    encoder = CKPT / f"encoder-{EPOCHS}.pt"
    assert encoded["sha256"] == sha(encoder)
    parent, _ = load_teacher(PARENT)
    net = VisualTeacher(parent).cuda().eval()
    stats = dict(
        parent=encoded["source"],
        encoder=encoded["sha256"],
        train=SPLIT["train"],
        val=SPLIT["val"],
        folds=5,
        alphas=ALPHAS,
        gains=GAINS,
        heads={},
        scores={},
    )
    p, a, gt, y = motion(net, SPLIT["train"], True)
    err = torch.cat([(gt - p).flatten(1), y - a], -1)
    for tag in ("base", "tuned"):
        x = inputs(SPLIT["train"], tag, True)
        selected = fit(net, x, err)
        stats["heads"][tag] = selected
        print(tag, "selected", selected)
        save(
            CKPT / f"{tag}-readout.pt",
            dict(selected=selected, mean=net.mean, scale=net.scale, weight=net.weight),
        )
    state = torch.load(encoder, weights_only=True, map_location="cpu", mmap=True)
    net.teacher.base.vision.load_state_dict(state["vision"])
    save(
        CKPT / "teacher.pt",
        dict(
            model=net.state_dict(),
            features=code_hashes(),
            split=SPLIT,
            source=stats["parent"],
            encoder=stats["encoder"],
        ),
    )
    stats["sha256"] = sha(CKPT / "teacher.pt")
    p, a, gt, y = motion(net, SPLIT["val"], False)
    stats["scores"]["masked"] = measure(p, a, gt, y, "masked")
    for tag in ("base", "tuned"):
        head = torch.load(CKPT / f"{tag}-readout.pt", weights_only=True, map_location="cuda:0")
        for key in ("mean", "scale", "weight"):
            getattr(net, key).copy_(head[key])
        delta = net.correct(inputs(SPLIT["val"], tag, False))
        stats["scores"][tag] = measure(p + delta[:, :495].view(-1, 33, 15), a + delta[:, 495:], gt, y, tag)
    write("evaluation.json", stats)
    print(stats["scores"])


if __name__ == "__main__":
    main()
