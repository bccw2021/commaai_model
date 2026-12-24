"""Reload full checkpoint, check causal structure, replay validation and export reconstructions."""

import hashlib
import json

import numpy as np
import torch
from springbok import CKPT, OUT
from springbok.model import pair_frames, rgb_target
from train_springbok import END, Data, evaluate, metrics, restore


@torch.no_grad()
def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    path = CKPT / "best.pt"
    net, epoch = restore(path)
    val = Data("val")
    summary, result = evaluate(net, val)
    old = np.load(OUT / "predictions.npz")
    delta = {}
    for key in ("pred", "truth", "action", "action_truth"):
        delta[key] = float(np.abs(old[key] - result[key]).max())
        np.testing.assert_allclose(old[key], result[key], rtol=0, atol=1e-5)
    history = json.loads((OUT / "history.json").read_text())
    assert epoch == min(history[1:], key=lambda r: r["ade5_m"])["epoch"]
    # Test time causality under a large change to five *future* camera observations.
    frames, _, _, _ = val.batch(np.arange(8) * 250 + 60)
    pair = pair_frames(frames)
    net2 = pair.clone()
    net2[:, 5:] = 255 - net2[:, 5:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        before = net(pair, reconstruct=True)
        after = net(net2)
        features = net.vision(pair)
    assert features.shape == (8, 10, 32, 512)
    early = max(
        float(abs(before[k][:, :5] - after[k][:, :5]).max())
        for k in ("plan", "action", "point", "lead", "geometry")
    )
    late = float(abs(before["plan"][:, 5:] - after["plan"][:, 5:]).max())
    assert early == 0 and late > 0
    rec = before["rgb"]
    target = rgb_target(frames[:, -1])
    np.savez(
        OUT / "unvision.npz",
        pred=rec.cpu().numpy(),
        target=target.cpu().numpy(),
        names=val.names,
        frame_id=240,
    )
    scores = {}
    for i, n in enumerate(val.names):
        sl = slice(i * len(END), (i + 1) * len(END))
        scores[n] = metrics(result["pred"][sl, :, :2], result["truth"][sl, :, :2])
    with path.open("rb") as fh:
        sha = hashlib.file_digest(fh, "sha256").hexdigest()
    report = dict(
        epoch=epoch,
        sha256=sha,
        scores=summary,
        reload_max_abs=delta,
        segments=scores,
        early_max_abs=early,
        late_max_abs=late,
        features=list(features.shape),
        sample_rgb_mse=float(torch.mean((rec - target) ** 2)),
    )
    print({k: v for k, v in report.items() if k != "segments"})
    (OUT / "reload.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
