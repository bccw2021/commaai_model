"""Probe autograd connectivity on real 20 Hz train frames, without writing any weights."""

import json

import numpy as np
import torch
from build_scarab_v2 import OUT
from cache_scarab_v2 import CACHE, SPLIT
from verify_scarab_v2 import load_verified


def main():
    net = load_verified().float().cuda().train()
    name = json.loads(SPLIT.read_text())["train"][0]
    frames = torch.from_numpy(np.load(CACHE / f"{name}.npy", mmap_mode="c")[:134]).cuda()
    x = net.inputs()
    with torch.no_grad():
        for frame in frames[:129]:
            x["new_img"] = frame
            net.advance(x, net(**x))
    # Capture one full dependency at lag four. Feed a desire pulse to exercise both encoders.
    x["desire"][1] = 1.0
    for i in range(129, 134):
        x["new_img"] = frames[i]
        y = net(**x)
        if i == 129:
            past = y["next_state_feat_q"]
            past.retain_grad()
        net.advance(x, y, detach=False)
    raw = y["outputs"]
    # A probe of every output head, not an imitation objective.
    probe = sum(torch.log1p(raw[:, sl].square()).mean() for sl in net.slices.values())
    probe.backward()
    grads = {k: p.grad for k, p in net.named_parameters()}
    assert all(g is not None for g in grads.values())
    norms = torch._foreach_norm(list(grads.values()))
    magnitudes = torch.stack(norms).cpu().numpy()
    assert np.isfinite(magnitudes).all()
    report = dict(
        segment=name,
        first_frame=129,
        last_frame=133,
        probe="sum over slices of mean(log1p(output^2))",
        connected=len(grads),
        nonzero=int(np.count_nonzero(magnitudes)),
        finite=True,
        past_feature_grad_l2=past.grad[-1].norm().item(),
        branches={k: sum(p.numel() for p in mod.parameters()) for k, mod in net.named_children()},
        grad_l2={k: float(v) for k, v in zip(grads, magnitudes, strict=True)},
    )
    assert report["past_feature_grad_l2"] > 0 and report["connected"] == 317
    (OUT / "gradients.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "grad_l2"})


if __name__ == "__main__":
    main()
