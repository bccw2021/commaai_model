"""Fit the fixed-lag readout and robust conditional distance calibration on training clips only."""

import numpy as np
import torch
from fit_visual import fit
from joint_calibration import Calibrated
from probe_joint import tokens
from segment import TIMES
from spatial_visual import projection
from springbok import LABELS, SPLIT
from springbok.loss import action_target
from springbok.teacher import sha
from springbok_joint import CACHE, CKPT, load_joint, read, report
from springbok_visual.model import PARITY
from train_springbok import save
from train_teacher import history


def arrays(names):
    def load(suffix, k):
        return (
            torch.from_numpy(np.stack([np.load(LABELS / (n + suffix))[k][10:] for n in names]))
            .cuda()
            .flatten(0, 1)
        )

    gt = load(".npz", "plan")
    cmd = action_target(gt, gt.new_tensor([0.3, 0.5]).expand(len(gt), 2), gt.new_tensor(TIMES))
    return (
        torch.cat([gt.flatten(1), cmd], 1),
        load("-aux.npz", "lead")[:, [0, 24, 48]],
        load("-aux.npz", "lead_prob") >= 0,
    )


@torch.no_grad()
def fit_heads(net, f, tr):
    basis, _ = projection(f)
    net.basis.copy_(basis)
    ids = torch.cat([i * 249 + torch.arange(9, 249, device="cuda") for i in range(len(tr))])
    assert len(ids) == 7440
    ds, lead = [], []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for idx in history(ids).split(24):
            x, p = net.features(f.flatten(0, 1)[idx])
            ds.append(x[:, -1])
            lead.append(p["lead"][:, -1, [0, 24, 48]])
    gt, distance, valid = arrays(tr)
    net.bias.copy_(gt.mean(0) * (gt.new_tensor(PARITY) > 0))
    selected = fit(net, torch.cat(ds), gt - net.bias)
    lead = torch.cat(lead)
    for i in range(3):
        x = lead[valid[:, i], i]
        target = distance[valid[:, i], i]
        slopes = torch.linspace(0, 1, 21, device=x.device)
        offsets = target[:, None] - slopes * x[:, None]
        biases = offsets.median(0).values
        best = (offsets - biases).abs().mean(0).argmin()
        net.lead_slope[i] = slopes[best]
        net.lead_bias[i] = biases[best]
    return selected, valid


@torch.no_grad()
def run():
    tr = SPLIT["train"]
    info = read("cache.json")
    assert sha(CKPT / "joint.pt") == info["model"]
    assert all(sha(CACHE / f"{n}.npy") == info["clips"][n] for n in tr)
    net = Calibrated(load_joint()).cuda().eval()
    f = tokens(tr)
    selected, valid = fit_heads(net, f, tr)
    file = CKPT / "calibrated.pt"
    save(file, dict(model=net.state_dict(), split=SPLIT, source=info["model"]))
    stats = dict(
        train=tr,
        lag=[0.3, 0.5],
        source=info["model"],
        sha256=sha(file),
        selected=selected,
        lead_slopes=net.lead_slope.tolist(),
        lead_offsets=net.lead_bias.tolist(),
        valid=valid.sum(0).tolist(),
    )
    report("calibration.json", stats)
    print(stats["lead_slopes"], stats["lead_offsets"], selected[0], selected[1])


if __name__ == "__main__":
    run()
