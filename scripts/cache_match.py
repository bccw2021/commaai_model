"""Prepare matching inputs on the training split alone. Never consume camera or pose data from validation."""

from pathlib import Path

import numpy as np
import torch
from springbok import IMAGES, LABELS, SPLIT
from springbok_joint import CKPT as PRIOR
from springbok_joint import read as previous
from springbok_match import CACHE, cost, sha, write


@torch.no_grad()
def main():
    names = SPLIT["train"]
    assert not set(names) & set(SPLIT["val"])
    h = sha(PRIOR / "joint.pt")
    assert h == previous("checks.json")["joint"]
    info = dict(train=names, sha=sha(Path(cost.__file__)), joint=h, clips={}, metrics={})
    errors = []
    for name in names:
        x = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        obs = cost.sequence(x[None])[0]
        assert obs.shape == (249, cost.WIDTH) and obs.isfinite().all()
        tracks, volume = cost.unpack(obs)
        w, pitch = cost.rotation(tracks)
        y = torch.from_numpy(np.load(LABELS / f"{name}.npz")["plan"][1:]).cuda()
        v = volume.mean(-2).argmax(-1) * 0.625
        err = torch.stack([(v - y[:, 0, 3]).abs(), (w * 5 - y[:, 0, 14]).abs(), pitch.abs()], -1)
        errors.append(err)
        print(name[:8], err.mean(0).tolist())
        dest = CACHE / f"{name}.cost.npy"
        np.save(dest, obs.cpu().numpy())
        info["clips"][name] = sha(dest)
    val = torch.cat(errors).mean(0).tolist()
    info["metrics"] = dict(speed_bin_mae=val[0], yaw_mae=val[1], abs_pitch=val[2])
    print(info["metrics"])
    write("cache.json", info)


if __name__ == "__main__":
    main()
