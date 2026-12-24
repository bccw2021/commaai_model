"""Encode the fixed 39 local clips using the released paired-camera autoencoder."""

import numpy as np
import torch
from comma_repro import CACHE, IMAGES, LABELS, ROOT, SPLIT, digest, report
from scipy.spatial.transform import Rotation
from segment import Segment
from springbok.model import rgb_target


@torch.inference_mode()
def main():
    path = ROOT / "models/encoder.pt2"
    sha = digest(path)
    assert sha == "fb0cfa3c713a8ee236e2864684cfbd1054bef0cf9bba513c04bb3fd2327bbe36"
    encoder = torch.export.load(path).module().to("cuda", torch.bfloat16)
    sums = []
    for i, name in enumerate(SPLIT["train"] + SPLIT["val"]):
        seg = Segment(name)
        s = seg.states[:1000:4]
        world = Rotation.from_quat(s[:, 3:7], scalar_first=True).as_matrix() @ seg.calib
        pos = np.einsum("ni,nij->nj", np.diff(s[:, :3], axis=0), world[:-1])
        euler = Rotation.from_matrix(world[:-1].transpose(0, 2, 1) @ world[1:]).as_euler("xyz")
        motion = np.vstack((np.zeros((1, 6)), np.column_stack((pos, euler)))).astype(np.float32)
        x = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        z = torch.cat([encoder(rgb_target(batch).bfloat16()).float().cpu() for batch in x.split(32)])
        y = np.load(LABELS / f"{name}.npz")["plan"]
        assert y.shape == (250, 33, 15) and z.shape == (250, 32, 16, 32)
        assert torch.isfinite(z).all() and np.isfinite(motion).all()
        np.savez(CACHE / f"{name}.npz", latents=z.numpy(), motion=motion, plan=y)
        sums.append(float(z.std()))
        if i % 5 == 0:
            print(i, name, sums[-1])
    report("encoded.json", dict(split=SPLIT, encoder=sha, frames=250 * len(sums), latent_std=sums))


if __name__ == "__main__":
    main()
