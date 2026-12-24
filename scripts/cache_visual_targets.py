"""Compute spatial FastViT features ONLY on training images. No plan or policy outputs."""

import numpy as np
import torch
from comma_repro.student import Student
from springbok import IMAGES
from springbok.model import pair_frames
from springbok_visual import CACHE, SPLIT, V2, flip, sha, write


@torch.inference_mode()
def main():
    student = Student().eval().requires_grad_(False).cuda()
    assert student.base.spec["graph_sha256"]
    meta = dict(source=sha(V2), names=SPLIT["train"], node="conv2d_60", shape=[2, 249, 32, 512], hashes={})
    for i, n in enumerate(SPLIT["train"]):
        assert n not in SPLIT["val"]
        pixels = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        pairs = pair_frames(pixels[None])[0]
        assert torch.equal(flip(flip(pairs[:1])), pairs[:1])
        views = []
        for view in [pairs, flip(pairs)]:
            tiles = []
            for batch in view.split(48):
                pooled, grid = student.encode(batch[:, None])
                torch.testing.assert_close(pooled, grid.mean(2), atol=1e-4, rtol=0.001)
                tiles.append(grid[:, 0].half())
            views.append(torch.cat(tiles))
        x = torch.stack(views)
        assert torch.isfinite(x).all() and list(x.shape) == meta["shape"]
        path = CACHE / f"{n}.target.npy"
        np.save(path, x.cpu().numpy())
        meta["hashes"][n] = sha(path)
        print(i + 1, n, x.float().std().item())
    write("targets.json", meta)


if __name__ == "__main__":
    main()
