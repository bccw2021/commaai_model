"""Extract frozen 32-token features for an independent temporal fine-tuning control."""

import hashlib
import json

import numpy as np
import torch
from springbok import CKPT, IMAGES, LABELS, SPLIT
from springbok.model import pair_frames
from train_springbok import restore


@torch.no_grad()
def main():
    path = CKPT / "best.pt"
    net, _ = restore(path)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    for j, n in enumerate(SPLIT["train"] + SPLIT["val"]):
        frames = torch.from_numpy(np.load(IMAGES / f"{n}.npy", mmap_mode="c")).cuda()
        out = [torch.zeros(1, 32, 512)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, 249, 80):
                out.append(net.vision(pair_frames(frames[None, i : i + 81]))[0].float().cpu())
        z = torch.cat(out)
        assert z.shape == (250, 32, 512) and torch.isfinite(z).all()
        np.save(LABELS / f"{n}.tokens.npy", z.numpy())
        if (j + 1) % 5 == 0:
            print(j + 1)
    (LABELS / "token_source.json").write_text(json.dumps(dict(base_sha256=sha, split=SPLIT)))


if __name__ == "__main__":
    main()
