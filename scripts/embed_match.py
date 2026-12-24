"""Cache the frozen image encoder on training clips for causal forecast and motion calibration."""

import numpy as np
import torch
from cache_visual import encode
from springbok import IMAGES, SPLIT
from springbok.model import pair_frames
from springbok_match import CACHE, CKPT, read, sha, write
from springbok_match.model import load_match


@torch.no_grad()
def main():
    h = sha(CKPT / "match.pt")
    assert read("model.json")["sha"] == h
    model = load_match()
    files = {}
    for i, name in enumerate(SPLIT["train"]):
        frames = torch.from_numpy(np.load(IMAGES / f"{name}.npy", mmap_mode="c")).cuda()
        f = encode(model.vision, pair_frames(frames[None])[0])
        path = CACHE / f"{name}.tokens.npy"
        np.save(path, f.cpu().numpy())
        files[name] = sha(path)
        print(i + 1, name[:8])
    write("embed.json", dict(model=h, files=files))


if __name__ == "__main__":
    main()
