"""Build causal motion features from local images, with no localization input."""

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from springbok import IMAGES, ROOT, SPLIT, motion

CACHE = ROOT / ".cache/springbok-teacher"
OUT = ROOT / "evidence/springbok-teacher"


def encode(name):
    cv2.setNumThreads(1)
    packed = np.load(IMAGES / f"{name}.npy", mmap_mode="c")
    y = motion.luma(packed)
    for j in range(4):
        assert np.array_equal(y[:, :, j % 2 :: 2, j // 2 :: 2], packed[:, :, j])
    f = motion.sequence(y)
    assert f.shape == (249, 108) and np.isfinite(f).all()
    np.save(CACHE / f"{name}.npy", np.pad(f, ((1, 0), (0, 0))))
    return name


if __name__ == "__main__":
    for path in (OUT, CACHE):
        path.mkdir(parents=True, exist_ok=True)
    names = SPLIT["train"] + SPLIT["val"]
    meta = dict(split=SPLIT, sha=hashlib.sha256(Path(motion.__file__).read_bytes()).hexdigest())
    with ProcessPoolExecutor(12) as pool:
        for i, n in enumerate(pool.map(encode, names), 1):
            print(i, n)
    (CACHE / "features.json").write_text(json.dumps(meta, indent=2))
