import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from cache_teacher_motion import CACHE, IMAGES, SPLIT, motion
from springbok import sweep


def run(n):
    cv2.setNumThreads(1)
    f = np.load(CACHE / f"{n}.npy")
    y = motion.luma(np.load(IMAGES / f"{n}.npy", mmap_mode="c"))
    m = sweep.sequence(y, f[1:])
    assert m.shape == (249, 8, 73) and np.isfinite(m).all()
    np.save(CACHE / f"{n}.sweep.npy", np.pad(m, ((1, 0), (0, 0), (0, 0))))
    return n


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        for i, n in enumerate(pool.map(run, SPLIT["train"] + SPLIT["val"])):
            print(i, n)
    meta = dict(split=SPLIT, sha=hashlib.sha256(Path(sweep.__file__).read_bytes()).hexdigest())
    (CACHE / "sweep.json").write_text(json.dumps(meta, indent=2))
