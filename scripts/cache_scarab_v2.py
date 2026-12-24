"""Rebuild full-rate paired inputs locally. A 5 Hz training cache cannot replay the ONNX queues."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from segment import REVISION, ROOT, Segment

CACHE = ROOT / ".cache/scarab-v2"
SPLIT = ROOT / "evidence/scarab-v1/split.json"
N = 981


def cache(name):
    cv2.setNumThreads(1)
    path = CACHE / f"{name}.npy"
    if path.is_file():
        x = np.load(path, mmap_mode="r")
        if x.shape == (N, 2, 6, 128, 256) and x.dtype == np.uint8:
            return name
    seg = Segment(name)
    tmp = path.with_suffix(".tmp.npy")
    x = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(N, 2, 6, 128, 256))
    for i, pair in seg.frames(N):
        x[i] = seg.pack(pair)
    x.flush()
    del x
    tmp.replace(path)
    return name


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    split = json.loads(SPLIT.read_text())
    assert split["revision"] == REVISION
    with ProcessPoolExecutor(4) as pool:
        for name in pool.map(cache, split["val"] + split["train"][:1]):
            print(name, N)
