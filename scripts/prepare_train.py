"""Build a frozen, segment-disjoint pilot dataset from the verified comma5k snapshot."""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from segment import CACHE, REVISION, ROOT, Segment

OUT = ROOT / "evidence/scarab-v1"
PACKED = ROOT / ".cache/scarab-v1"
IDS = (OUT / "segments.txt").read_text().split()
N = 250


def prepare(name):
    cv2.setNumThreads(1)
    s = Segment(name, source=CACHE)
    path = PACKED / f"{name}.npy"
    if not path.is_file():
        tmp = path.with_suffix(".part")
        x = np.lib.format.open_memmap(tmp, mode="w+", dtype="uint8", shape=(N, 2, 6, 128, 256))
        for i, pair in s.frames(4 * N - 3):
            if i % 4 == 0:
                x[i // 4] = s.pack(pair)
        x.flush()
        del x
        tmp.replace(path)
    y = np.stack([s.reference(i) for i in range(0, 4 * N, 4)]).astype("float32")
    assert y.shape == (N, 33, 3) and np.isfinite(y).all()
    np.save(PACKED / f"{name}.xyz.npy", y)
    return name


def split():
    assert len(IDS) == len(set(IDS)) == 39
    # Sample one segment per speed stratum, excluding nearby routes across splits.
    paths = {n: Segment(n, source=CACHE).states[::20, :3].copy() for n in IDS}
    speeds = {n: np.linalg.norm(np.diff(p, axis=0), axis=1).mean() for n, p in paths.items()}
    rng = np.random.default_rng(20261219)
    eligible = [
        n
        for n in IDS
        if all(np.linalg.norm(paths[n][:, None] - paths[m], axis=-1).min() > 2000 for m in IDS if m != n)
    ]
    val = [str(rng.choice(group)) for group in np.array_split(sorted(eligible, key=speeds.get), 8)]
    train = [n for n in IDS if n not in val]
    return dict(
        revision=REVISION,
        train=train,
        val=val,
        min_distance_m=float(
            min(np.linalg.norm(paths[n][:, None] - paths[m], axis=-1).min() for n in val for m in train)
        ),
    )


if __name__ == "__main__":
    t = time.monotonic()
    PACKED.mkdir(parents=True, exist_ok=True)
    spec = split()
    (OUT / "split.json").write_text(json.dumps(spec, indent=2))
    print("val", spec["val"], spec["min_distance_m"])
    with ProcessPoolExecutor(5) as pool:
        for i, n in enumerate(pool.map(prepare, spec["val"] + spec["train"])):
            print(i + 1, n, round(time.monotonic() - t, 1))
