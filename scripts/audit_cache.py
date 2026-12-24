"""Compare the pinned HF snapshot with the official file list. All cache access is read-only."""

import argparse
import hashlib
import json
from collections import Counter

import numpy as np
from segment import CACHE, REQUIRED, REVISION, ROOT, Segment

OUT = ROOT / "evidence"


def audit(check_hash):
    meta = json.loads((OUT / "comma5k-revision.json").read_text())
    assert meta["sha"] == REVISION and meta["id"] == "commaai/comma5k"
    files = {x["rfilename"] for x in meta["siblings"] if x["rfilename"].startswith("data/")}
    expected = {p.split("/")[1] for p in files}
    names = {p.split("/")[2] for p in files}
    assert len(files) == len(expected) * len(names)
    local = {p.name for p in CACHE.iterdir() if p.is_dir()}
    missing, failed, ready = {}, {}, []
    hashed = 0
    sizes = Counter()
    for name in sorted(local & expected):
        path = CACHE / name
        absent = []
        for file in sorted(names):
            f = path / file
            if not f.is_file() or not f.stat().st_size:
                absent.append(file)
            elif check_hash:
                with f.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != f.resolve().name:
                    raise ValueError(f"Bad cache blob: {f}")
                hashed += 1
        if absent:
            missing[name] = absent
        if set(absent).intersection(REQUIRED):
            continue
        try:
            seg = Segment(name, source=CACHE)
            if not np.isfinite(seg.states[:, :10]).all() or len(seg.t) != len(seg.states):
                raise ValueError("bad localization")
            # Decode both views, then verify early, middle and late trajectory targets.
            for _, pair in seg.frames(1):
                x = seg.pack(pair)
                if x.shape != (2, 6, 128, 256):
                    raise ValueError("bad image shape")
            for i in (40, len(seg.t) // 2, len(seg.t) - 202):
                y = seg.reference(i)
                if y.shape != (33, 3) or not np.isfinite(y).all() or np.linalg.norm(y[0]) > 1e-6:
                    raise ValueError("bad trajectory")
        except (OSError, ValueError, RuntimeError, KeyError, IndexError) as exc:
            failed[name] = str(exc)
            continue
        ready.append(name)
        sizes["%dx%d" % seg.size] += 1
    stats = dict(
        revision=REVISION,
        snapshot=str(CACHE.parent),
        expected=len(expected),
        local_dirs=len(local),
        absent_dirs=len(expected - local),
        complete_six=len(local & expected) - len(missing),
        ready=len(ready),
        resolutions=dict(sizes),
        hashes_verified=hashed,
        incomplete=missing,
        failed=failed,
        unexpected=sorted(local - expected),
    )
    (OUT / "comma5k-cache.json").write_text(json.dumps(stats, indent=2) + "\n")
    (OUT / "comma5k-ready.txt").write_text("".join(name + "\n" for name in ready))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hash", action="store_true", help="Read and verify every local blob")
    audit(p.parse_args().hash)
