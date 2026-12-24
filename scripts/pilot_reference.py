"""Stream official v1.0 predictions on every held-out segment, retaining the exact 20 Hz history."""

import json

from drive import SHA, run
from prepare_train import OUT
from segment import ROOT

spec = json.loads((OUT / "split.json").read_text())
for name in spec["val"]:
    path = OUT / "official" / name
    if (path / "inference.json").is_file() and (path / "plans.npz").is_file():
        meta = json.loads((path / "inference.json").read_text())
        if meta["sha256"] == SHA and meta["frames"] == 981 and meta["segment"] == name:
            continue
    run(name, 981, "CUDA", str(path.relative_to(ROOT / "evidence")))
