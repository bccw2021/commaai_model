"""Small-data reproduction of the openpilot 1.0 training stages."""

import hashlib
import json
from pathlib import Path

from springbok import IMAGES as IMAGES
from springbok import LABELS as LABELS
from springbok import ROOT, RUN
from springbok import SPLIT as SPLIT

FOLDER = "comma-repro" + ("-" + RUN if RUN else "")
OUT = ROOT / "evidence" / FOLDER
CKPT = ROOT / "checkpoints" / FOLDER
CACHE = ROOT / ".cache" / FOLDER
for p in (OUT, CKPT, CACHE):
    p.mkdir(parents=True, exist_ok=True)
SEED = 20261219
REV = "20a7eb27abbf87eaafd15cfee92e33a6276c1185"
PACKAGE = (
    Path.home()
    / ".cache/huggingface/hub/models--commaai--worldmodel-4B/snapshots"
    / REV
    / "model.fp8_nvfp4.torchpackage"
)
SHA = "838729020a58f6b6a6f88e5a6786c08483c7b75f72576045acda05407ef09dd1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def report(filename, obj):
    path = OUT / filename
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save(filename, obj):
    import torch

    path = CKPT / filename
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)
