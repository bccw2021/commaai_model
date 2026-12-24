"""Camera-only ConvNeXt-XL experiments. Keep all outputs separate from previous teachers."""

import json

import torch
from springbok import ROOT
from springbok import SPLIT as SPLIT
from springbok.teacher import CKPT as TEACHER
from springbok.teacher import sha as sha

OUT = ROOT / "evidence/springbok-visual"
CACHE = ROOT / ".cache/springbok-visual"
CKPT = ROOT / "checkpoints/springbok-visual"
PARENT = TEACHER / "best.pt"
V2 = ROOT / "checkpoints/scarab-v2/Scarab-V2.safetensors"
SEED = 20261221
for p in (OUT, CACHE, CKPT):
    p.mkdir(parents=True, exist_ok=True)


def write(name, value):
    target = OUT / name
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(target)


def read(name):
    return json.loads((OUT / name).read_text())


def flip(pair):
    # Horizontal reflection swaps the two luma subcolumns in each YUV420 group.
    idx = torch.tensor([2, 3, 0, 1, 4, 5], device=pair.device)
    return pair.unflatten(-3, (4, 6)).index_select(-3, idx).flip(-1).flatten(-4, -3)
