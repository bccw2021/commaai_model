"""Local-only camera matching and representation learning experiment."""

import json

from springbok import ROOT
from springbok.teacher import sha as sha

CKPT = ROOT / "checkpoints/springbok-match"
OUT = ROOT / "evidence/springbok-match"
CACHE = ROOT / ".cache/springbok-match"
for folder in (CKPT, OUT, CACHE):
    folder.mkdir(parents=True, exist_ok=True)
SEED = 39261221


def write(name, obj):
    dest = OUT / name
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False, indent=2, ensure_ascii=False) + "\n")
    temp.replace(dest)


def read(name):
    return json.loads((OUT / name).read_text())
