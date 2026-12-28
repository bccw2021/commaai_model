"""Springbok-V3, offline visual odometry on the fixed comma5k split."""

import json
import os
import re

from springbok import ROOT
from springbok.teacher import sha as sha

RUN = os.environ.get("SPRINGBOK_V3_RUN", "")
if RUN and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", RUN):
    raise ValueError("Invalid Springbok-V3 run name")
FOLDER = "springbok-v3" + ("-" + RUN if RUN else "")
CACHE = ROOT / ".cache" / FOLDER
CKPT = ROOT / "checkpoints" / FOLDER
OUT = ROOT / "evidence" / FOLDER
SEED = 20261228
for directory in (CACHE, CKPT, OUT):
    directory.mkdir(exist_ok=True, parents=True)


def write(file, obj):
    path = OUT / file
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def read(file):
    return json.loads((OUT / file).read_text())
