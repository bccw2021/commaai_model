"""Springbok-V3 stage 2, isolated from the accepted speed model."""

import json
import os
import re

from springbok import ROOT
from springbok.teacher import sha as sha
from springbok_v3 import CKPT as V3
from springbok_v3 import OUT as PRIOR_OUT

PRIOR = PRIOR_OUT
RUN = os.environ.get("SPRINGBOK_FUTURE_RUN", "")
if RUN and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", RUN):
    raise ValueError("Invalid stage 2 run ID")
NAME = "springbok-v3-stage2" + ("-" + RUN if RUN else "")
CACHE = ROOT / ".cache" / NAME
CKPT = ROOT / "checkpoints" / NAME
OUT = ROOT / "evidence" / NAME
PARENT = V3 / "Springbok-V3.pt"
SEED = 20261230
for directory in (CACHE, CKPT, OUT):
    directory.mkdir(exist_ok=True, parents=True)


def write(name, obj):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(dest)


def read(name, directory=OUT):
    return json.loads((directory / name).read_text())
