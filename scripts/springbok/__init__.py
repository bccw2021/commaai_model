"""Offline Springbok experiments on the project's existing comma5k split."""

import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = os.environ.get("COMMA_REPRO_RUN", "")
if RUN and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", RUN):
    raise ValueError("Invalid run name")
FOLDER = "springbok" + ("-" + RUN if RUN else "")
OUT = ROOT / "evidence" / FOLDER
CKPT = ROOT / "checkpoints" / FOLDER
LABELS = ROOT / ".cache" / FOLDER
IMAGES = ROOT / ".cache/scarab-v1"
SPLIT = json.loads((ROOT / "evidence/scarab-v1/split.json").read_text())
assert len(SPLIT["train"]) == 31 and len(SPLIT["val"]) == 8 and len(set(SPLIT["train"] + SPLIT["val"])) == 39
for d in (OUT, CKPT, LABELS):
    d.mkdir(parents=True, exist_ok=True)
