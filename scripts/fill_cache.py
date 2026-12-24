"""Resume missing files from the fixed comma5k revision in dataset order."""

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download
from segment import CACHE, HUB, REVISION, ROOT


def fetch(file):
    if shutil.disk_usage(HUB).free < 200 * 1024**3:
        raise RuntimeError("less than 200 GiB left on cache disk")
    for attempt in range(4):
        try:
            hf_hub_download(
                "commaai/comma5k", filename=file, repo_type="dataset", revision=REVISION, cache_dir=HUB
            )
            return file
        except Exception as error:
            print(file, type(error).__name__, str(error)[:120], flush=True)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, required=True)
    args = p.parse_args()
    meta = json.loads((ROOT / "evidence/comma5k-revision.json").read_text())
    assert meta["sha"] == REVISION
    files = [s["rfilename"] for s in meta["siblings"] if s["rfilename"].startswith("data/")]
    ids = sorted({f.split("/")[1] for f in files}, key=lambda x: (not (CACHE / x).is_dir(), x))
    assert 0 < args.count <= len(ids)
    wanted = set(ids[: args.count])
    missing = [f for f in files if f.split("/")[1] in wanted and not (CACHE.parent / f).is_file()]
    print("segments", len(wanted), "missing files", len(missing), flush=True)
    with ThreadPoolExecutor(4) as pool:
        for i, name in enumerate(pool.map(fetch, missing)):
            print(i + 1, len(missing), name, flush=True)
