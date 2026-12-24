"""Run or verify a named local experiment without overwriting the reference checkpoints."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

STAGES = [
    "prepare_springbok",
    "aux_springbok",
    "train_springbok",
    "evaluate_springbok",
    "cache_springbok",
    "probe_world_training",
    "encode_repro",
    "train_world4b",
    "export_world4b",
    "bench_repro",
    "quant_control",
    "train_scarab_stages",
    "rollout_repro",
    "finish_repro",
    "infer_repro",
    "render_repro",
    "check_repro",
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--train", metavar="NAME", help="train in isolated directories using only local inputs"
    )
    group.add_argument("--resume", metavar="NAME", help="resume a named run at the first incomplete stage")
    group.add_argument("--verify", nargs="?", const="", metavar="NAME", help="audit saved results (default)")
    group.add_argument("--plan", action="store_true", help="list the local training stages without running")
    args = p.parse_args()
    if args.plan:
        print("\n".join(STAGES))
        return
    run = args.train or args.resume or args.verify or ""
    os.environ.update(COMMA_REPRO_RUN=run, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from comma_repro import CACHE, CKPT, OUT, PACKAGE, ROOT, report
    from springbok import CKPT as large_ckpt
    from springbok import LABELS
    from springbok import OUT as large_out

    def call(stage, *params):
        cmd = [sys.executable, str(Path(__file__).with_name(stage + ".py")), *params]
        print("Running", stage, *params, flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)

    if args.train is None and args.resume is None:
        call("check_repro")
        return
    if not run:
        p.error("Choose a non-empty experiment name")
    for path in [
        PACKAGE,
        ROOT / "models/encoder.pt2",
        ROOT / "models/decoder.pt2",
        ROOT / "models/model.fp8_nvfp4.torchpackage",
        ROOT / "evidence/scarab-v2/streams.npz",
        ROOT / "checkpoints/scarab-v2/Scarab-V2.safetensors",
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)
    state = OUT / "pipeline.json"
    if args.train:
        if any(any(d.iterdir()) for d in [OUT, CKPT, CACHE, large_out, large_ckpt, LABELS]):
            raise FileExistsError("Run already exists. Use --resume NAME or a different name.")
        report("pipeline.json", dict(run=run, done=[]))
    progress = json.loads(state.read_text())
    done = progress["done"]
    if progress["run"] != run or done != STAGES[: len(done)]:
        raise ValueError("Inconsistent pipeline progress")
    for step in STAGES[len(done) :]:
        resume = (step == "train_world4b" and (CKPT / "world4b.pt").exists()) or (
            step == "train_springbok" and (large_ckpt / "last.pt").exists()
        )
        call(step, *(["--resume"] if resume else []))
        done.append(step)
        report("pipeline.json", progress)
    print("Finished", OUT)


if __name__ == "__main__":
    main()
