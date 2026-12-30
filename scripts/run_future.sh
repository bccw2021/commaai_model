#!/usr/bin/env bash
# Run under a fresh name so previously measured results and checkpoints remain intact.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# -ne 1 || ! "${1:-}" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ ]]; then
    echo "Usage: scripts/run_future.sh <new-run-id>" >&2
    exit 2
fi
export SPRINGBOK_FUTURE_RUN="$1"
unset SPRINGBOK_V3_RUN
name="springbok-v3-stage2-$SPRINGBOK_FUTURE_RUN"
for parent in .cache checkpoints evidence; do
    if [[ -e "$parent/$name" ]]; then
        echo "Already exists: $parent/$name" >&2
        exit 1
    fi
done
out="evidence/$name"
mkdir "$out"
./run.sh scripts/cache_future.py 2>&1 | tee "$out/cache.log"
./run.sh scripts/train_future.py 2>&1 | tee "$out/train.log"
./run.sh scripts/infer_future.py --export 2>&1 | tee "$out/infer.log"
./run.sh scripts/evaluate_future.py 2>&1 | tee "$out/evaluation.log"
./run.sh scripts/probe_future.py 2>&1 | tee "$out/probe.log"
./run.sh scripts/check_future.py 2>&1 | tee "$out/checks.log"
./run.sh scripts/bench_future.py 2>&1 | tee "$out/single.log"
./run.sh scripts/render_future.py
