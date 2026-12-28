#!/usr/bin/env bash
# Offline replay of the exact V3 protocol, protecting all existing runs.
set -euo pipefail
cd "$(dirname "$0")/.."
export SPRINGBOK_V3_RUN="${1:-}"
if [[ $# -gt 1 || ( -n "$SPRINGBOK_V3_RUN" && ! "$SPRINGBOK_V3_RUN" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$ ) ]]; then
    echo "Usage: scripts/run_v3.sh [new-run-id]" >&2
    exit 2
fi
name="springbok-v3${SPRINGBOK_V3_RUN:+-$SPRINGBOK_V3_RUN}"
for base in .cache evidence checkpoints; do
    if [[ -e "$base/$name" ]]; then
        echo "$base/$name exists. Choose a new run ID." >&2
        exit 1
    fi
done
out="evidence/$name"
mkdir "$out"
./run.sh scripts/cache_v3.py 2>&1 | tee "$out/cache.log"
./run.sh scripts/prepare_v3.py 2>&1 | tee "$out/prepare.log"
./run.sh scripts/train_v3.py 2>&1 | tee "$out/train.log"
./run.sh scripts/infer_v3.py --export 2>&1 | tee "$out/infer.log"
./run.sh scripts/evaluate_v3.py 2>&1 | tee "$out/evaluation.log"
./run.sh scripts/check_v3.py 2>&1 | tee "$out/checks.log"
./run.sh scripts/diagnose_v3.py
./run.sh scripts/render_v3.py
