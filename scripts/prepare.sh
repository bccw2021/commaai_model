#!/usr/bin/env bash
# Rebuild on the GB10 host. Existing assets are verified and never overwritten.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party models data evidence
wheel="$HOME/spark_env/onnxruntime_gpu-1.25.0-cp312-cp312-linux_aarch64.whl"
echo "da487cc1ccd3aa11389efec14c6f0f8b6bd7ca6734423de3b528e578023cb200  $wheel" | sha256sum -c -
if [[ ! -e .venv/bin/python ]]; then
    uv venv --python /usr/bin/python3.12 .venv
fi
if [[ "${1:-}" != "--assets-only" ]]; then
    uv pip install --no-deps --index https://download.pytorch.org/whl/cu130 torch==2.12.1+cu130 triton==3.7.1
    uv pip install -r requirements-gb10.txt
fi
export GIT_LFS_SKIP_SMUDGE=1
if [[ ! -d third_party/openpilot/.git ]]; then
    git clone --branch v1.0 --depth 1 --sparse --filter=blob:none https://github.com/commaai/openpilot third_party/openpilot
    git -C third_party/openpilot sparse-checkout set openpilot/selfdrive/modeld openpilot/common openpilot/cereal openpilot/tools/lib
fi
test "$(git -C third_party/openpilot rev-parse HEAD)" = 8773a6b3f7a92479638e2e97829a10d067f61e27
fetch() {
    local path=$1 url=$2
    if [[ ! -e "$path" ]]; then
        mkdir -p "$(dirname "$path")"
        curl --http1.1 -fsSL --retry 4 --retry-all-errors -C - "$url" -o "$path.partial"
        echo "$3  $path.partial" | sha256sum -c -
        mv "$path.partial" "$path"
    fi
}
while read -r sha path; do
    case "$path" in
        models/*.onnx) url="https://media.githubusercontent.com/media/commaai/openpilot/v1.0/openpilot/selfdrive/modeld/$path";;
        models/*.torchpackage) url="https://huggingface.co/commaai/worldmodel-4B/resolve/20a7eb27abbf87eaafd15cfee92e33a6276c1185/${path##*/}";;
        models/*.pt2) url="https://huggingface.co/commaai/vit-ae-2x-f8c32/resolve/cb5126e2a0b280b8bb78f3790da4eca4481d8e58/${path##*/}";;
        data/*) url="https://huggingface.co/datasets/commaai/comma5k/resolve/aeb406feb114e2e230e3e4caab3ac635e04e3fee/$path";;
        *) exit 1;;
    esac
    fetch "$path" "$url" "$sha"
done < <(cat evidence/{models,data}.sha256)
sha256sum -c evidence/{models,data}.sha256
