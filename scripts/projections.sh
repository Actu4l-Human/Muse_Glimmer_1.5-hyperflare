#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh projections
[[ $DRY_RUN == 0 ]] || die 'projections require real GPU execution; unset DRY_RUN'
exporter=work/spark-0.7.7-971c64bc9a91/exporter/venv/bin
[[ -x $exporter/python ]] || die 'first prepare the pinned managed exporter'
cuda=${CUDA_HOME:-/usr/local/cuda}
exec env -i HOME="$STATE_DIR" STATE_DIR="$STATE_DIR" HF_CACHE="$HF_CACHE" LC_ALL=C.UTF-8 \
    PATH="$PWD/$exporter:$cuda/bin:/usr/bin:/bin" CUDA_HOME="$cuda" HF_HOME="$STATE_DIR/hf" \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1 \
    "$exporter/python" -EBs tools/projection_study.py "$@"
