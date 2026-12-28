#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
export FLARE_PROFILE=${1:-control} PARALLEL=1
source ./scripts/config.sh profile
[[ $# == 2 ]] || die 'usage: model/scripts/profile.sh PROFILE NEW_OUTPUT_DIRECTORY'
[[ $DRY_RUN == 0 ]] || die 'Nsight requires real GPU execution; unset DRY_RUN'
[[ -z ${FLARE_API_KEY_FILE:-} && -z ${FLARE_CORE:-} && -z ${FLARE_BIN:-} && ${HOST:-127.0.0.1} == 127.0.0.1 ]] ||
  die 'profiling requires an anonymous loopback session and a named managed export'
mkdir -m 700 -- "$2"
out=$(readlink -f -- "$2")
# Nsight injects tracing libraries into the child. Start it with a clean environment,
# unlike an ordinary shell where LD_PRELOAD and inherited credentials are untrusted.
env -i HOME="$HOME" PATH="$PATH" LC_ALL=C.UTF-8 STATE_DIR="$STATE_DIR" HF_CACHE="$HF_CACHE" \
  STACK_RELEASE="$STACK_RELEASE" STACK_TOOLS="$STACK_TOOLS" STACK_NAME="$STACK_NAME" STACK_TITLE="$STACK_TITLE" \
  PINNED_MODEL="$PINNED_MODEL" PINNED_REVISION="$PINNED_REVISION" FLARE_PROFILE="$FLARE_PROFILE" \
  DRY_RUN=0 PORT="${PORT:-8888}" HF_HUB_OFFLINE=1 PREPARE=0 PARALLEL=1 \
  nsys profile --trace=cuda --sample=none --cuda-graph-trace=node --export=sqlite --output="$out/trace" \
  "$launcher_python" -EBs model/tools/graph_trace.py collect "$out" --profile "$1"
exec "$launcher_python" -EBs model/tools/graph_trace.py summarize "$out"
