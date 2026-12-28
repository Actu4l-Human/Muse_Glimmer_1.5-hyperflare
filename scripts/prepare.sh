#!/usr/bin/env bash
# Verify the pinned checkpoint and export a single-GPU Hyperflare core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh

[[ $# == 0 ]] || die 'usage: scripts/prepare.sh'
source ./model/prepare.sh

hub="$HF_CACHE/hub"
managed_bin="$STACK_TOOLS/$exporter_component/venv/bin"
ignition=${IGNITION_BIN:-"$managed_bin/ignition"}
model_export_plan
export_cmd=("$ignition" export "$view" --gpus 0 --max-concurrency "$PARALLEL" "${export_args[@]}")
# The managed exporter's config: [paths] from the core, then optional model tables.
model_config=
if [[ -z ${IGNITION_BIN:-} ]] && declare -F model_export_config >/dev/null; then
  model_config=$(model_export_config) || die 'model_export_config failed'
fi
export_config() {
  "$launcher_python" -I - "$hub" "$STATE_DIR" "$1" "$model_config" <<'PY' ||
import json, sys, tomllib
from pathlib import Path
hub, state, kernels, extra = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
paths = {'hub_cache': hub, 'core_cache': str(state / 'cores'), 'kernel_cache': str(state / kernels)}
text = '[paths]\n' + ''.join(f'{key} = {json.dumps(path, ensure_ascii=False)}\n' for key, path in paths.items())
if extra:
    # Top-level keys would land in [paths]; a [paths] table would replace the core's.
    try:
        tables = tomllib.loads(extra)
        valid = 'paths' not in tables and tomllib.loads(text + extra + '\n') == {'paths': paths, **tables}
    except tomllib.TOMLDecodeError as error:
        sys.exit(f'invalid TOML: {error}')
    if not valid:
        sys.exit('it may only add tables other than [paths]')
    text += extra + '\n'
sys.stdout.write(text)
PY
    die 'model_export_config must print TOML tables other than [paths]'
}
if [[ $DRY_RUN == 1 ]]; then
  if [[ -z ${IGNITION_BIN:-} ]]; then
    log "Would check Spark prerequisites and install missing pinned exporter tools under $STACK_TOOLS"
    export_cmd+=(--config "$STATE_DIR/<temporary-export-config>")
  fi
  if [[ -n $model_config ]]; then
    preview=$(export_config "$(model_kernel_cache)")
    log 'Would write the export config:'
    while IFS= read -r line; do log "  $line"; done <<< "$preview"
  fi
  model_dry_run_notes
  printf 'Would run:'; printf ' %q' "${export_cmd[@]}"; printf '\n'
  log "Would record the exported model.safetensors path in $CORE_MARKER"
  exit 0
fi

command -v "$launcher_python" >/dev/null || die 'Python 3 is required to verify the checkpoint'
mkdir -p -- "$STATE_DIR"
[[ -O $STATE_DIR && $(stat -Lc %a -- "$STATE_DIR") == 700 ]] || die 'STATE_DIR must be private and owned by you (chmod 700)'
lock="$STATE_DIR/prepare.lock"
if [[ -v STACK_PREPARE_LOCK_FD ]]; then
  # Auto-prepare inherits the same open file description from the launcher.
  lock_fd=$STACK_PREPARE_LOCK_FD
  [[ $lock_fd =~ ^[1-9][0-9]*$ && "/proc/self/fd/$lock_fd" -ef $lock ]] || die 'invalid inherited preparation lock'
  unset STACK_PREPARE_LOCK_FD
else
  exec {lock_fd}>>"$lock"
fi
flock -n "$lock_fd" || die 'another start, stop or prepare is already running'
# Refuse even stale or malformed state here. Only the service manager may
# verify and clear its records; the shared lock excludes a launch in progress.
[[ ! -e $STATE_DIR/service.json && ! -L $STATE_DIR/service.json ]] ||
  die 'managed Hyperflare state exists; run ./stop.sh before preparing a core'

if [[ -z ${IGNITION_BIN:-} ]]; then
  env -i PATH=/usr/bin:/bin STACK_TOOLS="$STACK_TOOLS" CUDA_HOME="${CUDA_HOME:-}" \
    HF_HUB_OFFLINE="$HF_HUB_OFFLINE" "$launcher_python" -EBs tools/toolchain.py "$exporter_component"
fi
ignition=$(command -v -- "$ignition") || die "IGNITION_BIN not found: ${IGNITION_BIN:-$managed_bin/ignition}"
download() {
  local repo=$1 revision=$2 hf="${ignition%/*}/hf"
  shift 2
  [[ $HF_HUB_OFFLINE != 1 ]] || die 'checkpoint incomplete; unset HF_HUB_OFFLINE to download missing files'
  if [[ ! -x $hf ]]; then
    hf=$(command -v hf) || die 'hf is required beside IGNITION_BIN or on PATH to download missing files'
  fi
  log "Downloading $repo@$revision"
  HF_HOME="$HF_CACHE" "$hf" download "$repo" --revision "$revision" --cache-dir "$hub" "$@"
}

model_verify_assets

output=$(mktemp "$STATE_DIR/.prepare.XXXXXXXX")
trap 'rm -f -- "$output" "$output.toml"' EXIT
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN API_KEY SECOND_API_KEY TENSORFOLD_API_KEY
if [[ -z ${IGNITION_BIN:-} ]]; then
  # Ignition keeps the development signer beside its config. Never borrow another
  # installation's signing key, kernel cache or configured checkpoint source.
  kernels=$(model_kernel_cache)
  export_config "$kernels" > "$output.toml"
  export_cmd+=(--config "$output.toml")
  export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
  export PATH="$managed_bin:$CUDA_HOME/bin:/usr/bin:/bin" PYTHONNOUSERSITE=1 HF_HOME="$HF_CACHE"
  unset PYTHONHOME PYTHONPATH
fi
exporter_note=
if [[ -z ${IGNITION_BIN:-} ]]; then exporter_note=" with the Hyperflare $STACK_RELEASE exporter"; fi
log "Exporting $FLARE_PROFILE$exporter_note on GPU 0; first-time tuning and graph capture may take an hour or more."
"${export_cmd[@]}" | tee "$output"

# Ignition prints the leased directory on stdout; it may also print a Hugging Face target.
prefix='Exported cache entry: '
entry=
while IFS= read -r line; do
  [[ $line == "$prefix"* ]] || continue
  [[ -z $entry && -n ${line#"$prefix"} ]] || die 'ignition reported an invalid cache entry'
  entry=${line#"$prefix"}
done < "$output"
[[ -n $entry && -d $entry ]] || die 'ignition did not report an existing cache entry directory'
entry=$(realpath -e -- "$entry")
core="$entry/model.safetensors"
[[ -f $core && -s $core && $core != *$'\n'* && $core != *$'\r'* ]] || die "invalid exported model.safetensors: $core"
printf '%s\n' "$core" > "$output"
mv -fT -- "$output" "$CORE_MARKER"
log "Prepared runtime core: $core"
