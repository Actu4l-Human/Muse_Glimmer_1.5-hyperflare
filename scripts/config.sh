# Shared by start, stop and preparation. Read .env as literal data, not shell code.
umask 077
log() { printf '[%s] %s\n' "${0##*/}" "$*"; }
die() { printf '[%s] ERROR: %s\n' "${0##*/}" "$*" >&2; exit 1; }
removed() { die "$1 was removed: $2. Delete it from .env and the shell."; }

# Prefer the Spark OS interpreter even inside a different activated environment.
launcher_python=python3
if [[ -x /usr/bin/python3.12 ]]; then launcher_python=/usr/bin/python3.12; fi
_stack_config=$("$launcher_python" -IB tools/stack.py config) || die 'cannot load model/stack.json'
{
  IFS= read -r STACK_NAME
  IFS= read -r STACK_TITLE
  IFS= read -r stack_latest
  IFS= read -r stack_releases
  IFS= read -r stack_tools_dir
  IFS= read -r stack_max_parallel
  IFS= read -r stack_default_context
} <<< "$_stack_config" || die 'incomplete stack configuration'
unset _stack_config

declare -A _model_keys=()
while IFS= read -r _key || [[ -n $_key ]]; do
  [[ $_key =~ ^[[:space:]]*(#|$) ]] && continue
  [[ $_key =~ ^[A-Z][A-Z0-9_]*$ ]] || die 'invalid key in model/env-keys.txt'
  _model_keys[$_key]=1
done < model/env-keys.txt || die 'cannot read model/env-keys.txt'

if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n $_line ]]; do
    [[ $_line =~ ^[[:space:]]*(#|$) ]] && continue
    [[ $_line =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z_0-9]*)=(.*)$ ]] || die 'invalid .env line; use NAME=value'
    _key=${BASH_REMATCH[2]} _value=${BASH_REMATCH[3]}
    case $_key in
      STATE_DIR|DRY_RUN|STOP_TIMEOUT) ;;
      *)
        [[ ${1:-} != stop ]] || continue
        case $_key in
          FLARE_VERSION|FLARE_PROFILE|FLARE_SCHEDULER_POLICY|SCHEDULER_COST_CACHE) ;;
          PREFIX_CACHE_DISK_GIB|PREFIX_CACHE_MAX_AGE_SECONDS|PREFIX_COALESCE_MS) ;;
          HOST|PORT|SERVED_NAME|CONTEXT|PARALLEL|FLARE_BIN|IGNITION_BIN|FLARE_CORE) ;;
          FLARE_TRUST_STORE|FLARE_PUBLISHER_KEYS|FLARE_API_KEY_FILE|HF_CACHE|HF_TOKEN) ;;
          HF_HUB_OFFLINE|CUDA_HOME|PREPARE|FOREGROUND|WAIT_TIMEOUT|INSPECT_TIMEOUT) ;;
          *) [[ -v _model_keys[$_key] ]] || die "unsupported .env option $_key; see .env.example for Hyperflare settings" ;;
        esac ;;
    esac
    if [[ $_value =~ ^\"([^\"]*)\"([[:space:]]+#.*)?[[:space:]]*$ || $_value =~ ^\'([^\']*)\'([[:space:]]+#.*)?[[:space:]]*$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%[[:space:]]\#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -v $_key ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value _model_keys

export STATE_DIR=${STATE_DIR-${XDG_STATE_HOME:-$HOME/.local/state}/$STACK_NAME-hyperflare}
export DRY_RUN=${DRY_RUN-0}
[[ $STATE_DIR == /* ]] || die 'STATE_DIR must be an absolute path'
[[ $DRY_RUN == 0 || $DRY_RUN == 1 ]] || die 'DRY_RUN must be 0 or 1'
[[ ${1:-} != stop ]] || return 0

# The exporter, runtime and core record all use this release.
release=${FLARE_VERSION:-$stack_latest}
pinned=0
for candidate in $stack_releases; do
  if [[ $candidate == "$release" ]]; then pinned=1; break; fi
done
[[ $pinned == 1 ]] ||
  die "FLARE_VERSION=$release is not pinned in this checkout; the shipped patches apply to Hyperflare $stack_releases"
unset pinned candidate
export STACK_RELEASE=$release STACK_NAME STACK_TITLE
export HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
case ${HF_HUB_OFFLINE:-0} in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) export HF_HUB_OFFLINE=1 ;;
  0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) export HF_HUB_OFFLINE=0 ;;
  *) die 'HF_HUB_OFFLINE must be 0 or 1' ;;
esac
[[ -z ${CUDA_HOME:-} || $CUDA_HOME == /* ]] || die 'CUDA_HOME must be an absolute path'
export STACK_TOOLS="$PWD/$stack_tools_dir"
source ./model/config.sh "$@"

[[ $HF_CACHE == /* ]] || die 'HF_CACHE must be an absolute path'
[[ $PARALLEL =~ ^[1-9][0-9]{0,6}$ ]] && (( PARALLEL <= stack_max_parallel )) ||
  die "PARALLEL must be 1–$stack_max_parallel"
[[ ${MODEL_ID:-$PINNED_MODEL} == "$PINNED_MODEL" && ${MODEL_REVISION:-$PINNED_REVISION} == "$PINNED_REVISION" ]] ||
  die 'checkpoint overrides are not supported; unset MODEL_ID and MODEL_REVISION'
