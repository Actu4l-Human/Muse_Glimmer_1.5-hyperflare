# Shared by start, stop and preparation. Read .env as literal data, not shell code.
umask 077
die() { printf '[%s] ERROR: %s\n' "${0##*/}" "$*" >&2; exit 1; }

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
          HOST|PORT|SERVED_NAME|CONTEXT|PARALLEL|FLARE_PROFILE|PREFIX_CACHE_MEMORY_GIB|PREFIX_CACHE_DISK_GIB|PREFIX_CACHE_WORK_PERCENT|FLARE_BIN|IGNITION_BIN|FLARE_CORE|FLARE_TRUST_STORE|FLARE_PUBLISHER_KEYS|FLARE_API_KEY_FILE|HF_CACHE|HF_HUB_OFFLINE|CUDA_HOME|PREPARE|FOREGROUND|WAIT_TIMEOUT|INSPECT_TIMEOUT) ;;
          *) die "unsupported .env option $_key; see .env.example for Hyperflare settings" ;;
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
unset _line _key _value

# Prefer the Spark OS interpreter even inside a different activated environment.
launcher_python=python3
if [[ -x /usr/bin/python3.12 ]]; then launcher_python=/usr/bin/python3.12; fi
export STATE_DIR=${STATE_DIR-${XDG_STATE_HOME:-$HOME/.local/state}/muse-glimmer-1.5-hyperflare}
export DRY_RUN=${DRY_RUN-0}
[[ $STATE_DIR == /* ]] || die 'STATE_DIR must be an absolute path'
[[ $DRY_RUN == 0 || $DRY_RUN == 1 ]] || die 'DRY_RUN must be 0 or 1'
[[ ${1:-} != stop ]] || return 0

export HF_CACHE=${HF_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}}
[[ $HF_CACHE == /* ]] || die 'HF_CACHE must be an absolute path'
case ${HF_HUB_OFFLINE:-0} in
  1|[Tt][Rr][Uu][Ee]|[Yy][Ee][Ss]|[Oo][Nn]) export HF_HUB_OFFLINE=1 ;;
  0|[Ff][Aa][Ll][Ss][Ee]|[Nn][Oo]|[Oo][Ff][Ff]) export HF_HUB_OFFLINE=0 ;;
  *) die 'HF_HUB_OFFLINE must be 0 or 1' ;;
esac
[[ -z ${CUDA_HOME:-} || $CUDA_HOME == /* ]] || die 'CUDA_HOME must be an absolute path'
