#!/usr/bin/env bash
# Run the opt-in local SGLang comparison server until interrupted.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ./scripts/config.sh sglang
exec "$launcher_python" -EBs model/tools/sglang.py "$@"
