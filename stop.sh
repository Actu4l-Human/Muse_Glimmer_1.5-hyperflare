#!/usr/bin/env bash
# Stop the managed native Flare process, retaining the prepared core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh stop
exec "$launcher_python" -EBs tools/service.py stop "$@"
