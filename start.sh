#!/usr/bin/env bash
# Serve one local Hyperflare core on GPU 0.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source ./scripts/config.sh start
exec "$launcher_python" -EBs tools/service.py start "$@"
