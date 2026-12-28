#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ./scripts/config.sh benchmark
exec "$launcher_python" -EBs model/tools/matrix.py "$@"
