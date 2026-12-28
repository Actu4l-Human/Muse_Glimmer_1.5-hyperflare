#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ./scripts/config.sh qualify
exec "$launcher_python" -EBs model/tools/qualify.py "$@"
