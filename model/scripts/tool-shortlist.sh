#!/usr/bin/env bash
# Benchmark a running loopback Muse Glimmer server; do not start or restart it.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source ./scripts/config.sh benchmark
exec "$launcher_python" -EBs model/tools/tool_shortlist.py "$@"
