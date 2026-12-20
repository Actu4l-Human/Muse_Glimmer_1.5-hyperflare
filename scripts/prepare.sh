#!/usr/bin/env bash
# Verify the pinned Muse Glimmer 1.5 checkpoint and export a single-GPU Hyperflare core.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
source ./scripts/config.sh prepare
exec "$launcher_python" -EBs tools/service.py prepare "$@"
