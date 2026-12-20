#!/usr/bin/env bash
# CPU-only: no model download, signing key, running server or GPU required.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTHONDONTWRITEBYTECODE=1

for script in start.sh stop.sh scripts/*.sh; do
  bash -n "$script"
done
python3 -B -m unittest discover -s tools -p 'test_*.py'
