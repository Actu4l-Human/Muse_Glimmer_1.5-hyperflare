#!/usr/bin/env bash
# CPU-only: no model download, signing key, running server or GPU required.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PYTHONDONTWRITEBYTECODE=1

for script in start.sh stop.sh scripts/*.sh model/*.sh; do
  bash -n "$script"
done
python3 -B -m unittest discover -s tools -p 'test_*.py'
# This is a standalone integration check, not a unittest module.
python3 -B tools/test_bench_stats.py
python3 -B tools/stack.py validate --digests
if [[ -e template.lock || -L template.lock ]]; then
  python3 -B tools/template_sync.py verify
else
  echo 'No template.lock; skipping core verification.'
fi
if [[ -d model/tests ]]; then
  PYTHONPATH=tools:model/tools:model/scripts python3 -B -m unittest discover -s model/tests -p 'test_*.py'
fi
