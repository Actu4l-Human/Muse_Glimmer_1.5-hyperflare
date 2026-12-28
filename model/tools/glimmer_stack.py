"""Glimmer paths and pins, derived from model/stack.json and the release scripts/config.sh selected."""
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
# Model tools run under `python -I`, which drops the script directory and PYTHONPATH.
if str(PROJECT / 'tools') not in sys.path:
    sys.path.insert(0, str(PROJECT / 'tools'))
import stack  # noqa: E402

_manifest = stack.get()
VERSION = os.environ.get('STACK_RELEASE') or _manifest['latest']
HYPERFLARE, RECIPES = stack.releases()[VERSION]
TOOLS = PROJECT / _manifest['tools_dir']
VARIANT = 'glimmer'
EXPORTER = TOOLS / f'exporter-{VERSION}-{VARIANT}'
RUNTIME = TOOLS / stack.runtime_dir(VERSION) / 'flare'
KERNELS = 'kernels-' + VERSION.replace('.', '')
# Only inputs that change an export: the dependency lock and the exporter's patch stack.
_exporter = _manifest['exporter']
INPUTS = {path: stack.inputs()[path]
          for path in [_exporter['lock'], *_exporter['engine_patches'], *_exporter['variants'][VARIANT]]}
