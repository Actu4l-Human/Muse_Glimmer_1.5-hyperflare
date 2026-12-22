"""Four-slot experiments on the pinned, tuned GB10 control geometry."""
import argparse
from importlib import import_module
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import experimental
from single_user import TOOLS
import tuned


OVERLAYS = {'sampling': 'sampling_policy', 'tree': 'tree_verify',
            'w4a16': 'gb10_w4a16', 'attn-kv': 'attention_fusion'}


def identity(kind):
    module = import_module(OVERLAYS[kind])
    files = ('gb10.py', 'tuned.py', 'single_user.py', *module.INPUTS)
    hashes = {name: experimental._digest(TOOLS / name) for name in files}
    experimental._CHANGES[kind] = dict(overlay_inputs=hashes)
    return experimental.identity(kind)


def command(kind, ignition, args, state, **options):
    identity(kind)
    argv = experimental.command(kind, ignition, args, state, **options)
    argv[2] = str(TOOLS / 'gb10.py')
    return argv


def core_cache(kind, state):
    identity(kind)
    return experimental.core_cache(kind, state)


def build(kind, site, stage):
    import_module(OVERLAYS[kind]).build(site, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('_export',))
    parser.add_argument('kind', choices=OVERLAYS)
    parser.add_argument('state', type=Path)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state, kind = args.state, args.kind
    experimental._private_state(state)
    site = experimental._managed_site()
    identity(kind)
    tuned.seed_decisions(state, state / 'kernels/experimental' / experimental._tag(kind))
    with tempfile.TemporaryDirectory(dir=state, prefix='.gb10-') as stage:
        build(kind, site, Path(stage))
        sys.path.insert(0, stage)
        try:
            return experimental._export(kind, state, args.args)
        finally:
            sys.path.remove(stage)


if __name__ == '__main__':
    raise SystemExit(main())
