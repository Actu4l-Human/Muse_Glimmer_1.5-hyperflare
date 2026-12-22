"""Build the M16 scale-layout experiment without re-keying existing signed comparators."""
import argparse
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import depth
import experimental
import scale_layout
from single_user import TOOLS
import tuned


KIND = 'scale-layout'


def identity(kind):
    if kind != KIND:
        raise ValueError(f'unknown layout experiment {kind!r}')
    inputs = ('layout_export.py', 'tuned.py', 'single_user.py', 'depth.py', *depth.INPUTS['verify'], *scale_layout.INPUTS)
    hashes = {name: experimental._digest(TOOLS / name) for name in inputs}
    experimental._CHANGES[kind] = dict(overlay_inputs=hashes)
    return experimental.identity(kind)


def command(kind, ignition, args, state, **options):
    identity(kind)
    argv = experimental.command(kind, ignition, args, state, **options)
    argv[2] = str(TOOLS / 'layout_export.py')
    return argv


def core_cache(kind, state):
    identity(kind)
    return experimental.core_cache(kind, state)


def build(kind, site, stage):
    if kind != KIND:
        raise ValueError(f'unknown layout experiment {kind!r}')
    scale_layout.build(site, stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('_export',))
    parser.add_argument('kind', choices=(KIND,))
    parser.add_argument('state', type=Path)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state = args.state
    experimental._private_state(state)
    site = experimental._managed_site()
    identity(KIND)
    tuned.seed_decisions(state, state / 'kernels/experimental' / experimental._tag(KIND))
    with tempfile.TemporaryDirectory(dir=state, prefix='.layout-') as stage:
        build(KIND, site, Path(stage))
        sys.path.insert(0, stage)
        try:
            return experimental._export(KIND, state, args.args)
        finally:
            sys.path.remove(stage)


if __name__ == '__main__':
    raise SystemExit(main())
