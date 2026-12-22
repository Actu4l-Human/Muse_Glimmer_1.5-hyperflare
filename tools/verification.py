"""Private signed experiments for matched projections, MLP loads and contextual branching."""
import argparse
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import branches
import depth
import experimental
from single_user import TOOLS
import tuned


MATCHED = ('matched', 'matched-stream')
PROFILES = (*MATCHED, 'mlp-pipeline', 'tree-context')


def identity(kind):
    if kind in MATCHED:
        import matched_projection
        import stream_w4a16
        inputs = (*matched_projection.INPUTS, *stream_w4a16.INPUTS)
    elif kind == 'mlp-pipeline':
        import mlp_pipeline
        inputs = (*mlp_pipeline.INPUTS, 'depth.py', *depth.INPUTS['verify'])
    elif kind == 'tree-context':
        inputs = ('context_tree.py', *branches.identity('tree-verify')['overlay_inputs'])
    else:
        raise ValueError(f'unknown verification experiment {kind!r}')
    files = dict.fromkeys(('verification.py', 'tuned.py', 'single_user.py', *inputs))
    hashes = {name: experimental._digest(TOOLS / name) for name in files}
    experimental._CHANGES[kind] = dict(overlay_inputs=hashes)
    return experimental.identity(kind)


def command(kind, ignition, args, state, **options):
    identity(kind)
    argv = experimental.command(kind, ignition, args, state, **options)
    argv[2] = str(TOOLS / 'verification.py')
    return argv


def core_cache(kind, state):
    identity(kind)
    return experimental.core_cache(kind, state)


def build(kind, site, stage):
    if kind in MATCHED:
        import matched_projection
        matched_projection.build(kind, site, stage)
    elif kind == 'mlp-pipeline':
        import mlp_pipeline
        mlp_pipeline.build(site, stage)
    elif kind == 'tree-context':
        import context_tree
        context_tree.build(site, stage)
    else:
        raise ValueError(f'unknown verification experiment {kind!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('_export',))
    parser.add_argument('kind', choices=PROFILES)
    parser.add_argument('state', type=Path)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state, kind = args.state, args.kind
    experimental._private_state(state)
    site = experimental._managed_site()
    identity(kind)
    tuned.seed_decisions(state, state / 'kernels/experimental' / experimental._tag(kind))
    with tempfile.TemporaryDirectory(dir=state, prefix='.verification-') as stage:
        build(kind, site, Path(stage))
        sys.path.insert(0, stage)
        try:
            return experimental._export(kind, state, args.args)
        finally:
            sys.path.remove(stage)


if __name__ == '__main__':
    raise SystemExit(main())
