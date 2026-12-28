"""Control-geometry experiments, sharing only the pinned control's tuning decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import glimmer_stack as bootstrap
import experimental
import single_user


TOOLS = Path(__file__).resolve().parent
INPUTS = {
    'tuned-window': ('live_window.py', 'live_window_kernel.py'),
    'projection': ('gb10_projection.py',),
    'distilled': ('distillation.py', 'distilled.json'),
}


def _register(kind):
    # Extend the managed exporter's registry without changing the wrapper hash
    # (and thus invalidating the signed one-slot and earlier experimental cores).
    inputs = ('tuned.py', 'single_user.py', *INPUTS[kind])
    experimental._CHANGES[kind] = dict(overlay_inputs={name: experimental._digest(TOOLS / name) for name in inputs})


def identity(kind):
    _register(kind)
    return experimental.identity(kind)


def core_cache(kind, state):
    _register(kind)
    return experimental.core_cache(kind, state)


def command(kind, ignition, args, state, **options):
    _register(kind)
    command = experimental.command(kind, ignition, args, state, **options)
    # Use the same isolated interpreter, checks and Ignition arguments.
    command[2] = str(TOOLS / 'tuned.py')
    return command


def seed_decisions(state, cache, identity):
    """Copy only the selection record matching the active b12x session."""
    key = json.dumps(identity, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    relative = Path('b12x/preparation') / f'{hashlib.sha256(key).hexdigest()}.json'
    source = state / bootstrap.KERNELS / relative
    destination = cache / relative
    experimental._private_directory(state, destination.parent, create=True)
    if destination.is_symlink():
        raise RuntimeError('unexpected tuning cache symlink')
    if destination.exists():
        return
    experimental._private_directory(state, source.parent, create=False)
    if source.is_symlink():
        raise RuntimeError('unexpected control tuning symlink')
    if not source.exists():
        return  # Normal cold tuning on a new machine.
    raw = source.read_bytes()
    payload = json.loads(raw)
    stored = json.dumps(payload['identity'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if stored != key or not isinstance(payload['records'], dict):
        raise RuntimeError('unexpected control tuning namespace')
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.write_bytes(raw)
        staged.replace(destination)
    print(f'Private tuning snapshot: {len(payload["records"])} records, SHA256 {hashlib.sha256(raw).hexdigest()}', flush=True)


def build(kind, site, stage):
    source, destination = site / 'hyperflare_recipes', stage / 'hyperflare_recipes'
    single_user.build('window' if kind == 'tuned-window' else 'solo', source, destination)
    if kind == 'projection':
        import gb10_projection
        gb10_projection.stage_kernel(site, stage)
        path = single_user.GLIMMER / 'decoder.py'
        (destination / path).write_text(gb10_projection.patch_decoder((source / path).read_text()))
    elif kind == 'distilled':
        import distillation
        path = single_user.GLIMMER / 'draft_weights.py'
        (destination / path).write_text(distillation.patch_weights((source / path).read_text(), TOOLS / 'distilled.json'))
    elif kind != 'tuned-window':
        raise ValueError(f'unknown tuned profile {kind!r}')


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('_export',))
    parser.add_argument('kind', choices=INPUTS)
    parser.add_argument('state', type=Path)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state, kind = args.state, args.kind
    experimental._private_state(state)
    site = experimental._managed_site()
    _register(kind)
    with tempfile.TemporaryDirectory(dir=state, prefix='.tuned-') as temporary:
        build(kind, site, Path(temporary))
        # Both b12x spawned workers and Ignition's Inductor workers inherit this path.
        sys.path.insert(0, temporary)
        try:
            return experimental._export(kind, state, args.args, seed=seed_decisions)
        finally:
            sys.path.remove(temporary)


if __name__ == '__main__':
    raise SystemExit(_main())
