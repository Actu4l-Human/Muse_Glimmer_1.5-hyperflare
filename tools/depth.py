"""Matched Glimmer experiments with shorter single-lane DFlash2 proposals or a fitted assistant."""
import argparse
from pathlib import Path
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import experimental
import gb10_projection
import single_user
from single_user import GLIMMER, TOOLS, _replace
import tuned


INPUTS = {
    'verify': ('gb10_projection.py', 'live_window.py', 'live_window_kernel.py'),
    'hidden': ('draft_adapter.py', 'hidden.json'),
}
WIDTHS = (1, 4, 8, 16)


def identity(kind):
    # Leave the hash of tuned.py (and all previously signed profiles) intact.
    inputs = ('depth.py', 'tuned.py', 'single_user.py', *INPUTS[kind])
    hashes = {name: experimental._digest(TOOLS / name) for name in inputs}
    experimental._CHANGES[kind] = dict(overlay_inputs=hashes)
    return experimental.identity(kind)


def core_cache(kind, state):
    identity(kind)
    return experimental.core_cache(kind, state)


def command(kind, ignition, args, state, **options):
    identity(kind)
    argv = experimental.command(kind, ignition, args, state, **options)
    argv[2] = str(TOOLS / 'depth.py')
    return argv


def _short_rounds(text):
    # Keep the control's original eight W=16 packed capacities, including
    # short tails. Extra B=1 graphs slice the draft head *before* sampling.
    extra = tuple((1, width, width) for width in WIDTHS[1:-1])
    text = _replace(text, '                self.speculative_graph_budget or 64,',
                    f'                self.speculative_graph_budget - {len(extra)},')
    return _replace(text, '            )\n            if self.dflash\n            else ()',
                    f'            ) + {extra!r}\n            if self.dflash\n            else ()')


def _fused_decoder(text):
    # Bind the two measured compact tactics. Only the M16 down projection
    # accepts concatenated gate/up values; the other rows keep the stock path.
    text = gb10_projection.patch_decoder(text)
    text = _replace(text, '    dense = configs[source.shape[1], output.shape[1]]\n'
                          '    plan = BlockscaledConfig(mode="quantized", dense_config=dense)', '''    shape = (weight.in_features, weight.out_features)
    fuse = kwargs.get("source_activation") == "swiglu_bf16"
    plan = BlockscaledConfig(mode="quantized", dense_config=configs[shape], fuse_swiglu=fuse)''')
    text = _replace(text, '        self.down_proj = _mlp_projection(\n            scratch.mlp_act,', '''        self.fuse = scratch.mlp_act.shape[0] == 16
        self.down_proj = _mlp_projection(
            scratch.mlp_gate_up if self.fuse else scratch.mlp_act,
'''.rstrip())
    text = _replace(text, '            name=name + ".down_proj",', '''            name=name + ".down_proj",
            source_activation="swiglu_bf16" if self.fuse else "identity",''')
    return _replace(text, '''        gate, up = projected.chunk(2, dim=-1)
        act = (F.silu(gate) * up).contiguous()''', '''        if self.fuse:
            act = projected
        else:
            gate, up = projected.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()''')


def build(kind, site, stage):
    source, target = site / 'hyperflare_recipes', stage / 'hyperflare_recipes'
    single_user.build('window' if kind == 'verify' else 'solo', source, target)
    if kind == 'verify':
        gb10_projection.stage_kernel(site, stage)
        for name, patch in (('decoder.py', _fused_decoder), ('bootstrap.py', _short_rounds)):
            (target / GLIMMER / name).write_text(patch((source / GLIMMER / name).read_text()))
    elif kind == 'hidden':
        import draft_adapter
        path = GLIMMER / 'draft_weights.py'
        (target / path).write_text(draft_adapter.patch_weights((source / path).read_text(), TOOLS / 'hidden.json'))
    else:
        raise ValueError(f'unknown verification experiment: {kind!r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('_export',))
    parser.add_argument('kind', choices=INPUTS)
    parser.add_argument('state', type=Path)
    parser.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    state, kind = args.state, args.kind
    experimental._private_state(state)
    site = experimental._managed_site()
    identity(kind)
    tuned.seed_decisions(state, state / 'kernels/experimental' / experimental._tag(kind))
    with tempfile.TemporaryDirectory(dir=state, prefix='.depth-') as staging:
        build(kind, site, Path(staging))
        sys.path.insert(0, staging)
        try:
            return experimental._export(kind, state, args.args)
        finally:
            sys.path.remove(staging)


if __name__ == '__main__':
    raise SystemExit(main())
