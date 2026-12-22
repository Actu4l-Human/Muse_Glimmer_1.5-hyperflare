"""Staged GB10 tree and streaming experiments, independent of existing core identities."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))

import depth
import experimental
from single_user import GLIMMER, TOOLS, _replace
import tree_verify
import tuned


ASYNC = ('tree-async', 'tree-verify')
TREES = ('tree-adaptive', *ASYNC)
PROFILES = (*TREES, 'stream')


def identity(kind):
    if kind == 'stream':
        import stream_w4a16
        inputs = stream_w4a16.INPUTS
    elif kind in TREES:
        inputs = (*tree_verify.INPUTS, 'branch_policy.py')
        if kind == 'tree-verify':
            inputs += ('depth.py', *depth.INPUTS['verify'])
    else:
        raise ValueError(f'unknown GB10 experiment {kind!r}')
    files = ('branches.py', 'tuned.py', 'single_user.py', *inputs)
    hashes = {name: experimental._digest(TOOLS / name) for name in files}
    experimental._CHANGES[kind] = dict(overlay_inputs=hashes)
    return experimental.identity(kind)


def command(kind, ignition, args, state, **options):
    identity(kind)
    argv = experimental.command(kind, ignition, args, state, **options)
    argv[2] = str(TOOLS / 'branches.py')
    return argv


def core_cache(kind, state):
    identity(kind)
    return experimental.core_cache(kind, state)


def _sampler(text, asynchronous):
    imports = 'from .branch_policy import rank_branches' + (', allow_reroute' if asynchronous else '')
    text = _replace(text, 'import triton.language as tl', 'import triton.language as tl\n' + imports)
    text = _replace(text, '''    # Hedge the first four uncertain predictions among the first eight. Only
    # remove late rows, after all decisions used to choose the prefix length.
''', '')
    text = _replace(text, '''    eligible = (length == 16) & (tl.load(Neutral) != 0) & (tl.max(other, 1) >= 0.02)
    rank = tl.cumsum(eligible.to(tl.int32), 0)
    use = eligible & (rank <= 4)''', '''    use, rank = rank_branches(parent, q, other, (length == 16) & (tl.load(Neutral) != 0))''')
    if not asynchronous:
        return text
    text = _replace(text, '''    if requests.grammar_delivery is not None:
        raise ValueError('tree verification requires synchronous grammar delivery')''', '''    delivery = requests.grammar_delivery
    if delivery is None or delivery.mask_words <= (requests.vocab_size + 31) // 32:
        raise ValueError('async tree requires padded grammar masks')''')
    text = _replace(text, 'limit, seed, ids, probabilities, valid):', 'limit, seed, ids, probabilities, valid, delivery):')
    return _replace(text, '        acceptance.valid, acceptance.accepted_drafts, acceptance.token_ids,',
                    '        allow_reroute(acceptance.valid, delivery), acceptance.accepted_drafts, acceptance.token_ids,')


def build(kind, site, stage):
    if kind == 'stream':
        import stream_w4a16
        stream_w4a16.build(site, stage)
        return
    if kind not in TREES:
        raise ValueError(f'unknown GB10 experiment {kind!r}')
    tree_verify.build(site, stage)
    source = site / 'hyperflare_recipes' / GLIMMER
    target = stage / 'hyperflare_recipes'
    components = target / 'components'
    sampler = components / 'tree_sampling.py'
    sampler.write_text(_sampler(sampler.read_text(), kind in ASYNC))
    shutil.copyfile(TOOLS / 'branch_policy.py', components / 'branch_policy.py')
    if kind in ASYNC:
        # Restore the stock publish/wait/commit cycle. Only allocation and
        # post-wait path choice differ from the primary-chain implementation.
        bootstrap = _replace((source / 'bootstrap.py').read_text(),
                             'from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery',
                             'from hyperflare_recipes.components.branch_policy import attach_tree_grammar as attach_recipe_grammar_delivery')
        parallel = components / 'parallel_draft.py'
        text = _replace(parallel.read_text(), '                    target_ids, target_probs, target_valid,\n                )',
                        '                    target_ids, target_probs, target_valid, gd,\n                )')
        parallel.write_text(text)
        if kind == 'tree-verify':
            import gb10_projection
            import live_window
            bootstrap = depth._short_rounds(bootstrap)
            gb10_projection.stage_kernel(site, stage)
            glimmer = target / GLIMMER
            (glimmer / 'decoder.py').write_text(depth._fused_decoder((source / 'decoder.py').read_text()))
            # Tree attention owns its private rows. Only the non-tree verification
            # shapes may use the linear window staging kernel.
            attention = glimmer / 'attention.py'
            attention.write_text(live_window.patch(attention.read_text()))
            shutil.copyfile(TOOLS / 'live_window_kernel.py', glimmer / 'live_window_kernel.py')
        (target / GLIMMER / 'bootstrap.py').write_text(bootstrap)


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
    with tempfile.TemporaryDirectory(dir=state, prefix='.gb10-') as stage:
        build(kind, site, Path(stage))
        sys.path.insert(0, stage)
        try:
            return experimental._export(kind, state, args.args)
        finally:
            sys.path.remove(stage)


if __name__ == '__main__':
    raise SystemExit(main())
