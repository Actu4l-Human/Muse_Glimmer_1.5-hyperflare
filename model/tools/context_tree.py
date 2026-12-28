"""Choose a linear path or confidence-ranked leaves from already committed history."""


MIN_BUDGET = 192


def use_tree(budget, generated, draft_offset):
    # Each M16 proposal advances the independent draft RNG by 4 * 15. Count
    # full-width equivalents, not target RNG draws, prompts or accepted leaves.
    # Subtract prefill's first sampled token. No decision reads the next draw.
    per_round = 4 * 15
    return ((budget >= MIN_BUDGET) & (draft_offset >= 8 * per_round)
            & ((generated - 1) * per_round < 4 * draft_offset))


def build(site, stage):
    import shutil
    import branches
    from single_user import _replace, GLIMMER, TOOLS

    branches.build('tree-verify', site, stage)
    components = stage / 'hyperflare_recipes/components'
    shutil.copyfile(TOOLS / 'context_tree.py', components / 'context_tree.py')
    sampler = components / 'tree_sampling.py'
    text = _replace(sampler.read_text(), 'from .branch_policy import rank_branches, allow_reroute',
                    'from .branch_policy import rank_branches, allow_reroute\nfrom .context_tree import use_tree')
    text = _replace(text, '    nodes = torch.empty_like(m.token_ids)', '''    neutral = neutral & use_tree(requests.max_new_tokens.index_select(0, safe),
                                 requests.generated_tokens.index_select(0, safe), proposal.base_offset)
    nodes = torch.empty_like(m.token_ids)''')
    sampler.write_text(text)

    # A leaf is the only off-chain ancestor of its own query. Give each CTA
    # one candidate (16 query heads per KV head), and put that leaf in the
    # same reduction column it will occupy after compaction. Masking columns
    # alone is not enough: moving a nonzero term can change BF16 attention.
    kernel = stage / 'hyperflare_recipes' / GLIMMER / 'tree_attention_kernel.py'
    text = _replace(kernel.read_text(), '_Q_TILE = 32', '_Q_TILE = 16')
    text = _replace(text, '    # One CTA works on 2 candidate rows x 16 query heads for a single KV head.',
                    '    # One CTA works on one candidate and the 16 query heads for one KV head.')
    text = _replace(text, '            node = tl.arange(0, 16)', '''            node = tl.arange(0, 16)
            row = tl.program_id(0)
            logical = tl.load(Depths + row)
            # Swap the leaf and the masked-out primary child (identity on the chain).
            node = tl.where(node == logical, row, tl.where(node == row, logical, node))''')
    kernel.write_text(text)
