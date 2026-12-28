"""Stage the pinned single-lane DFlash2 tree without changing other graph shapes."""
from pathlib import Path
import shutil

import single_user
from single_user import GLIMMER, TOOLS, _replace


INPUTS = ('tree_verify.py', 'tree_sampling.py', 'tree_attention.py', 'tree_attention_kernel.py')


def _metadata(text):
    return _replace(text, '''    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)''', '''    max_query_tokens: int
    rotary_positions: torch.Tensor | None = None
    steering_scale: torch.Tensor | None = field(default=None, kw_only=True)
    tree_mask: torch.Tensor | None = field(default=None, kw_only=True)
    tree_depth: torch.Tensor | None = field(default=None, kw_only=True)''')


def _round(text):
    text = _replace(text, 'from dataclasses import dataclass\n', '''from dataclasses import dataclass, replace
from .tree_sampling import plan_tree, finish_tree, compact_path
''')
    text = _replace(text, '        gd = getattr(target, "grammar_delivery", None)', '''        tree = self.sparse_verification and b == 1 and w == 16 and self.target_token_capacity == 16
        if tree:
            metadata, main_limit, tree_seed = plan_tree(metadata, proposal, o.requests, row_slots)
        gd = getattr(target, "grammar_delivery", None)''')
    text = _replace(text, '''                draft_valid=proposal.valid,
                target_valid=target_valid,
                **limit_kwargs,
            )''', '''                draft_valid=proposal.valid,
                target_valid=target_valid,
                **({"token_limits": main_limit} if tree else limit_kwargs),
            )
            if tree:
                if early is not None or pending_context is not None or pending_context_main is not None:
                    raise ValueError("tree verification requires path selection before draft context projection")
                acceptance, path = finish_tree(
                    metadata, proposal, acceptance, main_limit, tree_seed,
                    target_ids, target_probs, target_valid,
                )
                inputs, hidden, logits, auxiliary, records = compact_path(
                    path, metadata.token_ids, hidden, logits, auxiliary, records,
                )
                proposal = replace(proposal, candidates=inputs)''')
    return text


def build(site, stage):
    import tree_attention
    source, target = site / 'hyperflare_recipes', stage / 'hyperflare_recipes'
    single_user.build('solo', source, target)
    components = Path('components')
    # The async worker evaluates only the primary chain. An all-ones mask
    # there is indistinguishable from an unconstrained request, even when a
    # side branch would activate a constraint. Use Helios' synchronous path:
    # constrained requests get a single token, never a speculative bonus.
    path = GLIMMER / 'bootstrap.py'
    bootstrap = _replace((source / path).read_text(),
                         'from hyperflare_recipes.components.grammar_delivery import attach_recipe_grammar_delivery\n', '')
    (target / path).write_text(_replace(bootstrap, '''        grammar_delivery = attach_recipe_grammar_delivery(
            requests, config, completion, frame=frame, shard=shard
        )''', '        grammar_delivery = None'))
    for path, patch in ((components / 'paged_batch.py', _metadata), (components / 'parallel_draft.py', _round),
                        (GLIMMER / 'attention.py', tree_attention.patch)):
        (target / path).write_text(patch((source / path).read_text()))
    shutil.copyfile(TOOLS / 'tree_sampling.py', target / components / 'tree_sampling.py')
    shutil.copyfile(TOOLS / 'tree_attention_kernel.py', target / GLIMMER / 'tree_attention_kernel.py')
