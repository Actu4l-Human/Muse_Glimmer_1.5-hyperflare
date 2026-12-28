"""Confidence-based leaf budgeting and single-path grammar delivery for Glimmer."""
import triton
import triton.language as tl


@triton.jit
def rank_branches(parent, q, other, enabled):
    # Top probability estimates conditional acceptance. Never inspect the tail
    # we're deciding to drop: even four hedges leave the first 11 drafts intact.
    confidence = tl.maximum(tl.max(q, 1), 1.e-6)
    survival = tl.cumprod(confidence, 0)
    reach = survival / confidence
    value = reach * tl.max(other, 1)
    # Stable descending rank, breaking exact ties in favor of earlier parents.
    better = (value[None, :] > value[:, None]) | (
        (value[None, :] == value[:, None]) & (parent[None, :] < parent[:, None]))
    rank = 1 + tl.sum(better.to(tl.int32), 1)
    # The r-th leaf costs draft 16-r. Extrapolate the first eight positions'
    # geometric mean confidence, not a fixed rejection rate, to that depth.
    log_survival = tl.log2(tl.maximum(tl.min(survival, 0), 1.e-12))
    cost = tl.exp2(log_survival * ((16 - rank) * .125))
    use = enabled & (rank <= 4) & (value > tl.maximum(cost, .02))
    return use, rank


def attach_tree_grammar(requests, config, completion, *, frame, shard):
    from ignition.components.grammar_delivery import GrammarDeliveryState
    from .grammar_delivery import grammar_delivery_enabled, recipe_max_packed_rows

    if not grammar_delivery_enabled(shard=shard):
        raise ValueError('asynchronous tree verification requires a single rank')
    # Helios 0.7.7 zero-fills mask words outside the vocabulary. Its -1 row
    # index ordinarily means either no parser OR a parser allowing every ID.
    # One unused word makes even an all-allowed parser mask nontrivial. Asking
    # for a wider stride does not add IDs to the model or alter any legal bit.
    state = GrammarDeliveryState.allocate(
        requests.generation.device, capacity=requests.capacity,
        max_packed_rows=recipe_max_packed_rows(requests.capacity, config),
        vocab_size=requests.vocab_size, mask_words=(requests.vocab_size + 31) // 32 + 1,
        commit_token_capacity=int(completion.token_capacity), frame=frame,
    )
    return requests.attach_grammar_delivery(state)


def allow_reroute(valid, delivery):
    # Called after the target sampler's external readiness wait. The single
    # 16-row lane starts at packed row zero. Only the primary chain went to
    # the parser: never reuse its mask for a sibling's bonus or replace the
    # verifier's masked residual. Mask index 0 is a real mask, not a sentinel.
    return valid & (delivery.row_mask_index[:16] == -1).all()
