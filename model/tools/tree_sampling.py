"""Single-lane stochastic DFlash2 tree: native first coupling, shared-noise residual hedge."""
from dataclasses import replace

import torch
import triton
import triton.language as tl


@triton.jit
def _race(seed, offset, ids, prob):
    # A Gumbel-max draw written as an exponential race. Counter bands never
    # overlap for Glimmer's 202048 IDs. The draft offset advances by 60 per
    # full graph, including a rejection at the root. No process-global RNG.
    counter = offset.to(tl.int64) * 262144 + ids.to(tl.int64)
    u = tl.maximum(tl.rand(seed ^ 0x474C494D54524545, counter), 2.3283064365386963e-10)
    return tl.where(prob > 0, prob / -tl.log(u), 0.)


@triton.jit
def _plan(Tokens, Length, Qids, Q, Seed, Offset, Neutral, Nodes, Depth, Mask, Limit,
          SUPPORT: tl.constexpr, BLOCK: tl.constexpr):
    # Hedge the first four uncertain predictions among the first eight. Only
    # remove late rows, after all decisions used to choose the prefix length.
    parent = tl.arange(0, 8)
    col = tl.arange(0, BLOCK)
    pos = parent[:, None] * SUPPORT + col[None, :]
    ids = tl.load(Qids + pos, col[None, :] < SUPPORT, other=0)
    q = tl.load(Q + pos, col[None, :] < SUPPORT, other=0.)
    main = tl.load(Tokens + parent + 1)
    other = tl.where(ids != main[:, None], q, 0.)
    length = tl.load(Length)
    eligible = (length == 16) & (tl.load(Neutral) != 0) & (tl.max(other, 1) >= 0.02)
    rank = tl.cumsum(eligible.to(tl.int32), 0)
    use = eligible & (rank <= 4)
    count = tl.sum(use.to(tl.int32), 0)
    tl.store(Limit, length - count)
    scores = _race(tl.load(Seed), tl.load(Offset) + parent[:, None], ids, other)
    winner = tl.argmax(scores, 1)
    alternate = tl.sum(tl.where(col[None, :] == winner[:, None], ids, 0), 1)
    row = tl.arange(0, 16)
    assigned = use[None, :] & (row[:, None] == (16 - rank[None, :]))
    branch = row >= 16 - count
    depth = tl.where(branch, tl.sum(tl.where(assigned, parent[None, :] + 1, 0), 1), row)
    token = tl.where(branch, tl.sum(tl.where(assigned, alternate[None, :], 0), 1), tl.load(Tokens + row))
    # A leaf attends to the primary path up to its parent, and to itself.
    ancestors = ((1 << depth) - 1) | (1 << row)
    tl.store(Nodes + row, token)
    tl.store(Depth + row, tl.where(row < length, depth, 0))
    tl.store(Mask + row, tl.where(row < length, ancestors, 0))


def plan_tree(m, proposal, requests, slots):
    safe = slots.long().clamp(0, requests.capacity - 1)
    seed = requests.seed.view(torch.int64).index_select(0, safe)
    params = requests.parameters.index_select(0, safe)
    # Match the signed-zero convention used by the sparse verifier's neutral path.
    bits = params.view(torch.int32)
    if requests.grammar_delivery is not None:
        raise ValueError('tree verification requires synchronous grammar delivery')
    neutral = ((params[:, 3] == 1) & (bits[:, 4] == 0) & (bits[:, 5] == 0)
               & (requests.grammar_enabled.index_select(0, safe) == 0))
    nodes = torch.empty_like(m.token_ids)
    depth = torch.empty_like(nodes, dtype=torch.int32)
    mask = torch.empty_like(depth)
    limit = torch.empty_like(m.lengths)
    support = proposal.support_ids.shape[-1]
    torch.library.wrap_triton(_plan)[(1,)](
        m.token_ids, m.lengths, proposal.support_ids.contiguous(), proposal.support_probabilities.contiguous(),
        seed, proposal.base_offset, neutral, nodes, depth, mask, limit,
        SUPPORT=support, BLOCK=triton.next_power_of_2(support), num_warps=1,
    )
    return replace(m, token_ids=nodes, tree_depth=depth, tree_mask=mask), limit, seed


@triton.jit
def _route(Nodes, Depth, Limit, Seed, Offset, Qids, Q, Pids, P, Pvalid,
           Valid, Accepted, Tokens, OutAccepted, OutTokens, Path,
           SUPPORT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.arange(0, 16)
    n = tl.load(Accepted)
    end = tl.load(Limit)
    emitted = tl.load(Tokens + row)
    path = row
    leaf = tl.max(tl.where((row >= end) & (tl.load(Depth + row) == n + 1), row, -1), 0)
    can_hedge = (tl.load(Valid) != 0) & (leaf >= 0) & (n < end - 1)
    if can_hedge:
        k = tl.arange(0, 64)
        j = tl.arange(0, BLOCK)
        ids = tl.load(Pids + n * 64 + k)
        p = tl.load(P + n * 64 + k)
        qids = tl.load(Qids + n * SUPPORT + j, j < SUPPORT, other=-1)
        q = tl.load(Q + n * SUPPORT + j, j < SUPPORT, other=0.)
        q_at_p = tl.sum(tl.where(ids[:, None] == qids[None, :], q[None, :], 0.), 1)
        residual = tl.maximum(p - q_at_p, 0.)
        # Native acceptance has already rejected x with probability 1-p(x)/q(x).
        # Replacing its final independent CDF draw by a race on the SAME residual
        # preserves p. Shared token-keyed noise couples this draw with the hedge.
        # Never choose between draws based on which one matches a leaf.
        if tl.sum(residual, 0) > 0.:
            seed = tl.load(Seed)
            offset = tl.load(Offset) + n
            chosen = tl.argmax(_race(seed, offset, ids, residual), 0)
            token = tl.sum(tl.where(k == chosen, ids, 0), 0)
            emitted = tl.where(row == n, token, emitted)
            # Never carry a grammar/header transition into an unmasked bonus.
            matched = (token == tl.load(Nodes + leaf)) & (token < 200000) & (tl.load(Pvalid + leaf) != 0)
            if matched:
                bonus_ids = tl.load(Pids + leaf * 64 + k)
                bonus_p = tl.load(P + leaf * 64 + k)
                winner = tl.argmax(_race(seed, offset + 8, bonus_ids, bonus_p), 0)
                bonus = tl.sum(tl.where(k == winner, bonus_ids, 0), 0)
                n += 1
                path = tl.where(row == n, leaf, path)
                emitted = tl.where(row == n, bonus, emitted)
    tl.store(OutAccepted, n)
    tl.store(OutTokens + row, emitted)
    tl.store(Path + row, path)


def finish_tree(m, proposal, acceptance, limit, seed, ids, probabilities, valid):
    if ids.shape != (1, 16, 64):
        raise ValueError('expected the pinned 16-row, top-64 sparse target')
    path = torch.empty_like(m.token_ids)
    accepted = torch.empty_like(acceptance.accepted_drafts)
    tokens = torch.empty_like(acceptance.token_ids)
    support = proposal.support_ids.shape[-1]
    torch.library.wrap_triton(_route)[(1,)](
        m.token_ids, m.tree_depth, limit, seed, proposal.base_offset, proposal.support_ids.contiguous(),
        proposal.support_probabilities.contiguous(), ids, probabilities, valid,
        acceptance.valid, acceptance.accepted_drafts, acceptance.token_ids, accepted, tokens, path,
        SUPPORT=support, BLOCK=triton.next_power_of_2(support), num_warps=1,
    )
    count = torch.where(acceptance.valid, accepted + 1, 0)
    # The original ratios describe only the primary branch. For a tree round
    # publish the observed prefix, as Helios does without a probability table.
    depth = torch.arange(15, device=path.device)
    observed = torch.where(depth < acceptance.offered_drafts[:, None], (depth < accepted[:, None]).float(), -1.)
    survival = torch.where(((limit < m.lengths) & acceptance.valid)[:, None], observed, acceptance.survival)
    return replace(acceptance, token_ids=tokens, proposed_count=count, accepted_drafts=accepted,
                   survival=survival), path


def compact_path(path, nodes, hidden, logits, auxiliary, records):
    # One permutation for *every* consumer. The native commit still enforces
    # generation, EOS, remaining budget and validity before exposing any state.
    inputs = nodes.index_select(0, path).view(1, 16)
    kv = [(key.index_select(0, path), value.index_select(0, path)) for key, value in records]
    return (inputs, hidden.index_select(0, path), logits.index_select(0, path),
            auxiliary.index_select(0, path), kv)
