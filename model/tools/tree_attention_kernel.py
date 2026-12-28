"""BF16 tree attention for one width-16 Muse-Glimmer target verify graph."""

import torch
import triton
import triton.language as tl


_WIDTH = 16
_HEADS = 32
_KV_HEADS = 2
_DIM = 128
_PAGE = 128
_WINDOW = 2048
_ROWS = _WIDTH * _HEADS
_SPLITS = 8
_Q_TILE = 32
_K_TILE = 64
_SCALE_LOG2 = _DIM**-0.5 * 1.4426950408889634


@triton.jit
def _partition(Starts, Lengths, Table, RING: tl.constexpr, CAPACITY: tl.constexpr,
               TABLE_WIDTH: tl.constexpr, TILE: tl.constexpr, SPLITS: tl.constexpr):
    start = tl.load(Starts)
    count = tl.load(Lengths)
    valid = (count > 0) & (count <= 16) & (start >= 0)
    if RING:
        state = tl.load(Table)
        valid &= (state > 0) & (state < CAPACITY)
        prefix = tl.minimum(start, 2047)
    else:
        state = tl.full((), 0, tl.int64)
        valid &= start <= TABLE_WIDTH * 128
        prefix = start
    prefix = tl.where(valid, prefix, 0).to(tl.int32)
    tiles = tl.cdiv(prefix, TILE)
    # Avoid partials/merge work for short prompts; longer histories spread over CTAs.
    per_split = tl.maximum(2, tl.cdiv(tiles, SPLITS))
    active = tl.maximum(1, tl.cdiv(tiles, per_split))
    return start, tl.where(valid, count, 0), state, prefix, per_split, active


@triton.jit
def _update(q, k, v, visible, mx, den, acc, SCALE: tl.constexpr):
    scores = tl.where(visible, tl.dot(q, tl.trans(k)) * SCALE, -float('inf'))
    next_mx = tl.maximum(mx, tl.max(scores, 1))
    # An empty tile or split has zero mass, including when an entire row is padding.
    center = tl.where(next_mx == -float('inf'), 0.0, next_mx)
    p = tl.exp2(scores - center[:, None])
    alpha = tl.exp2(mx - center)
    acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:, None])
    return next_mx, den * alpha + tl.sum(p, 1), acc


@triton.jit
def _tree_attention(
    Query, Key, Value, HistoryK, HistoryV, Starts, Lengths, Table, Masks, Depths,
    Output, Scratch,
    HK: tl.constexpr, HV: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    RING: tl.constexpr, CAPACITY: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    BQ: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr, SCALE: tl.constexpr,
):
    # One CTA works on 2 candidate rows x 16 query heads for a single KV head.
    split = tl.program_id(1)
    start, count, state, prefix, per_split, active = _partition(
        Starts, Lengths, Table, RING, CAPACITY, TABLE_WIDTH, BK, SPLITS,
    )
    kv_head = tl.program_id(2)
    base = tl.program_id(0) * BQ
    group_row = base + tl.arange(0, BQ)
    candidate = group_row // 16
    q_head = kv_head * 16 + group_row % 16
    q_row = candidate * 32 + q_head
    dim = tl.arange(0, 128)
    if split < active and base // 16 < count:
        bits = tl.load(Masks + candidate)
        depth = tl.load(Depths + candidate)
        q_live = (candidate < count) & ((bits & (1 << candidate)) != 0) & (depth >= 0) & (depth < count)
        q = tl.load(Query + q_row[:, None] * 128 + dim[None, :], q_live[:, None], 0.0)
        mx = tl.full((BQ,), -float('inf'), tl.float32)
        den = tl.full((BQ,), 0.0, tl.float32)
        acc = tl.full((BQ, 128), 0.0, tl.float32)

        old = tl.arange(0, BK)
        for tile in range(split * per_split, tl.minimum((split + 1) * per_split, tl.cdiv(prefix, BK))):
            token = tile * BK + old
            valid = token < prefix
            if RING:
                physical = ((start & 2047).to(tl.int32) - prefix + token) & 2047
                kp = HistoryK + state * HK[0] + (physical * HK[1])[:, None] + (kv_head * HK[2] + dim * HK[3])[None, :]
                vp = HistoryV + state * HV[0] + (physical * HV[1])[:, None] + (kv_head * HV[2] + dim * HV[3])[None, :]
                # Window includes self; later logical siblings share the same cutoff.
                visible = token[None, :] >= (prefix + depth - 2047)[:, None]
            else:
                page = tl.load(Table + (token // 128) * TABLE_STRIDE, valid, -1).to(tl.int64)
                valid &= (page >= 0) & (page < CAPACITY)
                physical = token % 128
                kp = HistoryK + (page * HK[0] + physical * HK[1])[:, None] + (kv_head * HK[2] + dim * HK[3])[None, :]
                vp = HistoryV + (page * HV[0] + physical * HV[1])[:, None] + (kv_head * HV[2] + dim * HV[3])[None, :]
                visible = tl.full((BQ, BK), True, tl.int1)
            k = tl.load(kp, valid[:, None], 0.0)
            v = tl.load(vp, valid[:, None], 0.0)
            visible &= q_live[:, None] & valid[None, :]
            mx, den, acc = _update(q, k, v, visible, mx, den, acc, SCALE)

        # Only split zero reads the private proposal K/V. No history is written.
        if split == 0:
            node = tl.arange(0, 16)
            node_bits = tl.load(Masks + node)
            node_depth = tl.load(Depths + node)
            live = (node < count) & ((node_bits & (1 << node)) != 0) & (node_depth >= 0) & (node_depth < count)
            address = (node * 2 + kv_head)[:, None] * 128 + dim[None, :]
            k = tl.load(Key + address, live[:, None], 0.0)
            v = tl.load(Value + address, live[:, None], 0.0)
            visible = q_live[:, None] & live[None, :] & ((bits[:, None] & (1 << node[None, :])) != 0)
            mx, den, acc = _update(q, k, v, visible, mx, den, acc, SCALE)

        if active == 1:
            result = acc / tl.where(den > 0.0, den, 1.0)[:, None]
            tl.store(Output + q_row[:, None] * 128 + dim[None, :], result)
        else:
            part_row = split * 512 + q_row
            stats = Scratch + SPLITS * 512 * 128
            tl.store(Scratch + part_row[:, None] * 128 + dim[None, :], acc)
            tl.store(stats + part_row, mx)
            tl.store(stats + SPLITS * 512 + part_row, den)
    elif split == 0 and active == 1:
        tl.store(Output + q_row[:, None] * 128 + dim[None, :], 0.0)


@triton.jit
def _merge_tree_partials(
    Starts, Lengths, Table, Scratch, Output,
    RING: tl.constexpr, CAPACITY: tl.constexpr, TABLE_WIDTH: tl.constexpr,
    BK: tl.constexpr, SPLITS: tl.constexpr, ROW_TILE: tl.constexpr,
):
    _, count, _, _, _, active = _partition(Starts, Lengths, Table, RING, CAPACITY, TABLE_WIDTH, BK, SPLITS)
    if active > 1:
        part = tl.arange(0, SPLITS)
        row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
        dim = tl.arange(0, 128)
        base = part[:, None] * 512 + row[None, :]
        valid = (part[:, None] < active) & (row[None, :] < count * 32)
        stats = Scratch + SPLITS * 512 * 128
        mx = tl.load(stats + base, valid, -float('inf'))
        den = tl.load(stats + SPLITS * 512 + base, valid, 0.0)
        best = tl.max(mx, 0)
        weight = tl.exp2(mx - tl.where(best == -float('inf'), 0.0, best)[None, :])
        total = tl.sum(den * weight, 0)
        partial = tl.load(Scratch + base[:, :, None] * 128 + dim[None, None, :], valid[:, :, None], 0.0)
        acc = tl.sum(partial * weight[:, :, None], 0)
        result = acc / tl.where(total > 0.0, total, 1.0)[:, None]
        tl.store(Output + row[:, None] * 128 + dim[None, :], result)


@torch.library.custom_op('glimmer_experiment::tree_attention', mutates_args=(), device_types='cuda')
def _attend(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    history_key: torch.Tensor, history_value: torch.Tensor,
    starts: torch.Tensor, lengths: torch.Tensor, table: torch.Tensor,
    masks: torch.Tensor, depths: torch.Tensor, ring: bool,
) -> torch.Tensor:
    output = torch.empty_like(query)
    scratch = torch.empty((_SPLITS * _ROWS * (_DIM + 2),), dtype=torch.float32, device=query.device)
    width = 0 if ring else table.shape[1]
    capacity = history_key.shape[0]
    _tree_attention[(_ROWS // (_Q_TILE * _KV_HEADS), _SPLITS, _KV_HEADS)](
        query, key, value, history_key, history_value, starts, lengths, table, masks, depths,
        output, scratch, history_key.stride(), history_value.stride(),
        0 if ring else table.stride(1), ring, capacity, width, _Q_TILE, _K_TILE, _SPLITS, _SCALE_LOG2,
        num_warps=4,
    )
    _merge_tree_partials[(_ROWS // 4,)](
        starts, lengths, table, scratch, output, ring, capacity, width, _K_TILE, _SPLITS, 4,
        num_warps=4,
    )
    return output


@_attend.register_fake
def _attend_fake(query, key, value, history_key, history_value, starts, lengths, table, masks, depths, ring):
    return torch.empty_like(query)


def attend_tree(query, key, value, history_key, history_value, m, window):
    """Apply ancestor masks to private candidates plus the live, read-only prefix."""
    ring = window == _WINDOW
    cache_shape = (_WINDOW, _KV_HEADS, _DIM) if ring else (_PAGE, _KV_HEADS, _DIM)
    device = query.device
    if (
        window not in (-1, _WINDOW)
        or device.type != 'cuda'
        or query.shape != (_WIDTH, _HEADS, _DIM)
        or key.shape != (_WIDTH, _KV_HEADS, _DIM)
        or value.shape != key.shape
        or history_key.shape != history_value.shape
        or history_key.shape[1:] != cache_shape
        or history_key.shape[0] == 0
        or not all(t.dtype == torch.bfloat16 and t.device == device and t.layout == torch.strided
                   for t in (query, key, value, history_key, history_value))
        or not all(t.is_contiguous() for t in (query, key, value))
    ):
        raise ValueError('Glimmer tree attention requires CUDA BF16 16x32x128 Q, 16x2x128 KV, and pinned history geometry')
    for tensor, shape, dtype in (
        (m.starts, (1,), torch.int64), (m.lengths, (1,), torch.int32),
        (m.tree_mask, (_WIDTH,), torch.int32), (m.tree_depth, (_WIDTH,), torch.int32),
    ):
        if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != device
                or tensor.layout != torch.strided or not tensor.is_contiguous()):
            raise ValueError('Glimmer tree attention requires contiguous single-request starts/lengths and int32[16] masks/depths')
    table = m.state_rows if ring else m.page_table
    if table.device != device or table.layout != torch.strided or (
        (table.shape != (1,) or table.dtype != torch.int64) if ring else
        (table.ndim != 2 or table.shape[0] != 1 or not 0 < table.shape[1] < 2**24 or table.dtype != torch.int32)
    ):
        raise ValueError('Glimmer tree attention requires one int64 state row or one int32 page-table row')
    return _attend(query, key, value, history_key, history_value, m.starts, m.lengths, table, m.tree_mask, m.tree_depth, ring)
