"""Fused BF16 Q/K normalization and KV staging or writing for Glimmer verify."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


_WINDOW = 2048
_PAGE = 128
_MAX_TOKENS = 16
_Q = (32, 128)
_KV = (2, 128)
_STAGED = (triton.cdiv(_WINDOW + _MAX_TOKENS, _PAGE), _PAGE, *_KV)


@triton.jit
def _bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _normalize(ptr, token, head, ROW_STRIDE: tl.constexpr, EPS: tl.constexpr,
               SCALE: tl.constexpr, HEADS: tl.constexpr, ROTARY: tl.constexpr,
               Positions, Inverse, PS: tl.constexpr, IS: tl.constexpr):
    d = tl.arange(0, 128)[None, :]
    x = tl.load(ptr + token * ROW_STRIDE + head[:, None] * 128 + d).to(tl.float32)
    # ATen adds four neighboring squares per lane and uses descending
    # shuffle offsets. Express the order independently of Triton's chosen
    # layout, which can otherwise group Q and K reductions differently.
    even, odd = tl.split(tl.reshape(x * x, (HEADS, 64, 2)))
    s0, s2 = tl.split(tl.reshape(even, (HEADS, 32, 2)))
    s1, s3 = tl.split(tl.reshape(odd, (HEADS, 32, 2)))
    total = ((s0 + s1) + s2) + s3
    for i in tl.static_range(5):
        lo, hi = tl.split(tl.permute(tl.reshape(total, (HEADS, 2, 16 >> i)), (0, 2, 1)))
        total = lo + hi
    rstd = libdevice.rsqrt(total * (1.0 / 128) + EPS)
    n = _bf16(x * rstd)
    if SCALE != 1.0:
        n = _bf16(n * SCALE)
    if ROTARY:
        # Glimmer rotates split halves and rounds the phases, both products,
        # and the sum to BF16 separately. Do not contract these operations.
        pair = tl.arange(0, 64)
        pos = tl.maximum(tl.load(Positions + token * PS), 0).to(tl.float32)
        phase = pos * tl.load(Inverse + pair * IS)
        cos = _bf16(libdevice.cos(phase))[None, :]
        sin = _bf16(libdevice.sin(phase))[None, :]
        left, right = tl.split(tl.permute(tl.reshape(n, (HEADS, 2, 64)), (0, 2, 1)))
        a = _bf16(left * cos) + _bf16(-right * sin)
        b = _bf16(right * cos) + _bf16(left * sin)
        return tl.reshape(tl.permute(tl.join(a, b), (0, 2, 1)), (HEADS, 128)).to(tl.bfloat16)
    return n.to(tl.bfloat16)


@triton.jit
def _verify_norm_rope_stage(
    Q, K, V, HistoryK, HistoryV, Starts, Counts, States, Cu, Positions, Inverse,
    QOut, KOut, VOut, StageK, StageV, Lengths,
    QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
    HKS: tl.constexpr, HVS: tl.constexpr, CS: tl.constexpr, PS: tl.constexpr, IS: tl.constexpr,
    TOKENS: tl.constexpr, STATE_ROWS: tl.constexpr, EPS: tl.constexpr, SCALE: tl.constexpr,
    Q_GROUP: tl.constexpr, WINDOW: tl.constexpr, PAGE: tl.constexpr, BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    q_groups: tl.constexpr = 32 // Q_GROUP
    if program < TOKENS * q_groups:
        token = program // q_groups
        head = program % q_groups * Q_GROUP + tl.arange(0, Q_GROUP)
        q = _normalize(Q, token, head, QS, EPS, SCALE, Q_GROUP, True, Positions, Inverse, PS, IS)
        tl.store(QOut + (token * 32 + head[:, None]) * 128 + tl.arange(0, 128)[None, :], q)
    else:
        start = tl.load(Starts)
        count = tl.load(Counts)
        state = tl.load(States)
        begin = tl.load(Cu)
        end = tl.load(Cu + CS)
        valid = (start >= 0) & (state > 0) & (state < STATE_ROWS) & (count > 0)
        valid = valid & (begin >= 0) & (end > begin) & (end <= TOKENS) & (end - begin == count)
        prefix = tl.minimum(start, WINDOW).to(tl.int32)
        length = tl.where(valid, prefix + count, 0)
        tail = program - TOKENS * q_groups
        if tail < TOKENS:
            token = tail
            head = tl.arange(0, 2)
            col = head[:, None] * 128 + tl.arange(0, 128)[None, :]
            key = _normalize(K, token, head, KS, EPS, 1.0, 2, True, Positions, Inverse, PS, IS)
            value = tl.load(V + token * VS + col)
            # Retain the stock accepted-prefix commit operands. Only the
            # private attention pages are updated here, never the ring.
            tl.store(KOut + token * 256 + col, key)
            tl.store(VOut + token * 256 + col, value)
            if valid & (token >= begin) & (token < end):
                slot = prefix + token - begin
                tl.store(StageK + slot * 256 + col, key)
                tl.store(StageV + slot * 256 + col, value)
            if token == 0:
                tl.store(Lengths, length)
        else:
            # Independent CTAs copy visible history and zero the tail of the
            # last page (TMA may load masked lanes). Candidate CTAs own the
            # intervening slots; no cross-CTA synchronization is needed.
            first = (tail - TOKENS) * BLOCK
            if first < tl.cdiv(length, PAGE) * PAGE:
                slot = first + tl.arange(0, BLOCK)
                col = tl.arange(0, 256)
                prev = slot < prefix
                ring = ((start & (WINDOW - 1)).to(tl.int32) - prefix + slot) & (WINDOW - 1)
                key = tl.load(HistoryK + state * HKS + ring[:, None] * 256 + col[None, :], prev[:, None], 0)
                value = tl.load(HistoryV + state * HVS + ring[:, None] * 256 + col[None, :], prev[:, None], 0)
                store = (prev | (slot >= length))[:, None]
                address = slot[:, None] * 256 + col[None, :]
                tl.store(StageK + address, key, store)
                tl.store(StageV + address, value, store)


@triton.jit
def _verify_norm_paged_write(
    Q, K, V, Positions, TokenPages, Starts, Counts, QOut, CacheK, CacheV, Lengths,
    QS: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr, PS: tl.constexpr,
    TS0: tl.constexpr, TS1: tl.constexpr, COLUMNS: tl.constexpr, PAGES: tl.constexpr,
    EPS: tl.constexpr, SCALE: tl.constexpr, Q_GROUP: tl.constexpr, PAGE: tl.constexpr,
):
    program = tl.program_id(0)
    groups: tl.constexpr = 32 // Q_GROUP + 1
    token = program // groups
    group = program % groups
    if group < groups - 1:
        head = group * Q_GROUP + tl.arange(0, Q_GROUP)
        q = _normalize(Q, token, head, QS, EPS, SCALE, Q_GROUP, False, None, None, 0, 0)
        tl.store(QOut + (token * 32 + head[:, None]) * 128 + tl.arange(0, 128)[None, :], q)
    else:
        # Absolute position selects a destination only; global Q/K never rotate.
        pos = tl.load(Positions + token * PS)
        column = tl.minimum(tl.maximum(pos, 0) // PAGE, COLUMNS - 1)
        page = tl.load(TokenPages + token * TS0 + column * TS1, pos >= 0, -1).to(tl.int64)
        if (pos >= 0) & (page >= 0) & (page < PAGES):
            slot = page * PAGE + pos % PAGE
            head = tl.arange(0, 2)
            col = head[:, None] * 128 + tl.arange(0, 128)[None, :]
            key = _normalize(K, token, head, KS, EPS, 1.0, 2, False, None, None, 0, 0)
            value = tl.load(V + token * VS + col)
            tl.store(CacheK + slot * 256 + col, key)
            tl.store(CacheV + slot * 256 + col, value)
        if token == 0:
            count = tl.load(Counts)
            start = tl.load(Starts)
            tl.store(Lengths, tl.where(count > 0, start + count, 0).to(tl.int32))


@torch.library.custom_op(
    'glimmer_experiment::verify_norm_rope_stage', device_types='cuda',
    mutates_args=('q_out', 'k_out', 'v_out', 'stage_k', 'stage_v', 'lengths'),
)
def _stage(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, history_k: torch.Tensor, history_v: torch.Tensor,
    starts: torch.Tensor, counts: torch.Tensor, states: torch.Tensor, cu: torch.Tensor,
    positions: torch.Tensor, inverse: torch.Tensor, q_out: torch.Tensor, k_out: torch.Tensor,
    v_out: torch.Tensor, stage_k: torch.Tensor, stage_v: torch.Tensor, lengths: torch.Tensor,
    eps: float, scale: float,
) -> None:
    tokens, group, block = q.shape[0], 4, 16
    _verify_norm_rope_stage[(tokens * (32 // group + 1) + _STAGED[0] * _PAGE // block,)](
        q, k, v, history_k, history_v, starts, counts, states, cu, positions, inverse,
        q_out, k_out, v_out, stage_k, stage_v, lengths,
        q.stride(0), k.stride(0), v.stride(0), history_k.stride(0), history_v.stride(0),
        cu.stride(0), positions.stride(0), inverse.stride(0), tokens, history_k.shape[0], eps, scale,
        group, _WINDOW, _PAGE, block, num_warps=4, enable_fp_fusion=False,
    )


@_stage.register_fake
def _stage_fake(q, k, v, history_k, history_v, starts, counts, states, cu, positions, inverse,
                q_out, k_out, v_out, stage_k, stage_v, lengths, eps, scale):
    return None


@torch.library.custom_op(
    'glimmer_experiment::verify_norm_paged_write', device_types='cuda',
    mutates_args=('q_out', 'cache_k', 'cache_v', 'lengths'),
)
def _write(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, positions: torch.Tensor, token_pages: torch.Tensor,
    starts: torch.Tensor, counts: torch.Tensor, q_out: torch.Tensor, cache_k: torch.Tensor,
    cache_v: torch.Tensor, lengths: torch.Tensor, eps: float, scale: float,
) -> None:
    group = 4
    _verify_norm_paged_write[(q.shape[0] * (32 // group + 1),)](
        q, k, v, positions, token_pages, starts, counts, q_out, cache_k, cache_v, lengths,
        q.stride(0), k.stride(0), v.stride(0), positions.stride(0), *token_pages.stride(),
        token_pages.shape[1], cache_k.shape[0], eps, scale, group, _PAGE,
        num_warps=4, enable_fp_fusion=False,
    )


@_write.register_fake
def _write_fake(q, k, v, positions, token_pages, starts, counts, q_out, cache_k, cache_v, lengths, eps, scale):
    return None


def _operand(tensor, device, dtype):
    return tensor.device == device and tensor.layout == torch.strided and tensor.dtype == dtype


def _supports(q, k, v, m):
    device = q.device
    if device.type != 'cuda' or q.shape[1:] != _Q:
        return False
    tokens = q.shape[0]
    return (
        0 < tokens <= m.max_query_tokens <= _MAX_TOKENS and k.shape == v.shape == (tokens, *_KV)
        and all(_operand(t, device, torch.bfloat16) and t.stride()[1:] == (128, 1)
                and t.stride(0) >= t.shape[1] * 128 for t in (q, k, v))
        and m.starts.shape == m.lengths.shape == (1,)
        and m.query_start_loc.shape == (2,) and m.positions.shape == (tokens,)
        and _operand(m.starts, device, torch.int64) and _operand(m.positions, device, torch.int64)
        and _operand(m.lengths, device, torch.int32) and _operand(m.query_start_loc, device, torch.int32)
    )


def supports_sliding(q, k, v, history_k, history_v, staged_shape, dtype, m, inverse):
    device = q.device
    return (
        _supports(q, k, v, m) and dtype == torch.bfloat16 and staged_shape == _STAGED
        and history_k.shape == history_v.shape and history_k.shape[1:] == (_WINDOW, *_KV)
        and history_k.shape[0] > 0
        and all(_operand(t, device, dtype) and t.stride()[1:] == (256, 128, 1)
                and t.stride(0) >= _WINDOW * 256 for t in (history_k, history_v))
        and m.state_rows.shape == (1,) and _operand(m.state_rows, device, torch.int64)
        and inverse.shape == (64,) and _operand(inverse, device, torch.float32)
    )


def supports_global(q, k, v, cache_k, cache_v, m):
    device = q.device
    return (
        _supports(q, k, v, m)
        and cache_k.shape == cache_v.shape and cache_k.shape[1:] == (_PAGE, *_KV) and cache_k.shape[0] > 0
        and all(_operand(t, device, torch.bfloat16) and t.is_contiguous() for t in (cache_k, cache_v))
        and m.page_table.ndim == 2 and m.page_table.shape[0] == 1 and m.page_table.shape[1] > 0
        and m.token_page_table.shape == (q.shape[0], m.page_table.shape[1])
        and all(_operand(t, device, torch.int32) for t in (m.page_table, m.token_page_table))
    )


def verify_sliding(q, k, v, history_k, history_v, m, inverse, eps, scale):
    q_out, k_out, v_out = (torch.empty_like(t, memory_format=torch.contiguous_format) for t in (q, k, v))
    stage_k = torch.empty(_STAGED, device=q.device, dtype=q.dtype)
    stage_v = torch.empty_like(stage_k)
    lengths = torch.empty_like(m.lengths)
    _stage(q, k, v, history_k, history_v, m.starts, m.lengths, m.state_rows, m.query_start_loc,
           m.positions, inverse, q_out, k_out, v_out, stage_k, stage_v, lengths, eps, scale)
    return q_out, k_out, v_out, stage_k, stage_v, lengths


def verify_global(q, k, v, cache_k, cache_v, m, eps, scale):
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    lengths = torch.empty_like(m.lengths)
    _write(q, k, v, m.positions, m.token_page_table, m.starts, m.lengths, q_out, cache_k, cache_v, lengths, eps, scale)
    return q_out, lengths
