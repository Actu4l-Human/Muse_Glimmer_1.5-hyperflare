"""Fused staging for single-request Glimmer SWA-2048 target verification."""

import torch
import triton
import triton.language as tl


_WINDOW = 2048
_PAGE_TOKENS = 128
_KV_SHAPE = (2, 128)
_MAX_CANDIDATES = 16
_STAGED_SHAPE = (triton.cdiv(_WINDOW + _MAX_CANDIDATES, _PAGE_TOKENS), _PAGE_TOKENS, *_KV_SHAPE)


@triton.jit
def _stage_pair(
    HistoryKey, HistoryValue, Key, Value, StagedKey, StagedValue,
    Starts, Counts, StateRows, QueryStarts, Lengths,
    HK: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    SK: tl.constexpr, SV: tl.constexpr, QUERY_STRIDE: tl.constexpr,
    STATE_ROWS: tl.constexpr, CANDIDATES: tl.constexpr,
    WINDOW: tl.constexpr, PAGE_TOKENS: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
    FP8: tl.constexpr, BLOCK_ROWS: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_ROWS
    start = tl.load(Starts).to(tl.int64)
    count = tl.load(Counts)
    state = tl.load(StateRows).to(tl.int64)
    begin = tl.load(QueryStarts)
    end = tl.load(QueryStarts + QUERY_STRIDE)
    # Pinned verification admission reserves state row zero for inactive rows.
    valid = (start >= 0) & (count > 0) & (state > 0) & (state < STATE_ROWS)
    valid = valid & (begin >= 0) & (end > begin) & (end <= CANDIDATES) & (end - begin == count)
    prefix = tl.minimum(start, WINDOW).to(tl.int32)
    length = tl.where(valid, prefix + count, 0)
    if block_start == 0:
        tl.store(Lengths, length)

    # The reader issues TMA loads of whole tiles (each divides PAGE_TOKENS).
    # Clear the final page's tail: masked V lanes can still reach the PV MMA.
    # No page beyond that extent is visible to attention, so leave it untouched.
    page_end = tl.cdiv(length, PAGE_TOKENS) * PAGE_TOKENS
    if block_start < page_end:
        token = block_start + tl.arange(0, BLOCK_ROWS)
        col = tl.arange(0, HEADS * DIM)
        head, dim = col // DIM, col % DIM
        page, slot = token // PAGE_TOKENS, token % PAGE_TOKENS
        out_k = StagedKey + (page * SK[0] + slot * SK[1])[:, None] + (head * SK[2] + dim * SK[3])[None, :]
        out_v = StagedValue + (page * SV[0] + slot * SV[1])[:, None] + (head * SV[2] + dim * SV[3])[None, :]

        if block_start < prefix:
            # WINDOW is a power of two; reduce the absolute start before
            # converting to i32, retaining the exact wrap for large positions.
            ring = ((start & (WINDOW - 1)).to(tl.int32) - prefix + token) & (WINDOW - 1)
            phys_k = HistoryKey + state * HK[0] + (ring * HK[1])[:, None] + (head * HK[2] + dim * HK[3])[None, :]
            phys_v = HistoryValue + state * HV[0] + (ring * HV[1])[:, None] + (head * HV[2] + dim * HV[3])[None, :]
            old = (token < prefix)[:, None]
            # Matching history/output dtypes make the baseline BF16
            # round-trip unnecessary, including the direct copy of FP8 bytes.
            tl.store(out_k, tl.load(phys_k, old), old)
            tl.store(out_v, tl.load(phys_v, old), old)

        if (block_start + BLOCK_ROWS > prefix) & (block_start < length):
            # Metadata.pack lays out positions at start + candidate_offset;
            # candidates with position -1 are the packed suffix beyond `end`.
            src = begin + token - prefix
            new = ((token >= prefix) & (token < length))[:, None]
            keys = tl.load(Key + (src * K[0])[:, None] + (head * K[1] + dim * K[2])[None, :], new)
            vals = tl.load(Value + (src * V[0])[:, None] + (head * V[1] + dim * V[2])[None, :], new)
            if FP8:
                keys = tl.clamp(keys.to(tl.float32), -448., 448., propagate_nan=tl.PropagateNan.ALL)
                vals = tl.clamp(vals.to(tl.float32), -448., 448., propagate_nan=tl.PropagateNan.ALL)
            tl.store(out_k, keys, new)
            tl.store(out_v, vals, new)

        if block_start + BLOCK_ROWS > length:
            pad = (token >= length)[:, None]
            tl.store(out_k, 0.0, pad)
            tl.store(out_v, 0.0, pad)


@torch.library.custom_op(
    "glimmer_experiment::stage_live_window",
    mutates_args=("staged_key", "staged_value", "lengths"),
    device_types="cuda",
)
def _stage(
    history_key: torch.Tensor, history_value: torch.Tensor,
    key: torch.Tensor, value: torch.Tensor, staged_key: torch.Tensor, staged_value: torch.Tensor,
    starts: torch.Tensor, counts: torch.Tensor, states: torch.Tensor, query_starts: torch.Tensor,
    lengths: torch.Tensor,
) -> None:
    block_rows = 16
    _stage_pair[(triton.cdiv(staged_key.shape[0] * _PAGE_TOKENS, block_rows),)](
        history_key, history_value, key, value, staged_key, staged_value,
        starts, counts, states, query_starts, lengths,
        history_key.stride(), history_value.stride(), key.stride(), value.stride(),
        staged_key.stride(), staged_value.stride(), query_starts.stride(0),
        history_key.shape[0], key.shape[0], _WINDOW, _PAGE_TOKENS, *_KV_SHAPE,
        staged_key.dtype == torch.float8_e4m3fn, block_rows, num_warps=4,
    )


@_stage.register_fake
def _stage_fake(history_key, history_value, key, value, staged_key, staged_value,
                starts, counts, states, query_starts, lengths):
    # The caller supplies all outputs; fake dispatch neither allocates nor launches.
    return None


def supports_live_window(history_key, history_value, key, value, staged_key, staged_value, m):
    """Only the pinned single-request geometry; no reads of device metadata here."""
    device = key.device
    return (
        device.type == "cuda"
        and m.starts.shape == m.lengths.shape == m.state_rows.shape == (1,)
        and m.query_start_loc.shape == (2,)
        and m.starts.dtype == m.state_rows.dtype == torch.int64
        and m.lengths.dtype == m.query_start_loc.dtype == torch.int32
        and history_key.shape == history_value.shape
        and history_key.shape[1:] == (_WINDOW, *_KV_SHAPE)
        and history_key.shape[0] > 0
        and key.shape == value.shape
        and key.shape[1:] == _KV_SHAPE
        and 0 < key.shape[0] <= _MAX_CANDIDATES
        and key.dtype == value.dtype == torch.bfloat16
        and staged_key.shape == staged_value.shape == _STAGED_SHAPE
        and history_key.dtype == history_value.dtype == staged_key.dtype == staged_value.dtype
        and staged_key.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and all(t.device == device and t.layout == torch.strided for t in (
            history_key, history_value, key, value, staged_key, staged_value,
            m.starts, m.lengths, m.state_rows, m.query_start_loc,
        ))
    )


def stage_live_window(history_key, history_value, key, value, staged_key, staged_value, m):
    """Write the visible staged pages and return their request-local KV length."""
    lengths = torch.empty_like(m.lengths)
    _stage(history_key, history_value, key, value, staged_key, staged_value,
           m.starts, m.lengths, m.state_rows, m.query_start_loc, lengths)
    return lengths
