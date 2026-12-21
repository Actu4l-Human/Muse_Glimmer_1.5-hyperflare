"""CUDA inference kernels for the opt-in pinned Muse-Glimmer source overlay."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qk_norm_rope_kernel(
    Q, K, Positions, Inverse, QOut, KOut,
    QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
    KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
    PS0: tl.constexpr, IS0: tl.constexpr,
    Q_HEADS: tl.constexpr, K_HEADS: tl.constexpr, DIM: tl.constexpr,
    EPS: tl.constexpr, Q_SCALE: tl.constexpr, ROTARY_DIM: tl.constexpr, GROUP: tl.constexpr,
):
    tl.static_assert(ROTARY_DIM == 0 or ROTARY_DIM == DIM)
    groups: tl.constexpr = (Q_HEADS + K_HEADS + GROUP - 1) // GROUP
    i = tl.program_id(0)
    token = (i // groups).to(tl.int64)
    head = (i % groups * GROUP + tl.arange(0, GROUP))[:, None]
    valid = head < Q_HEADS + K_HEADS
    is_query = head < Q_HEADS
    k_head = head - Q_HEADS
    cols = tl.arange(0, DIM)[None, :]
    src = tl.where(is_query, Q + token * QS0 + head * QS1 + cols * QS2,
                   K + token * KS0 + k_head * KS1 + cols * KS2)
    dst = tl.where(is_query, QOut + (token * Q_HEADS + head) * DIM,
                   KOut + (token * K_HEADS + k_head) * DIM)
    x = tl.load(src, mask=valid, other=0).to(tl.float32)

    # The pinned CUDA mean reduces FP32 vectors of four neighboring squares first.
    # In CUDA, pow(mean, -0.5) dispatches to the same rsqrt used by centered RMSNorm.
    even, odd = tl.split(tl.reshape(x * x, (GROUP, DIM // 2, 2)))
    s0, s2 = tl.split(tl.reshape(even, (GROUP, DIM // 4, 2)))
    s1, s3 = tl.split(tl.reshape(odd, (GROUP, DIM // 4, 2)))
    rstd = libdevice.rsqrt(tl.sum(((s0 + s1) + s2) + s3, axis=1) * (1.0 / DIM) + EPS)
    n = _round_bf16(x * rstd[:, None])
    # Python scalars in ATen's BF16 multiply are loaded at FP32 opmath precision.
    n = tl.where(is_query, _round_bf16(n * Q_SCALE), n)
    if ROTARY_DIM:
        # Glimmer rotates split halves, not adjacent pairs. Compute each phase once
        # for both halves, using CUDA libdevice for accurate long-position reduction.
        left, right = tl.split(tl.permute(tl.reshape(n, (GROUP, 2, DIM // 2)), (0, 2, 1)))
        pair = tl.arange(0, DIM // 2)
        pos = tl.maximum(tl.load(Positions + token * PS0), 0).to(tl.float32)
        angle = pos * tl.load(Inverse + pair * IS0)
        cos = _round_bf16(libdevice.cos(angle))[None, :]
        sin = _round_bf16(libdevice.sin(angle))[None, :]
        # The reference has BF16 destinations for *each* product and for the sum.
        tl.store(dst + pair[None, :], _round_bf16(left * cos) + _round_bf16(-right * sin), mask=valid)
        tl.store(dst + DIM // 2 + pair[None, :], _round_bf16(right * cos) + _round_bf16(left * sin), mask=valid)
    else:
        tl.store(dst + cols, n, mask=valid)


@torch.library.custom_op(
    "flare::muse_glimmer_qk_norm_rope_out", mutates_args=("q_out", "k_out"), device_types="cuda",
)
def _qk_norm_rope_out(
    q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor | None, inverse: torch.Tensor | None,
    q_out: torch.Tensor, k_out: torch.Tensor, eps: float, query_scale: float, rotary_dim: int,
) -> None:
    tokens, q_heads, dim = q.shape
    k_heads = k.shape[1]
    if tokens:
        # Give single-token decode individual head CTAs. At higher token counts,
        # amortize the rotary phases across four heads per CTA instead.
        group = 4 if rotary_dim and tokens >= 16 else 1
        _qk_norm_rope_kernel[(tokens * triton.cdiv(q_heads + k_heads, group),)](
            q, k, positions, inverse, q_out, k_out,
            *q.stride(), *k.stride(), positions.stride(0) if rotary_dim else 0,
            inverse.stride(0) if rotary_dim else 0,
            q_heads, k_heads, dim, eps, query_scale, rotary_dim, group,
            num_warps=group, enable_fp_fusion=False,
        )


@_qk_norm_rope_out.register_fake
def _qk_norm_rope_fake(q, k, positions, inverse, q_out, k_out, eps, query_scale, rotary_dim):
    return None


def qk_norm_rope(q, k, positions, inverse, eps, query_scale, rotary_dim):
    """Return contiguous BF16 Q and K from the pinned split QKV projection views."""
    q_out = torch.empty_like(q, memory_format=torch.contiguous_format)
    k_out = torch.empty_like(k, memory_format=torch.contiguous_format)
    _qk_norm_rope_out(q, k, positions, inverse, q_out, k_out, eps, query_scale, rotary_dim)
    return q_out, k_out


@triton.jit
def _centered_norm_residual_kernel(
    Branch, Residual, Weight, Out,
    BS0: tl.constexpr, BS1: tl.constexpr, RS0: tl.constexpr, RS1: tl.constexpr,
    WS0: tl.constexpr, WIDTH: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    valid = cols < WIDTH
    x = tl.load(Branch + row * BS0 + cols * BS1, mask=valid, other=0).to(tl.float32)
    rstd = libdevice.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + EPS)
    weight = tl.load(Weight + cols * WS0, mask=valid, other=0).to(tl.float32)
    branch = _round_bf16((x * rstd) * (1.0 + weight))
    residual = tl.load(Residual + row * RS0 + cols * RS1, mask=valid, other=0).to(tl.float32)
    tl.store(Out + row * WIDTH + cols, residual + branch, mask=valid)


@torch.library.custom_op(
    "flare::muse_glimmer_centered_norm_residual_out", mutates_args=("out",), device_types="cuda",
)
def _centered_norm_residual_out(
    branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, eps: float,
) -> None:
    rows, width = branch.shape
    if rows:
        _centered_norm_residual_kernel[(rows,)](
            branch, residual, weight, out, *branch.stride(), *residual.stride(), weight.stride(0),
            width, eps, triton.next_power_of_2(width), num_warps=8, enable_fp_fusion=False,
        )


@_centered_norm_residual_out.register_fake
def _centered_norm_residual_fake(branch, residual, weight, out, eps):
    return None


def centered_norm_residual(branch, residual, weight, eps):
    """Normalize a 2D BF16 sublayer result, then add and round the BF16 residual."""
    out = torch.empty_like(residual, memory_format=torch.contiguous_format)
    _centered_norm_residual_out(branch, residual, weight, out, eps)
    return out
