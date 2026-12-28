# SPDX-License-Identifier: Apache-2.0
"""Diagnostic SIMT emulation of the pinned b12x W4A16 BF16 MMA paths."""
from dataclasses import dataclass
from functools import lru_cache

import triton
import triton.language as tl

from precision_study_math import _E2_VALUES, _E4_VALUES


# Keep the K recurrence inside the compiled software kernel. There is no MMA,
# native NVFP4 conversion, swizzled weight access, or b12x launch in this model.
BASELINES = ('fp64_tactic_fp32_partials', 'k16_tactic_rne', 'k16_tactic_rtz')
MODEL = 'k16_tactic_denormalized_25bit_rtz'
HYPOTHESES = (*BASELINES, MODEL)
_BLOCK_N = 32
_NUM_WARPS = 4
_KERNEL_OPTIONS = {'num_warps': _NUM_WARPS, 'enable_fp_fusion': False, 'enable_reflect_ftz': False}


@dataclass(frozen=True)
class Geometry:
    program: str
    rows: int
    logical_k: int
    padded_k: int
    n: int
    tile_m: int
    tile_n: int
    tile_k: int
    split_k: int
    k_warps: int
    gemv: bool

    @classmethod
    def from_prepared(cls, state):
        """Read only stock materialized launch metadata, never weight or output buffers."""
        from b12x._lib.compile_plan import program_keys
        from b12x.gemm.blockscaled._nvfp4_tc_gemv import (
            effective_nvfp4_tc_gemv_chunk_k, effective_nvfp4_tc_gemv_warps,
            nvfp4_tc_gemv_n128_enabled,
        )
        from b12x.gemm.blockscaled._tuning import effective_a16_config

        q, c = state.query, state.config
        key, = program_keys(state.programs['gemm'])
        if (key.dialect != 'cute' or q.recipe != 'nvfp4' or c.mode != 'a16'
                or q.global_scale_kind != 'multiplier' or q.source_activation != 'identity'):
            raise RuntimeError(f'unexpected W4A16 lowering: {key.name}')
        m, k, padded_k, n = q.num_tokens, q.in_features, q.padded_in_features, q.out_features
        if c.a16_backend == 'tc_gemv' and key.name == 'gemm.blockscaled.nvfp4_tc_gemv':
            # compile_nvfp4_tc_gemv may widen N64 before resolving the warp and
            # K-chunk geometry; the kernel constructor uses the rounded M cap.
            tile_n = c.tile_n or 16
            splits = c.split_k
            if (nvfp4_tc_gemv_n128_enabled() and tile_n == 64 and 17 <= m <= 96
                    and n % 128 == 0 and n // 128 * splits >= 128):
                tile_n = 128
            warps = effective_nvfp4_tc_gemv_warps(padded_k, splits, c.mma_warps or 4, tile_n, max_rows=m)
            tile_m = (m + 7) // 8 * 8
            tile_k = effective_nvfp4_tc_gemv_chunk_k(padded_k, splits, warps, tile_n, max_rows=tile_m)
            k_warps = (effective_nvfp4_tc_gemv_warps(padded_k, splits, warps, tile_n, max_rows=tile_m)
                       if tile_n in (16, 32) else 1)
            gemv = True
        elif c.a16_backend in ('auto', 'packed') and key.name == 'gemm.dense':
            tile_m = c.tile_m or 16
            tile_n, tile_k, splits = effective_a16_config(q, c)
            k_warps, gemv = 1, False
        else:
            raise RuntimeError(f'no independent arithmetic model for W4A16 program {key.name}')
        if (k % 16 or tile_k % (64 if gemv else 16) or padded_k % 16
                or (gemv and padded_k % (tile_k * splits * k_warps))):
            raise RuntimeError(f'unexpected W4A16 K geometry: K={k}, padded K={padded_k}, tile={tile_k}')
        return cls(key.name, m, k, padded_k, n, tile_m, tile_n, tile_k, splits, k_warps, gemv)


@lru_cache(maxsize=2)
def _decode_lut(device):
    import torch

    # The largest significand in the product is 15 * 3, so the product
    # including E4M3 subnormals needs at most six significant bits. This one
    # correctly rounded table equals both b12x BF16 conversion/mul paths.
    return torch.tensor([scale * fp4 for scale in _E4_VALUES for fp4 in _E2_VALUES],
                        device=device, dtype=torch.bfloat16)


@triton.jit
def _bfma_exponent(x):
    bits = x.to(tl.uint32, bitcast=True)
    # Subnormal BF16 operands and FP32 accumulators share the exponent of the
    # smallest normal. Zeros themselves are excluded from exponent selection.
    return tl.maximum(((bits >> 23) & 255).to(tl.int32) - 127, -126)


@triton.jit
def _power_of_two(exp):
    return ((exp.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)


@triton.jit
def _fp32_rtz(value):
    nearest = value.to(tl.float32)
    # A nearest-even cast differs by one representable value only when it
    # overshoots in magnitude. Stepping the encoding down preserves the sign,
    # including FP32 subnormal-to-zero and infinity-to-largest-finite ties.
    overshot = tl.abs(nearest.to(tl.float64)) > tl.abs(value)
    return (nearest.to(tl.uint32, bitcast=True) - overshot.to(tl.uint32)).to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=['N'])
def _partial_dots(X, Packed, Scales, Lut, Partial, N, K: tl.constexpr, PADDED_K: tl.constexpr,
                  TILE_K: tl.constexpr, SPLITS: tl.constexpr, K_WARPS: tl.constexpr,
                  GEMV: tl.constexpr, COMPARE: tl.constexpr, BLOCK_N: tl.constexpr):
    feature = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split, warp = tl.program_id(1), tl.program_id(2)
    lane = tl.arange(0, 16)
    if GEMV:
        tiles: tl.constexpr = PADDED_K // TILE_K // SPLITS // K_WARPS
        start = (split * K_WARPS + warp) * tiles * TILE_K
        steps = tiles * (TILE_K // 16)
    else:
        tiles: tl.constexpr = triton.cdiv(PADDED_K, TILE_K)
        first_tile = split * tiles // SPLITS
        start = first_tile * TILE_K
        steps = ((split + 1) * tiles // SPLITS - first_tile) * (TILE_K // 16)
    exact = tl.full((BLOCK_N,), 0., tl.float64)
    rne = tl.full((BLOCK_N,), 0., tl.float32)
    rtz = tl.full((BLOCK_N,), 0., tl.float32)
    modeled = tl.full((BLOCK_N,), 0., tl.float32)
    for step in range(steps):
        if GEMV:
            # q is an 8-wide register load in each of four lane quads.
            # Two MMAs per q take four consecutive values from *each* quad;
            # treating a GEMV instruction as a contiguous K16 changes its sum.
            col = start + (step // (TILE_K // 16)) * TILE_K + (step % (TILE_K // 16)) * 4
            col = col + (lane // 4) * (TILE_K // 4) + lane % 4
        else:
            col = start + step * 16 + lane
        valid = (feature[:, None] < N) & (col[None, :] < K)
        raw = tl.load(Packed + feature[:, None] * (K // 2) + col[None, :] // 2, valid, 0).to(tl.int32)
        sc = tl.load(Scales + feature[:, None] * (K // 16) + col[None, :] // 16, valid, 0).to(tl.int32)
        code = (raw >> ((col[None, :] & 1) * 4)) & 15
        w = tl.load(Lut + sc * 16 + code).to(tl.float32)
        x = tl.load(X + col, col < K, 0).to(tl.float32)
        products = x[None, :].to(tl.float64) * w.to(tl.float64)
        if COMPARE:
            summed = tl.sum(products, 1)
            exact += summed
            rne = (rne.to(tl.float64) + summed).to(tl.float32)
            rtz = _fp32_rtz(rtz.to(tl.float64) + summed)

        # Khattak & Mikaitis' H100/B200 BF16 model: align denormalized products
        # with 23 + 2 fractional bits and include C in the same aligned sum.
        # E(p) is E(A)+E(B), not the exponent of the normalized product.
        product_exp = _bfma_exponent(x)[None, :] + _bfma_exponent(w)
        product_exp = tl.where(products != 0., product_exp, -133)
        common_exp = tl.maximum(tl.max(product_exp, 1), tl.where(modeled != 0., _bfma_exponent(modeled), -133))
        shift = _power_of_two(25 - common_exp)
        # Aligned signed terms each fit in int32; sum exactly in FP64 to avoid
        # signed int32 carry overflow after cancellation or a large same-sign sum.
        aligned = (products * shift[:, None]).to(tl.int32).to(tl.float64)
        aligned_c = (modeled.to(tl.float64) * shift).to(tl.int32).to(tl.float64)
        value = (tl.sum(aligned, 1) + aligned_c) * _power_of_two(common_exp - 25)
        # Exceptional inference operands are not modeled; propagate a nonfinite
        # result to the receipt rather than letting integer conversion hide it.
        nonfinite = tl.max((_bfma_exponent(x)[None, :] == 128) | (_bfma_exponent(w) == 128), 1)
        exceptional = (nonfinite != 0) | (_bfma_exponent(modeled) == 128)
        value = tl.where(exceptional, tl.sum(products, 1) + modeled.to(tl.float64), value)
        modeled = tl.where(tl.abs(value) >= 2.0 ** 128, value.to(tl.float32), _fp32_rtz(value))

    partial_stride = SPLITS * K_WARPS * N
    output = Partial + (split * K_WARPS + warp) * N + feature
    if COMPARE:
        tl.store(output, exact.to(tl.float32), feature < N)
        tl.store(output + partial_stride, rne, feature < N)
        tl.store(output + 2 * partial_stride, rtz, feature < N)
        output += 3 * partial_stride
    tl.store(output, modeled, feature < N)


def projection(values, packed, scales, gain, geometry, *, compare):
    """Model one row, streaming checkpoint chunks in the caller's logical N order."""
    import torch

    width, packed_k = packed.shape
    if packed_k * 2 != geometry.logical_k or values.numel() != geometry.logical_k or width > geometry.n:
        raise ValueError('checkpoint/source dimensions do not match the captured W4A16 geometry')
    if scales.shape != (width, packed_k // 8):
        raise ValueError('checkpoint W4A16 scale dimensions do not match the payload')
    names = HYPOTHESES if compare else (MODEL,)
    partial = torch.empty((len(names), geometry.split_k, geometry.k_warps, width),
                          dtype=torch.float32, device=values.device)
    source = values.reshape(-1).to(torch.bfloat16)
    _partial_dots[(triton.cdiv(width, _BLOCK_N), geometry.split_k, geometry.k_warps)](
        source, packed.contiguous(), scales.view(torch.uint8).contiguous(), _decode_lut(values.device), partial,
        width, geometry.logical_k, geometry.padded_k, geometry.tile_k, geometry.split_k, geometry.k_warps,
        geometry.gemv, compare, _BLOCK_N, **_KERNEL_OPTIONS,
    )
    return dict(zip(names, finish_projection(partial, gain, geometry.gemv).unbind(), strict=True))


def finish_projection(partials, gain, gemv):
    """Reduce FP32 partials in pinned warp/split order and apply the FP32 alpha."""
    import torch

    splits = partials.unbind(1)
    total = torch.zeros_like(splits[0][:, 0]) if len(splits) > 1 else None
    for s in splits:
        warps = s.unbind(1)
        if len(warps) == 1:
            subtotal = warps[0]
        else:
            subtotal = torch.zeros_like(warps[0])
            for w in warps:
                subtotal.add_(w)
        # Packed dense applies alpha before writing each CTA split to scratch.
        # TC-GEMV applies it after the last CTA sums the scratch in split order.
        scaled = subtotal * gain if not gemv or total is None else subtotal
        if total is None:
            return scaled.bfloat16()
        total.add_(scaled)
    return (total * gain if gemv else total).bfloat16()
