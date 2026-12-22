# SPDX-License-Identifier: Apache-2.0
"""Independent group16 NVFP4 arithmetic; no native or recipe kernels."""
from dataclasses import dataclass


GROUP = 16
OUTPUT_TILE = 1024
_E2_MAGNITUDES = (0., 0.5, 1., 1.5, 2., 3., 4., 6.)
_E2_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.)
_E2_VALUES = _E2_MAGNITUDES + tuple(-value for value in _E2_MAGNITUDES)
_E4_MAGNITUDES = tuple(
    ((code & 7) + (8 if code >> 3 else 0)) * 2.0 ** (max(1, code >> 3) - 10)
    for code in range(127)
)
_E4_MIDPOINTS = tuple((lo + hi) * 0.5 for lo, hi in zip(_E4_MAGNITUDES, _E4_MAGNITUDES[1:]))
_E4_POSITIVE = (*_E4_MAGNITUDES, float('nan'))
_E4_VALUES = _E4_POSITIVE + tuple(-value for value in _E4_POSITIVE)


@dataclass(frozen=True)
class Activation:
    packed: object
    scales: object


def _lut(values, like, dtype):
    import torch

    return torch.tensor(values, device=like.device, dtype=dtype)


def _rn_code(value, midpoints):
    import torch

    below = torch.bucketize(value.contiguous(), midpoints)
    tie = ((below & 1) != 0) & (value == midpoints[below.clamp_max(len(midpoints) - 1)])
    return (below + tie).to(torch.uint8)


def _scale_values(codes, dtype):
    return _lut(_E4_VALUES, codes, dtype)[codes.long()]


def _pack(codes):
    return codes[..., ::2] | (codes[..., 1::2] << 4)


def _unpack(packed):
    import torch

    return torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)


def quantize(values, input_scale, *, staged=False):
    """Return software E4M3FN and E2M1 bytes using nearest-even and saturation.

    Default: checkpoint physical scale and FP64 intermediates; E2M1 ties are
    evaluated against the exact scaled midpoints, without a reciprocal. Staged:
    round to FP32 at each operation of the pinned dense Triton pack and use its
    rounded FP32 reciprocal calibration. This is a separate software comparator,
    not a native pack or a claim about an arbitrary device's quantizer.
    """
    import torch

    if values.ndim < 1 or not values.shape[-1] or values.shape[-1] % GROUP:
        raise ValueError('NVFP4 activation width must be a nonzero multiple of 16')
    d = input_scale.reshape(()).double()
    if staged:
        groups = values.float().unflatten(-1, (-1, GROUP))
        maximum = groups.abs().amax(dim=-1)
        g = d.reciprocal().float()
        unscaled = (maximum * (1 / 6)) * g
        scales = _rn_code(unscaled, _lut(_E4_MIDPOINTS, groups, groups.dtype))
        effective = _scale_values(scales, groups.dtype) * g.double().reciprocal().float()
        multiplier = torch.where(effective != 0, effective.double().reciprocal().float(), 0.)
        z = (groups * multiplier.unsqueeze(-1)).abs()
        magnitude = _rn_code(z, _lut(_E2_MIDPOINTS, groups, groups.dtype))
    else:
        groups = values.double().unflatten(-1, (-1, GROUP))
        # With BF16 source and FP32 calibration, the scaled E4M3 midpoints
        # are exact in FP64. Bucketizing their physical values avoids rounding
        # the quotient before making the discrete decision.
        thresholds = _lut(_E4_MIDPOINTS, groups, groups.dtype) * (6 * d)
        absolute = groups.abs()
        scales = _rn_code(absolute.amax(dim=-1), thresholds)
        effective = (_scale_values(scales, groups.dtype) * d).unsqueeze(-1)
        magnitude = sum((absolute >= effective * midpoint) if code % 2
                        else (absolute > effective * midpoint)
                        for code, midpoint in enumerate(_E2_MIDPOINTS)).to(torch.uint8)
        magnitude.masked_fill_(scales.unsqueeze(-1) == 0, 0)
    signed = magnitude | (((groups < 0) & (magnitude != 0)).to(torch.uint8) << 3)
    return Activation(_pack(signed.flatten(-2)), scales)


def native_activation(workspace, scale_start, logical_k, padded_k):
    """Read row zero of b12x's row-major payload and F8_128x4 scales."""
    tiles = (padded_k + 63) // 64
    blocks = workspace[scale_start:scale_start + tiles * 512].view(tiles, 512)
    scales = blocks[:, :4].flatten()[:logical_k // GROUP]
    return Activation(workspace[:logical_k // 2], scales)


def activation_differences(candidate, baseline):
    """Count changed values (not packed bytes) and scale blocks separately."""
    xor = candidate.packed ^ baseline.packed
    return {'different_e2m1_values': int((xor & 15).count_nonzero()) + int((xor >> 4).count_nonzero()),
            'e2m1_values': xor.numel() * 2,
            'different_e4m3_blocks': int((candidate.scales != baseline.scales).count_nonzero()),
            'e4m3_blocks': baseline.scales.numel()}


def dequantize(activation):
    """Decode E2M1 × group scale in FP64, without adding a global factor."""
    import torch

    codes = _unpack(activation.packed).unflatten(-1, (-1, GROUP))
    # The two input factors are short binary floats, so this multiply is exact
    # even in FP32; widen before multiplying activations by weights and summing.
    decoded = _lut(_E2_VALUES, codes, torch.float32)[codes.long()]
    return (decoded * _scale_values(activation.scales, torch.float32).unsqueeze(-1)).flatten(-2).double()


def fp64_dots(rows, packed, scale_bytes):
    """Unscaled FP64 dot products for one or more rows, with bounded weight decode."""
    import torch

    output = rows.new_empty((rows.shape[0], packed.shape[0]))
    for start in range(0, packed.shape[0], OUTPUT_TILE):
        extent = slice(start, start + OUTPUT_TILE)
        weight = dequantize(Activation(packed[extent], scale_bytes[extent]))
        torch.mm(rows, weight.T, out=output[:, extent])
    return output


def bf16_rne(values):
    """One FP64-to-BF16 nearest-even rounding, including BF16 subnormals."""
    import torch

    # A direct Tensor cast may pass through float32 and round twice at a tie.
    _, exponent = torch.frexp(values)
    spacing = exponent.clamp_min(-125) - 8
    rounded = torch.ldexp(torch.round(torch.ldexp(values, -spacing)), spacing)
    return rounded.bfloat16()


def staged_alpha(weight_gain, input_scale):
    """FP32 gain / rounded reciprocal calibration, as in the dense NVFP4 pack."""
    reciprocal = input_scale.reshape(()).double().reciprocal().float()
    return (weight_gain.reshape(()).double() / reciprocal.double()).float()


def staged_mlp(values, projection):
    """Replay W4A4 with checkpoint-only packing and a staged FP32 epilogue."""
    import torch

    rows = dequantize(quantize(values, projection.input_scale, staged=True))
    dots = fp64_dots(rows.reshape(-1, rows.shape[-1]), projection.packed, projection.scales.view(torch.uint8))
    alpha = staged_alpha(projection.weight_scale_2, projection.input_scale)
    return (dots.float() * alpha).bfloat16().view(*values.shape[:-1], -1)


def independent_linear(values, projection, *, quant_scale_math='micro'):
    """Projection override for the existing layer-streamed one-row reference."""
    import torch

    if quant_scale_math != 'micro':
        raise ValueError('independent projection requires the one-row micro reference plan')
    if projection.input_scale is None:
        # BF16 input and E2M1 × E4M3 weights (products fit exactly in BF16).
        rows = values.bfloat16().double()
        alpha = projection.weight_scale_2.reshape(()).double()
    else:
        rows = dequantize(quantize(values, projection.input_scale))
        alpha = projection.weight_scale_2.reshape(()).double() * projection.input_scale.reshape(()).double()
    output = fp64_dots(rows.flatten(0, -2) if rows.ndim > 1 else rows[None],
                       projection.packed, projection.scales.view(torch.uint8))
    return bf16_rne(output * alpha).view(*values.shape[:-1], -1)
