"""CPU tests of independent NVFP4 numerical boundaries and attribution."""
from fractions import Fraction
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

from precision_study_math import (
    Activation, activation_differences, bf16_rne, dequantize, fp64_dots, independent_linear,
    native_activation, quantize,
)


@unittest.skipUnless(find_spec('torch'), 'requires CPU PyTorch')
class PrecisionStudyTests(unittest.TestCase):
    def test_e2m1_midpoints_signs_and_neighboring_values(self):
        import torch

        values = torch.tensor([6, .25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5,
                               5, -5, .251953125], dtype=torch.bfloat16)
        actual = quantize(values, torch.tensor(1.))
        self.assertEqual(actual.scales.tolist(), [0x38])
        self.assertEqual(actual.packed.tolist(), [0x07, 0x20, 0x2A, 0x4A, 0x4C, 0x6C, 0x6E, 0x1E])
        self.assertEqual(dequantize(actual).tolist(), [6, 0, 0, 1, -1, 1, -1, 2, -2, 2, -2, 4, -4, 4, -4, .5])

    def test_e4m3_subnormal_ties_exponent_boundary_and_saturation(self):
        import torch

        maxima = [0, 6 / 1024, 18 / 1024, 6 * 15 / 1024, 6 * 17 / 16, 6 * 19 / 16, 3072]
        values = torch.zeros(len(maxima), 16, dtype=torch.bfloat16)
        values[:, 0] = -torch.tensor(maxima)
        actual = quantize(values, torch.tensor(1.))
        self.assertEqual(actual.scales.tolist(), [[0], [0], [2], [8], [0x38], [0x3A], [0x7E]])
        self.assertEqual(actual.packed[:2].count_nonzero(), 0)
        self.assertEqual(dequantize(actual)[-1, 0].item(), -2688)

    def test_staged_fp32_rounding_can_change_the_pack_without_native_ops(self):
        import torch

        values = torch.tensor([9 / 1024, 9 / 8192] + [0.] * 14, dtype=torch.bfloat16)
        # At exact d=1/10, the maximum would land on E4M3's 0x07/0x08
        # midpoint. The stored FP32 d is slightly above 1/10, but staged
        # operations round back to the midpoint and select even code 0x08.
        scale = torch.tensor(.1, dtype=torch.float32)
        ideal = quantize(values, scale)
        staged = quantize(values, scale, staged=True)
        self.assertEqual(ideal.scales.tolist(), [7])
        self.assertEqual(staged.scales.tolist(), [8])
        self.assertEqual(ideal.packed[0].item(), 0x27)
        self.assertEqual(staged.packed[0].item(), 0x17)

    def test_native_capture_reads_only_row_zero_and_counts_nibbles(self):
        import torch

        workspace = torch.full((128 + 1024,), 0x7F, dtype=torch.uint8)
        workspace[:40].fill_(0xD2)
        workspace[128:132] = torch.tensor([0x38, 0x40, 0x00, 0x30], dtype=torch.uint8)
        workspace[640] = 0x48
        row = native_activation(workspace, 128, 80, 128)
        self.assertEqual(dequantize(row).tolist(), [1, -3] * 8 + [2, -6] * 8 + [0, 0] * 8
                         + [.5, -1.5] * 8 + [4, -12] * 8)
        changed_pack = row.packed.clone()
        changed_pack[:2] ^= torch.tensor([0x01, 0x11], dtype=torch.uint8)
        changed_scales = row.scales.clone()
        changed_scales[3] ^= 1
        self.assertEqual(activation_differences(Activation(changed_pack, changed_scales), row),
                         {'different_e2m1_values': 3, 'e2m1_values': 80,
                          'different_e4m3_blocks': 1, 'e4m3_blocks': 5})

    def test_fp64_dots_preserve_small_residual_across_scaled_blocks(self):
        import torch

        weights = Activation(torch.full((1, 24), 0x77, dtype=torch.uint8),
                             torch.tensor([[0x7E, 1, 0x7E]], dtype=torch.uint8))
        activation = Activation(torch.tensor([0x77] * 16 + [0xFF] * 8, dtype=torch.uint8),
                                torch.tensor([0x7E, 1, 0x7E], dtype=torch.uint8))
        actual = fp64_dots(dequantize(activation)[None], weights.packed, weights.scales).item()
        exact = sum(Fraction(16) * (6 * a) * (6 * w) for a, w in (
            (448, 448), (Fraction(1, 512), Fraction(1, 512)), (-448, 448)))
        self.assertEqual(actual, exact)
        self.assertNotEqual(actual, 0)

    def test_fp64_dots_keep_rows_and_last_output_tile_in_checkpoint_order(self):
        import torch

        from precision_study_math import OUTPUT_TILE

        weights = torch.zeros(OUTPUT_TILE + 1, 8, dtype=torch.uint8)
        weights[0, 0], weights[-1, 0] = 0x12, 0xA3
        scales = torch.full((OUTPUT_TILE + 1, 1), 0x38, dtype=torch.uint8)
        rows = torch.zeros(2, 16, dtype=torch.float64)
        rows[:, :2] = torch.tensor([[3., -1.], [-2., 4.]])
        result = fp64_dots(rows, weights, scales)
        self.assertEqual(result[:, [0, -1]].tolist(), [[2.5, 5.5], [0, -7]])
        self.assertEqual(result[:, 1:-1].count_nonzero().item(), 0)

    def test_bf16_rounds_once_and_keeps_subnormal_ties_to_even(self):
        import torch

        midpoint = 1 + 2 ** -8
        values = torch.tensor([midpoint, midpoint + 2 ** -34, -midpoint - 2 ** -34,
                               2 ** -134, 3 * 2 ** -134], dtype=torch.float64)
        self.assertEqual(bf16_rne(values).tolist(), [1, 1 + 2 ** -7, -1 - 2 ** -7, 0, 2 ** -132])

    def test_paired_projection_counters_do_not_charge_pack_error_to_accumulation(self):
        import torch

        from precision_study import _paired_projection_metrics

        def row(value):
            return torch.tensor([value], dtype=torch.float64)

        metrics = _paired_projection_metrics({
            'native': row(1.).bfloat16(),
            'pinned': row(1.5).float(),
            'fp64_native_pack_native_alpha': row(1.),
            'fp64_native_pack_fp32_epilogue': row(1.).float(),
            'fp64_pinned_pack_pinned_alpha': row(1.5),
            'fp64_ideal_pack_ideal_alpha': row(3.),
            'fp64_ideal_pack_native_alpha': row(2.),
            'fp64_staged_pack_native_alpha': row(1.),
            'fp64_pinned_pack_native_alpha': row(1.5),
        })
        self.assertEqual(metrics['native_bf16_vs_rounded_fp64_same_pack_and_alpha']['different_values'], 0)
        self.assertEqual(metrics['fp64_same_native_alpha_pack_error']['ideal']['max_absolute_error'], 1.)
        self.assertEqual(metrics['fp64_same_native_alpha_pack_error']['pinned']['max_absolute_error'], .5)
        self.assertEqual(metrics['fp64_same_ideal_pack_alpha_error']['max_absolute_error'], 1.)

    def test_projection_distinguishes_activation_quantization_from_w4a16(self):
        import torch

        values = torch.tensor([6, .375, -.375, -.375] + [0] * 12, dtype=torch.bfloat16).view(1, 1, -1)
        projection = SimpleNamespace(packed=torch.tensor([[0x22, 0x22] + [0] * 6], dtype=torch.uint8),
                                     scales=torch.tensor([[0x40]], dtype=torch.uint8),
                                     weight_scale_2=torch.tensor(.25), input_scale=torch.tensor(1.))
        self.assertEqual(independent_linear(values, projection).tolist(), [[[2.75]]])
        projection.input_scale = None
        self.assertEqual(independent_linear(values, projection).tolist(), [[[2.8125]]])


if __name__ == '__main__':
    unittest.main()
