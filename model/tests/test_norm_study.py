"""CPU edge cases for the same-input centered RMSNorm experiment."""

from importlib.util import find_spec
import json
import unittest

from norm_study import CenteredNormStudy, stable_centered_rms_norm


@unittest.skipUnless(find_spec('torch'), 'requires CPU PyTorch')
class StableCenteredNormTests(unittest.TestCase):
    def test_odd_width_and_strided_hidden_axis_are_stable_across_batch_shapes(self):
        import torch

        one = torch.tensor([[0.125, 64.0, -0.0625, 4.0, 0.25, 2.0, 0.5]], dtype=torch.float32)
        others = torch.arange(35, dtype=torch.float32).reshape(5, 7)
        packed = torch.cat((one, others), dim=0).T.contiguous().T
        weight = torch.linspace(-0.5, 0.5, 7, dtype=torch.bfloat16)
        self.assertFalse(packed.is_contiguous())

        expected = torch.cat([stable_centered_rms_norm(row[None], weight, 1e-5) for row in packed])
        a = stable_centered_rms_norm(packed, weight, 1e-5)
        b = stable_centered_rms_norm(packed.reshape(2, 3, 7), weight, 1e-5)
        torch.testing.assert_close(a, expected, rtol=0, atol=0)
        torch.testing.assert_close(b, expected.reshape(2, 3, 7), rtol=0, atol=0)
        # A shape-stable implementation still must include the odd tail.
        oracle = one.double() * (one.double().square().mean(-1, keepdim=True) + 1e-5).rsqrt()
        oracle = oracle * (1.0 + weight.double())
        torch.testing.assert_close(a[:1].double(), oracle, rtol=4e-7, atol=0)

    def test_scale_and_output_follow_pinned_cast_order(self):
        import torch

        values = torch.ones((1, 1, 1), dtype=torch.bfloat16)
        weight = torch.tensor([2 ** -10], dtype=torch.bfloat16)
        eps = 63 / 256
        actual = stable_centered_rms_norm(values, weight, eps)
        self.assertEqual(actual.dtype, torch.bfloat16)
        # Rounding either the centered scale or the unscaled output to BF16
        # before their product would give 0.89453125 instead.
        self.assertEqual(actual.item(), 0.8984375)

        weight64 = torch.tensor([-1 + 2 ** -26], dtype=torch.float64)
        actual64 = stable_centered_rms_norm(values.double(), weight64, 0.25)
        self.assertEqual(actual64.dtype, torch.float64)
        self.assertEqual(actual64.item(), 0.0)


@unittest.skipUnless(find_spec('torch'), 'requires CPU PyTorch')
class CenteredNormStudyTests(unittest.TestCase):
    def test_measurement_separates_addition_order_and_scale_rounding(self):
        import torch

        values = torch.tensor([[[1, 2 ** -12, 2 ** -12, 2 ** -12]]], dtype=torch.float32)
        weight = torch.full((4,), 2 ** -26, dtype=torch.float32)
        study = CenteredNormStudy(padded_rows=8)
        study.observe(3, 'input_layernorm', values, weight, 0.25)
        study.observe(8, 'input_layernorm', values[0], weight, 0.25)
        receipt = study.report()
        self.assertEqual(receipt['layers_observed'], 2)
        self.assertEqual(receipt['sites_observed'], 2)
        self.assertEqual(receipt['native_output_sites_observed'], 0)
        self.assertEqual(receipt['padded_rows'], 8)
        component = receipt['components']['input_layernorm']
        self.assertEqual([row['layer_index_0_based'] for row in component['layers']], [3, 8])
        for row in component['layers']:
            rounding = row['fp32_rounding']
            self.assertEqual(rounding['square_then_fp64_mean']['different_values'], 0)
            self.assertEqual(rounding['centered_scale']['different_values'], 4)
            self.assertEqual(rounding['centered_scale']['max_absolute_error'], 2 ** -26)
            pairwise = row['against_fp64']['fp32_pairwise']
            self.assertEqual(pairwise['reduction_and_reciprocal']['different_values'], 1)
            self.assertEqual(pairwise['reduction_and_reciprocal']['max_absolute_error'], 2 ** -26)
            same_input = row['padded_vs_one_row']
            self.assertEqual(same_input['fp32_pairwise']['mean_of_squares']['different_values'], 0)
            self.assertEqual(same_input['fp32_pairwise']['output']['different_values'], 0)
            self.assertEqual(same_input['native']['squares']['different_values'], 0)
            self.assertEqual(same_input['native']['output_after_substituting_only_padded_mean']['different_values'], 0)
        scale = component['aggregate']['fp32_rounding']['centered_scale']
        self.assertEqual((scale['sites_with_differences'], scale['different_values']), (2, 8))
        json.dumps(receipt, allow_nan=False)

    def test_fp32_square_error_is_not_reported_as_reduction_error(self):
        import torch

        study = CenteredNormStudy(padded_rows=4)
        study.observe(0, 'pre_feedforward_layernorm', torch.tensor([[1 + 2 ** -13]]), torch.zeros(1), 1e-5)
        row, = study.report()['components']['pre_feedforward_layernorm']['layers']
        self.assertEqual(row['fp32_rounding']['squares']['max_absolute_error'], 2 ** -26)
        pairwise = row['against_fp64']['fp32_pairwise']
        self.assertEqual(pairwise['reduction_and_reciprocal']['different_values'], 0)
        self.assertEqual(pairwise['mean_of_squares']['max_absolute_error'], 2 ** -26)
    def test_output_error_is_measured_both_before_and_after_rounding_fp64(self):
        import torch

        values = torch.ones((1, 1), dtype=torch.bfloat16)
        weight = torch.tensor([2 ** -8], dtype=torch.bfloat16)
        actual_native = torch.full_like(values, 0.8984375)
        study = CenteredNormStudy(padded_rows=4)
        study.observe(0, 'post_attention_layernorm', values, weight, 0.25, native_output=actual_native)
        receipt = study.report()
        self.assertEqual(receipt['native_output_sites_observed'], 1)
        row, = receipt['components']['post_attention_layernorm']['layers']
        native = row['against_fp64']['native_one_row']
        self.assertEqual(row['actual_vs_replayed_one_row']['output']['different_values'], 0)
        pairwise = row['candidate_vs_native']['fp32_pairwise']
        self.assertEqual(pairwise['one_row']['output']['different_values'], 0)
        self.assertEqual(pairwise['padded']['output']['different_values'], 0)
        self.assertGreater(native['output']['max_absolute_error'], 0)
        self.assertEqual(native['output_vs_rounded_fp64']['different_values'], 0)
        self.assertGreater(row['fp32_rounding']['output_cast']['max_absolute_error'], 0)

    def test_nonfinite_output_remains_visible_in_strict_json(self):
        import torch

        study = CenteredNormStudy(padded_rows=4)
        study.observe(0, 'input_layernorm', torch.tensor([[float('inf')]]), torch.zeros(1), 1e-5)
        receipt = study.report()
        component = receipt['components']['input_layernorm']
        summary = component['aggregate']['against_fp64']['native_one_row']['output']
        self.assertEqual(summary['nonfinite_sites'], 1)
        self.assertIsNone(summary['max_absolute_error'])
        json.dumps(receipt, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
