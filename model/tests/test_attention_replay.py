# SPDX-License-Identifier: Apache-2.0
"""CPU checks for short-prefill attention arithmetic and replay boundaries."""
from contextlib import nullcontext
from dataclasses import replace
from importlib.util import find_spec
import json
from types import SimpleNamespace
import unittest

from attention_replay import (
    _HYPOTHESES, _K16_STACK, _NATIVE_SHAPED, _NORMALIZE_FIRST, _candidate_attention, _delta, _evaluate, _k16_dot,
    _stage_deltas, _visible,
)
from position_study import _Rows, _reference_taps_and_norms


def _rounding_case():
    import torch

    query = torch.ones((1, 2, 1), dtype=torch.bfloat16)
    key = torch.tensor([[[0.], [-0.625]]], dtype=query.dtype)
    value = torch.tensor([[[0.], [1.]]], dtype=query.dtype)
    return query, key, value


@unittest.skipUnless(find_spec('torch'), 'requires pinned CPU PyTorch')
class AttentionMathTests(unittest.TestCase):
    def test_grouped_heads_and_sliding_window_use_only_visible_values(self):
        import torch

        q = torch.zeros((4, 4, 1), dtype=torch.bfloat16)
        k = torch.zeros((2, 4, 1), dtype=q.dtype)
        values = torch.tensor([[[1.], [3.], [9.], [17.]], [[11.], [15.], [27.], [39.]]], dtype=q.dtype)
        expected = torch.tensor([[1, 2, 6, 13], [1, 2, 6, 13], [11, 13, 21, 33], [11, 13, 21, 33]],
                                dtype=q.dtype)
        visible = _visible(4, 2, q.device)
        changed = values.clone()
        changed[:, -1] = torch.nan
        for name, (model, _) in _HYPOTHESES.items():
            with self.subTest(model=name):
                output, _ = _evaluate(q, k, values, visible, 1., model)
                torch.testing.assert_close(output[..., 0], expected, rtol=0, atol=0)
                altered, _ = _evaluate(q, k, changed, visible, 1., model)
                torch.testing.assert_close(altered[:, :-1], output[:, :-1], rtol=0, atol=0)
                self.assertTrue(torch.isnan(altered[:, -1]).all())

    def test_native_shaped_pv_rounds_before_dividing_by_unrounded_sum(self):
        q, k, v = _rounding_case()
        mask = _visible(2, None, q.device)
        native_shaped, (_, _, exponent, denominator, operand, pv) = _evaluate(q, k, v, mask, 1., _NATIVE_SHAPED)
        eager_order, _ = _evaluate(q, k, v, mask, 1., _NORMALIZE_FIRST)
        self.assertAlmostEqual(exponent[0, 1, 1].item(), 0.5352614, places=6)
        self.assertAlmostEqual(denominator[0, 1, 0].item(), 1.5352614, places=6)
        self.assertEqual(operand[0, 1, 1].item(), 0.53515625)
        self.assertEqual(pv[0, 1, 0].item(), 0.53515625)
        self.assertEqual(native_shaped[0, 1, 0].item(), 0.34765625)
        self.assertEqual(eager_order[0, 1, 0].item(), 0.349609375)

    def test_neighbor_deltas_compare_only_like_quantities(self):
        q, k, v = _rounding_case()
        mask = _visible(2, None, q.device)
        for name, excluded in (
            ('exp2_scale_first', {'score_before_max_shift'}),
            ('natural_exp_scale_first_normalized', {'score_before_max_shift'}),
            ('exp2_normalize_before_bf16', {'pv_operand', 'pv_accumulator'}),
            ('fp32_exp_for_pv', set()),
        ):
            with self.subTest(mode=name):
                model, neighbor_name = _HYPOTHESES[name]
                neighbor = _HYPOTHESES[neighbor_name][0]
                stages = [_evaluate(q, k, v, mask, 0.5, m)[1] for m in (model, neighbor)]
                result = _stage_deltas(*stages, model, neighbor)
                self.assertEqual({k for k, row in result.items() if 'not_compared' in row}, excluded)
                self.assertEqual(result['qk_dot']['different_values'], 0)
                if name == 'fp32_exp_for_pv':
                    self.assertGreater(result['pv_operand']['different_values'], 0)

    def test_k16_truncates_before_cancellation_and_carries_rounded_value(self):
        import torch

        # The first row loses an unalignable term. The second would round up
        # to 1 + 2^-23 under nearest-even before cancelling with the next tile.
        x = torch.zeros((2, 17))
        x[0, :3] = torch.tensor([1., 2.**-26, -1.])
        x[1, 0], x[1, 1], x[1, 16] = 1., 3 * 2.**-25, -1.
        terms = torch.stack((x, -x))
        self.assertTrue(terms.double().sum(-1).ne(0).all())
        self.assertTrue(_k16_dot(terms, torch.ones(17)).eq(0).all())
        x[0, 1] = 2.**-25
        self.assertEqual(_k16_dot(x, torch.ones(17))[0].item(), 2.**-25)

    def test_pv_accumulation_precision_changes_a_cancelling_sum(self):
        import torch

        q = k = torch.zeros((1, 3, 1), dtype=torch.bfloat16)
        v = torch.tensor([[[2.**24], [1.], [-2.**24]]], dtype=q.dtype)
        mask = _visible(3, None, q.device)
        floated, stages = _evaluate(q, k, v, mask, 1., _NATIVE_SHAPED)
        widened, wide_stages = _evaluate(q, k, v, mask, 1., replace(_NATIVE_SHAPED, fp64_pv_reduction=True))
        self.assertEqual(stages[-1][0, 2, 0].item(), 0.)
        self.assertEqual(wide_stages[-1][0, 2, 0].item(), 1.)
        self.assertEqual(floated[0, 2, 0].item(), 0.)
        self.assertEqual(widened[0, 2, 0].item(), 0.333984375)

    def test_vector_report_counts_both_sides_without_serializing_nan(self):
        import torch

        compared = _delta(torch.tensor([torch.inf, torch.nan]), torch.tensor([1., -torch.inf]))
        self.assertFalse(compared['finite'])
        self.assertEqual(compared['candidate_nonfinite_values'], 2)
        self.assertEqual(compared['baseline_nonfinite_values'], 1)
        json.dumps(compared, allow_nan=False)

    @unittest.skipUnless(find_spec('transformers'), 'requires pinned CPU Transformers')
    def test_candidate_changes_only_layer_zero_and_restores_eager(self):
        import torch
        from transformers.models.muse_glimmer import modeling_muse_glimmer as impl

        q, k, v = _rounding_case()
        mask = torch.zeros((2, 2), dtype=q.dtype).masked_fill(~_visible(2, None, q.device), torch.finfo(q.dtype).min)
        args = (q[None], k[None], v[None], mask[None, None], 1.)
        layer0 = SimpleNamespace(training=False, num_key_value_groups=1, layer_idx=0)
        layer1 = SimpleNamespace(training=False, num_key_value_groups=1, layer_idx=1)
        original = impl.eager_attention_forward(layer0, *args)[0]
        with _candidate_attention():
            changed = impl.eager_attention_forward(layer0, *args)[0]
            unmodified = impl.eager_attention_forward(layer1, *args)[0]
        for model in (_NATIVE_SHAPED, _K16_STACK):
            with _candidate_attention(model, all_layers=True):
                stacked = impl.eager_attention_forward(layer1, *args)[0]
            torch.testing.assert_close(stacked, changed, rtol=0, atol=0)
        self.assertEqual(original[0, 1, 0, 0].item(), 0.349609375)
        self.assertEqual(changed[0, 1, 0, 0].item(), 0.34765625)
        torch.testing.assert_close(unmodified, original, rtol=0, atol=0)
        torch.testing.assert_close(impl.eager_attention_forward(layer0, *args)[0], original, rtol=0, atol=0)

    @unittest.skipUnless(find_spec('transformers'), 'requires pinned CPU Transformers')
    def test_all_layer_controls_separate_dot_arithmetic_at_later_layers(self):
        import torch
        from transformers.models.muse_glimmer import modeling_muse_glimmer as impl

        q = torch.zeros((1, 1, 3, 1), dtype=torch.bfloat16)
        v = torch.tensor([[[[2.**24], [1.], [-2.**24]]]], dtype=q.dtype)
        mask = torch.zeros((1, 1, 3, 3), dtype=q.dtype).masked_fill(~_visible(3, None, q.device), -torch.inf)
        layer = SimpleNamespace(training=False, num_key_value_groups=1, layer_idx=1)
        for model, expected in ((_NATIVE_SHAPED, 0.), (_K16_STACK, 0.333984375)):
            with _candidate_attention(model, all_layers=True):
                output = impl.eager_attention_forward(layer, q, q, v, mask, 1.)[0]
            self.assertEqual(output[0, 2, 0, 0].item(), expected)

    @unittest.skipUnless(find_spec('transformers'), 'requires pinned CPU Transformers')
    def test_traced_decoder_propagates_change_after_qkv_not_before(self):
        import torch
        from transformers.masking_utils import create_causal_mask
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
        from transformers.models.muse_glimmer import modeling_muse_glimmer as impl

        config = MuseGlimmerTextConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=4)
        config._attn_implementation = 'eager'
        embeddings = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16).sin().bfloat16()
        positions = torch.arange(3)[None]

        def run(candidate):
            tape = _Rows(3)
            with (torch.no_grad(), torch.random.fork_rng(devices=[]),
                  _candidate_attention() if candidate else nullcontext(), _reference_taps_and_norms(tape)):
                torch.random.default_generator.manual_seed(17)
                hidden = impl.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)(embeddings)
                mask = create_causal_mask(config=config, inputs_embeds=hidden, attention_mask=None,
                                          past_key_values=None, position_ids=positions)
                layer = impl.MuseGlimmerTextDecoderLayer(config, 0).to(torch.bfloat16).eval()
                hidden = layer(hidden, attention_mask=mask, position_ids=positions)
                impl.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)(hidden[0])
            return tape

        eager, candidate = run(False), run(True)
        comparisons = candidate.compare(eager, 1)
        self.assertIsNone(comparisons[0]['first_different_or_invalid'])
        self.assertEqual(comparisons[1]['first_different_or_invalid']['component'], 'attention')
        self.assertFalse(torch.equal(eager.values[None, 'final_norm'][1:], candidate.values[None, 'final_norm'][1:]))


if __name__ == '__main__':
    unittest.main()
