"""CPU checks for position-local diagnostic tracing and causal replay."""
from importlib.util import find_spec
import unittest

from position_study import _Rows, _reference_taps_and_norms


@unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'requires pinned CPU Transformers and PyTorch')
class PositionStudyTests(unittest.TestCase):
    def test_future_token_change_does_not_diverge_at_earlier_positions(self):
        import torch
        from transformers.masking_utils import create_causal_mask
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
        from transformers.models.muse_glimmer import modeling_muse_glimmer as model

        config = MuseGlimmerTextConfig(hidden_size=16, intermediate_size=24, num_hidden_layers=1,
                                       num_attention_heads=4, num_key_value_heads=2, head_dim=4)
        config._attn_implementation = 'eager'
        embeddings = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16).sin()
        changed = embeddings.clone()
        changed[0, -1].neg_()
        positions = torch.arange(3)[None]

        def capture(inputs):
            tape = _Rows(3)
            with torch.no_grad(), torch.random.fork_rng(devices=[]), _reference_taps_and_norms(tape):
                torch.random.default_generator.manual_seed(17)
                hidden = model.MuseGlimmerRMSNorm(eps=config.rms_norm_eps, with_scale=False)(inputs)
                mask = create_causal_mask(config=config, inputs_embeds=hidden, attention_mask=None,
                                          past_key_values=None, position_ids=positions)
                layer = model.MuseGlimmerTextDecoderLayer(config, 0).eval()
                hidden = layer(hidden, attention_mask=mask, position_ids=positions)
                model.MuseGlimmerRMSNorm(config.hidden_size, eps=config.rms_norm_eps)(hidden[0])
            return tape

        baseline, candidate = capture(embeddings), capture(changed)
        comparisons = candidate.compare(baseline, 1)
        self.assertIsNone(comparisons[0]['first_different_or_invalid'])
        self.assertIsNone(comparisons[1]['first_different_or_invalid'])
        self.assertEqual(comparisons[2]['first_different_or_invalid']['component'], 'embedding')
        self.assertEqual(comparisons[2]['first_different_or_invalid']['different_values'], 16)
        keys = candidate.values[0, 'attention_key']
        self.assertEqual(keys.shape, (3, config.num_key_value_heads * config.head_dim))
        self.assertFalse(torch.equal(keys[0], keys[1]))
        self.assertFalse(torch.equal(candidate.values[None, 'final_norm'][2], baseline.values[None, 'final_norm'][2]))


if __name__ == '__main__':
    unittest.main()
