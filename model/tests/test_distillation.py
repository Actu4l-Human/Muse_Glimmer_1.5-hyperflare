import hashlib
import json
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from glimmer_checkpoint import ASSISTANT, TARGET
import distillation


SOURCE = '''def load(loader):
    with loader:
        values = loader.load_tensors((
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ))
    return values
'''
HAS_TORCH = find_spec('torch') is not None


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'selector.json'
        d = distillation
        self.adapter = dict(schema=d.SCHEMA, target=TARGET.revision, assistant=ASSISTANT.revision,
                            recipes=d.RECIPES, selector_width=d.DIM, rank=d.RANK,
                            left=[0.] * (d.DIM * d.RANK), right=[0.] * (d.DIM * d.RANK))

    def _write(self, **values):
        self.path.write_text(json.dumps(self.adapter | values), encoding='utf-8')

    def test_bundled_training_revision_is_not_a_general_override(self):
        bundled = Path(distillation.__file__).with_name('distilled.json')
        values = distillation._read_adapter(bundled)
        self.assertEqual(values['recipes'], '971c64bc9a9156ecff6aa380c1b6b9014285cf42')
        self.path.write_bytes(bundled.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'pinned Glimmer checkpoint pair and recipe'):
            distillation.patch_weights(SOURCE, self.path)
        with patch.object(distillation, 'RECIPES', '0' * 40), self.assertRaises(ValueError):
            distillation.patch_weights(SOURCE, bundled)

    def test_managed_dflash_sources_match_the_reviewed_adapter_port(self):
        recipe = find_spec('hyperflare_recipes')
        if recipe is None:
            self.skipTest('requires the managed recipe')
        root = Path(recipe.origin).parent
        # The selector, proposal walk and weight loader are unchanged from training.
        # The reviewed port adds the draft NVFP4 flag and explicit A16 selection.
        sources = {
            'components/draft_sampling.py': '796a6430fb056385c651a05c2e57fdbcc44e532081a23126e8da829dac336079',
            'components/parallel_draft.py': '9af0b625a3b7c599b06c0415bf262ba5a0ec88a8a96739e8f7ded93f1d0ffc0a',
            'recipes/muse_glimmer/draft_weights.py': '8538fc91fdb4f03a88ff4f5e9302d5041b81d206c9bb468eb7169a4dba679b19',
            'recipes/muse_glimmer/dflash.py': '7867db08da4273c0d5392f95aa2770ad7cd3e6e08860dcdf695cc08c70b87dfc',
            'recipes/muse_glimmer/draft_config.py': '896164889e76f7404871955d2c09777e73467028774e00f1d5cb2034157fd381',
            'components/dflash2.py': '235be935ac0daef1be33732e4fc436c6e35cc7608ab8a5f4c96fec6ed1227aa2',
        }
        for name, digest in sources.items():
            with self.subTest(module=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)

    def test_rejects_wrong_pair_or_pinned_recipe(self):
        for key in ('target', 'assistant', 'recipes'):
            with self.subTest(key=key):
                self._write(**{key: '0' * 40})
                with self.assertRaisesRegex(ValueError, 'pinned Glimmer checkpoint pair and recipe'):
                    distillation.patch_weights(SOURCE, self.path)

    def test_rejects_malformed_factors_instead_of_embedding_them_in_source(self):
        for value in (True, '0.0', float('nan'), float('inf'), .251):
            with self.subTest(value=value):
                self._write(right=[value, *self.adapter['right'][1:]])
                with self.assertRaisesRegex(ValueError, 'invalid distillation right factors'):
                    distillation.patch_weights(SOURCE, self.path)
        self._write(left=self.adapter['left'][1:])
        with self.assertRaisesRegex(ValueError, 'invalid distillation left factors'):
            distillation.patch_weights(SOURCE, self.path)
        self._write(rank=8.0)
        with self.assertRaisesRegex(ValueError, 'invalid distillation adapter dimensions'):
            distillation.patch_weights(SOURCE, self.path)

    def test_requires_one_pinned_codebook_load(self):
        self._write()
        for source in (SOURCE.replace('successor_codebook', 'other_codebook'), SOURCE + SOURCE):
            with self.assertRaisesRegex(RuntimeError, 'does not uniquely match'):
                distillation.patch_weights(source, self.path)

    @unittest.skipUnless(HAS_TORCH, 'requires exporter PyTorch (CPU only)')
    def test_persistent_bf16_update_matches_training_logits(self):
        import torch

        self.adapter['left'][0] = .25
        self.adapter['right'][1] = .25   # Move input channel 0 into output channel 1.
        self._write()
        scope = {}
        exec(distillation.patch_weights(SOURCE, self.path), scope)
        base = torch.zeros((2, distillation.DIM), dtype=torch.bfloat16)
        base[0, :2] = torch.tensor([.5078125, .5])
        allocations, recorded = [], []

        def persistent_empty(*args, **kwargs):
            result = torch.empty(*args, **kwargs)
            allocations.append(result)
            return result

        persistent = ModuleType('ignition.preparation.persistent')
        persistent.persistent_empty = persistent_empty
        metadata = ModuleType('ignition.preparation.tensor_metadata')
        metadata.record_numeric_tensor = recorded.append

        class Loader:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def load_tensors(self, names):
                return tuple(None for _ in names)

            def load_tensor(self, name, *, temporary=False):
                if name != 'candidate_selector.successor_codebook' or not temporary:
                    raise AssertionError('the original successor table must be transient')
                return base

        modules = {m.__name__: m for m in (persistent, metadata)}
        with patch.dict(sys.modules, modules):
            _, _, successor = scope['load'](Loader())
        self.assertIs(successor, allocations[0])
        self.assertIs(successor, recorded[0])
        self.assertEqual(successor.dtype, torch.bfloat16)
        self.assertEqual(base[0, 1].item(), .5)
        self.assertEqual(successor[0, 1].item(), .53125)

        coded = torch.zeros((1, distillation.DIM), dtype=torch.bfloat16)
        coded[0, 1] = 3.75
        unary = torch.tensor([[.125, .25]])
        positions = distillation.Positions(coded, unary, torch.tensor([[0, 1]]), None, None, None)
        factors = distillation._factor_tensors(self.adapter, base.device)
        trained = distillation._logits(base, positions, factors)
        self.assertEqual(trained.tolist(), [[2.1171875, .25]])
        torch.testing.assert_close(trained, distillation._logits(successor, positions), rtol=0, atol=0)


@unittest.skipUnless(HAS_TORCH, 'requires exporter PyTorch (CPU only)')
class FittingTests(unittest.TestCase):
    def test_counts_and_validates_whole_prompts_and_uses_held_out_overlap(self):
        import torch

        d = distillation
        table = torch.zeros((2, d.DIM), dtype=torch.bfloat16)
        table[:, 0] = torch.tensor([8, -8])
        coded = torch.zeros((4, d.DIM), dtype=torch.bfloat16)
        coded[:, 1] = 8
        ids = torch.tensor([[0, 1]]).expand(4, -1)
        unary = torch.zeros((4, 2))
        proposal = torch.full((4, 2), .5)
        target = torch.tensor([[1., 0.]]).expand(3, -1)
        held_out_mass = torch.tensor([[.75, .25]])
        examples = d.Examples(4)
        examples.record(table, coded[:3], unary[:3], ids[:3], target, proposal[:3])
        with self.assertRaisesRegex(ValueError, 'visible-answer flags'):
            examples.finish_prompt([True])
        examples.finish_prompt([True, False, True])
        examples.record(table, coded[3:], unary[3:], ids[3:], held_out_mass, proposal[3:])
        with self.assertRaisesRegex(ValueError, 'completed prompts'):
            examples.split(1)
        examples.finish_prompt([True])
        with patch.object(d, 'EPOCHS', 3):
            adapter, metrics = d.fit(examples, 1)
        training, validation = metrics['training'], metrics['validation']
        self.assertEqual((training['positions'], training['answer_positions']), (3, 2))
        self.assertEqual((validation['positions'], validation['answer_positions']), (1, 1))
        self.assertEqual(training['base']['answer_overlap'], .5)
        self.assertEqual(validation['base']['answer_overlap'], .75)
        best = max(validation['by_epoch'], key=lambda row: row['answer_weighted_overlap'])
        self.assertEqual(validation['selected'], best)
        self.assertGreater(best['answer_overlap'], .75)
        _, held_out = examples.split(1)
        deployed = d._factor_tensors(adapter, table.device)
        probability = d.filtered(d._logits(table, held_out, deployed))
        self.assertAlmostEqual(torch.minimum(probability, held_out_mass).sum().item(), best['answer_overlap'])

    def test_refuses_a_replay_that_disagrees_with_the_real_proposal(self):
        import torch

        d = distillation
        rows = torch.zeros((2, d.DIM), dtype=torch.bfloat16)
        unary = torch.zeros((1, 2))
        shortlist = torch.tensor([[0, 1]])
        mass = torch.tensor([[1., 0.]])
        examples = d.Examples(2)
        for _ in range(2):
            examples.record(rows, rows[:1], unary, shortlist, mass, mass)
            examples.finish_prompt([True])
        with self.assertRaisesRegex(ValueError, 'do not reproduce the captured proposal'):
            d.fit(examples, 1)


if __name__ == '__main__':
    unittest.main()
