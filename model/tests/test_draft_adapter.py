from array import array
import base64
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from glimmer_checkpoint import ASSISTANT, TARGET
import draft_adapter as d


HAS_TORCH = find_spec('torch') is not None
SOURCE = '''def load(loader):
    with loader:
        values = loader.load_tensors((
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ))
    return values
'''


def encode(coefficients):
    packed = array('h', coefficients)
    if sys.byteorder != 'little':
        packed.byteswap()
    return base64.b64encode(packed).decode('ascii')


class Loader:
    def __init__(self, projection, predecessor, successor):
        self.weights = projection, predecessor, successor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def load_tensor(self, name, *, temporary):
        if name != 'candidate_selector.hidden_projection.weight' or not temporary:
            raise ValueError('projection must not reserve a second persistent slot')
        return self.weights[0]

    def load_tensors(self, names):
        weights = dict(zip(('candidate_selector.hidden_projection.weight',
                            'candidate_selector.predecessor_codebook',
                            'candidate_selector.successor_codebook'), self.weights, strict=True))
        return tuple(weights[name] for name in names)


def deploy(path, adapter, base, predecessor=None, successor=None):
    import torch

    path.write_text(json.dumps(adapter), encoding='utf-8')
    scope, recorded = {}, []
    exec(d.patch_weights(SOURCE, path), scope)
    persistent = ModuleType('ignition.preparation.persistent')
    persistent.persistent_empty = torch.empty
    metadata = ModuleType('ignition.preparation.tensor_metadata')
    metadata.record_numeric_tensor = recorded.append
    with patch.dict(sys.modules, {x.__name__: x for x in (persistent, metadata)}):
        values = scope['load'](Loader(base, predecessor, successor))
    return values, recorded


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'hidden.json'
        self.coefficients = [0] * (d.RANK * (d.WIDTH + d.HIDDEN))

    def artifact(self, **overrides):
        fields = dict(schema=d.SCHEMA, target=TARGET.revision, assistant=ASSISTANT.revision, recipes=d.RECIPES,
                      hidden_width=d.HIDDEN, selector_width=d.WIDTH, rank=d.RANK,
                      factors_i16le=encode(self.coefficients))
        return fields | overrides

    def test_only_exact_bundled_factors_transfer_to_the_reviewed_recipe(self):
        bundled = Path(d.__file__).with_name('hidden.json')
        self.assertEqual(d._read_adapter(bundled), json.loads(bundled.read_bytes())['factors_i16le'])
        self.path.write_bytes(bundled.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'pinned Glimmer checkpoint pair and recipe'):
            d.patch_weights(SOURCE, self.path)
        with patch.object(d, 'RECIPES', '0' * 40), self.assertRaises(ValueError):
            d.patch_weights(SOURCE, bundled)

    def test_rejects_unpinned_metadata_and_ambiguous_source(self):
        for changes, error in (({'assistant': 'other'}, 'pinned Glimmer checkpoint'),
                               ({'target': 'other'}, 'pinned Glimmer checkpoint'),
                               ({'recipes': 'other'}, 'pinned Glimmer checkpoint'),
                               ({'hidden_width': float(d.HIDDEN)}, 'dimensions'),
                               ({'rank': True}, 'dimensions'),
                               ({'custom_code': 'ignored'}, 'fields')):
            with self.subTest(changes=changes):
                self.path.write_text(json.dumps(self.artifact(**changes)), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, error):
                    d.patch_weights(SOURCE, self.path)
        self.path.write_text(json.dumps(self.artifact()), encoding='utf-8')
        for source in SOURCE.replace('successor_codebook', 'other_codebook'), SOURCE * 2:
            with self.assertRaisesRegex(RuntimeError, 'does not uniquely match'):
                d.patch_weights(source, self.path)

    def test_rejects_invalid_coefficients_duplicates_and_large_input(self):
        self.coefficients[-1] = d.MAX_COEFFICIENT + 1
        for fields, error in ((self.artifact(), 'allowed range'),
                              (self.artifact(factors_i16le='?'), 'encoding')):
            with self.subTest(error=error):
                self.path.write_text(json.dumps(fields), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, error):
                    d.patch_weights(SOURCE, self.path)
        self.coefficients[-1] = 0
        self.path.write_text('{"rank": 4, ' + json.dumps(self.artifact())[1:], encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'duplicate hidden adapter key'):
            d.patch_weights(SOURCE, self.path)
        self.path.write_bytes(b' ' * 128_000)
        with self.assertRaisesRegex(ValueError, 'exceeds size limit'):
            d.patch_weights(SOURCE, self.path)

    @unittest.skipUnless(HAS_TORCH, 'requires exporter PyTorch (CPU only)')
    def test_persistent_projection_changes_logits_without_mutating_checkpoint(self):
        import torch

        self.coefficients[0] = d.MAX_COEFFICIENT
        self.coefficients[d.WIDTH * d.RANK + d.HIDDEN - 1] = -d.MAX_COEFFICIENT
        base = torch.zeros((d.WIDTH, d.HIDDEN), dtype=torch.bfloat16)
        base[0, -1] = .5078125
        pred, succ = object(), object()
        (deployed, unchanged_pred, unchanged_succ), recorded = deploy(self.path, self.artifact(), base, pred, succ)
        hidden = torch.zeros((2, d.HIDDEN), dtype=torch.bfloat16)
        hidden[:, -1] = torch.tensor([4., -4.])
        displacement = (hidden @ deployed.T) - (hidden @ base.T)
        self.assertTrue(torch.equal(displacement[:, 0], torch.tensor([-.0625, .0625], dtype=torch.bfloat16)))
        self.assertFalse(displacement[:, 1:].any())
        self.assertEqual(base[0, -1].item(), .5078125)
        self.assertEqual(deployed.dtype, torch.bfloat16)
        self.assertIs(recorded[0], deployed)
        self.assertIs(unchanged_pred, pred)
        self.assertIs(unchanged_succ, succ)
        with self.assertRaisesRegex(ValueError, 'pinned BF16 selector projection'):
            deploy(self.path, self.artifact(), base[:, :2])


@unittest.skipUnless(HAS_TORCH, 'requires exporter PyTorch (CPU only)')
class FittingTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.enterContext(patch.multiple(d, HIDDEN=8, BATCH=4, EPOCHS=4))
        base = torch.zeros((d.WIDTH, d.HIDDEN), dtype=torch.bfloat16)
        base[0, 0] = .125
        pred = torch.zeros((2, d.WIDTH), dtype=torch.bfloat16)
        pred[:, 0] = torch.tensor([4., -4.])
        succ = torch.zeros((d.SHORTLIST, d.WIDTH), dtype=torch.bfloat16)
        succ[:2, 0] = torch.tensor([3., -3.])
        self.weights = dict(projection=base, predecessor=pred, successor=succ)

    def rows(self, examples, n, *, validation=False, bad=None):
        import torch

        hidden = torch.zeros((n, d.HIDDEN), dtype=torch.bfloat16)
        hidden[:, 0] = 1
        hidden[:, 1] = 32
        if validation:
            hidden[:, 2] = 2
        features = hidden @ self.weights['projection'].T
        previous = torch.arange(n) % 2
        ids = torch.arange(d.SHORTLIST).expand(n, -1)
        unary = torch.zeros(n, d.SHORTLIST)
        # Use an independent baseline: +1.5/-1.5 corrections from an exact
        # 0.125 feature and opposite BF16 predecessor/successor signs.
        scores = unary.clone()
        scores[:, 0] = torch.where(previous == 0, 1.5, -1.5)
        scores[:, 1] = -scores[:, 0]
        probability = scores.softmax(-1)
        probability.scatter_(1, (1 - previous)[:, None], 0.)
        probability /= probability.sum(-1, keepdim=True)
        target = torch.zeros_like(unary).scatter_(1, previous[:, None], .8 if validation else .95)
        if bad == 'proposal':
            probability = probability.roll(1, dims=1)
        if bad == 'hidden':
            hidden[:, 0] = -1
        examples.record(self.weights, hidden, features, previous, unary, ids, target, probability)
        # Simulate a subsequent forward overwriting its scratch storage.
        hidden.zero_()
        features.zero_()
        target.zero_()

    def test_held_out_folded_selection_improves_reached_decisions(self):
        import torch

        examples = d.Examples(16)
        self.rows(examples, 8)
        with self.assertRaisesRegex(ValueError, 'complete prompt'):
            examples.finish_prompt([True])
        examples.finish_prompt([True, False] * 4)
        self.rows(examples, 4, validation=True)
        with self.assertRaisesRegex(ValueError, 'completed prompts'):
            examples.split(1)
        examples.finish_prompt([True, False] * 2)

        adapter, metrics = d.fit(examples, 1)
        train, validation = metrics['training'], metrics['validation']
        self.assertEqual((train['positions'], validation['positions'], validation['answer_positions']), (8, 4, 2))
        self.assertLess(train['base_replay']['mean_total_variation_from_captured_proposal'], 1e-6)
        self.assertGreater(validation['selected']['answer_weighted_overlap'], validation['base']['answer_weighted_overlap'])
        self.assertTrue(validation['improved_over_base'])
        self.assertEqual(validation['selected'], max(validation['by_epoch'], key=lambda row: row['answer_weighted_overlap']))

        held_out = examples.split(1)[1]
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'trained.json'
        base = self.weights['projection']
        (weight, _, _), _ = deploy(path, adapter, base)
        features = (held_out.hidden @ weight.T).float()
        coded = (features * held_out.predecessor).to(torch.bfloat16).float()
        scores = held_out.unary + (held_out.successors.float() * coded[:, None]).sum(-1).to(torch.bfloat16).float()
        probability = d.filtered(scores)
        observed = probability.minimum(held_out.target).sum(-1)[held_out.answer].mean().item()
        self.assertAlmostEqual(observed, validation['selected']['answer_overlap'], places=5)
        self.assertGreater(validation['selected']['changed_weight_values'], 0)
        self.assertEqual(base.count_nonzero().item(), 1)

    def test_rejects_misaligned_hidden_or_wrong_proposal(self):
        for bad in 'hidden', 'proposal':
            with self.subTest(bad=bad):
                examples = d.Examples(8)
                self.rows(examples, 4)
                examples.finish_prompt([True] * 4)
                self.rows(examples, 4, validation=True, bad=bad)
                examples.finish_prompt([True] * 4)
                with self.assertRaisesRegex(ValueError, 'validation hidden selector replay disagrees'):
                    d.fit(examples, 1)
