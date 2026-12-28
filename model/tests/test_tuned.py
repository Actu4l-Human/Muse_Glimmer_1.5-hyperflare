"""Cache isolation and geometry edge cases for the control-geometry trials."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import glimmer_stack as bootstrap
from glimmer_prepare import marker
from profiles import CONTROL, PROFILES
import tuned


class TunedTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.state / bootstrap.KERNELS / 'experimental/trial'
        self.namespace = {'schema_version': 23, 'sm_count': 48}
        key = hashlib.sha256(json.dumps(self.namespace, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        relative = Path('b12x/preparation') / f'{key}.json'
        self.control = self.state / bootstrap.KERNELS / relative
        self.control.parent.mkdir(parents=True)
        self.destination = self.cache / relative

    def test_trial_cannot_overwrite_control_or_import_progress_ledger(self):
        original = json.dumps(dict(identity=self.namespace, records={'winner': 4}))
        self.control.write_text(original)
        self.control.with_suffix('.progress.sqlite3').touch()
        tuned.seed_decisions(self.state, self.cache, self.namespace)
        self.assertEqual(self.destination.read_text(), original)
        self.assertFalse(self.destination.with_suffix('.progress.sqlite3').exists())
        self.destination.write_text('local changes')
        tuned.seed_decisions(self.state, self.cache, self.namespace)
        self.assertEqual(self.destination.read_text(), 'local changes')
        self.assertEqual(self.control.read_text(), original)

    def test_different_checkpoint_never_seeds_a_trial(self):
        self.control.write_text(json.dumps(dict(identity=self.namespace, records={'winner': 4})))
        tuned.seed_decisions(self.state, self.cache, self.namespace | {'checkpoint': 'another'})
        self.assertFalse(self.destination.exists())
        self.assertEqual(list(self.cache.rglob('*.json')), [])

    def test_foreign_cache_or_symlink_not_used(self):
        self.control.write_text(json.dumps(dict(identity={'sm_count': 120}, records={})))
        with self.assertRaisesRegex(RuntimeError, 'namespace'):
            tuned.seed_decisions(self.state, self.cache, self.namespace)
        self.assertFalse(self.destination.exists())
        other = self.state / 'other'
        self.control.rename(other)
        self.control.symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, 'symlink'):
            tuned.seed_decisions(self.state, self.cache, self.namespace)

    def test_control_geometry_does_not_make_export_interchangeable(self):
        for name in tuned.INPUTS:
            trial = PROFILES[name]
            self.assertEqual(trial.flags(), CONTROL.flags())
            self.assertNotEqual(marker(self.state, trial), marker(self.state, CONTROL))
            self.assertEqual(trial.exporter().core_cache(name, self.state).parent,
                             self.state / 'cores/experimental')
