"""Cache isolation and geometry edge cases for the control-geometry trials."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepare import marker, publish
from profiles import CONTROL, PROFILES
import tuned


class TunedTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.state / 'kernels/experimental/trial'
        self.namespace = {'schema_version': 23, 'sm_count': 48}
        key = hashlib.sha256(json.dumps(self.namespace, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        self.enterContext(patch.object(tuned, 'SELECTION', key))
        relative = Path('b12x/preparation') / f'{key}.json'
        self.control = self.state / 'kernels' / relative
        self.control.parent.mkdir(parents=True)
        self.destination = self.cache / relative

    def test_trial_cannot_overwrite_control_or_import_progress_ledger(self):
        original = json.dumps(dict(identity=self.namespace, records={'winner': 4}))
        self.control.write_text(original)
        self.control.with_suffix('.progress.sqlite3').touch()
        tuned.seed_decisions(self.state, self.cache)
        self.assertEqual(self.destination.read_text(), original)
        self.assertFalse(self.destination.with_suffix('.progress.sqlite3').exists())
        self.destination.write_text('local changes')
        tuned.seed_decisions(self.state, self.cache)
        self.assertEqual(self.destination.read_text(), 'local changes')
        self.assertEqual(self.control.read_text(), original)

    def test_foreign_cache_or_symlink_not_used(self):
        self.control.write_text(json.dumps(dict(identity={'sm_count': 120}, records={})))
        with self.assertRaisesRegex(RuntimeError, 'namespace'):
            tuned.seed_decisions(self.state, self.cache)
        self.assertFalse(self.destination.exists())
        other = self.state / 'other'
        self.control.rename(other)
        self.control.symlink_to(other)
        with self.assertRaisesRegex(RuntimeError, 'symlink'):
            tuned.seed_decisions(self.state, self.cache)

    def test_control_geometry_does_not_make_export_interchangeable(self):
        directory = self.state / 'cores/control'
        directory.mkdir(parents=True)
        (directory / 'model.safetensors').write_bytes(b'control')
        for name in tuned.INPUTS:
            trial = PROFILES[name]
            self.assertEqual(trial.flags(), CONTROL.flags())
            self.assertNotEqual(marker(self.state, trial), marker(self.state, CONTROL))
            with self.assertRaisesRegex(RuntimeError, 'invalid exported core'):
                publish(self.state, [str(directory)], trial)
            self.assertFalse(marker(self.state, trial).exists())
