"""Offline failure cases for the source snapshot and signed core handoff."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from checkpoint import Snapshot, verified_view
from profiles import CONTROL, PROFILES
import prepare


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = self.state / 'cache/hub'
        self.ignition = self.state / 'ignition'
        self.enterContext(patch.dict(os.environ, {
            'HF_CACHE': str(self.hub.parent), 'HF_HUB_OFFLINE': '1', 'IGNITION_BIN': str(self.ignition),
        }))
        self.target = self.snapshot('test/target', b'edited weights')
        self.assistant = self.snapshot('test/draft', b'original assistant')
        self.view = self.state / prepare.MODEL_ID
        self.enterContext(patch.object(prepare, 'TARGET', self.target))
        self.enterContext(patch.object(prepare, 'ASSISTANT', self.assistant))
        prepare.configure(self.state)

    def snapshot(self, repo, weights):
        snap = Snapshot(repo, 'a' * 40, {'model.safetensors': hashlib.sha256(weights).hexdigest()})
        directory = snap.directory(self.hub)
        directory.mkdir(parents=True)
        (directory / 'model.safetensors').write_bytes(weights)
        (directory / 'manifest.json').write_text('unverified override')
        return snap

    def test_rechecks_existing_views_and_excludes_unpinned_files(self):
        verified_view(self.target, self.hub, self.view, self.ignition)
        self.assertFalse((self.view / 'manifest.json').exists())
        (self.view / 'model.safetensors.index.json').write_text('injected index')
        with self.assertRaisesRegex(ValueError, 'unexpected checkpoint view'):
            verified_view(self.target, self.hub, self.view, self.ignition)
        (self.target.directory(self.hub) / 'model.safetensors').write_bytes(b'tampered')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            verified_view(self.target, self.hub, self.view, self.ignition)

    def test_offline_missing_draft_does_not_publish_a_view(self):
        (self.assistant.directory(self.hub) / 'model.safetensors').unlink()
        with self.assertRaisesRegex(RuntimeError, 'HF_HUB_OFFLINE'):
            verified_view(self.assistant, self.hub, self.view, self.ignition)
        self.assertFalse(self.view.exists())

    def test_export_uses_verified_sources_and_failure_preserves_previous_core(self):
        self.ignition.write_text('''#!/usr/bin/python3
import os, sys, tomllib
from pathlib import Path
config = Path(sys.argv[sys.argv.index('--config') + 1])
paths = tomllib.loads(config.read_text())['paths']
assert os.environ['HF_HUB_OFFLINE'] == '1'
target = Path(sys.argv[2])
assert (target / 'model.safetensors').read_bytes() == b'edited weights'
hub = Path(paths['hub_cache'])
draft = hub / 'models--test--draft' / 'snapshots' / ('a' * 40)
assert (draft / 'model.safetensors').read_bytes() == b'original assistant'
assert not (draft / 'manifest.json').exists()
entry = Path(paths['core_cache']) / ('second' if (config.parent / 'fail').exists() else 'first')
entry.mkdir(parents=True)
(entry / 'model.safetensors').write_bytes(b'core')
print('Exported cache entry: ' + str(entry))
sys.exit(2 if entry.name == 'second' else 0)
''')
        self.ignition.chmod(0o700)
        with (self.state / 'lock').open('a') as lock:
            prepare.prepare(self.state, lock_fd=lock.fileno())
            (self.state / 'fail').touch()
            with self.assertRaises(subprocess.CalledProcessError):
                prepare.prepare(self.state, lock_fd=lock.fileno())
        recorded = Path(prepare.marker(self.state).read_text().strip())
        self.assertEqual(recorded, self.state / 'cores/first/model.safetensors')

    def test_adaptive_setting_reuses_only_matching_graphs(self):
        def record(profile, label):
            target = self.state / 'cores' / label
            target.mkdir(parents=True)
            core = target / 'model.safetensors'
            core.write_bytes(b'signed bytes')
            prepare.publish(self.state, [str(target)], PROFILES[profile])
            return str(core)

        original = record('control', 'baseline')
        candidate = record('fixed32', 'candidate')
        self.assertEqual(prepare.existing_marker(self.state, PROFILES['balanced']).read_text().strip(), candidate)
        self.assertEqual(prepare.existing_marker(self.state, PROFILES['adaptive']).read_text().strip(), original)
        self.assertFalse(prepare.existing_marker(self.state, PROFILES['wide']).exists())
        self.assertEqual(prepare.marker(self.state, PROFILES['verify']), prepare.marker(self.state, PROFILES['dynamic']))
        self.assertNotEqual(prepare.marker(self.state, PROFILES['dynamic']), prepare.marker(self.state, CONTROL))
        with patch.object(prepare.bootstrap, 'HYPERFLARE', 'changed'):
            self.assertFalse(prepare.existing_marker(self.state, CONTROL).exists())

    def test_original_install_does_not_reexport_or_leak_into_trials(self):
        with patch.dict(os.environ, IGNITION_BIN=''):
            old = self.state / f'{prepare.MODEL_ID}-{prepare.bootstrap.RECIPES[:12]}.core'
            old.write_text('/previous/core\n')
            self.assertEqual(prepare.existing_marker(self.state, CONTROL), old)
            self.assertFalse(prepare.existing_marker(self.state, PROFILES['prefill4k']).exists())
            with patch.dict(prepare.bootstrap.INPUTS, {'requirements/uv.lock': 'different'}):
                self.assertFalse(prepare.existing_marker(self.state, CONTROL).exists())

    def test_export_cannot_select_an_unrelated_or_ambiguous_entry(self):
        unrelated = self.target.directory(self.hub)
        for entries in ([str(unrelated)], [str(unrelated), str(unrelated)], []):
            with self.subTest(entries=entries), self.assertRaises(RuntimeError):
                prepare.publish(self.state, entries)
        self.assertFalse(prepare.marker(self.state).exists())
