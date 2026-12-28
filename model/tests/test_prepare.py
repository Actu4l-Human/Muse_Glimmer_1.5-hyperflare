"""Offline checks for the verified export views, core records and the profile plan."""
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from glimmer_checkpoint import Snapshot, export_view, verified_view
import glimmer_prepare
from profiles import CONTROL, PROFILES

PLANNER = Path(glimmer_prepare.__file__)


class Views(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.hub = self.state / 'cache/hub'
        self.ignition = self.state / 'ignition'
        self.enterContext(patch.dict(os.environ, {'HF_HUB_OFFLINE': '1'}))
        self.target = self.snapshot('test/target', b'edited weights')
        self.assistant = self.snapshot('test/draft', b'original assistant')
        self.enterContext(patch('glimmer_checkpoint.TARGET', self.target))
        self.enterContext(patch('glimmer_checkpoint.ASSISTANT', self.assistant))
        self.view = self.state / 'views/draft/model'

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
            export_view(self.hub, self.view, self.ignition, drafts=True)
        self.assertFalse((self.view / 'assistant').exists())

    def test_draft_view_embeds_only_the_pinned_assistant(self):
        for _ in range(2):  # A second export reuses the same verified view.
            export_view(self.hub, self.view, self.ignition, drafts=True)
        self.assertEqual({p.name for p in self.view.iterdir()}, {'model.safetensors', 'assistant'})
        self.assertEqual((self.view / 'assistant/model.safetensors').read_bytes(), b'original assistant')
        self.assertFalse((self.view / 'assistant/manifest.json').exists())
        (self.view / 'assistant/config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'unexpected checkpoint view'):
            export_view(self.hub, self.view, self.ignition, drafts=True)

    def test_text_view_refuses_a_stray_assistant(self):
        text = self.state / 'views/text/model'
        export_view(self.hub, text, self.ignition, drafts=False)
        self.assertEqual({p.name for p in text.iterdir()}, {'model.safetensors'})
        (text / 'assistant').mkdir()
        with self.assertRaisesRegex(ValueError, 'unexpected checkpoint view'):
            export_view(self.hub, text, self.ignition, drafts=False)


class Records(unittest.TestCase):
    def test_records_follow_export_inputs(self):
        state = Path('/state')
        marker = glimmer_prepare.marker
        self.assertTrue(marker(state, CONTROL).name.startswith(f'core-{glimmer_prepare.glimmer_stack.VERSION}-'))
        self.assertEqual(marker(state, PROFILES['verify']), marker(state, PROFILES['dynamic']))
        self.assertEqual(marker(state, PROFILES['adaptive']), marker(state, CONTROL))
        self.assertEqual(len({marker(state, PROFILES[name]) for name in ('control', 'fixed32', 'fixed64', 'fp8',
                                                                         'native', 'prefill4k', 'solo')}), 7)
        before = marker(state, CONTROL)
        with patch.object(glimmer_prepare.glimmer_stack, 'HYPERFLARE', 'changed'):
            self.assertNotEqual(marker(state, CONTROL), before)
        with patch.dict(os.environ, IGNITION_BIN='/opt/ignition'):
            self.assertNotEqual(marker(state, CONTROL), before)

    def test_draft_exports_set_the_profile_verification_capacity(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                args = profile.export_args()
                if profile.drafts:
                    self.assertIn('--speculative-token-capacity', args)
                    self.assertEqual(args[args.index('--speculative-token-capacity') + 1], str(profile.rows))
                else:
                    self.assertNotIn('--speculative-token-capacity', args)

    def test_every_export_is_text_only_with_an_explicit_kv_dtype(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                args = profile.export_args()
                self.assertIn('--language-model-only', args)
                self.assertEqual(args[args.index('--kv-cache-dtype') + 1], 'fp8' if name == 'fp8' else 'bf16')
                self.assertNotIn('--max-concurrency', args)
                self.assertNotIn('--gpus', args)


class Plan(unittest.TestCase):
    def plan(self, **env):
        state = self.enterContext(tempfile.TemporaryDirectory())
        result = subprocess.run([sys.executable, '-IB', PLANNER, 'shell'], capture_output=True, text=True,
                                env=dict(PATH=os.defpath, STATE_DIR=state, **env), timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        script = result.stdout + 'declare -p plan_error plan_slots plan_export_args 2>/dev/null || declare -p plan_error'
        shown = subprocess.run(['bash', '-c', script], capture_output=True, text=True, check=True).stdout
        return shown

    def test_profile_plan_for_the_launcher(self):
        shown = self.plan(FLARE_PROFILE='solo')
        self.assertIn('plan_slots="1"', shown)
        self.assertIn('[0]="--compile-workers"', shown)
        self.assertIn('plan_error=""', shown)
        self.assertIn('plan_slots="4"', self.plan(FLARE_PROFILE='control'))

    def test_invalid_selection_is_reported_not_planned(self):
        self.assertIn('unknown FLARE_PROFILE=wrong', self.plan(FLARE_PROFILE='wrong'))
        self.assertIn('managed exporter', self.plan(FLARE_PROFILE='pdl', IGNITION_BIN='/opt/ignition'))

    def test_shell_output_is_quoted(self):
        output = subprocess.run([sys.executable, '-IB', PLANNER, 'shell'], capture_output=True, text=True,
                                env=dict(PATH=os.defpath, STATE_DIR="/tmp/a b'$(x)", FLARE_PROFILE='control'),
                                timeout=30, check=True).stdout
        marker = next(line for line in output.splitlines() if line.startswith('plan_marker='))
        self.assertEqual(shlex.split(marker.split('=', 1)[1])[0][:len("/tmp/a b'$(x)")], "/tmp/a b'$(x)")
