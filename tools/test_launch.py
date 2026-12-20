"""CLI edge cases which must fail or return before setup or model download."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from checkpoint import ASSISTANT, TARGET


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        project = Path(__file__).resolve().parents[1]
        for directory in ('scripts', 'tools'):
            shutil.copytree(project / directory, self.root / directory, ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy(project / 'start.sh', self.root)

    def preview(self, **env):
        return subprocess.run([self.root / 'start.sh', '--dry-run'], cwd=self.root, text=True,
                              env=dict(PATH=os.defpath, HOME=str(self.root), **env), capture_output=True, timeout=5)

    def test_dry_run_uses_literal_settings_and_does_not_create_state(self):
        (self.root / '.env').write_text('PORT=8889\nHF_CACHE="/cache/$(touch executed)"\n')
        result = self.preview(PORT='9999')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--port 9999', result.stdout)
        self.assertIn('/cache/$(touch executed)/hub', result.stdout)
        for snapshot in TARGET, ASSISTANT:
            self.assertIn(f'{snapshot.repo}@{snapshot.revision}', result.stdout)
        for name in ('executed', '.local', 'work'):
            self.assertFalse((self.root / name).exists())

    def test_invalid_plan_rejected_before_auto_install(self):
        for settings, detail in (({'HOST': '0.0.0.0'}, 'FLARE_API_KEY_FILE'), ({'PARALLEL': '5'}, 'PARALLEL'),
                                 ({'CONTEXT': '2047'}, 'CONTEXT'), ({'PREPARE': '0'}, 'no prepared core')):
            with self.subTest(settings=settings):
                result = self.preview(**settings)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(detail, result.stderr)
                self.assertFalse((self.root / 'work').exists())
