"""Offline edge cases for the opt-in managed Ignition wrapper."""
from dataclasses import dataclass
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import bootstrap
import experimental


class ExperimentalTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ignition = bootstrap.TOOLS / 'exporter/venv/bin/ignition'
        self.args = ['export', str(self.state / 'local weights'), '--config', str(self.state / 'glimmer.toml'),
                     '--gpus', '0', '--compile-workers', '2']

    def test_dry_run_does_not_fetch_or_create_state(self):
        missing = self.state / 'missing'
        with patch('assets._unpack', side_effect=AssertionError('dry-run fetched upstream')):
            command = experimental.command('splitk', self.ignition, self.args, missing,
                                           dry_run=True, offline=False)
        self.assertFalse(missing.exists())
        self.assertEqual(command[0], str(self.ignition.with_name('python')))
        self.assertEqual(command[-len(self.args):], self.args)

    def test_unmanaged_ignition_is_not_eligible_even_in_dry_run(self):
        with self.assertRaisesRegex(ValueError, 'managed Ignition'):
            experimental.command('pdl', self.state / 'custom-ignition', self.args, self.state,
                                 dry_run=True, offline=True)

    def test_offline_missing_overlay_and_modified_overlay_are_not_used(self):
        with patch('assets._unpack', side_effect=AssertionError('offline attempted download')):
            with self.assertRaisesRegex(RuntimeError, 'offline split-K.*prefetch-splitk'):
                experimental.command('splitk', self.ignition, self.args, self.state,
                                     dry_run=False, offline=True)
            destination = experimental._source_dir(self.state)
            (destination / 'b12x').mkdir(parents=True)
            (destination / 'b12x' / '__init__.py').write_text('raise AssertionError("unverified overlay")')
            with self.assertRaisesRegex(RuntimeError, 'overlay is incomplete or modified'):
                experimental.command('splitk', self.ignition, self.args, self.state,
                                     dry_run=False, offline=True)

    def test_incomplete_online_overlay_does_not_become_the_offline_source(self):
        def unpack(root, asset, tree, *, prefixes):
            shim = tree / '_compat' / 'b12x' / '__init__.py'
            shim.parent.mkdir(parents=True)
            shim.write_text('_root = Path(_flashinfer.origin).parent / "experimental" / "b12x"\n')

        with patch('assets._unpack', side_effect=unpack):
            with self.assertRaisesRegex(RuntimeError, 'overlay is incomplete or modified'):
                experimental.prefetch_splitk(self.state)
        self.assertFalse(experimental._source_dir(self.state).exists())

    def test_offline_prefetch_rejects_symlinked_source_parent(self):
        elsewhere = self.state / 'default'
        elsewhere.mkdir()
        (self.state / 'experimental').symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaisesRegex(RuntimeError, 'must not be a link'):
            experimental.prefetch_splitk(self.state, offline=True)

    def test_overlay_rejects_symlink_even_if_target_has_identical_bytes(self):
        tree = self.state / 'b12x'
        tree.mkdir()
        source = tree / 'kernel.py'
        source.write_text('')
        expected = experimental._tree_digest(tree)
        source.rename(self.state / 'real.py')
        source.symlink_to(self.state / 'real.py')
        with patch.object(experimental, '_SPLITK_TREE', expected):
            with self.assertRaisesRegex(RuntimeError, 'unexpected symbolic link'):
                experimental._verify_splitk(self.state)

    def test_profile_caches_are_under_managed_cores_but_never_shared(self):
        cores = self.state / 'cores'
        profiles = [experimental.core_cache(kind, self.state) for kind in ('pdl', 'fp8', 'splitk')]
        for cache in profiles:
            self.assertEqual(cache.parent, cores / 'experimental')
        self.assertEqual(len(set(profiles)), 3)

    def test_preparation_override_reaches_frozen_dtype_and_validates_result(self):
        @dataclass(frozen=True)
        class Config:
            kv_cache_dtype: str = 'bf16'

        torch = SimpleNamespace(version=SimpleNamespace(hip=None), cuda=SimpleNamespace(
            is_available=lambda: True, get_device_capability=lambda index: (12, 1)))
        glimmer = ModuleType('hyperflare_recipes.recipes.muse_glimmer')
        glimmer.bootstrap = SimpleNamespace(PreparationConfig=Config)
        original_capture = lambda **kwargs: ({'decode': object()}, {'decode': object()})
        glimmer.bootstrap.capture_forwards = original_capture
        original_config = Config()
        accepted, closed = [], []

        def prepare_local(snapshot, config):
            accepted.append(config.kv_cache_dtype)
            glimmer.bootstrap.capture_forwards(compile_decoder=True)
            return SimpleNamespace(memory_report={'kv_dtype': 'bfloat16'}, server_config={'identity': 'base'},
                                   close=lambda: closed.append(True))

        glimmer.bootstrap.prepare = prepare_local
        plan = SimpleNamespace(world_size=1, tuning_gpus=())

        def prepare(snapshot, plan, **options):
            return glimmer.bootstrap.prepare(snapshot, original_config)

        with patch.dict('sys.modules', {'torch': torch, glimmer.__name__: glimmer}):
            with self.assertRaisesRegex(RuntimeError, 'did not apply fp8'):
                experimental._prepare_glimmer(prepare, 'fp8', 'fp8-tag', Path('model'), plan,
                                             compile_forwards=True)
        self.assertEqual(accepted, ['fp8'])
        self.assertEqual(closed, [True])
        self.assertEqual(original_config.kv_cache_dtype, 'bf16')
        self.assertIs(glimmer.bootstrap.prepare, prepare_local)
        self.assertIs(glimmer.bootstrap.capture_forwards, original_capture)


if __name__ == '__main__':
    unittest.main()
