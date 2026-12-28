"""Offline edge cases for the opt-in managed Ignition wrapper."""
from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
import tempfile
import tomllib
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import glimmer_stack as bootstrap
from glimmer_checkpoint import MODEL_ID
import experimental


class ExperimentalTests(unittest.TestCase):
    def setUp(self):
        self.state = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ignition = bootstrap.EXPORTER / 'venv/bin/ignition'
        self.view = self.state / 'views/draft' / MODEL_ID
        self.config = self.state / '.prepare.abcdefgh.toml'
        self.args = ['export', str(self.view), '--gpus', '0', '--max-concurrency', '4',
                     '--compile-workers', '2', '--config', str(self.config)]

    def test_experiment_identity_matches_the_managed_dependency_lock(self):
        with (bootstrap.PROJECT / 'requirements/uv.lock').open('rb') as source:
            packages = {item['name']: item for item in tomllib.load(source)['package']}
        identity = experimental.identity('pdl')
        self.assertEqual(identity['flashinfer_revision'], packages['flashinfer-python']['source']['git'].split('#')[1])
        for name, version in identity['dependencies'].items():
            if name != 'hyperflare-recipes':  # Installed from the separately pinned recipe tree.
                self.assertEqual(version, packages[name]['version'], name)

    def test_dry_run_does_not_fetch_or_create_state(self):
        missing = self.state / 'missing'
        with patch('glimmer_assets._unpack', side_effect=AssertionError('dry-run fetched upstream')):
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
        with patch('glimmer_assets._unpack', side_effect=AssertionError('offline attempted download')):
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

        with patch('glimmer_assets._unpack', side_effect=unpack):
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
        profiles = [experimental.core_cache(kind, self.state) for kind in ('pdl', 'solo', 'splitk')]
        for cache in profiles:
            self.assertEqual(cache.parent, cores / 'experimental')
        self.assertEqual(len(set(profiles)), 3)

    def test_pinned_overlays_stage_without_a_gpu(self):
        recipe = find_spec('hyperflare_recipes')
        if recipe is None or find_spec('b12x') is None:
            self.skipTest('requires the managed recipe and FlashInfer')
        import depth
        import matched_projection
        import single_user
        import tuned

        source = Path(recipe.origin).parent
        site = source.parent
        for kind, build, output in (
            ('splitk', lambda stage: experimental._splitk_recipe(source, stage / 'hyperflare_recipes'),
             'hyperflare_recipes/components/linear.py'),
            ('fused', lambda stage: single_user.build('fused', source, stage / 'hyperflare_recipes'),
             'hyperflare_recipes/recipes/muse_glimmer/attention.py'),
            ('hidden', lambda stage: depth.build('hidden', site, stage),
             'hyperflare_recipes/recipes/muse_glimmer/draft_weights.py'),
            ('distilled', lambda stage: tuned.build('distilled', site, stage),
             'hyperflare_recipes/recipes/muse_glimmer/draft_weights.py'),
            ('matched-stream', lambda stage: matched_projection.build('matched-stream', site, stage),
             'b12x/gemm/blockscaled/_glimmer_gb10_stream_w4a16.py'),
        ):
            with self.subTest(kind=kind):
                stage = self.state / kind
                stage.mkdir()
                build(stage)
                self.assertTrue((stage / output).is_file())
                for path in stage.rglob('*.py'):
                    compile(path.read_bytes(), str(path), 'exec')

    def test_template_export_redirects_only_managed_cache_paths(self):
        @dataclass(frozen=True)
        class Recipe:
            prepare: object

        class Config:
            path = self.config

            def directory(self, name):
                return self.path.parent / name

        def export(parsed):
            config = Config()
            return tuple(config.directory(key) for key in ('core_cache', 'kernel_cache', 'hub_cache'))

        def main(argv, **kwargs):
            parsed = SimpleNamespace(config=Path(argv[-1]), model=argv[1], ranks=1, tp=None, tuning_gpus=None,
                                     export_destination=None, no_weights=False, reuse_weights=False, gpus='0')
            return cli.serve.export(parsed)

        cli = ModuleType('ignition.cli')
        cli.main, cli.serve = main, SimpleNamespace(export=export)
        recipe = 'hyperflare_recipes.recipes.muse_glimmer.recipe'
        modules = {cli.__name__: cli, 'ignition.cli.config': SimpleNamespace(Configuration=Config),
                   recipe: SimpleNamespace(RECIPE=Recipe(None))}
        self.config.touch()
        with (patch.dict('sys.modules', modules), patch.dict(os.environ),
              patch.object(experimental, '_managed_site', return_value=self.state)):
            core, kernel, hub = experimental._export('pdl', self.state, self.args)
            self.assertEqual(core, experimental.core_cache('pdl', self.state))
            self.assertEqual(kernel, self.state / bootstrap.KERNELS / 'experimental' / core.name)
            self.assertEqual(hub, self.state / 'hub_cache')
            for index, bad in ((1, self.state / MODEL_ID), (-1, self.state.parent / self.config.name)):
                with self.subTest(index=index), self.assertRaises(RuntimeError):
                    args = self.args.copy()
                    args[index] = str(bad)
                    experimental._export('pdl', self.state, args)
        self.assertIs(cli.serve.export, export)
        self.assertEqual(Config().directory('core_cache'), self.state / 'core_cache')


if __name__ == '__main__':
    unittest.main()
