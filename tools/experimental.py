"""Opt-in, managed single-GB10 Ignition exports; no package installs or default-cache reuse."""

import argparse
from dataclasses import fields, replace
import fcntl
from functools import partial
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import sys
import tempfile


# Executed under -I: import project modules only from this checkout.
if __name__ == '__main__':
    sys.path.append(str(Path(__file__).resolve().parent))
import single_user


_SCRIPT = Path(__file__).resolve()
_FLASHINFER = '03328b4a663864ef233962fa633f28043ef5acdd'
_SPLITK = '5990830efd47842b6bed3b24d2eed4a399116198'
_SPLITK_URL = f'https://codeload.github.com/local-inference-lab/flashinfer/tar.gz/{_SPLITK}'
_SPLITK_ARCHIVE = 'cbd224d7cb1aa39dbf0d1bfd7d4bbc6c660aaa0dc2afde11f161bea87af7eb0b'
_SPLITK_TREE = 'f0cce13e90c71dbe30a356bd1ada4aae25652230c17265c5108556f83acdc3a4'
_LOCKED_DEPS = {'ignition': '0.1.0', 'hyperflare-recipes': '0.1.0', 'torch': '2.14.1+cu132',
                'triton': '3.8.0', 'flashinfer-python': '0.7.3', 'nvidia-cutlass-dsl': '4.8.1',
                'nvidia-cutlass-dsl-libs-cu13': '4.8.1', 'cuda-python': '13.3.1',
                'cuda-tile': '1.6.0', 'apache-tvm-ffi': '0.1.16'}
_CHANGES = {
    **{kind: {'variants': list(changes)} for kind, changes in single_user.VARIANTS.items()},
    'pdl': {'recipes_pr_572': 'b933b1dc03d21f48393e38d7e83731730d9c3c67', 'triton.enable_pdl': True},
    'fp8': {'PreparationConfig.kv_cache_dtype': 'fp8'},
    'splitk': {'recipes_pr_491': '6f7981ca8a9a7af4ea8f6a724cdbb4775ec29073',
               'flashinfer_pr_574_b12x_only': _SPLITK, 'archive_sha256': _SPLITK_ARCHIVE,
               'overlay_sha256': _SPLITK_TREE},
}


def _digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def identity(kind):
    """Fingerprint the selected experiment without requiring an installed exporter."""
    import bootstrap

    if kind not in _CHANGES:
        raise ValueError(f'unknown experimental export: {kind!r}')
    details = _CHANGES[kind]
    if kind in single_user.VARIANTS:
        details = dict(details, overlay_inputs=single_user.identity(kind))
    return dict(kind=kind, hyperflare_version=bootstrap.VERSION, hyperflare_revision=bootstrap.HYPERFLARE,
                recipes_revision=bootstrap.RECIPES, flashinfer_revision=_FLASHINFER,
                dependencies=dict(_LOCKED_DEPS), locked_inputs=dict(bootstrap.INPUTS),
                wrapper_sha256=_digest(_SCRIPT), **details)


def _tag(kind):
    digest = hashlib.sha256(json.dumps(identity(kind), sort_keys=True).encode()).hexdigest()
    return f'{kind}-{digest}'


def core_cache(kind, state):
    return state / 'cores' / 'experimental' / _tag(kind)


def _private_state(state):
    if not state.is_absolute():
        raise ValueError('experimental state path must be absolute')
    info = state.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('experimental state must be private and owned by you (chmod 700)')


def _source_dir(state):
    return state / 'experimental' / 'sources' / f'flashinfer-{_SPLITK}'


def _private_directory(state, directory, *, create):
    parent = state
    for part in directory.relative_to(state).parts:
        parent /= part
        if create:
            try:
                parent.mkdir(mode=0o700)
            except FileExistsError:
                pass
        try:
            info = parent.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(info.st_mode):
            raise RuntimeError(f'experimental directory must not be a link or special file: {parent}')


def _tree_digest(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*'), key=lambda item: item.relative_to(root).as_posix()):
        if path.is_symlink():
            raise RuntimeError(f'unexpected symbolic link in b12x overlay: {path}')
        if path.is_dir():
            continue
        if not path.is_file():
            raise RuntimeError(f'unexpected entry in b12x overlay: {path}')
        digest.update(path.relative_to(root).as_posix().encode() + b'\0' + bytes.fromhex(_digest(path)))
    return digest.hexdigest()


def _verify_splitk(destination):
    tree = destination / 'b12x'
    if destination.is_symlink() or tree.is_symlink() or _tree_digest(tree) != _SPLITK_TREE:
        raise RuntimeError(f'pinned split-K b12x overlay is incomplete or modified: {destination}; move it aside')


def _replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError('upstream experimental patch no longer matches the pinned source')
    return text.replace(old, new, 1)


def prefetch_splitk(state, *, offline=False):
    """Stage only the reviewed FlashInfer b12x subtree, by archive and extracted-tree hashes."""
    _private_state(state)
    destination = _source_dir(state)
    root = destination.parent
    _private_directory(state, root, create=False)
    if destination.exists() or destination.is_symlink():
        _verify_splitk(destination)
        return destination
    if offline:
        setup = shlex.join(('python3.12', '-EBs', str(_SCRIPT), 'prefetch-splitk', str(state)))
        raise RuntimeError(f'offline split-K export requires the pinned b12x overlay; run {setup} while online')

    from assets import _Asset, _unpack

    _private_directory(state, root, create=True)
    with (root / 'prefetch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not destination.exists() and not destination.is_symlink():
            asset = _Asset(_SPLITK_URL, _SPLITK_ARCHIVE, 160 << 20, 32 << 20)
            with tempfile.TemporaryDirectory(dir=root, prefix='.splitk-') as temporary:
                staging = Path(temporary) / 'overlay'
                tree = staging / 'b12x'
                prefix = f'flashinfer-{_SPLITK}/flashinfer/experimental/b12x'
                _unpack(root, asset, tree, prefixes=(prefix,))
                # Keep upstream's canonical b12x/FlashInfer aliasing without importing
                # b12x from the old FlashInfer package or duplicating custom-op registration.
                shim = tree / '_compat' / 'b12x' / '__init__.py'
                (tree / '__init__.py').write_text(_replace_once(
                    shim.read_text(), 'Path(_flashinfer.origin).parent / "experimental" / "b12x"',
                    'Path(__file__).resolve().parent'))
                _verify_splitk(staging)
                staging.rename(destination)
        else:
            _verify_splitk(destination)
    return destination


def command(kind, ignition, args, state, *, dry_run, offline):
    """Replace only the executable; the standard Ignition CLI processes the same args."""
    import bootstrap

    if kind not in _CHANGES:
        raise ValueError(f'unknown experimental export: {kind!r}')
    ignition = Path(ignition)
    if ignition != bootstrap.TOOLS / 'exporter/venv/bin/ignition':
        raise ValueError('experimental export requires the managed Ignition installation (unset IGNITION_BIN)')
    if not args or args[0] != 'export':
        raise ValueError('experimental command requires Ignition export arguments')
    if not state.is_absolute():
        raise ValueError('experimental state path must be absolute')
    if not dry_run:
        _private_state(state)
        if kind == 'splitk':
            prefetch_splitk(state, offline=offline)
    return [str(ignition.with_name('python')), '-IB', str(_SCRIPT), '_export', kind, str(state), *args]


def _managed_site():
    import bootstrap

    stage = (bootstrap.TOOLS / 'exporter').resolve(strict=True)
    venv = stage / 'venv'
    if (Path(sys.prefix).resolve() != venv or not stage.is_relative_to(bootstrap.TOOLS.resolve())
            or (stage / '.installing').exists() or sys.version_info[:2] != (3, 12)):
        raise RuntimeError('experimental export requires the pinned managed Python 3.12 environment')
    for package, checkout, revision in (('ignition', 'hyperflare', bootstrap.HYPERFLARE),
                                        ('hyperflare-recipes', 'recipes', bootstrap.RECIPES)):
        source = stage / checkout
        origin = json.loads(metadata.distribution(package).read_text('direct_url.json') or '{}')
        if origin.get('url') != source.as_uri() or (source / '.git/HEAD').read_text().strip() != revision:
            raise RuntimeError(f'experimental export requires the managed {package} revision {revision}')
    if _digest(stage / 'hyperflare/uv.lock') != bootstrap.INPUTS['requirements/uv.lock']:
        raise RuntimeError('experimental export requires the pinned managed dependency lock')
    for name, version in _LOCKED_DEPS.items():
        if metadata.version(name) != version:
            raise RuntimeError(f'experimental export requires managed {name}=={version}')
    direct = json.loads(metadata.distribution('flashinfer-python').read_text('direct_url.json') or '{}')
    if direct.get('vcs_info', {}).get('commit_id') != _FLASHINFER:
        raise RuntimeError('experimental export requires the managed FlashInfer baseline')
    return venv / 'lib/python3.12/site-packages'


def _splitk_recipe(source, destination):
    # Adapted from Apache-2.0 hyperflare-recipes PR #491, pinned above. Glimmer's
    # attention, decoder and DFlash2 need QuantizedProjection, not its grouped
    # MLA WO or MoE paths. Backport only the standalone blockscaled path.
    # Only these two modules change. Keep ordinary sibling imports backed by the
    # read-only managed recipe via package __path__, including in spawned workers.
    for package in (Path('.'), Path('components'), Path('fixtures')):
        target = destination / package
        target.mkdir()
        original = source / package
        (target / '__init__.py').write_text((original / '__init__.py').read_text()
                                            + f'\n__path__.append({str(original)!r})\n')
    files = {
        'fixtures/blockscaled_gemm.py': (
            ('from b12x.preparation import PreparedCall\n', '''import torch
from b12x.preparation import PreparedCall


def candidate_flags(state, device):
    size = persistent_flags_bytes(state)
    return torch.zeros((size // 4,), dtype=torch.uint32, device=device) if size else None


def persistent_flags_bytes(state):
    size = int(getattr(state, "persistent_flags_bytes", 0) or 0)
    if size < 0 or size % 4:
        raise ValueError(f"invalid persistent split-K flag size: {size}")
    return size
'''),
            ('    storage = selected_workspace(state.required_workspace)\n', '''    storage = selected_workspace(state.required_workspace)
    flags = candidate_flags(state, operands.source.device)
    extra = {} if flags is None else {"flags": flags}
'''),
            ('                  activation_scale=activation_scale)\n',
             '                  activation_scale=activation_scale, **extra)\n'),
            ('    return PreparedCall(run=run, produce=operands.produce,\n'
             '                        output=operands.output, owners=(operands, storage, weight))\n',
             '''    owners = (operands, storage, weight) if flags is None else (operands, storage, weight, flags)
    return PreparedCall(run=run, produce=operands.produce, output=operands.output, owners=owners)
'''),
        ),
        'components/linear.py': (
            ('class QuantizedProjection:\n', '_experimental_nvfp4_flag_bindings = 0\n\n\nclass QuantizedProjection:\n'),
            ('        self.weight = weight\n        self.output = output\n        self.activation_scale = (',
             '        self.weight = weight\n        self.output = output\n        self.persistent_flags = None\n'
             '        self.activation_scale = ('),
            ('''        def prepare(state):
            storage = selected_workspace(state.required_workspace)
            return PreparedCall(run=lambda: state.run(source, values, scales, gain,
                                                       out=output, workspace=storage, activation_scale=self.activation_scale),
                                owners=prime_owners(workspace, storage) if storage is not None else ())
''', '''        def prepare(state):
            storage = selected_workspace(state.required_workspace)

            def run():
                flags = gemm_fixtures.candidate_flags(state, source.device)
                return state.run(source, values, scales, gain,
                                 out=output, workspace=storage, activation_scale=self.activation_scale,
                                 **({} if flags is None else {"flags": flags}))

            return PreparedCall(run=run, owners=prime_owners(workspace, storage) if storage is not None else ())

        def bind_flags(device=source.device):
            global _experimental_nvfp4_flag_bindings
            from b12x.preparation.types import require_prepared
            from ignition.preparation.persistent import persistent_zeros

            state = require_prepared(self.plan, "gemm.blockscaled_precision", device)
            size = gemm_fixtures.persistent_flags_bytes(state)
            if size:
                self.persistent_flags = persistent_zeros((size // 4,), torch.uint32, device)
                if state.query.recipe == "nvfp4":
                    _experimental_nvfp4_flag_bindings += 1
'''),
            ('''        register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)

    def functional(self, *, session, release_weight=False):
        """Keep selected plans while moving private storage into the forward.
''', '''        register_finalizer(session, lambda: setattr(self, "workspace", selected_workspace()), workspace=workspace)
        if not self.sm103:
            register_finalizer(session, bind_flags)

    def functional(self, *, session, release_weight=False):
        """Keep selected plans while moving private storage into the forward.
'''),
            ('''            activation_scale = getattr(self, "activation_scale", None)
            blockscaled.mm(source, self.weight if weight is None else weight,
                           out=output, plan=self.plan, workspace=workspace,
                           **({} if activation_scale is None else {"activation_global_scale": activation_scale}))
''', '''            activation_scale = getattr(self, "activation_scale", None)
            extra = {} if activation_scale is None else {"activation_global_scale": activation_scale}
            if self.persistent_flags is not None:
                extra["flags"] = self.persistent_flags
            blockscaled.mm(source, self.weight if weight is None else weight,
                           out=output, plan=self.plan, workspace=workspace, **extra)
'''),
        ),
    }
    for name, changes in files.items():
        text = (source / name).read_text()
        for old, new in changes:
            text = _replace_once(text, old, new)
        (destination / name).write_text(text)


def _prepare_glimmer(prepare, kind, tag, snapshot, plan, **options):
    # Runs only after Ignition chooses CUDA_VISIBLE_DEVICES and its cache environment.
    import torch
    from hyperflare_recipes.recipes.muse_glimmer import bootstrap as glimmer

    if plan.world_size != 1 or plan.tuning_gpus or not options.get('compile_forwards'):
        raise RuntimeError('experimental exports require one GPU and compiled serving forwards')
    if (torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(0) != (12, 1)):
        raise RuntimeError('experimental exports require an NVIDIA GB10 (SM121)')
    prepare_local, capture = glimmer.prepare, glimmer.capture_forwards
    captured = False

    def prepare_config(snapshot, config, **kwargs):
        if kind == 'fp8':
            config = replace(config, kv_cache_dtype='fp8')
        return prepare_local(snapshot, config, **kwargs)

    def capture_forwards(*args, **kwargs):
        nonlocal captured
        if kind == 'pdl':
            from torch._inductor import config

            # Same hardware gate as recipes #572 (already restricted to CUDA SM121),
            # with an explicit error rather than silently compiling without PDL.
            if not hasattr(config.triton, 'enable_pdl') or not kwargs.get('compile_decoder'):
                raise RuntimeError('managed Torch does not support compiled Triton PDL')
            compile_options = dict(kwargs.get('compile_options') or {})
            compile_options['triton.enable_pdl'] = True
            kwargs['compile_options'] = compile_options
        elif kind == 'splitk':
            if not linear._experimental_nvfp4_flag_bindings:
                raise RuntimeError('no Glimmer NVFP4 projection selected a kernel supporting persistent split-K flags')
        graphs, compiled = capture(*args, **kwargs)
        if not graphs or not compiled:
            raise RuntimeError('experimental export produced no compiled serving graphs')
        captured = True
        return graphs, compiled

    if kind == 'fp8' and not any(field.name == 'kv_cache_dtype' and field.default == 'bf16'
                                 for field in fields(glimmer.PreparationConfig)):
        raise RuntimeError('managed Glimmer no longer exposes the pinned BF16 preparation default')
    if kind == 'splitk':
        import inspect
        from b12x.gemm import blockscaled
        from hyperflare_recipes.components import linear
        from b12x.gemm.blockscaled._nvfp4_tc_gemv import nvfp4_tc_gemv_persistent_flags_enabled
        from b12x.gemm.blockscaled._ops import linear as packed_linear

        if (not callable(getattr(blockscaled, 'allocate_persistent_flags', None))
                or 'flags' not in inspect.signature(packed_linear).parameters
                or not nvfp4_tc_gemv_persistent_flags_enabled()):
            raise RuntimeError('selected b12x does not support persistent NVFP4 split-K flags')
        linear._experimental_nvfp4_flag_bindings = 0

    glimmer.prepare, glimmer.capture_forwards = prepare_config, capture_forwards
    try:
        prepared = prepare(snapshot, plan, **options)
    finally:
        glimmer.prepare, glimmer.capture_forwards = prepare_local, capture
    if not captured or (kind == 'fp8' and prepared.memory_report.get('kv_dtype') != 'float8_e4m3fn'):
        prepared.close()
        raise RuntimeError(f'Glimmer preparation did not apply {kind}')
    old_identity = prepared.server_config['identity']
    prepared.server_config['identity'] = hashlib.sha256(f'{old_identity}:{tag}'.encode()).hexdigest()
    return prepared


def _export(kind, state, args):
    from checkpoint import MODEL_ID

    _private_state(state)
    site = _managed_site()
    tag = _tag(kind)
    kernels = state / 'kernels' / 'experimental' / tag
    cache = state / 'cores' / 'experimental' / tag
    staging_root = state / 'experimental'
    xdg_cache = kernels / 'xdg'
    for directory in (xdg_cache, cache, staging_root):
        _private_directory(state, directory, create=True)
    # Ignition sets the explicit compiler caches. Isolate XDG fallbacks as well
    # and keep independently spawned optimizer workers from writing into the venv.
    os.environ.update(XDG_CACHE_HOME=str(xdg_cache), PYTHONDONTWRITEBYTECODE='1')
    with tempfile.TemporaryDirectory(dir=staging_root, prefix='.export-') as staging:
        stage = Path(staging)
        recipe_root = site / 'hyperflare_recipes'
        # Bind the wrapper source (not unrelated project tools) into Ignition's
        # native export and forward-source identity, in addition to distinct caches.
        provenance = stage / 'provenance'
        provenance.mkdir()
        shutil.copyfile(_SCRIPT, provenance / 'experimental.py')
        roots = [('hyperflare_recipes', recipe_root), (f'glimmer-experimental:{tag}', provenance)]
        if kind == 'splitk':
            candidate = _source_dir(state)
            _private_directory(state, candidate, create=False)
            _verify_splitk(candidate)
            overlay = stage / 'hyperflare_recipes'
            _splitk_recipe(recipe_root, overlay)
            # b12x spawn preserves sys.path; Ignition's environment.apply sends
            # the same ordered paths to TorchInductor's subprocess workers.
            sys.path[:0] = [str(stage), str(candidate)]
            roots.extend((('b12x', candidate / 'b12x'), ('splitk_recipe_overlay', overlay)))
        elif kind in single_user.VARIANTS:
            overlay = stage / 'hyperflare_recipes'
            single_user.build(kind, recipe_root, overlay)
            sys.path.insert(0, str(stage))
            roots.append(('glimmer_overlay', overlay))

        from ignition.cli import main as ignition_main, serve
        from ignition.cli.config import Configuration
        from hyperflare_recipes.recipes.muse_glimmer.recipe import RECIPE

        def directory(configuration, name):
            if configuration.path == state / 'glimmer.toml':
                if name == 'core_cache':
                    return cache
                if name == 'kernel_cache':
                    return kernels
            return original_directory(configuration, name)

        def export(parsed):
            if (parsed.config != state / 'glimmer.toml' or Path(parsed.model or '') != state / MODEL_ID
                    or parsed.ranks != 1 or parsed.tp not in (None, '1') or parsed.tuning_gpus is not None
                    or parsed.export_destination is not None or parsed.no_weights or parsed.reuse_weights
                    or parsed.gpus != '0'):
                raise RuntimeError('experimental exports require the managed Glimmer config and local GPU 0 export')
            return original_export(parsed)

        original_export, original_directory = serve.export, Configuration.directory
        serve.export, Configuration.directory = export, directory
        try:
            experiment = replace(RECIPE, prepare=partial(_prepare_glimmer, RECIPE.prepare, kind, tag))
            return ignition_main(args, recipes=(experiment,), prog='ignition', source_roots=roots)
        finally:
            serve.export, Configuration.directory = original_export, original_directory


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    prefetch = actions.add_parser('prefetch-splitk', help='stage the pinned b12x-only source overlay')
    prefetch.add_argument('state', type=Path)
    exporting = actions.add_parser('_export')
    exporting.add_argument('kind', choices=_CHANGES)
    exporting.add_argument('state', type=Path)
    exporting.add_argument('args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        if args.action == '_export':
            return _export(args.kind, args.state, args.args)
        if not args.state.is_absolute():
            raise ValueError('experimental state path must be absolute')
        args.state.mkdir(mode=0o700, parents=True, exist_ok=True)
        print(prefetch_splitk(args.state))
        return 0
    except (OSError, RuntimeError, ValueError, metadata.PackageNotFoundError) as error:
        print(f'experimental Ignition: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(_main())
