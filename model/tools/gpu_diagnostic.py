"""Set up one offline, uncompiled Glimmer diagnostic in its own worker process."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile

import experimental
from glimmer_prepare import configure
from profiles import PROFILES
import single_user


@contextmanager
def gpu_config(state, profile, *, native_switch=False):
    """Stage before the first recipe import; never mix variants in a Python process."""
    if native_switch and profile != 'tree-context':
        raise ValueError('native switching requires the contextual tree overlay')
    site = experimental._managed_site()
    configure(state)
    if 'hyperflare_recipes' in sys.modules:
        raise RuntimeError('recipe already imported before diagnostic selection')
    with tempfile.TemporaryDirectory(dir=state, prefix='.diagnostic-') as staging:
        if profile != 'control':
            if profile in single_user.VARIANTS:
                single_user.build(profile, site / 'hyperflare_recipes', Path(staging) / 'hyperflare_recipes')
            else:
                overlay = PROFILES[profile].exporter()
                overlay.identity(profile)
                overlay.build(profile, site, Path(staging))
            if native_switch:
                from native_switch import stage
                stage(Path(staging))
            sys.path.insert(0, staging)
        try:
            from ignition.cli.config import Configuration
            from ignition.cli import environment
            from ignition.planning import discover_gpus

            config = Configuration.load(state / 'glimmer.toml')
            if profile != 'control':
                cache = state / 'kernels' / 'diagnostic' / experimental._tag(profile)
                experimental._private_directory(state, cache, create=True)
                config.values['paths']['kernel_cache'] = str(cache)
                os.environ['XDG_CACHE_HOME'] = str(cache / 'xdg')
            gpu = next((gpu for gpu in discover_gpus() if gpu.index == 0 and gpu.capability == (12, 1)), None)
            if gpu is None:
                raise RuntimeError('GPU 0 must be the project SM121 device')
            environment.apply(config, (gpu,))
            yield config
        finally:
            if profile != 'control':
                sys.path.remove(staging)
