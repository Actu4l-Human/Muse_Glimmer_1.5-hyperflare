"""Set up one offline, uncompiled Glimmer diagnostic in its own worker process."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import tempfile

import depth
import experimental
import gb10
from prepare import configure
import single_user
import tuned


@contextmanager
def gpu_config(state, profile):
    """Stage before the first recipe import; never mix variants in a Python process."""
    site = experimental._managed_site()
    configure(state)
    if 'hyperflare_recipes' in sys.modules:
        raise RuntimeError('recipe already imported before diagnostic selection')
    with tempfile.TemporaryDirectory(dir=state, prefix='.diagnostic-') as staging:
        if profile != 'control':
            if profile in gb10.OVERLAYS or profile in tuned.INPUTS or profile in depth.INPUTS:
                overlay = gb10 if profile in gb10.OVERLAYS else depth if profile in depth.INPUTS else tuned
                overlay.identity(profile)
                overlay.build(profile, site, Path(staging))
            else:
                single_user.build(profile, site / 'hyperflare_recipes', Path(staging) / 'hyperflare_recipes')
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
