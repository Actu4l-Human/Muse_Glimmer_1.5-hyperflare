"""Export one signed, text-only GB10 core using the pinned Glimmer recipe."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import bootstrap
from checkpoint import ASSISTANT, MODEL_ID, TARGET, verified_view


MAX_ACTIVE = 4
PREFILL = 2048


def marker(state):
    return state / f'{MODEL_ID}-{bootstrap.RECIPES[:12]}.core'


def _write(path, content):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content)
        temporary.replace(path)


def configure(state):
    # Use our own development signer, caches and runtime defaults, never an
    # unrelated ~/.config/flare/config.toml. Only Ignition creates signing keys.
    paths = {'hub_cache': state / 'verified-hub', 'core_cache': state / 'cores', 'kernel_cache': state / 'kernels'}
    data = '[paths]\n' + ''.join(f'{name} = {json.dumps(str(path), ensure_ascii=False)}\n'
                               for name, path in paths.items())
    config = state / 'glimmer.toml'
    if config.exists():
        if config.read_text() != data:
            raise RuntimeError(f'unexpected managed configuration: {config}; move it aside before retrying')
        return
    _write(config, data)


def export_command(ignition, state):
    # The recipe alias would download Meta's unmodified checkpoint. The local
    # directory selects the same recipe by architecture with our actual weights.
    return [str(ignition), 'export', str(state / MODEL_ID), '--config', str(state / 'glimmer.toml'),
            '--gpus', '0', '--compile-workers', '2', '--max-concurrency', str(MAX_ACTIVE),
            '--prefill-chunk-size', str(PREFILL), '--mtp-draft-tokens', '15', '--no-mtp-adaptive-verification']


def publish(state, entries):
    if len(entries) != 1 or not Path(entries[0]).is_absolute():
        raise RuntimeError('Ignition did not report one absolute cache entry; check the export log')
    core = (Path(entries[0]) / 'model.safetensors').resolve(strict=True)
    if not core.is_relative_to((state / 'cores').resolve()) or not core.is_file() or not core.stat().st_size:
        raise RuntimeError(f'invalid exported core: {core}')
    _write(marker(state), str(core) + '\n')
    print(f'Prepared runtime core: {core}')
    return str(core)


def prepare(state, *, dry_run=False, lock_fd=None):
    managed = not os.getenv('IGNITION_BIN')
    ignition = bootstrap.TOOLS / 'exporter/venv/bin/ignition' if managed else Path(os.environ['IGNITION_BIN'])
    hub = Path(os.environ['HF_CACHE']) / 'hub'
    command = export_command(ignition, state)
    offline = os.environ['HF_HUB_OFFLINE'] == '1'
    if dry_run:
        if managed:
            print(f'Exporter: Hyperflare {bootstrap.VERSION} @{bootstrap.HYPERFLARE}, recipes PR 571 @{bootstrap.RECIPES}')
        for snapshot in (TARGET, ASSISTANT):
            print(f'Would verify {snapshot.repo}@{snapshot.revision} in {hub} (offline={offline})')
        print(shlex.join(command))
        return f'<core recorded in {marker(state)}>'

    if managed:
        bootstrap.ensure(bootstrap.TOOLS, 'exporter', offline=offline)
    if not ignition.is_file() or not os.access(ignition, os.X_OK):
        raise RuntimeError(f'IGNITION_BIN not executable: {ignition}')
    cached = state / 'verified-hub'
    verified_view(TARGET, hub, state / MODEL_ID, ignition)
    verified_view(ASSISTANT, hub, ASSISTANT.directory(cached), ignition)
    # The recipe calls snapshot_download for its pinned assistant. Keep it
    # offline against only our verified view, even during an online first run.
    cuda = os.getenv('CUDA_HOME') or '/usr/local/cuda'
    env = {key: os.environ[key] for key in ('HOME', 'CUDA_VISIBLE_DEVICES', 'LD_LIBRARY_PATH') if key in os.environ}
    env.update(PATH=f'{ignition.parent}:{cuda}/bin:/usr/bin:/bin', CUDA_HOME=cuda, PYTHONNOUSERSITE='1',
               HF_HOME=str(state / 'hf'), HF_HUB_CACHE=str(cached), HF_HUB_OFFLINE='1', LC_ALL='C.UTF-8')
    print('Exporting Muse Glimmer 1.5 on GPU 0. Initial tuning and graph capture can take a while.', flush=True)
    prefix = 'Exported cache entry: '
    entries = []
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True, pass_fds=(lock_fd,)) as child:
        for line in child.stdout:
            print(line, end='', flush=True)
            if line.startswith(prefix):
                entries.append(line[len(prefix):].rstrip('\n'))
        if child.wait():
            raise subprocess.CalledProcessError(child.returncode, command)
    return publish(state, entries)
