"""Export one signed, text-only GB10 core using the pinned Glimmer recipe."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import bootstrap
from checkpoint import ASSISTANT, MODEL_ID, TARGET, verified_view
from profiles import CONTROL, ORIGINAL


def marker(state, profile=CONTROL):
    return state / f'{MODEL_ID}-{profile.fingerprint()}.core'


def existing_marker(state, profile):
    current = marker(state, profile)
    if not current.exists() and profile.fingerprint() == ORIGINAL:
        original = state / f'{MODEL_ID}-{bootstrap.RECIPES[:12]}.core'
        if original.exists():
            return original
    return current


def _write(path, content):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content)
        temporary.replace(path)


def config_path(state, checkpoint_work=5):
    return state / ('glimmer.toml' if checkpoint_work == 5 else f'glimmer-work-{checkpoint_work}.toml')


def configure(state, checkpoint_work=5):
    # Use our own development signer, caches and runtime defaults, never an
    # unrelated ~/.config/flare/config.toml. Only Ignition creates signing keys.
    paths = {'hub_cache': state / 'verified-hub', 'core_cache': state / 'cores', 'kernel_cache': state / 'kernels'}
    data = '[paths]\n' + ''.join(f'{name} = {json.dumps(str(path), ensure_ascii=False)}\n'
                               for name, path in paths.items())
    # Flare 0.7.7 accepts this only via [server]. Keep the exporter and the
    # default service on their original config, including after a restart.
    if checkpoint_work != 5:
        data += f'\n[server]\nscheduler_checkpoint_extra_work_fraction = {checkpoint_work / 100}\n'
    config = config_path(state, checkpoint_work)
    if config.exists():
        if config.read_text() != data:
            raise RuntimeError(f'unexpected managed configuration: {config}; move it aside before retrying')
        return
    _write(config, data)


def export_command(ignition, state, profile=CONTROL, *, dry_run=False):
    # The recipe alias would download Meta's unmodified checkpoint. The local
    # directory selects the same recipe by architecture with our actual weights.
    args = ['export', str(state / MODEL_ID), '--config', str(state / 'glimmer.toml'), *profile.flags()]
    if profile.experiment:
        if os.getenv('IGNITION_BIN'):
            raise ValueError('experimental profiles require the managed exporter; unset IGNITION_BIN')
        import experimental
        return experimental.command(profile.experiment, ignition, args, state, dry_run=dry_run,
                                    offline=os.environ['HF_HUB_OFFLINE'] == '1')
    return [str(ignition), *args]


def publish(state, entries, profile=CONTROL):
    if len(entries) != 1 or not Path(entries[0]).is_absolute():
        raise RuntimeError('Ignition did not report one absolute cache entry; check the export log')
    core = (Path(entries[0]) / 'model.safetensors').resolve(strict=True)
    root = state / 'cores'
    if profile.experiment:
        import experimental
        root = experimental.core_cache(profile.experiment, state)
    if not core.is_relative_to(root.resolve()) or not core.is_file() or not core.stat().st_size:
        raise RuntimeError(f'invalid exported core: {core}')
    _write(marker(state, profile), str(core) + '\n')
    print(f'Prepared runtime core: {core}')
    return str(core)


def prepare(state, profile=CONTROL, *, dry_run=False, lock_fd=None):
    managed = not os.getenv('IGNITION_BIN')
    ignition = bootstrap.TOOLS / 'exporter/venv/bin/ignition' if managed else Path(os.environ['IGNITION_BIN'])
    hub = Path(os.environ['HF_CACHE']) / 'hub'
    offline = os.environ['HF_HUB_OFFLINE'] == '1'
    if dry_run:
        command = export_command(ignition, state, profile, dry_run=True)
        if managed:
            print(f'Exporter: Hyperflare {bootstrap.VERSION} @{bootstrap.HYPERFLARE}, recipes PR 571 @{bootstrap.RECIPES}')
        for snapshot in ((TARGET, ASSISTANT) if profile.drafts else (TARGET,)):
            print(f'Would verify {snapshot.repo}@{snapshot.revision} in {hub} (offline={offline})')
        print(shlex.join(command))
        return f'<core recorded in {marker(state, profile)}>'

    if managed:
        bootstrap.ensure(bootstrap.TOOLS, 'exporter', offline=offline)
    if not ignition.is_file() or not os.access(ignition, os.X_OK):
        raise RuntimeError(f'IGNITION_BIN not executable: {ignition}')
    cached = state / 'verified-hub'
    verified_view(TARGET, hub, state / MODEL_ID, ignition)
    if profile.drafts:
        verified_view(ASSISTANT, hub, ASSISTANT.directory(cached), ignition)
    command = export_command(ignition, state, profile)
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
    return publish(state, entries, profile)
