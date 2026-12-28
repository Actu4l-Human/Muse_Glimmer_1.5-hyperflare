"""Plan the text-only Glimmer exports that scripts/prepare.sh runs, and the study tools reuse."""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

# model/config.sh and the export wrapper run this file under -I, which drops its directory.
# Insert it first: Ubuntu's dist-packages ship an unrelated `tuned` package.
if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import glimmer_stack  # noqa: E402
from glimmer_checkpoint import MODEL_ID, TARGET, export_view  # noqa: E402
from profiles import PROFILES  # noqa: E402


def view_path(state, profile):
    # Ignition signs the view's basename as model_id; only the parent differs by profile.
    return state / 'views' / ('draft' if profile.drafts else 'text') / MODEL_ID


def marker(state, profile):
    # Release-qualified and keyed by every export input (see Profile.fingerprint).
    return state / f'core-{glimmer_stack.VERSION}-{profile.fingerprint()}.path'


def existing_marker(state, profile):
    return marker(state, profile)


def _write(path, content):
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        temporary.write_text(content)
        temporary.replace(path)


def config_path(state, checkpoint_work=5):
    return state / ('glimmer.toml' if checkpoint_work == 5 else f'glimmer-work-{checkpoint_work}.toml')


def config_text(state, checkpoint_work=5):
    # Our own development signer, caches and runtime defaults, never an unrelated
    # ~/.config/flare/config.toml. Only Ignition creates signing keys.
    paths = {'hub_cache': state / 'verified-hub', 'core_cache': state / 'cores',
             'kernel_cache': state / glimmer_stack.KERNELS}
    data = '[paths]\n' + ''.join(f'{name} = {json.dumps(str(path), ensure_ascii=False)}\n'
                               for name, path in paths.items())
    if checkpoint_work != 5:
        data += f'\n[server]\nscheduler_checkpoint_extra_work_fraction = {checkpoint_work / 100}\n'
    return data


def configure(state, checkpoint_work=5):
    data = config_text(state, checkpoint_work)
    config = config_path(state, checkpoint_work)
    if config.exists():
        if config.read_text() != data:
            raise RuntimeError(f'unexpected managed configuration: {config}; move it aside before retrying')
        return
    _write(config, data)


def export_command(ignition, state, profile, *, dry_run=False):
    args = ['export', str(view_path(state, profile)), '--gpus', '0', '--max-concurrency', str(profile.slots),
            *profile.export_args(), '--config', str(config_path(state))]
    return experiment_command(ignition, state, profile, args, dry_run=dry_run) if profile.experiment \
        else [str(ignition), *args]


def experiment_command(ignition, state, profile, args, *, dry_run):
    if os.getenv('IGNITION_BIN'):
        raise ValueError('experimental profiles require the managed exporter; unset IGNITION_BIN')
    return profile.exporter().command(profile.experiment, ignition, args, state, dry_run=dry_run,
                                      offline=os.environ.get('HF_HUB_OFFLINE') == '1')


def _shell(env):
    def emit(name, value):
        print(f'{name}={shlex.quote(str(value))}')

    name = env.get('FLARE_PROFILE', 'control')
    profile = PROFILES.get(name)
    error = ''
    if profile is None:
        error = f'unknown FLARE_PROFILE={name}; profiles: {", ".join(sorted(PROFILES))}'
    elif profile.experiment and env.get('IGNITION_BIN'):
        error = 'experimental profiles require the managed exporter; unset IGNITION_BIN'
    emit('plan_error', error)
    emit('plan_model', TARGET.repo)
    emit('plan_revision', TARGET.revision)
    if error:
        return
    state = Path(env['STATE_DIR'])
    emit('plan_slots', profile.slots)
    emit('plan_drafts', profile.drafts)
    emit('plan_experiment', profile.experiment)
    emit('plan_marker', marker(state, profile))
    emit('plan_view', view_path(state, profile))
    print('plan_export_args=(' + ' '.join(map(shlex.quote, profile.export_args())) + ')')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('shell', help='print the selected profile plan as shell assignments')
    verify = commands.add_parser('verify', help='verify the checkpoints and link the export view')
    verify.add_argument('ignition', type=Path, help='Ignition beside the hf used for missing files')
    run = commands.add_parser('exec-export', help='run an experimental export (scripts/prepare.sh)')
    run.add_argument('argv', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    env = os.environ
    if args.command == 'shell':
        _shell(env)
        return
    state = Path(env['STATE_DIR'])
    profile = PROFILES[env['FLARE_PROFILE']]
    if args.command == 'verify':
        export_view(Path(env['HF_CACHE']) / 'hub', view_path(state, profile), args.ignition,
                    drafts=bool(profile.drafts))
        return
    # scripts/prepare.sh runs model/scripts/glimmer-ignition in place of Ignition; replace only the
    # executable and keep the arguments, including the --config it wrote.
    if not args.argv or args.argv[0] != 'export':
        parser.error('exec-export requires Ignition export arguments')
    command = experiment_command(glimmer_stack.EXPORTER / 'venv/bin/ignition', state, profile, args.argv,
                                 dry_run=False)
    os.execv(command[0], command)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f'glimmer_prepare: {error}')
