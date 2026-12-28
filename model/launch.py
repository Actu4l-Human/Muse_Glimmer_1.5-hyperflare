"""Muse Glimmer serving policy for the shared Hyperflare launcher."""

from pathlib import Path
import re
import subprocess
import sys

from stack import LaunchError


sys.path.insert(0, str(Path(__file__).resolve().parent / 'tools'))


def _limit(env, name, default, maximum):
    value = env.get(name, default)
    if not re.fullmatch(r'0|[1-9][0-9]{0,2}', value) or int(value) > maximum:
        raise LaunchError(f'{name} must be between 0 and {maximum}')
    return int(value)


def configure(args, env):
    # Stop must work without a configured release or a loadable exporter.
    from profiles import PROFILES

    name = env['FLARE_PROFILE']
    if name not in PROFILES:
        raise LaunchError(f'unknown FLARE_PROFILE: {name}')
    args.profile = PROFILES[name]
    if args.parallel > args.profile.slots:
        raise LaunchError(f'PARALLEL must be between 1 and {args.profile.slots} for {name}')
    if args.core and name != 'control':
        raise LaunchError('an explicit FLARE_CORE cannot be combined with a non-control profile')
    for key in ('FLARE_BIN', 'IGNITION_BIN'):
        if env.get(key) and not Path(env[key]).is_absolute():
            raise LaunchError(f'{key} must be an absolute path')
    if args.profile.experiment and env.get('IGNITION_BIN'):
        raise LaunchError('experimental profiles require the managed exporter; unset IGNITION_BIN')

    state = Path(env['STATE_DIR'])
    if not env.get('FLARE_TRUST_STORE'):
        env['FLARE_TRUST_STORE'] = str(state / 'trust.toml')
    if not env.get('FLARE_PUBLISHER_KEYS') and (
            not args.core or Path(args.core).is_relative_to((state / 'cores').resolve())):
        env['FLARE_PUBLISHER_KEYS'] = str(state / 'development-publisher.json')
    memory = _limit(env, 'PREFIX_CACHE_MEMORY_GIB', '0', 16)
    args.memory = f'{memory}G' if memory else '0'
    args.checkpoint_work = _limit(env, 'PREFIX_CACHE_WORK_PERCENT', '5', 100)


def server_config(args, env) -> str:
    from glimmer_prepare import config_text

    # The launcher has parsed CONTEXT and disk GiB by this point.
    if args.context < args.profile.chunk:
        raise LaunchError(f'CONTEXT must cover at least the {args.profile.chunk}-token prefill chunk')
    if args.disk_gib > 16:
        raise LaunchError('PREFIX_CACHE_DISK_GIB must be between 0 and 16')
    if args.disk_gib and args.stop_timeout <= 5:
        raise LaunchError('STOP_TIMEOUT must exceed the 5s disk cache drain')
    return config_text(Path(env['STATE_DIR']), args.checkpoint_work)


def ready_request(args, env) -> dict:
    # The chat template ignores enable_thinking and defaults to xhigh reasoning, which
    # spends the launcher's 16-token probe before any visible answer.
    return {'reasoning_effort': 'low', 'max_tokens': 512}

def required_flags(args, env) -> dict[str, str]:
    return {'--memory-limit': 'the Glimmer 40G memory limit',
            '--prefix-cache-memory': 'PREFIX_CACHE_MEMORY_GIB',
            '--prefix-cache-disk-limit': 'PREFIX_CACHE_DISK_GIB'}


def _optional_flags(args):
    flags = []
    if args.disk_gib:
        flags.append('--prefix-cache-drain-on-shutdown=5s')
    if args.profile.adaptive:
        flags.append('--mtp-adaptive-verification')
    return flags


def check_help(args, env, help_text: bytes):
    # Clap hides adaptive verification and displays drain as an optional =value.
    # Parse both before replacing an active service, without loading a core.
    flags = _optional_flags(args)
    if flags:
        probe = subprocess.run([args.binary, 'run', *flags, '--help'], env=env,
                               stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=args.inspect_timeout)
        if probe.returncode:
            raise LaunchError(f"FLARE_BIN does not support {' '.join(flags)}")


def _check_cache(profile, state, core):
    # Several overlays have identical signed geometry. Check the actual path
    # from the locked marker, including after automatic preparation.
    actual = core.resolve()
    if profile.experiment:
        root = profile.exporter().core_cache(profile.experiment, state)
        matches = actual.is_relative_to(root.resolve())
    else:
        matches = not actual.is_relative_to((state / 'cores/experimental').resolve())
    if not matches:
        raise LaunchError('experimental cache does not match the selected profile; re-export it')


def run_command(args, env, run: list[str]) -> list[str]:
    core = Path(run[2])
    if not args.core and core.is_absolute():  # Dry-run before export has no path yet.
        _check_cache(args.profile, Path(env['STATE_DIR']), core)
    run.extend(['--memory-limit', '40G'])
    if args.disk_gib:
        # Core supplies the private, release-specific disk store and its limits.
        run[run.index('--prefix-cache-memory') + 1] = args.memory
        if hasattr(args, 'study_cache_dir'):
            run[run.index('--prefix-cache-disk') + 1] = str(args.study_cache_dir)
    else:
        run.extend(['--prefix-cache-memory', args.memory, '--prefix-cache-disk-limit', '0'])
    run.extend(_optional_flags(args))
    return run


def _check_kv(profile, preparation):
    if not isinstance(preparation, dict):
        return
    parameters = preparation.get('parameters', [])
    if not isinstance(parameters, list) or not all(isinstance(item, dict) for item in parameters):
        raise LaunchError('invalid signed KV cache parameters; re-export the selected profile')
    for parameter in parameters:
        if parameter.get('key') == 'kv_cache_dtype':
            dtype = parameter.get('value')
            break
    else:
        flags = preparation.get('reproduction_args')
        if not isinstance(flags, list):
            return
        # Ignition omits options equal to the recipe default.
        dtype = 'fp8'
        if '--kv-cache-dtype' in flags:
            index = flags.index('--kv-cache-dtype') + 1
            dtype = flags[index] if index < len(flags) else None
    if dtype != profile.kv:
        raise LaunchError(f'signed KV cache does not match the selected {profile.kv} profile; re-export it')


def check_core(args, env, report: dict):
    from glimmer_checkpoint import MODEL_ID
    from depth import WIDTHS

    model = report['model']
    if model.get('model_id') != MODEL_ID:
        raise LaunchError('not the pinned Muse Glimmer 1.5 Uncensored core; run scripts/prepare.sh')
    metadata = report.get('core')
    if not isinstance(metadata, dict) or metadata.get('signatures_verified') is not True:
        raise LaunchError('Flare could not verify core signatures')
    if args.core:
        return
    profile = args.profile
    spec = report.get('speculation') or {}
    if (model['max_active'] != profile.slots or model.get('prefill_chunk_size') != profile.chunk
            or not isinstance(spec, dict)
            or (profile.extra_widths and spec.get('widths') != list(WIDTHS))
            or (profile.drafts and (spec.get('fixed_width') != profile.drafts + 1
                                    or spec.get('token_capacity') != profile.rows))
            or (not profile.drafts and spec.get('widths'))):
        raise LaunchError('signed graph settings do not match the selected profile; re-export it')
    _check_kv(profile, report.get('preparation'))
