"""Manage one local Muse Glimmer Hyperflare server and its signed export on Linux."""
# Lifecycle and shell entry points adapted from Actu4l-Human/Qwen4-hyperflare
# at c9124357aff5f890a7f926ece5286d0ea2575417. The core and state are not interchangeable.
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import stat
import subprocess
import sys
from threading import Event, Thread
import time
import tomllib

import bootstrap
import depth
from checkpoint import MODEL_ID, TARGET
from prepare import config_path, configure, existing_marker, prepare
from profiles import PROFILES
from ready import ApiError, probe


class LaunchError(Exception):
    pass


@dataclass(frozen=True, repr=False)
class ActiveProcess:
    fd: int
    pid: int
    port: int
    command: list[str]
    snapshot: bytes


def number(value, name, limit):
    if not re.fullmatch('[1-9][0-9]{0,6}', value) or int(value) > limit:
        raise LaunchError(f'{name} must be between 1 and {limit}')
    return int(value)


def options(action, argv):
    env = os.environ
    parser = argparse.ArgumentParser(
        prog='scripts/prepare.sh' if action == 'prepare' else f'./{action}.sh', allow_abbrev=False,
        description=f'Manage {TARGET.repo} on one DGX Spark (text only).',
        epilog='See .env.example for settings. First launch requires interactive publisher review in Flare.',
    )
    if action != 'stop':
        parser.add_argument('--profile', choices=PROFILES, default=env.get('FLARE_PROFILE', 'control'),
                            help='named export and serving settings (default: control)')
    if action == 'start':
        parser.add_argument('mode', nargs='?', choices=['restart'], help='replace an existing managed server')
        parser.add_argument('--core', default=env.get('FLARE_CORE'), help='absolute path to a prepared Glimmer core')
        parser.add_argument('--parallel', default=env.get('PARALLEL'), help='concurrent requests (up to profile capacity)')
        parser.add_argument('--context', default=env.get('CONTEXT', '1114112'), help='shared KV pool in tokens')
        parser.add_argument('--foreground', action='store_true', help='stay attached to Flare')
        parser.add_argument('--no-scheduler-cost-cache', action='store_true',
                            help='do not read or write persistent graph timings for this launch')
    parser.add_argument('--dry-run', action='store_true', help='print the plan without writing or starting anything')
    args = parser.parse_args(argv)
    args.action = action
    args.dry_run |= env['DRY_RUN'] == '1'
    args.stop_timeout = number(env.get('STOP_TIMEOUT', '30'), 'STOP_TIMEOUT', 3600)
    if action == 'stop':
        return args
    if env.get('IGNITION_BIN') and not Path(env['IGNITION_BIN']).is_absolute():
        raise LaunchError('IGNITION_BIN must be an absolute path')
    if args.profile not in PROFILES:
        raise LaunchError('unknown FLARE_PROFILE; use --help to list profiles')
    args.profile = PROFILES[args.profile]
    if args.profile.experiment and env.get('IGNITION_BIN'):
        raise LaunchError('experimental profiles require the managed exporter; unset IGNITION_BIN')
    if action == 'prepare':
        return args
    if args.core and args.profile != PROFILES['control']:
        raise LaunchError('an explicit FLARE_CORE cannot be combined with a non-control profile')
    args.parallel = number(str(args.profile.slots) if args.parallel is None else args.parallel,
                           'PARALLEL', args.profile.slots)
    args.context = number(args.context, 'CONTEXT', 1114112)
    if args.context < args.profile.chunk:
        raise LaunchError(f'CONTEXT must cover at least the {args.profile.chunk}-token prefill chunk')
    args.wait = number(env.get('WAIT_TIMEOUT', '600'), 'WAIT_TIMEOUT', 86400)
    args.inspect_timeout = number(env.get('INSPECT_TIMEOUT', '60'), 'INSPECT_TIMEOUT', 3600)
    args.port = number(env.get('PORT', '8888'), 'PORT', 65535)
    args.host = env.get('HOST', '127.0.0.1')
    if args.host not in ('127.0.0.1', '0.0.0.0'):
        raise LaunchError('HOST must be 127.0.0.1 or 0.0.0.0')
    args.model = env.get('SERVED_NAME', TARGET.repo.split('/')[-1])
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./-]{0,199}', args.model):
        raise LaunchError('invalid SERVED_NAME')
    state = Path(env['STATE_DIR'])
    args.marker = existing_marker(state, args.profile)
    args.memory = cache_size('PREFIX_CACHE_MEMORY_GIB')
    args.disk = cache_size('PREFIX_CACHE_DISK_GIB')
    work = env.get('PREFIX_CACHE_WORK_PERCENT', '5')
    args.checkpoint_work = 0 if work == '0' else number(work, 'PREFIX_CACHE_WORK_PERCENT (or 0)', 100)
    if args.disk != '0':
        args.cache_dir = state / 'prefix-cache'
        if args.stop_timeout <= 5:
            raise LaunchError('STOP_TIMEOUT must exceed the 5s disk cache drain')
    args.managed = not env.get('FLARE_BIN')
    args.runtime_version = bootstrap.VERSION
    args.binary = env.get('FLARE_BIN') or str(bootstrap.TOOLS / 'flare/flare')
    args.trust_store = env.get('FLARE_TRUST_STORE') or str(state / 'trust.toml')
    args.key_file = env.get('FLARE_API_KEY_FILE')
    args.publisher = env.get('FLARE_PUBLISHER_KEYS')
    if args.host == '0.0.0.0' and not args.key_file:
        raise LaunchError('non-loopback serving requires FLARE_API_KEY_FILE')
    for name, path in [('FLARE_BIN', args.binary), ('FLARE_CORE', args.core), ('FLARE_API_KEY_FILE', args.key_file),
                       ('FLARE_PUBLISHER_KEYS', args.publisher), ('FLARE_TRUST_STORE', args.trust_store)]:
        if path and not Path(path).is_absolute():
            raise LaunchError(f'{name} must be an absolute path')
    if env.get('FOREGROUND', '0') not in ('0', '1') or env.get('PREPARE', 'auto') not in ('auto', '0'):
        raise LaunchError('FOREGROUND must be 0 or 1; PREPARE must be auto or 0')
    args.foreground |= env.get('FOREGROUND') == '1'
    args.auto = env.get('PREPARE', 'auto') == 'auto'
    return args


def cache_size(name):
    value = os.getenv(name, '0')
    if value == '0':
        return value
    return f'{number(value, name, 16)}G'


def read_key(path):
    if not path:
        return ''
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise LaunchError('FLARE_API_KEY_FILE must be a private regular file you own (chmod 600)')
    key = Path(path).read_bytes().removesuffix(b'\n')
    if not re.fullmatch(rb'[!-~]{1,4096}', key):
        raise LaunchError('FLARE_API_KEY_FILE must contain a single printable ASCII key without whitespace')
    return key.decode('ascii')


def resolve_core(args):
    if args.core:
        return args.core
    try:
        path = args.marker.read_text().strip()
    except FileNotFoundError:
        return None
    if not Path(path).is_absolute() or '\n' in path or '\r' in path:
        raise LaunchError(f'invalid {args.marker}; run scripts/prepare.sh')
    # Several overlays have identical signed graph geometry. A stale marker must
    # not turn a control run into an experiment, or label one trial as another.
    state = args.marker.parent
    actual = Path(path).resolve()
    if args.profile.experiment:
        root = args.profile.exporter().core_cache(args.profile.experiment, state)
        matches = actual.is_relative_to(root.resolve())
    else:
        matches = not actual.is_relative_to((state / 'cores/experimental').resolve())
    if not matches:
        raise LaunchError('experimental cache does not match the selected profile; re-export it')
    return path


def commands(args, core):
    state = args.marker.parent
    common = [core, '--tensor-parallel', '1', '--trust-store', args.trust_store]
    if args.publisher:
        common.extend(['--publisher-keys', args.publisher])
    elif not args.core or Path(core).is_relative_to((state / 'cores').resolve()):
        common.extend(['--publisher-keys', str(state / 'development-publisher.json')])
    common.extend(['--config', str(config_path(state, args.checkpoint_work))])
    inspect = [args.binary, 'inspect', *common, '--json']
    run = [args.binary, 'run', *common,
           '--gpus', '0', '--verify-weights', '--no-advertise', '--host', args.host, '--port', str(args.port),
           '--served-model-name', args.model, '--max-concurrency', str(args.parallel), '--memory-limit', '40G',
           '--kv-cache-limit', str(args.context), '--prefix-cache-memory', args.memory, '--prefix-cache-disk-limit', args.disk]
    if args.disk != '0':
        run.extend(['--prefix-cache-disk', str(args.cache_dir), '--prefix-cache-drain-on-shutdown=5s'])
    if args.no_scheduler_cost_cache:
        run.append('--no-scheduler-cost-cache')
    if args.profile.adaptive:
        run.append('--mtp-adaptive-verification')
    if os.environ['HF_HUB_OFFLINE'] == '1':
        run.append('--offline')
    if args.key_file:
        run.extend(['--api-key-file', args.key_file])
    return inspect, run


def recorded_identity(record, snapshot):
    invalid = LaunchError(f'invalid service record {record}; no signal sent')
    try:
        data = json.loads(snapshot)
    except (ValueError, RecursionError):
        raise invalid from None
    if not isinstance(data, dict):
        raise invalid
    pid, nonce, command, port = (data.get(name) for name in ('pid', 'nonce', 'command', 'port'))
    if (type(pid) is not int or not 0 < pid < 2**31
            or not isinstance(nonce, str) or not re.fullmatch('[0-9a-f]{48}', nonce)
            or not isinstance(command, list) or len(command) < 3
            or any(not isinstance(arg, str) or not arg or '\0' in arg for arg in command)
            or not Path(command[0]).is_absolute() or command[1] != 'run' or not Path(command[2]).is_absolute()
            or type(port) is not int or not 0 < port <= 65535):
        raise invalid
    return pid, nonce, command, port


def discard_record(record, snapshot):
    # Hold the management lock and never remove a different record.
    try:
        if record.read_bytes() == snapshot:
            record.unlink()
    except FileNotFoundError:
        pass


def exited(fd, timeout=0):
    return bool(select.select([fd], [], [], timeout)[0])


def matches_command(proc, command):
    argv = (proc / 'cmdline').read_bytes().removesuffix(b'\0').split(b'\0')
    # A shebang may prepend an interpreter and its argument. Compare the
    # original launch arguments without relying on a now-replaced executable.
    return len(command) <= len(argv) <= len(command) + 2 and all(
        os.fsencode(arg) == actual for arg, actual in zip(reversed(command), reversed(argv)))


@contextmanager
def owned_process(record):
    """Pin the PID before checking its per-launch nonce, including across PID reuse."""
    try:
        snapshot = record.read_bytes()
    except FileNotFoundError:
        yield None
        return
    pid, nonce, command, port = recorded_identity(record, snapshot)
    try:
        fd = os.pidfd_open(pid)
    except ProcessLookupError:
        pass
    else:
        try:
            if not exited(fd):
                marker = f'GLIMMER_LAUNCH_ID={nonce}'.encode()
                proc = Path(f'/proc/{pid}')
                try:
                    ours = (proc.stat().st_uid == os.getuid()
                            and marker in (proc / 'environ').read_bytes().split(b'\0')
                            and matches_command(proc, command))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    ours = False
                if not exited(fd):
                    if not ours:
                        raise LaunchError('recorded Flare process identity could not be verified; no signal sent; '
                                          'state retained')
                    yield ActiveProcess(fd, pid, port, command, snapshot)
                    return
        finally:
            os.close(fd)
    discard_record(record, snapshot)
    yield None


def stop(active, record, timeout):
    if not active:
        print('No managed Hyperflare process running.')
        return
    try:
        signal.pidfd_send_signal(active.fd, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if not exited(active.fd, timeout):
        raise LaunchError(f'Flare still draining after {timeout}s; state retained')
    discard_record(record, active.snapshot)
    print(f'Stopped Hyperflare (PID {active.pid}); core retained.')


def listening_sockets(host, port, *, overlapping=False):
    """Return local IPv4 TCP listeners for this bind address and optional overlaps."""
    address = f'{int.from_bytes(ipaddress.IPv4Address(host).packed, sys.byteorder):08X}'
    wanted_port = f'{port:04X}'
    with open('/proc/net/tcp') as table:
        next(table)
        sockets = set()
        for line in table:
            row = line.split()
            bound, local_port = row[1].split(':')
            if (local_port == wanted_port and row[3] == '0A'
                    and (address == bound or (overlapping and '00000000' in (address, bound)))):
                sockets.add(f'socket:[{row[9]}]')
    return sockets


def owns_listeners(pid, sockets):
    """Do not probe or take down a server if an unknown process also occupies its endpoint."""
    if sockets:
        try:
            for fd in Path(f'/proc/{pid}/fd').iterdir():
                try:
                    sockets.discard(os.readlink(fd))
                except FileNotFoundError:  # descriptors may close during enumeration
                    continue
                if not sockets:
                    return True
        except (FileNotFoundError, ProcessLookupError):  # process may exit during enumeration
            pass
    return False


def precheck_port(args, active):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((args.host, args.port))
        except OSError as exc:
            if not (exc.errno == errno.EADDRINUSE and active and args.port == active.port
                    and owns_listeners(active.pid, listening_sockets(args.host, args.port, overlapping=True))
                    and not exited(active.fd)):
                raise


def watched_probe(port, model, key, remaining, check_exit):
    # An accepted socket can outlive the listener PID. Watch the pidfd without
    # shortening the chat deadline for a live server or joining a stalled probe.
    done = Event()
    error = None

    def request():
        nonlocal error
        try:
            probe(port, model, key, remaining)
        except BaseException as exc:
            error = exc
        finally:
            done.set()

    Thread(target=request, daemon=True).start()
    deadline = time.monotonic() + remaining
    while not done.wait(0.1):
        check_exit()
        if time.monotonic() >= deadline:
            raise ApiError('readiness deadline expired')
    check_exit()
    if error is not None:
        raise error


def ready(fd, pid, args, key, child=None):
    url = f'http://127.0.0.1:{args.port}'
    deadline = time.monotonic() + args.wait
    last = 'not listening'

    def check_exit(timeout=0):
        if exited(fd, timeout):
            if child is not None:
                status = child.poll()
                raise LaunchError(f'Flare exited with status {status}')
            raise LaunchError(f'Flare (PID {pid}) exited while waiting for readiness')

    while time.monotonic() < deadline:
        check_exit()
        try:
            listening = owns_listeners(pid, listening_sockets(args.host, args.port))
        except OSError:
            check_exit()
            raise
        check_exit()
        remaining = deadline - time.monotonic()
        if listening and remaining > 0:
            try:
                watched_probe(args.port, args.model, key, remaining, check_exit)
            except ApiError as exc:
                last = str(exc)
            else:
                print(f'Hyperflare ready: {url}/v1  model={args.model}  PID={pid}', flush=True)
                return
        check_exit(max(0, min(0.25, deadline - time.monotonic())))
    check_exit()
    raise LaunchError(f'readiness timeout: {last}')


def _needs_review(store, publisher):
    """Choose the terminal, not trust: only Flare authenticates and accepts a signer."""
    if not publisher:
        return False
    try:
        with store.open('rb') as stream:
            trusted = tomllib.load(stream).get('trusted', [])
    except FileNotFoundError:
        return True
    return not any(entry.get('fingerprint') == publisher['fingerprint']
                   and entry.get('namespace') == publisher['namespace'] for entry in trusted)


def start(args, state, record, active, lock_fd, *, trace=False):
    key = read_key(args.key_file)
    if args.disk != '0':
        args.cache_dir.mkdir(mode=0o700, exist_ok=True)
        info = args.cache_dir.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise LaunchError('prefix-cache directory must be private and owned by you')
    core = resolve_core(args)
    if core is None and active:
        raise LaunchError('stop the managed service before preparing a new core')
    if core is None and not args.auto:
        raise LaunchError('no prepared core; run scripts/prepare.sh or set FLARE_CORE')
    if core is not None and not Path(core).is_file():
        raise LaunchError(f'missing core {core}; run scripts/prepare.sh or correct FLARE_CORE')
    if active and args.mode != 'restart':
        _, run = commands(args, core)
        if run != active.command:
            raise LaunchError('different serving settings; use ./start.sh restart')
        try:
            ready(active.fd, active.pid, args, key)
        finally:
            if exited(active.fd):
                discard_record(record, active.snapshot)
        return None
    precheck_port(args, active)
    if args.managed:
        bootstrap.ensure(bootstrap.TOOLS, 'runtime', offline=os.environ['HF_HUB_OFFLINE'] == '1')
    if not shutil.which(args.binary):
        raise LaunchError(f'FLARE_BIN not found: {args.binary}')
    env = {k: os.environ[k] for k in ('HOME', 'PATH', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES', 'TERM', 'LANG')
           if k in os.environ}
    version = subprocess.check_output([args.binary, '--version'], env=env, timeout=args.inspect_timeout).strip()
    if version != f'flare {args.runtime_version}'.encode():
        raise LaunchError(f'expected Flare {args.runtime_version}; check FLARE_BIN or use the pinned runtime')
    if core is None:
        core = prepare(state, args.profile, lock_fd=lock_fd)
    if args.checkpoint_work != 5:
        configure(state, args.checkpoint_work)
    inspect, run = commands(args, core)
    # Authenticate the core and check the revision before replacing a working process.
    report = json.loads(subprocess.check_output(inspect, env=env, timeout=args.inspect_timeout))
    model = report.get('model') if isinstance(report, dict) else None
    if not isinstance(model, dict) or model.get('model_id') != MODEL_ID:
        raise LaunchError('not the pinned Muse Glimmer 1.5 Uncensored core; run scripts/prepare.sh')
    if type(model.get('max_active')) is not int or model['max_active'] < args.parallel:
        raise LaunchError(f'core lacks capacity for {args.parallel} requests; lower PARALLEL or re-export')
    metadata = report.get('core')
    if not isinstance(metadata, dict) or metadata.get('signatures_verified') is not True:
        raise LaunchError('Flare could not verify core signatures')
    if not args.core:
        # A model ID alone does not distinguish a stale/wrong export record.
        spec = report.get('speculation') or {}
        profile = args.profile
        if (model['max_active'] != profile.slots or model.get('prefill_chunk_size') != profile.chunk
                or (profile.experiment == 'verify' and spec.get('widths') != list(depth.WIDTHS))
                or (profile.drafts and (spec.get('fixed_width') != profile.drafts + 1
                                        or spec.get('token_capacity') != profile.rows))
                or (not profile.drafts and spec.get('widths'))):
            raise LaunchError('signed graph settings do not match the selected profile; re-export it')
    publisher = metadata.get('publisher')
    store = Path(args.trust_store)
    review = _needs_review(store, publisher)
    if review:
        if not (sys.stdin.isatty() and sys.stderr.isatty()):
            raise LaunchError('first use requires publisher and terms review; run ./start.sh in an interactive terminal')
        print('First use: review the publisher and terms in Flare. This run stays in the foreground.',
              file=sys.stderr, flush=True)
        args.foreground = True
    precheck_port(args, active)
    if active:
        stop(active, record, args.stop_timeout)
    nonce = secrets.token_hex(24)
    if trace:
        # profile.sh starts Nsight under env -i. Without QUADD_CUDA_CONFIG,
        # its injected child records whole graphs even in --cuda-graph-trace=node.
        env.update({k: v for k, v in os.environ.items()
                    if k in ('LD_PRELOAD', 'CUPTI_PROFILE_MODE', 'TRACE_START_IMMEDIATELY')
                    or k.startswith(('NSYS_', 'QUADD_', 'CUDA_INJECTION'))})
    env['GLIMMER_LAUNCH_ID'] = nonce
    log = state / 'flare.log'
    if args.foreground:
        child = subprocess.Popen(run, env=env)
    else:
        print(f'Hyperflare log: {log}', flush=True)
        with log.open('ab') as output:
            child = subprocess.Popen(run, env=env, stdin=subprocess.DEVNULL, stdout=output,
                                     stderr=subprocess.STDOUT, start_new_session=True)
    snapshot = json.dumps(dict(pid=child.pid, nonce=nonce, command=run, port=args.port)).encode()
    recorded = False
    try:
        temp = record.with_suffix('.tmp')
        temp.write_bytes(snapshot)
        temp.replace(record)
        recorded = True
        fd = os.pidfd_open(child.pid)
        try:
            # Human review can outlast WAIT_TIMEOUT. Flare persists approval only
            # after verification, or exits on refusal. Neither case is a timeout.
            while review and not exited(fd, 0.25) and _needs_review(store, publisher):
                pass
            ready(fd, child.pid, args, key, child)
        finally:
            os.close(fd)
    except BaseException as startup_error:
        try:
            child.terminate()
            child.wait(timeout=args.stop_timeout)
            discard_record(record, snapshot)
        except subprocess.TimeoutExpired:
            recovery = 'state retained' if recorded else 'could not record recovery state'
            raise LaunchError(f'{str(startup_error) or "startup interrupted"}; Flare (PID {child.pid}) still draining '
                              f'after {args.stop_timeout}s; {recovery}') from None
        except (OSError, KeyboardInterrupt) as cleanup_error:
            raise LaunchError(f'{str(startup_error) or "startup interrupted"}; '
                              f'cleanup failed: {str(cleanup_error) or "interrupted"}') from None
        raise
    return child, snapshot


@contextmanager
def locked_state(state):
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = state.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise LaunchError('STATE_DIR must be private and owned by you (chmod 700)')
    with (state / 'prepare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise LaunchError('another start, stop or prepare is already running') from None
        yield lock


def main():
    args = options(sys.argv[1], sys.argv[2:])
    state = Path(os.environ['STATE_DIR'])
    record = state / 'service.json'
    stopping = args.action == 'stop'
    if args.dry_run:
        if stopping:
            print(f'Would stop the managed Flare process recorded in {record}')
        elif args.action == 'prepare':
            prepare(state, args.profile, dry_run=True)
        else:
            if args.managed and not Path(args.binary).is_file():
                print(f'Would install verified Flare {bootstrap.VERSION} at {args.binary}')
            core = resolve_core(args)
            if core is None:
                if not args.auto:
                    raise LaunchError('no prepared core; run scripts/prepare.sh or set FLARE_CORE')
                core = prepare(state, args.profile, dry_run=True)
            for command in commands(args, core):
                print(shlex.join(command))
        return 0
    if stopping and not state.exists():
        stop(None, record, args.stop_timeout)
        return 0
    # Hold one lock across setup, preparation, inspection, and readiness.
    with locked_state(state) as lock:
        with owned_process(record) as active:
            if stopping:
                stop(active, record, args.stop_timeout)
                return 0
            configure(state)
            if args.action == 'prepare':
                if active:
                    raise LaunchError('stop the managed service before preparing a core')
                prepare(state, args.profile, lock_fd=lock.fileno())
                return 0
            launched = start(args, state, record, active, lock.fileno())
        if launched and args.foreground:
            child, snapshot = launched
            fcntl.flock(lock, fcntl.LOCK_UN)
            try:
                return child.wait()
            except KeyboardInterrupt:
                child.terminate()
                child.wait(timeout=args.stop_timeout)
                return 130
            finally:
                if child.poll() is not None:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    discard_record(record, snapshot)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, LaunchError, subprocess.SubprocessError) as exc:
        sys.exit(f'Hyperflare: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
