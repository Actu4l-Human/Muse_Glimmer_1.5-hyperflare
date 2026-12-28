"""Foreground, loopback-only comparison with the published Spark SGLang image."""
import argparse
from functools import partial
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid

from glimmer_checkpoint import ASSISTANT, MODEL_ID, TARGET, verify
from study_service import locked_state, service


# AdrianBinDC/Muse-Glimmer-1.5-30B-NVFP4-SGLang-DGX-Spark pins this OCI index
# (dev-cu13-muse-glimmer-15); select its native linux/arm64 manifest explicitly.
IMAGE = 'lmsysorg/sglang@sha256:b3bf08e765265b5e5e49a33d1f04e3d335a04dc5b46076f66043c7ab0383e587'
CONTAINER_PORT = 30000
MAX_CONTEXT = 524288
MEM_FRACTION = '0.70'
OWNER_LABEL = 'org.muse-glimmer.sglang.launch'
PROFILES = {'c1': 1, 'c4': 4, 'c8': 8}


class LaunchError(RuntimeError):
    pass


def model_files(snapshot, hub, view, *, preview=False):
    source = snapshot.directory(hub)
    if preview and not (view.exists() or view.is_symlink()):
        for name in snapshot.files:
            yield name, f'<verified file from {view / name}>'
        return
    if view.is_symlink() or not view.is_dir() or {p.name for p in view.iterdir()} != snapshot.files.keys():
        raise LaunchError(f'missing or unexpected verified view: {view}; prepare the checkpoints first')
    if view.resolve(strict=True) != view:
        raise LaunchError(f'verified view traverses a symlink: {view}')

    real_hub = hub.resolve(strict=True)
    real_source = snapshot.directory(real_hub)
    blobs = real_source.parents[1] / 'blobs'
    if real_source.resolve(strict=True) != real_source:
        raise LaunchError(f'unexpected snapshot directory: {source}')
    for name, digest in snapshot.files.items():
        link = view / name
        if not link.is_symlink() or link.readlink() != source / name:
            raise LaunchError(f'unexpected verified view link: {link}')
        file = link.resolve(strict=True)
        # The Hub also deduplicates large files across repositories under
        # hub/blobs/<first two hex digits>/<64-hex content ID>. The ID need
        # not be the file SHA-256, so still verify the bytes below.
        repo_blob = file.parent == blobs and re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', file.name)
        shared_blob = (file.parent == real_hub / 'blobs' / file.name[:2]
                       and re.fullmatch(r'[0-9a-f]{64}', file.name))
        if file != real_source / name and not repo_blob and not shared_blob:
            raise LaunchError(f'checkpoint link escapes its pinned snapshot and blob store: {link}')
        if preview:
            if not stat.S_ISREG(file.stat().st_mode):
                raise LaunchError(f'not a regular checkpoint file: {link}')
        else:
            verify(file, digest)
        yield name, str(file)


def mount_args(state, hub, *, preview=False):
    # Bind the resolved files, never the view, HF cache, or STATE_DIR. The
    # views and Hub snapshots contain symlinks that cross directory boundaries.
    for snapshot, view, target in ((TARGET, state / MODEL_ID, '/models/target'),
                                   (ASSISTANT, ASSISTANT.directory(state / 'verified-hub'), '/models/draft')):
        for name, file in model_files(snapshot, hub, view, preview=preview):
            if any(char in file for char in ',"\r\n'):
                raise LaunchError('checkpoint path contains unsupported Docker mount characters')
            yield '--mount'
            yield f'type=bind,src={file},dst={target}/{name},readonly'


def container_args(args, name, owner, mounts):
    if args.gpu_mode == 'cdi':
        gpu = ['--device=nvidia.com/gpu=0', '--env=NVIDIA_VISIBLE_DEVICES=void']
    else:
        gpu = ['--gpus=device=0', '--env=NVIDIA_VISIBLE_DEVICES=0']
    return [
        'container', 'create', '--name', name, '--label', f'{OWNER_LABEL}={owner}',
        '--pull=never', '--platform=linux/arm64', '--init', '--cap-drop=ALL',
        '--security-opt=no-new-privileges', '--shm-size=16g', '--ulimit=memlock=-1', '--network=bridge',
        '--user', f'{os.getuid()}:{os.getgid()}', '--env=HOME=/tmp', '--env=USER=sglang',
        '--publish', f'127.0.0.1:{args.port}:{CONTAINER_PORT}', *gpu,
        '--env=CUDA_VISIBLE_DEVICES=0', '--env=HF_HUB_OFFLINE=1',
        '--env=HF_HUB_DISABLE_IMPLICIT_TOKEN=1', '--env=HF_HUB_DISABLE_TELEMETRY=1',
        '--env=TRANSFORMERS_OFFLINE=1', *mounts, IMAGE,
        'python3', '-m', 'sglang.launch_server', '--model-path', '/models/target',
        '--load-format', 'safetensors',
        '--served-model-name', args.model, '--host', '0.0.0.0', '--port', str(CONTAINER_PORT),
        '--tp-size', '1', '--context-length', str(args.context), '--max-running-requests',
        str(PROFILES[args.profile]), '--mem-fraction-static', MEM_FRACTION,
        '--disable-multimodal', '--kv-cache-dtype', 'bf16', '--attention-backend', 'flashinfer',
        '--fp4-gemm-backend', args.fp4_gemm_backend,
        '--reasoning-parser', 'muse', '--tool-call-parser', 'muse', '--enable-metrics', '--enable-cache-report',
        '--speculative-algorithm', 'DFLASH', '--speculative-draft-model-path', '/models/draft',
        '--speculative-draft-model-quantization', 'modelopt_fp4',
        '--speculative-draft-kv-cache-dtype', 'bf16', '--speculative-num-draft-tokens', '8',
    ]


def probe(port, path, timeout, model=None):
    connection = HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        connection.request('GET', path)
        with connection.getresponse() as response:
            if response.status != 200:
                return False
            if model is None:
                return True
            data = json.loads(response.read(65536))
            return isinstance(data, dict) and any(isinstance(row, dict) and row.get('id') == model
                                                  for row in data.get('data') or ())
    except (OSError, HTTPException, ValueError, TypeError):
        return False
    finally:
        connection.close()


def wait_ready(process, args):
    deadline = time.monotonic() + args.wait_timeout
    while (remaining := deadline - time.monotonic()) > 0:
        if (status := process.poll()) is not None:
            raise LaunchError(f'container exited before readiness (status {status}); see startup output')
        if probe(args.port, '/health', min(1, remaining)):
            remaining = deadline - time.monotonic()
            if remaining > 0 and probe(args.port, '/v1/models', min(1, remaining), args.model):
                return
        time.sleep(max(0, min(0.5, deadline - time.monotonic())))
    raise LaunchError(f'health/model check timed out after {args.wait_timeout}s; see startup output')


def docker_options(config):
    # Do not use the user's Docker context, config (including proxies), or
    # credential helpers. Only the local daemon and its existing image are used.
    return ['docker', '--config', str(config), '--host', 'unix:///var/run/docker.sock']


DOCKER_ENV = {'PATH': os.defpath, 'LC_ALL': 'C'}


def docker_run(options, *args, timeout=20):
    return subprocess.run([*options, *args], env=DOCKER_ENV, start_new_session=True,
                          capture_output=True, text=True, timeout=timeout, check=True).stdout.strip()


def check_host(run, port):
    if platform.system() != 'Linux' or platform.machine() not in ('aarch64', 'arm64'):
        raise LaunchError('this comparison requires a native arm64 Linux GB10 host')
    version = run('version', '--format', '{{.Server.Version}}')
    major = re.match(r'^(\d+)\.', version)
    # Older bridge implementations could expose localhost publishes to L2 peers.
    if not major or int(major[1]) < 28:
        raise LaunchError('Docker Engine 28+ is required for loopback-only bridge publishing')
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        name, _, value = line.partition(':')
        if name in ('MemTotal', 'MemAvailable'):
            memory[name] = int(value.split()[0])
    kib_per_gib = 1024 ** 2
    required = max(24 * kib_per_gib, int(memory['MemTotal'] * float(MEM_FRACTION)) + 10 * kib_per_gib)
    if memory['MemAvailable'] < required:
        raise LaunchError('not enough available shared GB10 memory for this profile; stop the other backend first')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as local:
        local.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        local.bind(('127.0.0.1', port))


def remove_container(run, name, owner, container_id):
    if not container_id:
        # If create was interrupted, only claim the exact, labeled container
        # from this invocation. Never remove an unrelated container by name.
        try:
            info = run('container', 'inspect', '--format', f'{{{{.Id}}}} {{{{index .Config.Labels "{OWNER_LABEL}"}}}}', name)
        except subprocess.CalledProcessError as error:
            if 'No such' in error.stderr:
                return
            raise
        container_id, _, label = info.partition(' ')
        if label != owner or not re.fullmatch('[0-9a-f]{64}', container_id):
            raise LaunchError('cannot confirm ownership of the newly created container')
    run('container', 'rm', '--force', '--volumes', container_id)


def run_server(options, args, mounts):
    run = partial(docker_run, options)
    check_host(run, args.port)
    owner = uuid.uuid4().hex
    name = f'muse-glimmer-sglang-{owner}'
    container_id = None
    process = None
    creating = False
    pending_signal = None

    def interrupted(signum, _frame):
        nonlocal pending_signal
        pending_signal = signum
        if not creating:
            raise KeyboardInterrupt

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, interrupted) for sig in signals}
    try:
        creating = True
        try:
            created = run(*container_args(args, name, owner, mounts), timeout=45)
            if not re.fullmatch('[0-9a-f]{64}', created):
                raise LaunchError('Docker did not return a full container ID')
            container_id = created
        finally:
            creating = False
        if pending_signal is not None:
            return 128 + pending_signal
        process = subprocess.Popen([*options, 'container', 'start', '--attach', container_id],
                                   env=DOCKER_ENV, start_new_session=True, stdin=subprocess.DEVNULL)
        wait_ready(process, args)
        print(f'SGLang ready: http://127.0.0.1:{args.port}/v1  model={args.model}  profile={args.profile}  '
              f'fp4_gemm_request={args.fp4_gemm_backend}', flush=True)
        return process.wait()
    except KeyboardInterrupt:
        return 128 + (pending_signal or signal.SIGINT)
    finally:
        for sig in signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            try:
                remove_container(run, name, owner, container_id)
            except (OSError, subprocess.SubprocessError) as error:
                raise LaunchError(f'could not clean up this launch ({container_id or name}): {error}') from error
            finally:
                if process is not None:
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def bounded_int(low, high):
    def parse(value):
        number = int(value)
        if not low <= number <= high:
            raise argparse.ArgumentTypeError(f'must be between {low} and {high}')
        return number
    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=PROFILES, type=str.lower, default='c8',
                        help='maximum running requests (default: c8)')
    parser.add_argument('--fp4-gemm-backend', choices=('auto', 'marlin', 'flashinfer_cutlass'), default='auto',
                        help='server-wide NVFP4 GEMM; Marlin uses 16-bit activations, CUTLASS can quantize them. '
                             'Auto preserves the image’s Glimmer-specific selection')
    parser.add_argument('--context', type=bounded_int(1, MAX_CONTEXT), default=MAX_CONTEXT)
    parser.add_argument('--port', type=bounded_int(1, 65535), default=os.getenv('PORT') or '8888')
    parser.add_argument('--wait-timeout', type=bounded_int(1, 1800), default=360, metavar='SECONDS')
    parser.add_argument('--gpu-mode', choices=('cdi', 'gpus'), default='cdi',
                        help='select GPU 0 using Docker CDI (default) or the legacy NVIDIA GPU request')
    parser.add_argument('--dry-run', action='store_true', default=os.getenv('DRY_RUN') == '1')
    args = parser.parse_args(argv)
    args.model = os.getenv('SERVED_NAME') or TARGET.repo.rsplit('/', 1)[-1]
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_./-]{0,199}', args.model):
        parser.error('invalid SERVED_NAME')
    try:
        state = Path(os.environ['STATE_DIR'])
        hub = Path(os.environ['HF_CACHE']) / 'hub'
        if not state.is_absolute() or not hub.is_absolute():
            raise LaunchError('STATE_DIR and HF_CACHE must be absolute paths')
        if args.dry_run:
            mounts = mount_args(state.resolve(), hub, preview=True)
            print(shlex.join([*docker_options('<private-config>'),
                              *container_args(args, '<unique-container>', '<owner>', mounts)]))
            return 0
        if not state.exists():
            raise LaunchError('STATE_DIR has not been prepared; run scripts/prepare.sh first')
        with locked_state(state):
            state = state.resolve(strict=True)
            with service.owned_process(state / 'service.json') as active:
                if active:
                    raise LaunchError('a managed service is already running; stop it before starting SGLang')
            mounts = list(mount_args(state, hub))
            with tempfile.TemporaryDirectory(prefix='sglang-docker-', dir=state) as config:
                return run_server(docker_options(config), args, mounts)
    except KeyboardInterrupt:
        return 130
    except (KeyError, OSError, ValueError, RuntimeError, service.LaunchError, subprocess.SubprocessError) as error:
        detail = (error.stderr.strip() if isinstance(error, subprocess.CalledProcessError) else '')
        print(f'[sglang] ERROR: {detail or error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
