"""Install the project-local Spark runtime or exporter; never install into the user's PATH."""
# Bootstrap, archive handling, prerequisite probes, dependency patch and lock adapted from
# https://github.com/Actu4l-Human/Qwen4-hyperflare/tree/c9124357aff5f890a7f926ece5286d0ea2575417
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shutil
import stat
import subprocess
import sys
import tempfile

from assets import install_build_tools, install_flare
from spark_prereqs import ensure_prerequisites


PROJECT = Path(__file__).resolve().parents[1]
VERSION = '0.7.7'
HYPERFLARE = '7af47681272586bf3d106b432e8cfc7f54444a2a'
# PR 571 implements the text decoder and NVFP4 DFlash2 on SM121.
RECIPES = '971c64bc9a9156ecff6aa380c1b6b9014285cf42'
TOOLS = PROJECT / 'work' / f'spark-{VERSION}-{RECIPES[:12]}'
INPUTS = {
    'patches/hyperflare-prepare-deps.patch': '9c99ec0f339084103b0288761b8fd17336fdfa35c809026f75d0f44242ffb65e',
    'patches/glimmer-local-draft.patch': 'e677431baf4db45655b60b3e1d39d3464bdffffd8c47726fcbf5e38d5aad73af',
    'requirements/uv.lock': '999ceb8e401414789fdc9dcbf97055d11c7d333937e6e7ec7a1180e66139aae2',
}


def check_host():
    if os.geteuid() == 0:
        raise RuntimeError('Run the Spark setup as your normal user, not root.')
    if (sys.platform != 'linux' or platform.machine() != 'aarch64'
            or platform.freedesktop_os_release()['ID'] != 'ubuntu' or sys.version_info[:2] != (3, 12)):
        raise RuntimeError('Automatic setup requires DGX Spark (Ubuntu arm64, Python 3.12). '
                           'For a manual installation set FLARE_BIN and IGNITION_BIN.')


def build_exporter(stage, lock_fd):
    print('[setup] Downloading and verifying uv and the Rust build tools...', flush=True)
    install_build_tools(stage)
    # Isolate build caches and do not pass the user's credentials to build tools.
    cache = stage.parent / 'cache'
    venv = stage / 'venv'
    env = dict(HOME=str(stage), PATH=f'{stage}/rust/bin:/usr/bin:/bin', LC_ALL='C.UTF-8',
               GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
               GIT_ALLOW_PROTOCOL='https', CARGO_HOME=str(cache / 'cargo'), CARGO_BUILD_JOBS='10',
               CARGO_NET_GIT_FETCH_WITH_CLI='true', UV_CACHE_DIR=str(cache / 'uv'),
               UV_PROJECT_ENVIRONMENT=str(venv), CUDA_HOME=os.environ.get('CUDA_HOME') or '/usr/local/cuda')

    def run(*args, stdout=None):
        # A surviving build subprocess must keep a retry from reclaiming its cwd.
        subprocess.run(args, cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL,
                       stdout=stdout, pass_fds=(lock_fd,))

    print('[setup] Fetching the pinned Hyperflare and Glimmer recipe sources...', flush=True)
    for directory, repo, revision in (
        ('hyperflare', 'NVIDIA/hyperflare-inference', HYPERFLARE),
        ('recipes', 'raphaelamorim/hyperflare-recipes', RECIPES),
    ):
        run('git', 'init', '-q', directory)
        run('git', '-C', directory, 'fetch', '--no-tags', '--depth=1', f'https://github.com/{repo}.git', revision)
        run('git', '-C', directory, 'checkout', '-q', '--detach', revision)
    run('git', '-C', 'hyperflare', 'apply', PROJECT / 'patches/hyperflare-prepare-deps.patch')
    # A pinned hash skips Hub revision resolution but can still cause a tree
    # request. The launcher already materialized the verified assistant view.
    run('git', '-C', 'recipes', 'apply', PROJECT / 'patches/glimmer-local-draft.patch')
    shutil.copyfile(PROJECT / 'requirements/uv.lock', stage / 'hyperflare/uv.lock')
    print('[setup] Building Ignition and installing the locked preparation environment. This can take a while.',
          flush=True)
    uv = stage / 'uv/uv'
    # uv clones its pinned Git dependencies from its own local object cache.
    env['GIT_ALLOW_PROTOCOL'] = 'https:file'
    run(uv, 'sync', '--locked', '--require-build-hashes', '--project', 'hyperflare',
        '--python', '/usr/bin/python3.12', '--no-python-downloads', '--extra', 'prepare')
    run(uv, 'pip', 'install', '--python', venv / 'bin/python', '--no-deps', '--no-build-isolation', './recipes')
    run(venv / 'bin/python', '-I', '-c', 'import flare_heliopause, hyperflare_recipes, ignition, huggingface_hub')
    run(venv / 'bin/ignition', 'export', 'muse-glimmer-1.5-30b-nvfp4', '--help', stdout=subprocess.DEVNULL)


def _reclaim_interrupted(root, lock_fd):
    # A directory name alone is not evidence of an interrupted installation.
    # Only unfinished stages carry a hard link to this checkout's locked inode.
    lock = os.fstat(lock_fd)
    if lock.st_nlink == 1:
        return
    for stage in root.glob('build-*'):
        info = stage.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            continue
        try:
            marker = (stage / '.installing').lstat()
        except FileNotFoundError:
            continue
        if os.path.samestat(marker, lock):
            shutil.rmtree(stage)


def _install_exporter(root, lock):
    for name, digest in INPUTS.items():
        if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'{name}: SHA-256 mismatch; restore the pinned checkout before preparing')
    ensure_prerequisites()
    _reclaim_interrupted(root, lock.fileno())
    # Venv scripts and editable builds record absolute paths. Publish a link, never
    # move an installed venv or expose a partially built one to another launch.
    stage = Path(tempfile.mkdtemp(dir=root, prefix='build-'))
    marker = stage / '.installing'
    try:
        os.link(lock.name, marker)
        build_exporter(stage, lock.fileno())
        for name in ('ignition', 'hf'):
            if not os.access(stage / 'venv/bin' / name, os.X_OK):
                raise RuntimeError(f'exporter installation did not provide {name}')
        marker.unlink()
        (root / 'exporter').symlink_to(stage.name, target_is_directory=True)
    finally:
        if not (root / 'exporter').is_symlink():
            shutil.rmtree(stage)


def ensure(root, component, *, offline):
    if component not in ('runtime', 'exporter'):
        raise ValueError('unknown setup component')
    root.parent.mkdir(mode=0o700, exist_ok=True)
    work = root.parent.lstat()
    if not stat.S_ISDIR(work.st_mode) or work.st_uid != os.getuid():
        raise RuntimeError(f'{root.parent} must be a real directory you own')
    if work.st_mode & 0o022:
        raise RuntimeError(f'{root.parent} is group- or world-writable. For a personal checkout run: chmod go-w work')
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError(f'{root} must be a private directory you own (chmod 700)')
    with (root / 'setup.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Spark tool setup is already running in this checkout') from None
        target = root / ('flare' if component == 'runtime' else 'exporter')
        if target.exists() or target.is_symlink():
            expected = ('flare',) if component == 'runtime' else ('venv/bin/ignition', 'venv/bin/hf')
            if not all((target / path).is_file() and os.access(target / path, os.X_OK) for path in expected):
                raise RuntimeError(f'incomplete installation: move {target} aside and retry')
            return
        if offline:
            raise RuntimeError(f'{component} is not installed; unset HF_HUB_OFFLINE to install it')
        check_host()
        if component == 'exporter':
            _install_exporter(root, lock)
        else:
            print(f'[setup] Downloading and verifying Flare {VERSION} for Linux arm64...', flush=True)
            with tempfile.TemporaryDirectory(dir=root) as stage:
                binary = install_flare(Path(stage))
                if subprocess.check_output([binary, '--version'], text=True, timeout=15).strip() != f'flare {VERSION}':
                    raise RuntimeError('unexpected Flare version; refusing to install')
                binary.parent.rename(target)
