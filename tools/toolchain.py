"""Install the project-local Spark runtime or exporter; never install into the user's PATH."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile

import stack
from assets import install_build_tools, install_rust
from spark_prereqs import ensure_prerequisites


PROJECT = stack.ROOT


def _runtimes():
    return {stack.runtime_component(release): release for release in stack.releases()}


def check_host():
    if os.geteuid() == 0:
        raise RuntimeError('Run the Spark setup as your normal user, not root.')
    if (sys.platform != 'linux' or platform.machine() != 'aarch64'
            or platform.freedesktop_os_release()['ID'] != 'ubuntu'):
        raise RuntimeError('Automatic setup requires DGX Spark (Ubuntu arm64). '
                           'For a manual installation set FLARE_BIN and IGNITION_BIN.')


def _build_environment(stage):
    # The toolchain and caches are project-local; nothing inherits Hub tokens,
    # ambient Git configuration, or installer/compiler overrides from the caller.
    return dict(HOME=str(stage), PATH=f'{stage}/rust/bin:/usr/bin:/bin', LC_ALL='C.UTF-8',
                GIT_CONFIG_NOSYSTEM='1', GIT_CONFIG_GLOBAL='/dev/null', GIT_TERMINAL_PROMPT='0',
                GIT_ALLOW_PROTOCOL='https', CARGO_HOME=str(stage.parent / 'cache/cargo'),
                CARGO_BUILD_JOBS='10', CARGO_NET_GIT_FETCH_WITH_CLI='true',
                CUDA_HOME=os.environ.get('CUDA_HOME') or '/usr/local/cuda')


def build_runtime(stage, lock_fd, release):
    print('[setup] Downloading and verifying the Rust build tools...', flush=True)
    install_rust(stage)
    env = _build_environment(stage)
    env['PATH'] = f"{stage}/rust/bin:{env['CUDA_HOME']}/bin:/usr/bin:/bin"
    env['CARGO_TARGET_DIR'] = str(stage / 'target')

    def run(*args, cwd=stage):
        subprocess.run(args, cwd=cwd, env=env, check=True, stdin=subprocess.DEVNULL, pass_fds=(lock_fd,))

    source = stage / 'hyperflare'
    revision = stack.releases()[release][0]
    repo = stack.get()['sources']['engine']
    print(f'[setup] Fetching the pinned Flare {release} source...', flush=True)
    run('git', 'init', '-q', source)
    run('git', '-C', source, 'fetch', '--no-tags', '--depth=1',
        f'https://github.com/{repo}.git', revision)
    run('git', '-C', source, 'checkout', '-q', '--detach', revision)
    for path, _ in stack.runtime_patches():
        run('git', '-C', source, 'apply', stage / Path(path).name)
    note = stack.get()['runtime']['build_note']
    print(f'[setup] Building Flare {release} {note}', flush=True)
    run(stage / 'rust/bin/cargo', 'build', '--locked', '--release', '--manifest-path',
        'flare-cli/Cargo.toml', '--bin', 'flare', cwd=source)
    return stage / 'target/release/flare'


def build_exporter(stage, lock_fd, component):
    print('[setup] Downloading and verifying uv and the Rust build tools...', flush=True)
    install_build_tools(stage)
    cache = stage.parent / 'cache'
    venv = stage / 'venv'
    env = _build_environment(stage) | dict(UV_CACHE_DIR=str(cache / 'uv'), UV_PROJECT_ENVIRONMENT=str(venv))

    def run(*args, stdout=None):
        # A surviving build subprocess must keep a retry from reclaiming its cwd.
        subprocess.run(args, cwd=stage, env=env, check=True, stdin=subprocess.DEVNULL,
                       stdout=stdout, pass_fds=(lock_fd,))

    manifest = stack.get()
    exporter = manifest['exporter']
    release, patches = stack.exporters()[component]
    hf_rev, rec_rev = stack.releases()[release]
    print(f"[setup] Fetching the pinned Hyperflare {release} and {manifest['title']} recipe sources...", flush=True)
    for directory, repo, revision in (
        ('hyperflare', manifest['sources']['engine'], hf_rev),
        ('recipes', manifest['sources']['recipes'], rec_rev),
    ):
        run('git', 'init', '-q', directory)
        run('git', '-C', directory, 'fetch', '--no-tags', '--depth=1', f'https://github.com/{repo}.git', revision)
        run('git', '-C', directory, 'checkout', '-q', '--detach', revision)
    # A patch that no longer applies to the selected release stops the build here.
    for patch in exporter['engine_patches']:
        run('git', '-C', 'hyperflare', 'apply', PROJECT / patch)
    for patch in patches:
        run('git', '-C', 'recipes', 'apply', PROJECT / patch)
    shutil.copyfile(PROJECT / exporter['lock'], stage / 'hyperflare/uv.lock')
    print('[setup] Building Ignition and installing the locked preparation environment. This can take a while.',
          flush=True)
    uv = stage / 'uv/uv'
    # uv clones its pinned Git dependencies from its own local object cache.
    env['GIT_ALLOW_PROTOCOL'] = 'https:file'
    # Ubuntu 26.04 ships no Python 3.12. uv verifies this CPython build against the digest
    # pinned in its own release; it lives outside the stage because every exporter venv links to it.
    env['UV_PYTHON_INSTALL_DIR'] = str(stage.parent / 'python')
    python = manifest['exporter_python']
    run(uv, 'python', 'install', python)
    run(uv, 'sync', '--locked', '--require-build-hashes', '--project', 'hyperflare',
        '--python', python, '--managed-python', '--no-python-downloads', '--extra', 'prepare')
    run(uv, 'pip', 'install', '--python', venv / 'bin/python', '--no-deps', '--no-build-isolation', './recipes')
    if exporter['import_check']:
        run(venv / 'bin/python', '-I', '-c', 'import ' + ', '.join(exporter['import_check']))
    run(venv / 'bin/ignition', 'export', '--help', stdout=subprocess.DEVNULL)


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


def _verify_runtime(binary, home, lock_fd, release):
    if binary.is_symlink() or not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError('missing regular Flare executable')
    env = dict(HOME=str(home), PATH='/usr/bin:/bin', LC_ALL='C.UTF-8')

    def probe(*args):
        return subprocess.check_output([binary, *args], env=env, stdin=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, timeout=15, pass_fds=(lock_fd,))

    try:
        if probe('--version').strip() not in (b'flare 0.0.0', f'flare {release}'.encode()):
            raise RuntimeError(f'unexpected Flare version (expected {release} or the untagged 0.0.0 build)')
        flags = set(re.findall(rb'^\s*(?:-[a-zA-Z],\s+)?(--[a-z][a-z0-9-]*)(?=\s|$)',
                               probe('run', '--help'), re.MULTILINE))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('cannot inspect the Flare executable') from exc
    for flag in stack.get()['runtime']['required_flags']:
        if flag.encode() not in flags:
            raise RuntimeError(f'Flare does not support {flag}')
    legacy_flags = {b'--mtp-adaptive-verification-alpha', b'--mtp-max-verification-token-budget'}
    if b'--scheduler-policy' not in flags or flags & legacy_flags:
        raise RuntimeError(f'Flare does not provide the Hyperflare {release} scheduler')
    if b'--no-scheduler-cost-cache' not in flags:
        # Flare can hide this flag in help but still accepts it before --help.
        try:
            probe('run', '--no-scheduler-cost-cache', '--help')
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError('Flare does not support --no-scheduler-cost-cache') from exc


def _install_runtime(root, lock, target, release):
    fd = lock.fileno()
    _reclaim_interrupted(root, fd)
    stage = Path(tempfile.mkdtemp(dir=root, prefix='build-'))
    try:
        os.link(lock.name, stage / '.installing')
        for name, digest in stack.runtime_patches():
            patch = PROJECT / name
            data = patch.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError(f'{patch}: SHA-256 mismatch; restore the pinned checkout before building')
            with (stage / patch.name).open('xb') as staged:
                staged.write(data)
        ensure_prerequisites()
        binary = build_runtime(stage, fd, release)
        _verify_runtime(binary, stage, fd, release)
        publish = stage / 'runtime'
        publish.mkdir(mode=0o700)
        binary.rename(publish / 'flare')
        publish.rename(target)
    except Exception:
        shutil.rmtree(stage)
        raise
    # On KeyboardInterrupt a subprocess can survive with the lock. Leave its cwd
    # and marker intact for a later locked retry, just as for a killed installer.
    shutil.rmtree(stage)


def verify_input(name, digest):
    if not digest:
        raise RuntimeError(f'{name}: SHA-256 not pinned in model/stack.json')
    if hashlib.sha256((PROJECT / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f'{name}: SHA-256 mismatch; restore the pinned checkout before preparing')


def _install_exporter(root, lock, component):
    deferred = stack.get().get('deferred_inputs', ())
    for name, digest in stack.inputs().items():
        if name not in deferred:
            verify_input(name, digest)
    ensure_prerequisites()
    _reclaim_interrupted(root, lock.fileno())
    # Venv scripts and editable builds record absolute paths. Publish a link, never
    # move an installed venv or expose a partially built one to another launch.
    stage = Path(tempfile.mkdtemp(dir=root, prefix='build-'))
    marker = stage / '.installing'
    try:
        os.link(lock.name, marker)
        build_exporter(stage, lock.fileno(), component)
        for name in ('ignition', 'hf'):
            if not os.access(stage / 'venv/bin' / name, os.X_OK):
                raise RuntimeError(f'exporter installation did not provide {name}')
        marker.unlink()
        (root / component).symlink_to(stage.name, target_is_directory=True)
    finally:
        if not (root / component).is_symlink():
            shutil.rmtree(stage)


def ensure(root, component, *, offline):
    runtime_release = _runtimes().get(component)
    if runtime_release is None:
        exporters = stack.exporters()
        if component not in exporters:
            raise ValueError('unknown setup component')
        _, patches = exporters[component]
        for name in stack.get().get('deferred_inputs', ()):
            if name in patches:
                verify_input(name, stack.inputs()[name])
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
        target = root / (stack.runtime_dir(runtime_release) if runtime_release is not None else component)
        if target.exists() or target.is_symlink():
            if runtime_release is not None:
                try:
                    if target.is_symlink():
                        raise RuntimeError('expected a local Flare installation, not a symlink')
                    _verify_runtime(target / 'flare', target, lock.fileno(), runtime_release)
                except RuntimeError as exc:
                    raise RuntimeError(f'{exc}; move {target} aside and retry') from exc
                _reclaim_interrupted(root, lock.fileno())
                return
            # is_file() follows venv/bin/python, so an OS upgrade that removed its interpreter fails here.
            expected = ('venv/bin/ignition', 'venv/bin/hf', 'venv/bin/python')
            if not all((target / path).is_file() and os.access(target / path, os.X_OK) for path in expected):
                raise RuntimeError(f'incomplete installation: move {target} aside and retry')
            installed = target / 'hyperflare/uv.lock'
            expected_digest = stack.inputs()[stack.get()['exporter']['lock']]
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).hexdigest() != expected_digest:
                raise RuntimeError(f'exporter dependency lock missing or changed: move {target} aside and retry')
            return
        if offline:
            raise RuntimeError(f'{component} is not installed; unset HF_HUB_OFFLINE to install it')
        check_host()
        if runtime_release is None:
            _install_exporter(root, lock, component)
        else:
            _install_runtime(root, lock, target, runtime_release)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=(*_runtimes(), *stack.exporters()))
    args = parser.parse_args()
    os.umask(0o077)
    try:
        ensure(Path(os.environ['STACK_TOOLS']), args.component, offline=os.getenv('HF_HUB_OFFLINE') == '1')
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f'[setup] ERROR: {exc}')
    except KeyboardInterrupt:
        sys.exit(130)
