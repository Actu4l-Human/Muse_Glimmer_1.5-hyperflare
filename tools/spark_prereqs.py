"""Native prerequisites for the managed NVIDIA DGX Spark exporter."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


_NATIVE_PACKAGES = (
    'git', 'ca-certificates', 'build-essential', 'cmake', 'ninja-build', 'pkg-config',
    'protobuf-compiler', 'libssl-dev', 'python3-dev', 'liburing-dev', 'nasm',
)
_CUDA_PACKAGE = 'cuda-toolkit-13-0'  # Toolkit only, not the CUDA driver metapackage.
_DEFAULT_CUDA = Path('/usr/local/cuda')
_SYSTEM_ENV = {'PATH': '/usr/sbin:/usr/bin:/sbin:/bin', 'LC_ALL': 'C'}


def _probe(args: list[str], guidance: str) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args, env=_SYSTEM_ENV, stdin=subprocess.DEVNULL, capture_output=True,
            encoding='utf-8', errors='replace', timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise RuntimeError(guidance) from None


def _check_driver() -> None:
    guidance = ('A working NVIDIA GB10 driver is required. Check /usr/bin/nvidia-smi and '
                'GPU access as this user; repair the DGX Spark driver before retrying.')
    result = _probe(['/usr/bin/nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], guidance)
    if result.returncode or not any(
        re.fullmatch(r'(?:NVIDIA )?GB10(?:\s+.*)?', name.strip())
        for name in result.stdout.splitlines()
    ):
        raise RuntimeError(guidance)


def _missing_packages(packages: tuple[str, ...]) -> list[str]:
    guidance = 'Cannot read Ubuntu package status with /usr/bin/dpkg-query; check the system package database.'
    result = _probe([
        '/usr/bin/dpkg-query', '--show',
        '--showformat=${Package}\\t${Architecture}\\t${db:Status-Status}\\t${db:Status-Eflag}\\n',
        '--', *packages,
    ], guidance)
    # dpkg-query exits 1 when some of the requested names are not in its database.
    if result.returncode not in (0, 1):
        raise RuntimeError(guidance)
    installed = set()
    for line in result.stdout.splitlines():
        fields = line.split('\t')
        if len(fields) == 4 and fields[1] in ('arm64', 'all') and fields[2:] == ['installed', 'ok']:
            installed.add(fields[0])
    return [name for name in packages if name not in installed]


def _cuda_missing() -> bool:
    """Report an installer-fixable absence; don't replace a selected toolkit."""
    configured = os.environ.get('CUDA_HOME')
    root = Path(configured) if configured else _DEFAULT_CUDA
    nvcc = root / 'bin' / 'nvcc'
    location = 'CUDA_HOME' if configured else str(root)
    fix = 'Set CUDA_HOME to a complete CUDA 13.x toolkit (nvcc and CUPTI development files).'
    if not nvcc.is_file():
        if configured:
            raise RuntimeError(f'CUDA_HOME has no bin/nvcc. {fix}')
        for candidate in sorted(root.parent.glob('cuda-13*')):
            if re.fullmatch(r'cuda-13(?:\.\d+)?', candidate.name) and (candidate / 'bin' / 'nvcc').is_file():
                raise RuntimeError(f'{location} has no bin/nvcc. Set CUDA_HOME={shlex.quote(str(candidate))} '
                                   'if that CUDA 13.x toolkit includes CUPTI, or select a complete toolkit.')
        return True

    guidance = f'Cannot run bin/nvcc under {location}. {fix}'
    result = _probe([str(nvcc), '--version'], guidance)
    if result.returncode:
        raise RuntimeError(guidance)
    if not re.search(r'\brelease\s+13\.\d+\b', result.stdout):
        raise RuntimeError(f'bin/nvcc under {location} is not CUDA 13.x. {fix}')

    layouts = (root, root / 'targets/sbsa-linux', root / 'targets/aarch64-linux', root / 'extras/CUPTI')
    if not any((path / 'include/cupti.h').is_file() for path in layouts) or not any(
        (path / lib / 'libcupti.so').is_file() for path in layouts for lib in ('lib64', 'lib')
    ):
        raise RuntimeError(f'Missing CUPTI headers or libcupti.so under {location}. {fix}')
    return False


def _check_prerequisites() -> list[str]:
    _check_driver()
    cuda_missing = _cuda_missing()
    packages = _NATIVE_PACKAGES + (_CUDA_PACKAGE,) if cuda_missing else _NATIVE_PACKAGES
    missing = _missing_packages(packages)
    if cuda_missing and _CUDA_PACKAGE not in missing:
        raise RuntimeError(f'{_CUDA_PACKAGE} is installed, but {_DEFAULT_CUDA} has no bin/nvcc. '
                           'Set CUDA_HOME to a working CUDA 13.x toolkit with CUPTI, or repair the installed toolkit.')
    return missing


def ensure_prerequisites() -> None:
    """Check native requirements, offering installation only on an interactive terminal."""
    missing = _check_prerequisites()
    if not missing:
        return

    command = ['/usr/bin/sudo', '-H', '--', '/usr/bin/apt-get', '--no-remove',
               '--no-install-recommends', 'install', *missing]
    display = shlex.join(command)
    problem = f'Missing Spark packages: {", ".join(missing)}.'
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        raise RuntimeError(f'{problem} Run ./start.sh from a terminal or ask your administrator to run: {display}')
    print(f'{problem}\nUsing existing APT sources only.\n  {display}\nRun this command? [y/N] ',
          file=sys.stderr, end='', flush=True)
    if sys.stdin.readline().strip().lower() not in ('y', 'yes'):
        raise RuntimeError(f'{problem} No package installation authorized.')

    try:
        subprocess.run(command, env=_SYSTEM_ENV, cwd='/', check=True)
    except (OSError, subprocess.CalledProcessError):
        raise RuntimeError('Spark package installation failed. Review the APT output and permissions; '
                           'ask your administrator to refresh the existing package indexes if needed. '
                           'If the CUDA toolkit package is unavailable, provision CUDA 13.x with CUPTI '
                           'separately and set CUDA_HOME before retrying.') from None

    missing = _check_prerequisites()
    if missing:
        raise RuntimeError(f'APT completed, but Spark packages are still missing: {", ".join(missing)}.')
