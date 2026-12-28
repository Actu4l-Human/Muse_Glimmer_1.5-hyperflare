"""One bounded local decode. No media bytes are read until after the syscall filter is live."""
import ctypes as c
import errno
import importlib
import json
from pathlib import Path
import resource
import sys


# No open, socket, exec, clone, ptrace or filesystem modification. The only inherited
# descriptors are the anonymous input and bounded output files and discarded stderr.
_SYSCALLS = (
    'read write readv writev close fstat lseek pread64 fcntl '
    'brk mmap mremap munmap madvise mprotect futex sched_yield sched_getaffinity '
    'rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack restart_syscall '
    'clock_gettime clock_nanosleep gettimeofday getrandom getpid gettid '
    'getuid geteuid getgid getegid getrusage exit exit_group'
).split()


def restrict():
    """Install a default-deny filter on all threads or refuse the job."""
    lib = c.CDLL('libseccomp.so.2')
    ctx = c.c_void_p
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = ctx
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctx, c.c_uint32, c.c_int, c.c_uint]
    lib.seccomp_attr_set.argtypes = [ctx, c.c_int, c.c_uint32]
    lib.seccomp_load.argtypes = [ctx]
    lib.seccomp_release.argtypes = [ctx]
    lib.seccomp_release.restype = None
    policy = lib.seccomp_init(0x00050000 | errno.EPERM)  # SCMP_ACT_ERRNO
    if not policy:
        raise OSError('cannot initialize seccomp')
    try:
        if lib.seccomp_attr_set(policy, 4, 1):  # SCMP_FLTATR_CTL_TSYNC
            raise OSError('seccomp thread synchronization unavailable')
        for name in _SYSCALLS:
            nr = lib.seccomp_syscall_resolve_name(name.encode('ascii'))
            if nr >= 0 and lib.seccomp_rule_add(policy, 0x7fff0000, nr, 0):  # SCMP_ACT_ALLOW
                raise OSError('cannot configure seccomp')
        if lib.seccomp_load(policy):
            raise OSError('cannot load seccomp')
    finally:
        lib.seccomp_release(policy)


def main():
    kind, settings = sys.argv[1:]
    if kind not in ('image', 'pdf', 'video'):
        return 1
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for limit, cap in ((resource.RLIMIT_CPU, 30), (resource.RLIMIT_AS, 1536 << 20),
                       (resource.RLIMIT_FSIZE, 32 << 20), (resource.RLIMIT_CORE, 0)):
        hard = resource.getrlimit(limit)[1]
        if hard != resource.RLIM_INFINITY:
            cap = min(hard, cap)
        resource.setrlimit(limit, (cap, cap))
    try:
        worker = importlib.import_module(kind + '_worker')
        worker.preload()
    except ImportError:
        return 2
    try:
        restrict()
    except (OSError, AttributeError):
        return 3
    # Only the parent supplies these options, never a path or media bytes.
    result = worker.process(sys.stdin.buffer.read(), **json.loads(settings))
    json.dump(result, sys.stdout, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
