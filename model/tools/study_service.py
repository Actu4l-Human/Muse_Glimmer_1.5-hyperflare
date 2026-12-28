"""Use the template lifecycle while a Glimmer study owns the preparation lock."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat
import sys

# Direct study entrypoints use -E, so PYTHONPATH is deliberately ignored.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import service


@contextmanager
def locked_state(state):
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = state.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise service.LaunchError('STATE_DIR must be private and owned by you (chmod 700)')
    with (state / 'prepare.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise service.LaunchError('another start, stop or prepare is already running') from None
        yield lock
