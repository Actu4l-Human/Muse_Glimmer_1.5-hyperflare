"""Persistent prefix identity for one trusted client. No prompts or credentials are stored."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import secrets
import stat
import tempfile

import client
import stack


_HEADER = stack.get()['name'].encode() + b'-prefix-namespace-v1\0'


def namespace(path, *, create=True):
    """Reuse an explicit private session file across restarts. Never repurpose a foreign file."""
    path = Path(path)
    try:
        directory = os.open(path.parent, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            parent = os.fstat(directory)
            if parent.st_uid != os.getuid() or parent.st_mode & 0o077:
                raise client.ApiError('cache session requires a private directory you own (mode 0700)')
            # Serialize first-use publication until the temporary hard link is gone.
            fcntl.flock(directory, fcntl.LOCK_EX)
            if create and not path.exists():
                with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                    tmp.write(_HEADER + secrets.token_bytes(32))
                    tmp.flush()
                    os.link(tmp.name, path.name, dst_dir_fd=directory)
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            try:
                info = os.fstat(fd)
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                        or info.st_nlink != 1 or info.st_size != len(_HEADER) + 32):
                    raise client.ApiError('cache session must be a private session file you own')
                seed = os.read(fd, len(_HEADER) + 33)
            finally:
                os.close(fd)
        finally:
            os.close(directory)
    except OSError as exc:
        raise client.ApiError(f'cannot access cache session: {exc.strerror}') from None
    if len(seed) != len(_HEADER) + 32 or not seed.startswith(_HEADER):
        raise client.ApiError('invalid cache session file')
    identity = json.dumps([client.endpoint(), client.model_id()]).encode()
    digest = hashlib.blake2b(identity, key=seed[-32:], digest_size=32)
    digest.update(client.current_key().encode())
    return digest.hexdigest()
