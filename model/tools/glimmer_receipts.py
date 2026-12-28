"""Write a complete private JSON receipt or leave the destination untouched."""
import json
import os
from pathlib import Path
import tempfile


def write_receipt(path, data):
    path = Path(path)
    # A same-directory hard link publishes the completed mode-0600 file atomically
    # without following or replacing any existing destination (including a symlink).
    fd, temporary = tempfile.mkstemp(prefix='.receipt-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, allow_nan=False, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)
