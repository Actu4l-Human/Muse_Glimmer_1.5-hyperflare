"""Write benchmark evidence without exposing a partial or world-readable result."""
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import client
import stack


def local_trial(model, build):
    """Bind a local qualification receipt to the running container, not a configurable API alias.

    Inspect only non-secret metadata. Qualification is always on numeric loopback, on a dedicated
    port, and launches the native binary directly with the verified revision-specific model view.
    """
    control = stack.get().get('tensorfold_control')
    if control is None:
        raise client.ApiError('no TensorFold control is configured in model/stack.json')
    fmt = ('{{.Id}} {{.State.Running}} {{.Image}} {{index .Config.Labels "tf.build"}} '
           '{{index .Config.Labels "tf.checkpoint"}} {{index .Config.Labels "tf.drafts"}} {{json .Args}}')
    try:
        raw = subprocess.check_output(['docker', 'container', 'inspect', '-f', fmt, control['container']],
                                      stderr=subprocess.DEVNULL, text=True, timeout=10)
        ident, running, image, actual, checkpoint, mode, command = raw.split(' ', 6)
        repo, revision = checkpoint.split('@')
        args = json.loads(command)
        if not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError
        view = f'{control["view_root"]}/{repo.replace("/", "-")}-{revision}-v2'
        port = args[args.index('--port') + 1]
        decoder = '0' if '--no-drafts' in args else 'dflash2' if '--drafter' in args else '1'
        if (running != 'true' or not re.fullmatch('[a-f0-9]{64}', ident)
                or not re.fullmatch('sha256:[a-f0-9]{64}', image)
                or not re.fullmatch('[a-f0-9]{12}', actual) or build != actual
                or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo)
                or not re.fullmatch('[a-f0-9]{40}', revision) or mode != decoder
                or args[:3] != ['/opt/tensorfold/native/bin/tensorfold-native', 'serve', view]
                or args[args.index('--name') + 1] != model
                or repo.split('/')[1] != model or args[args.index('--host') + 1] != '127.0.0.1'
                or client.endpoint() != f'http://127.0.0.1:{port}'):
            raise ValueError
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        raise client.ApiError('cannot match the local control/unbound trial, checkpoint, build and API endpoint') from None
    return dict(checkpoint=repo, revision=revision, draft_mode=mode, image_id=image, container_id=ident)


def write_receipt(path: Path, data):
    name = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.receipt-', delete=False, encoding='utf-8') as f:
            name = f.name
            json.dump(data, f, indent=1, allow_nan=False)
            f.write('\n')
        os.replace(name, path)
        name = None
    except OSError as exc:
        raise client.ApiError(f'cannot write receipt: {exc.strerror}') from None
    finally:
        if name:
            Path(name).unlink(missing_ok=True)
