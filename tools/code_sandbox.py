"""Run function submissions only in a disposable, offline, non-root Docker container.

Supply a trusted local Python image by its immutable ID. Neither host paths, credentials, expected
answers nor a GPU are passed into the container. This is for a dedicated evaluation host, not a
multi-tenant code execution service. The caller compares results outside the untrusted process.
"""
import json
import os
import re
import selectors
import signal
import subprocess
import tempfile
import time

import client
import quality_cases as qc

OUTPUT_LIMIT = 256 * 1024
# Only this fixed runner goes on the container command line. Submissions arrive over stdin.
RUNNER = '''
import contextlib, json, os, sys
os.environ.clear()
source, name, inputs = json.load(sys.stdin)
ns = {'__name__': 'submission'}
with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    try:
        if isinstance(source, dict):
            import types
            helper = types.ModuleType('helper')
            sys.modules['helper'] = helper
            exec(compile(source['helper.py'], 'helper.py', 'exec'), vars(helper))
            source = source['solution.py']
        exec(compile(source, '<submission>', 'exec'), ns)
        results = [ns[name](*args) for args in inputs] if callable(ns.get(name)) else {'error': 'missing-entry'}
    except SyntaxError:
        results = {'error': 'syntax'}
    except Exception as error:
        results = {'error': {ValueError:'value-error', TypeError:'type-error', IndexError:'index-error',
                             KeyError:'key-error', ZeroDivisionError:'division-by-zero',
                             AssertionError:'assertion'}.get(type(error), 'runtime')}
print(json.dumps(results, allow_nan=False, separators=(',', ':')))
'''


def _read_bounded(process, timeout, limit):
    """Return stdout at process exit, or None only if the time or size bound was hit."""
    deadline = time.monotonic() + timeout
    output = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while time.monotonic() < deadline and len(output) <= limit:
            if not selector.select(max(0, deadline - time.monotonic())):
                break
            block = os.read(process.stdout.fileno(), min(16384, limit + 1 - len(output)))
            if not block:
                try:
                    process.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    break
                return output
            output.extend(block)
    return None


def _stop(process):
    if process.poll() is not None:
        return False
    process.kill()
    return process.wait(timeout=5) == -signal.SIGKILL


def read_bounded(process, timeout, limit=OUTPUT_LIMIT):
    """Read a successful worker's stdout without letting it exceed the host's time or size bounds."""
    output = _read_bounded(process, timeout, limit)
    if output is None:
        _stop(process)
    return output if process.returncode == 0 else None


def _check_state(ident, returncode, interrupted):
    # Never retrieve the daemon's free-text error; it may contain worker details.
    fields = '{{.State.Status}} {{.State.StartedAt}} {{.State.ExitCode}} {{if .State.Error}}error{{else}}ok{{end}}'
    state = subprocess.run(['docker', 'inspect', '--type=container', '--format', fields, ident],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=5).stdout.split()
    if len(state) != 4 or not state[2].isdigit():
        raise client.ApiError('could not read the isolated Python sandbox state')
    status, started, code, error = state
    if error != b'ok' or started.startswith(b'0001-01-01T') or status not in (b'running', b'exited'):
        raise client.ApiError('Docker could not start or run the isolated Python sandbox')
    if not interrupted and (status != b'exited' or str(returncode).encode('ascii') != code):
        raise client.ApiError('Docker lost the isolated Python sandbox process')


def run_isolated(image, payload, *, program=RUNNER, output_limit=OUTPUT_LIMIT, cpu=3, timeout=10):
    """Run a fixed worker with bounded input and output. Only an immutable local image is allowed."""
    if not re.fullmatch('sha256:[0-9a-f]{64}', image):
        raise client.ApiError('supply the immutable local sandbox image ID, not a tag')
    options = ['docker', 'create', '-i', '--pull=never', '--runtime=runc', '--network=none', '--ipc=none',
               '--read-only', '--user=65534:65534', '--cap-drop=ALL', '--security-opt=no-new-privileges',
               '--memory=256m', '--memory-swap=256m', '--cpus=1', '--pids-limit=16', f'--ulimit=cpu={cpu}:{cpu+1}',
               '--ulimit=nofile=64:64', '--ulimit=fsize=1048576:1048576', '--log-driver=none', '--no-healthcheck',
               '--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=8m,mode=1777', '--workdir=/tmp', '--entrypoint=python3',
               image, '-I', '-S', '-B', '-c', program]
    try:
        created = subprocess.run(options, capture_output=True, check=True, timeout=20)
        ident = created.stdout.decode('ascii').strip()
        if not re.fullmatch('[0-9a-f]{64}', ident) or created.stderr:
            # Docker warns rather than refusing when some resource controls are unavailable.
            if re.fullmatch('[0-9a-f]{64}', ident):
                subprocess.run(['docker', 'rm', ident], check=True, capture_output=True, timeout=15)
            raise client.ApiError('sandbox creation failed or Docker reported a warning')
        try:
            with tempfile.TemporaryFile() as arguments:
                arguments.write(payload)
                arguments.seek(0)
                proc = subprocess.Popen(['docker', 'start', '-ai', ident], stdin=arguments, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL)
                with proc.stdout:
                    try:
                        output = _read_bounded(proc, timeout, output_limit)
                    finally:
                        interrupted = _stop(proc)
            _check_state(ident, proc.returncode, interrupted)
            return output if proc.returncode == 0 else None
        finally:
            # By the full ID returned by create, including when the client timed out or was interrupted.
            subprocess.run(['docker', 'rm', '-f', ident], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        raise client.ApiError('could not create, run or clean up the isolated Python sandbox') from None


ERRORS = frozenset(('missing-entry', 'syntax', 'value-error', 'type-error', 'index-error', 'key-error',
                    'division-by-zero', 'assertion', 'runtime'))


def diagnostic(image, source, function_name, args, expected):
    """Return only a closed failure class or first mismatching index. Use public cases for feedback."""
    if isinstance(source, dict):
        if source.keys() != {'solution.py', 'helper.py'}:
            return 'bad-files'
        files = source.values()
    else:
        files = (source,)
    if not all(isinstance(s, str) and s.strip() for s in files) or sum(map(len, files)) > 65536:
        return 'bad-source'
    if not args or len(args) != len(expected) or not function_name.isidentifier():
        return 'bad-tests'
    payload = json.dumps([source, function_name, args], allow_nan=False).encode()
    if len(payload) > 16 << 20:
        raise client.ApiError('code case exceeds sandbox input limit')
    output = run_isolated(image, payload)
    if not output:
        return 'no-result'
    try:
        values = qc.parse_json(output)
    except (ValueError, RecursionError):
        return 'bad-result'
    if isinstance(values, dict):
        reason = values.get('error')
        return reason if isinstance(reason, str) and reason in ERRORS else 'bad-result'
    if not isinstance(values, list) or len(values) != len(expected):
        return 'bad-result'
    for i, (got, want) in enumerate(zip(values, expected), 1):
        if not qc.same(got, want):
            return f'assertion-{i}'
    return None


def evaluate(image, source, function_name, args, expected):
    return diagnostic(image, source, function_name, args, expected) is None


def sanity_check(image):
    """Exercise the same isolated runner with fixed code and data, before asking for a proposal."""
    if diagnostic(image, 'def sandbox_probe(value): return value + 1', 'sandbox_probe', [[41]], [42]) is not None:
        raise client.ApiError('the isolated Python sandbox did not pass its sanity check')
