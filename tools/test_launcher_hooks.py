"""Exercise the launcher's model extension points with a synthetic model pack and a fake Flare."""
import json
import os
from pathlib import Path
import shutil
import socket
import stat
import subprocess
import tempfile
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
CORE = ('start.sh', 'stop.sh', 'scripts/config.sh', 'scripts/prepare.sh', 'tools/service.py', 'tools/stack.py',
        'tools/client.py', 'tools/request_policy.py', 'tools/hyperflare_ready.py')
CONFIG_ERROR = 'model_export_config must print TOML tables other than [paths]'

# Answers the launcher's runtime probes, inspect and readiness checks, and logs every call.
FAKE_FLARE = r'''#!/usr/bin/python3
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
argv = sys.argv[1:]
config = argv[argv.index('--config') + 1] if '--config' in argv else None
with Path(__file__).with_name('calls.jsonl').open('a') as log:
    log.write(json.dumps({'argv': argv, 'config': Path(config).read_text() if config else None}) + '\n')
if argv == ['--version']:
    print('flare 0.7.11')
elif argv[:2] == ['run', '--help']:
    print('  --scheduler-policy <POLICY>\n  --no-scheduler-cost-cache')
elif argv[0] == 'inspect':
    print(json.dumps({'model': {'max_active': 16}, 'core': {}}))
else:
    model = argv[argv.index('--served-model-name') + 1]
    replies = {
        '/health': {'status': 'ok'},
        '/v1/models': {'object': 'list', 'data': [{'id': model, 'object': 'model'}]},
        '/v1/chat/completions': {
            'id': 'chat', 'object': 'chat.completion', 'model': model,
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}},
    }

    # A reasoning-first model spends a small token budget before any visible answer.
    reasoning_first = Path(__file__).with_name('reasoning-first').exists()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            raw = self.rfile.read(int(self.headers.get('Content-Length') or 0))
            reply = replies[self.path.split('?')[0]]
            request = json.loads(raw) if raw else {}
            if reasoning_first and request.get('max_tokens', 0) < 64:
                reply = dict(reply, choices=[{'index': 0, 'message': {'role': 'assistant', 'content': ''},
                                              'finish_reason': 'length'}])
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_POST = do_GET

        def log_message(self, *args):
            pass

    host, port = argv[argv.index('--host') + 1], int(argv[argv.index('--port') + 1])
    ThreadingHTTPServer((host, port), Handler).serve_forever()
'''


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class LauncherHookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / 'checkout'
        self.state = self.tmp / 'state'
        for path in CORE:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, self.root / path)

    def write_pack(self, *, max_parallel=16, prepare='', launch=''):
        model = self.root / 'model'
        model.mkdir(exist_ok=True)
        (model / 'stack.json').write_text(json.dumps({
            'schema': 1, 'name': 'demo', 'title': 'Demo', 'latest': '0.7.11',
            'releases': {'0.7.11': {'engine': 'a' * 40, 'recipes': 'b' * 40}},
            'sources': {'engine': 'example/engine', 'recipes': 'example/recipes'},
            'exporter_python': 'cpython-3.12', 'tools_dir': 'work/tools', 'max_parallel': max_parallel,
            'default_context': 393216,
            'runtime': {'label': 'base', 'build_note': '', 'required_flags': [], 'patches': []},
            'exporter': {'lock': 'requirements/uv.lock', 'import_check': ['ignition'], 'engine_patches': [],
                         'variants': {'default': []}},
            'inputs': {'requirements/uv.lock': '0' * 64},
        }))
        (model / 'env-keys.txt').write_text('')
        (model / 'config.sh').write_text(
            'export PINNED_MODEL=example/Model PINNED_REVISION=' + '0' * 40 + '\n'
            'export FLARE_PROFILE=${FLARE_PROFILE:-control} PARALLEL=${PARALLEL:-1}\n'
            'export CORE_MARKER="$STATE_DIR/core-$STACK_RELEASE.path"\n'
            'exporter_component="exporter-$STACK_RELEASE-default"\n')
        (model / 'prepare.sh').write_text(
            'model_export_plan() { view="$HF_CACHE/view"; export_args=(); }\n'
            'model_dry_run_notes() { :; }\nmodel_verify_assets() { :; }\n'
            'model_kernel_cache() { echo kernels; }\n' + prepare)
        (model / 'launch.py').write_text(launch)

    def run_script(self, *command, **settings):
        env = {'HOME': str(self.tmp / 'home'), 'PATH': '/usr/bin:/bin', 'STATE_DIR': str(self.state),
               'HF_CACHE': str(self.tmp / 'hf')} | settings
        return subprocess.run(command, cwd=self.root, env=env, capture_output=True, text=True, timeout=60)

    def test_parallel_accepts_every_value_up_to_a_two_digit_limit(self):
        self.write_pack(max_parallel=16)
        for value in ('1', '8', '10', '16'):
            with self.subTest(value=value):
                result = self.run_script('./start.sh', '--dry-run', PARALLEL=value, FLARE_CORE='/core')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f' --max-concurrency {value} ', result.stdout)
        for value in ('17', '0', '08', '1a', '+1', '1 ', '99999999999'):
            with self.subTest(value=value):
                result = self.run_script('./start.sh', '--dry-run', PARALLEL=value, FLARE_CORE='/core')
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn('PARALLEL must be 1–16', result.stderr)

    def test_parallel_limit_follows_the_model_stack(self):
        self.write_pack(max_parallel=8)
        result = self.run_script('./start.sh', '--dry-run', PARALLEL='9', FLARE_CORE='/core')
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('PARALLEL must be 1–8', result.stderr)

    def preview(self, result):
        """The export config that a dry run says it would write."""
        lines = result.stdout.splitlines()
        start = lines.index('[prepare.sh] Would write the export config:') + 1
        body = []
        for line in lines[start:]:
            if not line.startswith('[prepare.sh]   '):
                break
            body.append(line.removeprefix('[prepare.sh]   '))
        return tomllib.loads('\n'.join(body))

    def test_export_config_hook_adds_model_tables_after_paths(self):
        self.write_pack(prepare='model_export_config() { printf \'[memory]\\nreserve = "8G"\\n\'; }\n')
        result = self.run_script('scripts/prepare.sh', DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.preview(result), {
            'paths': {'hub_cache': str(self.tmp / 'hf/hub'), 'core_cache': str(self.state / 'cores'),
                      'kernel_cache': str(self.state / 'kernels')},
            'memory': {'reserve': '8G'}})
        self.assertFalse(self.state.exists(), 'a dry run must not write')
        # A caller-supplied exporter uses its own configuration.
        external = self.run_script('scripts/prepare.sh', DRY_RUN='1', IGNITION_BIN='/usr/bin/true')
        self.assertEqual(external.returncode, 0, external.stderr)
        self.assertNotIn('export config', external.stdout)

    def test_export_config_without_hook_is_unchanged(self):
        self.write_pack()
        result = self.run_script('scripts/prepare.sh', DRY_RUN='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('export config', result.stdout)

    def test_export_config_hook_cannot_change_paths_or_print_invalid_toml(self):
        for text in ('reserve = "8G"', '[paths]\\nhub_cache = "/elsewhere"', '[memory', '[paths.extra]\\nx = 1'):
            with self.subTest(text=text):
                self.write_pack(prepare=f"model_export_config() {{ printf '{text}\\n'; }}\n")
                result = self.run_script('scripts/prepare.sh', DRY_RUN='1')
                self.assertEqual(result.returncode, 1, result.stdout)
                self.assertIn(CONFIG_ERROR, result.stderr)

    SERVER_HOOK = 'def server_config(args, env):\n    return env.get("DEMO_SERVER_CONFIG")\n'

    def test_server_config_dry_run_shows_it_without_writing(self):
        self.write_pack(launch=self.SERVER_HOOK)
        path = self.state / 'server.toml'
        result = self.run_script('./start.sh', '--dry-run', FLARE_CORE='/core',
                                 DEMO_SERVER_CONFIG='[server]\nfraction = 0.5\n')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f'Would write {path}:\n  [server]\n  fraction = 0.5\n', result.stdout)
        inspect, run = result.stdout.splitlines()[-2:]
        for command in (inspect, run):
            self.assertIn(f' --config {path} ', command)
        self.assertFalse(self.state.exists(), 'a dry run must not write')

        unset = self.run_script('./start.sh', '--dry-run', FLARE_CORE='/core')
        self.assertEqual(unset.returncode, 0, unset.stderr)
        self.assertNotIn('--config', unset.stdout)
        self.assertNotIn('server.toml', unset.stdout)

    def test_server_config_must_be_toml(self):
        self.write_pack(launch=self.SERVER_HOOK)
        result = self.run_script('./start.sh', '--dry-run', FLARE_CORE='/core', DEMO_SERVER_CONFIG='[server')
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('server_config must return TOML text or None', result.stderr)

    def test_ready_request_lets_a_reasoning_first_model_pass_readiness(self):
        flare = self.tmp / 'bin/flare'
        flare.parent.mkdir()
        flare.write_text(FAKE_FLARE)
        flare.chmod(0o700)
        flare.with_name('reasoning-first').touch()
        core = self.tmp / 'core.safetensors'
        core.write_bytes(b'core')
        self.addCleanup(lambda: self.run_script('./stop.sh'))

        def start(launch):
            self.write_pack(launch=launch)
            return self.run_script('./start.sh', FLARE_BIN=str(flare), FLARE_CORE=str(core), PREPARE='0',
                                   PORT=str(free_port()), WAIT_TIMEOUT='3')

        refused = start('')
        self.assertEqual(refused.returncode, 1, refused.stdout)
        self.assertIn('did not return a completed, nonempty answer', refused.stderr)
        hook = 'def ready_request(args, env):\n    return {"reasoning_effort": "low", "max_tokens": 512}\n'
        result = start(hook)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Hyperflare ready', result.stdout)

    def test_ready_request_cannot_change_the_question(self):
        self.write_pack(launch='def ready_request(args, env):\n    return {"messages": []}\n')
        result = self.run_script('./start.sh', '--dry-run', FLARE_CORE='/core')
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('ready_request must return a dict without model, messages', result.stderr)

    def test_server_config_is_written_privately_and_a_change_requires_restart(self):
        self.write_pack(launch=self.SERVER_HOOK)
        flare = self.tmp / 'bin/flare'
        flare.parent.mkdir()
        flare.write_text(FAKE_FLARE)
        flare.chmod(0o700)
        core = self.tmp / 'core.safetensors'
        core.write_bytes(b'core')
        calls = flare.with_name('calls.jsonl')
        path = self.state / 'server.toml'
        first, second = '[server]\nfraction = 0.5\n', '[server]\nfraction = 0.25\n'

        def start(*args, config=first):
            return self.run_script('./start.sh', *args, FLARE_BIN=str(flare), FLARE_CORE=str(core), PREPARE='0',
                                   PORT=str(port), WAIT_TIMEOUT='30', DEMO_SERVER_CONFIG=config)

        def serving():
            rows = [json.loads(line) for line in calls.read_text().splitlines()]
            return [row for row in rows if row['argv'][0] in ('inspect', 'run') and '--help' not in row['argv']]

        port = free_port()
        self.addCleanup(lambda: self.run_script('./stop.sh'))
        result = start()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_text(), first)
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual([(row['argv'][0], row['config']) for row in serving()], [('inspect', first), ('run', first)])
        for row in serving():
            self.assertEqual(row['argv'][row['argv'].index('--config') + 1], str(path))

        result = start()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(serving()), 2, 'an unchanged config reuses the running server')

        result = start(config=second)
        self.assertEqual(result.returncode, 1, result.stdout)
        self.assertIn('different serving settings; use ./start.sh restart', result.stderr)
        self.assertEqual(path.read_text(), first, 'a refused start must not rewrite the running config')

        result = start('restart', config=second)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(path.read_text(), second)
        self.assertEqual([row['config'] for row in serving()[2:]], [second, second])
        self.assertEqual(sorted(os.listdir(self.state)), sorted({'flare.log', 'prepare.lock', 'server.toml',
                                                                 'service.json'}))
        stopped = self.run_script('./stop.sh')
        self.assertEqual(stopped.returncode, 0, stopped.stderr)


if __name__ == '__main__':
    unittest.main()
