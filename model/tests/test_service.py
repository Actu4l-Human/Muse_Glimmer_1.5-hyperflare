import http.client
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import tempfile
import tomllib
import unittest

from glimmer_checkpoint import MODEL_ID
from glimmer_prepare import marker
from profiles import PROFILES
from stack import ROOT
HOST = "127.0.0.1"

FAKE_FLARE = '''\
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import signal
import sys

marker = Path(__file__)
args = sys.argv[1:]
if args == ["--version"]:
    print("flare 0.7.11")
    sys.exit()
if args[0] == "inspect":
    marker.with_name("inspect.json").write_text(json.dumps(args))
    print(Path(args[1]).read_text())
    sys.exit()
if args[0] != "run":
    sys.exit("unexpected flare command")
if "--mtp-adaptive-verification" in args and marker.with_name("fixed-only").exists():
    sys.exit("unsupported flag")
if "--help" in args:
    # Like 0.7.11, accept but don't advertise scheduler cost and adaptive flags.
    for flag in ("scheduler-policy", "memory-limit", "prefix-cache-memory", "prefix-cache-disk",
                 "prefix-cache-disk-limit", "prefix-cache-max-age", "prefix-cache-drain-on-shutdown"):
        print("  --" + flag)
    sys.exit()

def option(name):
    return args[args.index(name) + 1]

model = option("--served-model-name")

class Handler(BaseHTTPRequestHandler):
    def reply(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply({"status": "ok"})
        elif self.path == "/v1/models":
            self.reply({"data": [{"id": model}]})
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body.get("model") != model or not body.get("messages"):
            return self.send_error(400, "expected a chat for the served model")
        # Glimmer's template ignores enable_thinking and reasons at xhigh unless asked otherwise.
        if body.get("reasoning_effort", "xhigh") != "low" and body.get("max_tokens", 512) <= 16:
            return self.reply({"choices": [{"message": {"role": "assistant", "content": "",
                                                        "reasoning_content": "Let me think"},
                                            "finish_reason": "length"}]})
        self.reply({"choices": [{"message": {"role": "assistant", "content": "OK",
                                           "reasoning_content": "I can answer this."},
                                 "finish_reason": "stop"}]})

# The fixture exits even if state is lost and stop.sh cannot find it.
signal.alarm(30)
with HTTPServer(("127.0.0.1", int(option("--port"))), Handler) as server:
    server.timeout = 0.1
    while marker.exists():
        server.handle_request()
'''


class ServiceFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        flare = self.tmp / "flare"
        flare.write_text("#!/usr/bin/env python3\n" + FAKE_FLARE)
        flare.chmod(0o700)
        self.state = self.tmp / "state"
        self.state.mkdir(mode=0o700)
        with socket.socket() as reservation:
            reservation.bind((HOST, 0))
            self.port = reservation.getsockname()[1]
        self.env = dict(PATH=os.pathsep.join((str(Path(sys.executable).parent), os.defpath)),
                        HOME=str(self.tmp), STATE_DIR=str(self.state), FLARE_BIN=str(flare),
                        FLARE_CORE=str(self.core("good")), PREPARE="0", HF_HUB_OFFLINE="1", FOREGROUND="0",
                        FLARE_API_KEY_FILE="", FLARE_TRUST_STORE="", FLARE_PUBLISHER_KEYS="", DRY_RUN="0",
                        IGNITION_BIN="", HF_CACHE=str(self.tmp / "hub-cache"), CONTEXT="262144",
                        FLARE_PROFILE="control", SCHEDULER_COST_CACHE="0", FLARE_VERSION="0.7.11",
                        PREFIX_CACHE_DISK_GIB="0", PREFIX_CACHE_MEMORY_GIB="0", PREFIX_CACHE_WORK_PERCENT="5",
                        PARALLEL="4", HOST=HOST, PORT=str(self.port), WAIT_TIMEOUT="4",
                        STOP_TIMEOUT="2", PYTHONDONTWRITEBYTECODE="1")
        self.addCleanup(self.launch, "stop")

    def core(self, name, model=MODEL_ID, slots=4):
        path = self.tmp / f"{name}.core"
        path.write_text(json.dumps({"model": {"model_id": model, "max_active": slots},
                                    "core": {"signatures_verified": True}}))
        return path

    def launch(self, script, *args, **overrides):
        return subprocess.run([ROOT / f"{script}.sh", *args], cwd=ROOT,
                              env=self.env | overrides, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=10)

    def start(self, *args, **overrides):
        result = self.launch("start", *args, **overrides)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Hyperflare ready", result.stdout)
        return json.loads((self.state / "service.json").read_text())["pid"]

    def health(self):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=2)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            return response.status, json.load(response)
        finally:
            conn.close()


class ServiceTests(ServiceFixture):
    def managed_core(self, name, *, slots=4, chunk=2048, spec=None):
        profile = PROFILES[name]
        directory = self.state / 'cores'
        if profile.experiment:
            directory = profile.exporter().core_cache(profile.experiment, self.state)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / 'model.safetensors'
        path.write_text(json.dumps({'model': {'model_id': MODEL_ID, 'max_active': slots,
                                              'prefill_chunk_size': chunk},
                                    'core': {'signatures_verified': True}, 'speculation': spec}))
        marker(self.state, profile).write_text(str(path))
        return path

    def reject(self, expected, *args, **env):
        result = self.launch('start', *args, **env)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn(expected, result.stderr)

    def test_profile_limits_are_checked_after_cli_overrides(self):
        for expected, args, env in (
                ('PARALLEL', ('--parallel', '2'), dict(FLARE_PROFILE='solo', PARALLEL='1')),
                ('CONTEXT', ('--context', '8191'), dict(FLARE_PROFILE='prefill8k')),
                ('FLARE_CORE', ('--core', self.env['FLARE_CORE']), dict(FLARE_PROFILE='adaptive')),
                ('IGNITION_BIN', (), dict(FLARE_PROFILE='dynamic', IGNITION_BIN='/tmp/ignition')),
                ('FLARE_BIN', (), dict(FLARE_BIN='relative')),
                ('PREFIX_CACHE_MEMORY_GIB', (), dict(PREFIX_CACHE_MEMORY_GIB='17')),
                ('PREFIX_CACHE_DISK_GIB', (), dict(PREFIX_CACHE_DISK_GIB='17', STOP_TIMEOUT='10')),
                ('STOP_TIMEOUT', (), dict(PREFIX_CACHE_DISK_GIB='1', STOP_TIMEOUT='5')),
                ('PREFIX_CACHE_WORK_PERCENT', (), dict(PREFIX_CACHE_WORK_PERCENT='101'))):
            with self.subTest(env=env):
                self.reject(expected, '--dry-run', *args, FLARE_CORE='', **env)

    def test_private_server_config_and_both_prefix_tiers(self):
        result = self.launch('start', '--dry-run', STOP_TIMEOUT='6', PREFIX_CACHE_MEMORY_GIB='16',
                             PREFIX_CACHE_DISK_GIB='2', PREFIX_CACHE_WORK_PERCENT='20')
        self.assertEqual(result.returncode, 0, result.stderr)
        inspect, run = [shlex.split(line) for line in result.stdout.splitlines()[-2:]]
        for command in (inspect, run):
            self.assertEqual(command[command.index('--config') + 1], str(self.state / 'server.toml'))
            self.assertEqual(command[command.index('--trust-store') + 1], str(self.state / 'trust.toml'))
            self.assertNotIn('--publisher-keys', command)
        for flag, value in (('--memory-limit', '40G'), ('--prefix-cache-memory', '16G'),
                            ('--prefix-cache-disk-limit', '2G'),
                            ('--prefix-cache-disk', str(self.state / 'prefix-cache-0.7.11'))):
            self.assertEqual(run.count(flag), 1)
            self.assertEqual(run[run.index(flag) + 1], value)
        self.assertIn('--prefix-cache-drain-on-shutdown=5s', run)
        self.assertFalse(list(self.state.iterdir()))

    def test_prefix_cache_directory_must_be_private(self):
        (self.state / 'prefix-cache-0.7.11').symlink_to(self.tmp)
        self.reject('private directory', PREFIX_CACHE_DISK_GIB='1', PREFIX_CACHE_MEMORY_GIB='1', STOP_TIMEOUT='10')
        self.assertFalse((self.state / 'service.json').exists())

    def test_checkpoint_work_is_load_time_only_and_changing_it_requires_restart(self):
        for percent in ('0', '20', '100'):
            pid = self.start('restart', PREFIX_CACHE_WORK_PERCENT=percent)
            command = json.loads((self.state / 'service.json').read_text())['command']
            self.assertNotIn('--scheduler-checkpoint-extra-work-fraction', command)
            config = tomllib.loads(Path(command[command.index('--config') + 1]).read_text())
            self.assertEqual(config['server']['scheduler_checkpoint_extra_work_fraction'], int(percent) / 100)
            self.assertEqual(config['paths']['core_cache'], str(self.state / 'cores'))
            self.reject('different serving settings')
            self.assertEqual(self.start(PREFIX_CACHE_WORK_PERCENT=percent), pid)

    def test_publisher_approval_uses_private_store_even_with_manual_runtime(self):
        core = Path(self.env['FLARE_CORE'])
        report = json.loads(core.read_text())
        report['core']['publisher'] = {'namespace': 'muse', 'fingerprint': 'fixture'}
        core.write_text(json.dumps(report))
        self.reject('publisher and terms review')
        self.assertFalse((self.state / 'service.json').exists())
        (self.state / 'trust.toml').write_text('[[trusted]]\nnamespace="muse"\nfingerprint="fixture"\n')
        self.start(FLARE_PUBLISHER_KEYS=str(self.tmp / 'keys.json'))
        inspect = json.loads((self.tmp / 'inspect.json').read_text())
        self.assertEqual(inspect[inspect.index('--publisher-keys') + 1], str(self.tmp / 'keys.json'))

    def test_wrong_model_and_unsigned_manual_core_do_not_displace_service(self):
        pid = self.start()
        unsigned = self.core('unsigned')
        report = json.loads(unsigned.read_text())
        report['core']['signatures_verified'] = False
        unsigned.write_text(json.dumps(report))
        self.reject('pinned Muse', 'restart', FLARE_CORE=str(self.core('unrelated', 'other-model')))
        self.reject('signatures', 'restart', FLARE_CORE=str(unsigned))
        self.assertEqual(self.start(), pid)

    def test_native_graph_has_no_speculation_or_extra_cache_tiers(self):
        self.managed_core('native', spec={'widths': [], 'fixed_width': None, 'token_capacity': 0})
        self.start(FLARE_PROFILE='native', FLARE_CORE='')
        command = json.loads((self.state / 'service.json').read_text())['command']
        self.assertEqual(command[command.index('--publisher-keys') + 1], str(self.state / 'development-publisher.json'))
        self.assertNotIn('--mtp-adaptive-verification', command)
        self.assertEqual(command[command.index('--prefix-cache-memory') + 1], '0')
        self.assertEqual(command[command.index('--prefix-cache-disk-limit') + 1], '0')
        self.managed_core('native', spec={'widths': [1, 16], 'fixed_width': 16, 'token_capacity': 16})
        self.reject('signed graph settings', 'restart', FLARE_PROFILE='native', FLARE_CORE='')

    def test_adaptive_short_proposals_require_the_complete_signed_ladder(self):
        env = dict(FLARE_PROFILE='dynamic', FLARE_CORE='', PARALLEL='1')
        spec = {'fixed_width': 16, 'token_capacity': 16, 'widths': [1, 16]}
        self.managed_core('dynamic', spec=spec)
        self.reject('signed graph settings', **env)
        self.managed_core('dynamic', spec=spec | {'widths': [1, 4, 8, 16]})
        self.start(**env)
        command = json.loads((self.state / 'service.json').read_text())['command']
        self.assertIn('--mtp-adaptive-verification', command)
        (self.tmp / 'fixed-only').touch()
        self.reject('--mtp-adaptive-verification', 'restart', **env)
        self.assertEqual(self.health(), (200, {'status': 'ok'}))

    def test_identical_graph_geometry_does_not_make_kv_formats_interchangeable(self):
        core = self.managed_core('control', spec={'fixed_width': 16, 'token_capacity': 16})
        report = json.loads(core.read_text())
        for preparation in ({'parameters': [{'key': 'kv_cache_dtype', 'value': 'fp8'}]},
                            {'reproduction_args': ['ignition', 'export', 'local']}):
            with self.subTest(preparation=preparation):
                core.write_text(json.dumps(report | {'preparation': preparation}))
                self.reject('KV cache', FLARE_CORE='')
        marker(self.state, PROFILES['fp8']).write_text(str(core))
        self.start(FLARE_PROFILE='fp8', FLARE_CORE='')

    def test_wrong_verification_rows_cannot_displace_live_server(self):
        pid = self.start()
        self.managed_core('fixed32', spec={'fixed_width': 16, 'token_capacity': 16, 'widths': [1, 16]})
        self.reject('signed graph settings', 'restart', FLARE_PROFILE='balanced', FLARE_CORE='')
        self.assertEqual(self.start(), pid)

    def test_misfiled_single_user_overlay_cannot_displace_live_server(self):
        pid = self.start()
        core = self.managed_core('selector', slots=1, chunk=256, spec={'fixed_width': 16, 'token_capacity': 16})
        for name in ('solo', 'calibrated', 'control'):
            with self.subTest(name=name):
                marker(self.state, PROFILES[name]).write_text(str(core))
                self.reject('experimental cache', 'restart', FLARE_PROFILE=name, FLARE_CORE='', PARALLEL='1')
        self.assertEqual(self.start(), pid)


if __name__ == "__main__":
    unittest.main()
