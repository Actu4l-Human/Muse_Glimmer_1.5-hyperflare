import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import tomllib
import unittest

from checkpoint import MODEL_ID

ROOT = Path(__file__).resolve().parents[1]
HOST = "127.0.0.1"

FAKE_FLARE = '''\
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import signal
import sys

args = sys.argv[1:]
if args == ["--version"]:
    print("flare 0.7.7")
    sys.exit()
if args[0] == "inspect":
    print(Path(args[1]).read_text())
    sys.exit()
if args[0] != "run":
    sys.exit("unexpected flare command")

def option(name):
    return args[args.index(name) + 1]

marker = Path(__file__)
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
        if (body.get("model") != model or body.get("reasoning_effort") != "low"
                or "temperature" in body or "chat_template_kwargs" in body or "Authorization" in self.headers
                or not any(m.get("role") == "user" and m.get("content")
                           for m in body.get("messages", []))):
            return self.send_error(400, "expected an anonymous chat with low reasoning")
        marker.with_name("chat-probed").touch()
        content = "" if marker.with_name("reasoning-only").exists() else "OK"
        self.reply({"choices": [{"message": {"role": "assistant", "content": content,
                                           "reasoning_content": "I can answer this."},
                                 "finish_reason": "stop"}]})

# The fixture exits even if state is lost and stop.sh cannot find it.
signal.alarm(30)
with HTTPServer(("127.0.0.1", int(option("--port"))), Handler) as server:
    server.timeout = 0.1
    while marker.exists():
        server.handle_request()
'''


class ServiceTests(unittest.TestCase):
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

    def test_checkpoint_work_is_load_time_only_and_changing_it_requires_restart(self):
        for percent in ('0', '20', '100'):
            pid = self.start('restart', PREFIX_CACHE_WORK_PERCENT=percent)
            command = json.loads((self.state / 'service.json').read_text())['command']
            self.assertNotIn('--scheduler-checkpoint-extra-work-fraction', command)
            config = tomllib.loads(Path(command[command.index('--config') + 1]).read_text())
            self.assertEqual(config['server']['scheduler_checkpoint_extra_work_fraction'], int(percent) / 100)
            self.assertNotIn('server', tomllib.loads((self.state / 'glimmer.toml').read_text()))
            self.assertIn('different serving settings', self.launch('start').stderr)
            self.assertEqual(self.start(PREFIX_CACHE_WORK_PERCENT=percent), pid)
    def test_reuses_and_protects_running_service(self):
        pid = self.start()
        self.assertEqual(self.start(), pid)
        unsigned = self.core("unsigned")
        report = json.loads(unsigned.read_text())
        report["core"]["signatures_verified"] = False
        unsigned.write_text(json.dumps(report))
        for bad in (self.core("unrelated", "other-model"), self.core("small", slots=1), unsigned):
            with self.subTest(core=bad.name):
                result = self.launch("start", "restart", FLARE_CORE=str(bad))
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(self.health(), (200, {"status": "ok"}))
                self.assertEqual(self.start(), pid)
        self.assertNotEqual(self.start("restart", FLARE_CORE=str(self.core("replacement"))), pid)
        result = self.launch("stop")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with self.assertRaises(ConnectionRefusedError):
            self.health()

    def test_adaptive_short_proposals_require_the_complete_signed_ladder(self):
        from prepare import marker
        from profiles import PROFILES

        profile = PROFILES['dynamic']
        root = profile.exporter().core_cache(profile.experiment, self.state)
        root.mkdir(parents=True)
        core = root / 'model.safetensors'
        report = json.loads(self.core('old').read_text())
        report['model']['prefill_chunk_size'] = 2048
        report['speculation'] = {'fixed_width': 16, 'token_capacity': 16, 'widths': [1, 16]}
        core.write_text(json.dumps(report))
        marker(self.state, profile).write_text(str(core))
        result = self.launch('start', '--profile', 'dynamic', FLARE_CORE='', PARALLEL='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('signed graph settings', result.stderr)
        self.assertFalse((self.state / 'service.json').exists())

    def test_runtime_trial_cannot_use_managed_binary_or_silently_prepare(self):
        for overrides in (dict(FLARE_BIN=''), dict(PREPARE='auto')):
            result = self.launch('scripts/benchmark-matrix', '--runtime', '0.7.8', '--dry-run',
                                 FLARE_CORE='', **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('explicit FLARE_BIN and PREPARE=0', result.stderr)

    def test_async_masks_reject_other_runtime_even_in_mixed_matrix(self):
        for profile in ('tree-async', 'tree-verify', 'tree-context'):
            result = self.launch('scripts/benchmark-matrix', '--runtime', '0.7.8', '--dry-run',
                                 '--profiles', f'control,{profile}', FLARE_CORE='')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('async tree masks require the pinned Helios runtime', result.stderr)
            self.assertFalse((self.state / 'service.json').exists())

    def test_wrong_verification_rows_cannot_displace_live_server(self):
        from prepare import marker
        from profiles import PROFILES

        pid = self.start()
        core = self.core('mislabeled')
        report = json.loads(core.read_text())
        report['model']['prefill_chunk_size'] = 2048
        report['speculation'] = {'fixed_width': 16, 'token_capacity': 16, 'widths': [1, 16]}
        core.write_text(json.dumps(report))
        marker(self.state, PROFILES['fixed32']).write_text(str(core))
        result = self.launch('start', 'restart', '--profile', 'balanced', FLARE_CORE='')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('signed graph settings', result.stderr)
        self.assertEqual(self.start(), pid)

    def test_misfiled_single_user_overlay_cannot_displace_live_server(self):
        from experimental import core_cache
        from prepare import marker
        from profiles import PROFILES

        pid = self.start()
        core = core_cache('selector', self.state) / 'model.safetensors'
        core.parent.mkdir(parents=True)
        report = json.loads(self.core('one', slots=1).read_text())
        report['model']['prefill_chunk_size'] = 256
        report['speculation'] = {'fixed_width': 16, 'token_capacity': 16}
        core.write_text(json.dumps(report))
        for name in ('solo', 'calibrated', 'control'):
            with self.subTest(name=name):
                marker(self.state, PROFILES[name]).write_text(str(core))
                result = self.launch('start', 'restart', '--profile', name, FLARE_CORE='', PARALLEL='1')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('experimental cache', result.stderr)
                self.assertEqual(self.start(), pid)

    def test_matrix_does_not_replace_a_running_service(self):
        pid = self.start()
        result = self.launch('scripts/benchmark-matrix', '--profiles', 'control', '--output', str(self.tmp / 'bench'),
                             FLARE_CORE='')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already running', result.stderr)
        self.assertEqual(self.start(), pid)

    def test_comparison_cannot_compete_with_managed_service(self):
        pid = self.start()
        result = self.launch('scripts/sglang', '--profile', 'c4')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already running', result.stderr)
        self.assertEqual(self.start(), pid)

    def test_matrix_releases_listener_on_interrupted_measurement(self):
        from matrix import session
        import service
        from unittest.mock import patch

        with patch.dict(os.environ, self.env | {'DRY_RUN': '0'}):
            plan = service.options('start', [])
            with service.locked_state(self.state) as lock:
                with self.assertRaises(KeyboardInterrupt):
                    with session(plan, self.state, lock):
                        self.health()
                        raise KeyboardInterrupt
        self.assertFalse((self.state / 'service.json').exists())
        with self.assertRaises(ConnectionRefusedError):
            self.health()

    def test_matrix_keeps_failed_workload_when_next_profile_cannot_launch(self):
        from prepare import marker
        from profiles import PROFILES

        core = self.core('control')
        report = json.loads(core.read_text())
        report['model']['prefill_chunk_size'] = 2048
        report['speculation'] = {'fixed_width': 16, 'token_capacity': 16}
        core.write_text(json.dumps(report))
        marker(self.state, PROFILES['control']).write_text(str(core))
        output = self.tmp / 'study'
        # The fixture doesn't advertise a sampling policy, so decode cannot write a receipt.
        result = self.launch('scripts/benchmark-matrix', '--profiles', 'control,fixed32', '--clients', '1',
                             '--output', str(output), FLARE_CORE='', PREFIX_CACHE_DISK_GIB='1', STOP_TIMEOUT='8')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('no prepared core', result.stderr)
        study = json.loads((output / 'index.json').read_text())
        self.assertFalse(study['complete'])
        row, = study['results']
        self.assertEqual((row['profile'], row['workload'], row['receipt']), ('control', 'decode-c1', None))
        self.assertNotEqual(row['status'], 0)
        self.assertFalse((self.state / 'prefix-cache').exists())
        self.assertFalse(list(self.state.glob('matrix-cache-*')))
        self.assertFalse((self.state / 'service.json').exists())
        with self.assertRaises(ConnectionRefusedError):
            self.health()
    def test_prefix_cache_directory_must_be_private(self):
        (self.state / 'prefix-cache').symlink_to(self.tmp)
        result = self.launch('start', PREFIX_CACHE_DISK_GIB='1', STOP_TIMEOUT='10')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('prefix-cache directory', result.stderr)
        self.assertFalse((self.state / 'service.json').exists())

    def test_reasoning_alone_does_not_report_ready(self):
        (self.tmp / "reasoning-only").touch()
        result = self.launch("start", WAIT_TIMEOUT="2")
        self.assertTrue((self.tmp / "chat-probed").exists(), result.stdout + result.stderr)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Hyperflare ready", result.stdout)


if __name__ == "__main__":
    unittest.main()
