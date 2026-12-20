import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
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
                or "chat_template_kwargs" in body or "Authorization" in self.headers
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

    def test_reasoning_alone_does_not_report_ready(self):
        (self.tmp / "reasoning-only").touch()
        result = self.launch("start", WAIT_TIMEOUT="2")
        self.assertTrue((self.tmp / "chat-probed").exists(), result.stdout + result.stderr)
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Hyperflare ready", result.stdout)


if __name__ == "__main__":
    unittest.main()
