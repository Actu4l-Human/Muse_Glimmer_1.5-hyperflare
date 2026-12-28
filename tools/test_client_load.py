"""client.load_status, load_counts and server_version against a server that answers as TensorFold 1.4.2 does with
API keys: /health carries its status alone, and the routes that name the lanes, the request counts and the release
answer only to a key. The response shapes were recorded on one DGX Spark."""
import http.server
import json
import os
import threading
import unittest
from unittest.mock import patch

import client

SECRET = "load-test-secret"
# /v1/load as a lane host publishes it: the server's values, then the requests group of a resident engine.
LEDGER = {"instance": "0" * 32, "timestamp": 1796951445.5, "model": "m", "parked": False, "lanes": 8,
          "http_active": {"chat_completions": 0}, "refusals": {"engine_busy": 0},
          "running": 3, "waiting": 2, "waiting_by_reason": {"engine_busy": 2}, "requests_started": 40}
PARKED = {k: v for k, v in LEDGER.items() if k not in ("running", "waiting", "waiting_by_reason")} | {"parked": True}


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, code=200):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        bearer = self.headers.get("Authorization")
        s.requests.append((self.path, bearer))
        if self.path == "/health":  # never gated; with keys it names nothing about the model
            return self.send({"status": "ok"})
        if s.keys and bearer not in {"Bearer " + key for key in s.keys}:
            return self.send({"error": {"message": "A valid API key is required", "code": "invalid_api_key"}}, 401)
        if self.path == "/v1/load":
            return self.send(s.load)
        if self.path == "/api/version":
            return self.send(s.version)
        self.send({"error": {"message": "unknown path " + self.path}}, 404)


class Engine(http.server.ThreadingHTTPServer):
    """`load` and `version` are the bodies of /v1/load and /api/version; `keys` turns the gate on."""

    def __init__(self, load=LEDGER, version={"version": "1.4.2"}, keys=(SECRET,)):
        super().__init__(("127.0.0.1", 0), Handler)
        self.load, self.version, self.keys, self.requests = load, version, tuple(keys), []
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def close(self):
        self.shutdown()
        self.server_close()


class LoadTest(unittest.TestCase):
    def serve(self, **fake):
        engine = Engine(**fake)
        self.addCleanup(engine.close)
        for patched in (patch.object(client, "API_URL", f"http://127.0.0.1:{engine.server_address[1]}"),
                        patch.dict(os.environ)):
            patched.start()
            self.addCleanup(patched.stop)
        os.environ.pop("API_KEY", None)
        return engine

    def ask(self, call, key=SECRET):
        """`call` with API_KEY set to `key`; None leaves it unset, as against a server without keys."""
        if key:
            os.environ["API_KEY"] = key
        return call()

    def test_startup_smoke_can_leave_but_waiting_clients_are_never_ignored(self):
        draining = LEDGER | {"running": 1, "waiting": 0}
        free = draining | {"running": 0}
        with patch.object(client, "load_status", side_effect=[draining, free]):
            self.assertEqual(client.settled_load(), free)
        with patch.object(client, "load_status", side_effect=[LEDGER, free]):
            self.assertEqual(client.settled_load(), LEDGER)
        with patch.object(client, "load_status", return_value=draining), \
                patch.object(client.time, "monotonic", side_effect=[0, 3]):
            self.assertEqual(client.settled_load(), draining)

    def test_a_keyed_ledger_is_read_with_the_key(self):
        # /health names neither the lanes nor the counts here: a reader that takes them from it has nothing.
        engine = self.serve()
        status = self.ask(client.load_status)
        self.assertEqual((status["lanes"], status["running"], status["waiting"]), (8, 3, 2))
        self.assertEqual(client.load_counts(status), (3, 2))  # the three in its lanes; the two queued are not active
        self.assertEqual(self.ask(client.server_version), "1.4.2")
        self.assertEqual(engine.requests, [("/v1/load", "Bearer " + SECRET), ("/api/version", "Bearer " + SECRET)])

    def test_a_refused_ledger_or_release_is_an_error_and_names_the_key(self):
        self.serve()
        for call, route in ((client.load_status, "/v1/load"), (client.server_version, "/api/version")):
            for key in (None, "not-a-server-key"):
                with self.subTest(route=route, key=key), self.assertRaises(client.ApiError) as refused:
                    self.ask(call, key)
                self.assertIn(f"{route} answered HTTP 401", str(refused.exception))
                self.assertIn("API_KEY", str(refused.exception))
                self.assertNotIn("not-a-server-key", str(refused.exception))

    def test_an_unkeyed_server_is_asked_the_same_without_a_bearer(self):
        engine = self.serve(keys=())
        self.assertEqual(client.load_counts(self.ask(client.load_status, None)), (3, 2))
        self.assertEqual(engine.requests, [("/v1/load", None)])

    def test_a_ledger_without_counts_is_unknown_never_idle(self):
        # A parked engine publishes the server's values alone, and a server can answer a count with null or words.
        for body in (PARKED, LEDGER | {"running": None}, LEDGER | {"running": "many", "waiting": 0},
                     LEDGER | {"waiting": -1}):
            with self.subTest(body=body):
                self.serve(load=body)
                with self.assertRaisesRegex(client.ApiError, "no request counts|not non-negative whole numbers"):
                    client.load_counts(self.ask(client.load_status))
        self.serve(load=LEDGER | {"running": 0, "waiting": 0})
        self.assertEqual(client.load_counts(self.ask(client.load_status)), (0, 0))

    def test_a_malformed_ledger_is_reported_without_what_the_server_sent(self):
        # The server's own values can repeat the bearer or carry control characters: the message names types only.
        def counts_of_ledger():
            return client.load_counts(client.load_status())

        for body, call, pattern in (
                (LEDGER | {"lanes": SECRET}, client.load_status, r"no positive lane count \(lanes is str\)"),
                (LEDGER | {"running": "\x1b[31m" + SECRET * 40, "waiting": 1.5}, counts_of_ledger,
                 "running is str, waiting is float")):
            with self.subTest(pattern=pattern):
                self.serve(load=body)
                with self.assertRaisesRegex(client.ApiError, pattern) as refused:
                    self.ask(call)
                self.assertNotIn(SECRET, str(refused.exception))
                self.assertNotIn("\x1b", str(refused.exception))

    def test_a_ledger_without_a_positive_lane_count_is_refused(self):
        for body in (LEDGER | {"lanes": 0}, LEDGER | {"lanes": None}, PARKED | {"lanes": None}, []):
            with self.subTest(body=body):
                self.serve(load=body)
                with self.assertRaisesRegex(client.ApiError, "no positive lane count"):
                    self.ask(client.load_status)

    def test_a_release_that_is_not_named_is_refused(self):
        for body in ({}, {"version": ""}, {"version": "bad\nrelease"}):
            with self.subTest(body=body):
                self.serve(version=body)
                with self.assertRaisesRegex(client.ApiError, "no usable engine version") as refused:
                    self.ask(client.server_version)
                self.assertNotIn(SECRET, str(refused.exception))

    def test_key_in_a_release_label_is_not_published(self):
        self.serve(version={"version": f"1.4.2+{SECRET}"})
        self.assertEqual(self.ask(client.server_version), "1.4.2+[API_KEY]")

if __name__ == "__main__":
    unittest.main()
