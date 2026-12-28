"""concurrent_vision against an in-process fake server: exact fit, per-request identity, concurrency evidence, parity."""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import stat
import struct
import tempfile
import threading
import time
import unittest
import zlib
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import mock_open, patch

import client
import concurrent_vision as cv

COLOURS = {rgb: name for name, rgb in cv.PALETTE}


def pixel(png: bytes, x: int, y: int) -> tuple:
    pos, idat = 8, b""
    while pos < len(png):
        n, kind = struct.unpack(">I4s", png[pos:pos + 8])
        if kind == b"IDAT":
            idat += png[pos + 8:pos + 8 + n]
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = 1 + 3 * cv.W
    i = y * stride + 1 + 3 * x
    return tuple(raw[i:i + 3])


class Fake(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 16

    def __init__(self, *, lanes=8, serialize=False, swap=False, draft_text=None, window=262144, busy=0,
                 keys=(), counts=True, version="1.4.2", waiting=0, budget_bytes=0, cached=0, memory=None,
                 usage=None, finish="length", telemetry=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.lanes, self.serialize, self.swap, self.draft_text, self.window = lanes, serialize, swap, draft_text, window
        self.keys, self.counts, self.version = tuple(keys), counts, version
        # `budget_bytes` is what /v1/memory's prompt_cache_plan says the server funded; None: the route is absent
        # (404), so the budget is unknown. `cached` is each reply's cached_tokens count; None: the reply omits it.
        # `counts` may be 'bool': a ledger whose counts are true booleans, which are not whole numbers.
        self.budget_bytes, self.cached, self.memory = budget_bytes, cached, memory
        self.usage, self.finish, self.telemetry = usage, finish, telemetry or {}
        self.burst = None
        self.lock, self.gate = threading.Lock(), threading.Lock()
        self.connections = busy + waiting
        self.running = busy  # a server already serving: one request in a lane, so the ledger's running count says so
        self.peak = 0
        self.asked = []  # every request's (path, Authorization)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        s = self.server
        bearer = self.headers.get("Authorization")
        s.asked.append((self.path, bearer))
        if self.path == "/health":
            # as TensorFold 1.4.2 answers it: its status alone once keys are set, the open body otherwise
            live = {"connections": s.connections, "waiting": s.connections - s.running}
            if s.keys:
                return self.send({"status": "ok"})
            return self.send({"status": "ok", "model": "m", "version": s.version, "max_batch_size": s.lanes, "live": live})
        if s.keys and bearer not in {"Bearer " + key for key in s.keys}:
            return self.send({"error": {"message": "A valid API key is required", "code": "invalid_api_key"}}, 401)
        if self.path == "/v1/load":
            body = {"model": "m", "parked": False, "lanes": s.lanes}
            if s.counts == "bool":
                return self.send(body | {"running": bool(s.running), "waiting": bool(s.connections - s.running)})
            return self.send(body | ({"running": s.running, "waiting": s.connections - s.running} if s.counts else {}))
        if self.path == "/v1/memory":
            if s.budget_bytes is None and s.memory is None:
                return self.send({"error": {"message": "no such route"}}, 404)
            return self.send(s.memory if s.memory is not None else {"prompt_cache_plan": {"budget_bytes": s.budget_bytes}})
        if self.path == "/api/version":
            return self.send({"version": s.version})
        if self.path == "/v1/models":
            return self.send({"data": [{"id": "m"}]})
        self.send({}, 404)

    @staticmethod
    def draft_flag(body):
        return body.get("draft") is not False

    @staticmethod
    def parts(body):
        content = body["messages"][0]["content"]
        if isinstance(content, str):
            return None, content
        image = next(p["image_url"]["url"] for p in content if p["type"] == "image_url")
        text = next(p["text"] for p in content if p["type"] == "text")
        return base64.b64decode(image.split(",", 1)[1]), text

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            if "prompt" in body:
                tokens = [1] * len(body["prompt"].split())
            else:
                png, text = self.parts(body)
                tokens = [cv.IMAGE_PAD] * 64 + [1] * (len(text.split()) + 5)
            self.send({"tokens": tokens, "count": len(tokens), "max_model_len": s.window})
            return
        png, text = self.parts(body)
        tokens = 64 + len(text.split()) + 5
        code = re.search(r"passphrase is (\S+?)\.", text).group(1)
        square = COLOURS[pixel(png, 100, 100)]
        circle = COLOURS[pixel(png, 360, 120)]
        if s.swap and code.endswith("0"):
            code = "wrong-code-1"
        reply = body.get("draft") is False and s.draft_text or f"CODE={code} SQUARE={square} CIRCLE={circle}"
        budget = body["max_tokens"]
        with s.lock:
            s.connections += 1
            s.peak = max(s.peak, s.connections)
        running = False
        try:
            if s.serialize:
                s.gate.acquire()
            with s.lock:
                s.running += 1
            running = True
            if (burst := s.burst) is not None:
                burst.wait(timeout=3)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def event(obj):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.flush()
            event({"choices": [{"delta": {"content": reply[:6]}}]})
            time.sleep(0.09)
            event({"choices": [{"delta": {"content": reply[6:]}, "finish_reason": s.finish}]})
            usage = {"prompt_tokens": tokens, "completion_tokens": budget} if s.usage is None else dict(s.usage)
            if s.cached is not None:
                usage["prompt_tokens_details"] = {"cached_tokens": s.cached}
            event({"choices": [], "usage": usage,
                   "tensorfold": {"token_sha": hashlib.sha256(reply.encode()).hexdigest()[:12],
                                  "drafts": Handler.draft_flag(body)} | s.telemetry})
            self.wfile.write(b"data: [DONE]\n\n")
        finally:
            if s.serialize:
                s.gate.release()
            with s.lock:
                s.connections -= 1
                s.running -= running


cv.INTERVAL = 0.02


class ConcurrentVisionTest(unittest.TestCase):
    def run_tool(self, *args, burst=None, env=None, **fake):
        server = Fake(**fake)
        if burst is not None:
            # Only synchronize the concurrent phase; the subsequent serial requests cannot fill the barrier.
            server.burst = threading.Barrier(burst, action=lambda: setattr(server, 'burst', None))
        threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        out = io.StringIO()
        try:
            # this shell's API_KEY, if any, is not the case's: it is unset unless the case sets one
            case_env = {k: v for k, v in os.environ.items() if k != "API_KEY"} | (env or {})
            with (patch.dict(os.environ, case_env, clear=True), patch.object(client, "API_URL", url),
                  patch.object(client, "_MODEL", "m"), contextlib.redirect_stdout(out)):
                code = cv.main(list(args))
        finally:
            server.shutdown()
            server.server_close()
        return code, out.getvalue(), server

    def test_fixture_run_is_exact_and_attributes_each_reply(self):
        code, out, server = self.run_tool("--fixture", "--fixture-tokens", "600", "--reply-tokens", "32",
                                          "--parity", "--draft-off", burst=8)
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(server.peak, 8)
        self.assertIn("8/8 correct", out)
        self.assertIn("prompts of exactly 600 tokens", out)
        self.assertIn("output overlap YES", out)

    def test_window_run_reports_exact_fill(self):
        # a full-window run is a capacity claim: it names its floor, and the memory it reads is this test's own
        with patch.object(cv, "read_meminfo", return_value=64 * 1024 ** 2, create=True):
            code, out, _ = self.run_tool("--context", "1200", "--reply-tokens", "40", "--streams", "3",
                                         "--min-mem-gib", "12", window=1200, burst=3)
        self.assertEqual(code, client.PASS, out)
        self.assertIn("3/3 filled window 1200 exactly", out)

    def test_window_mismatch_cannot_run(self):
        with self.assertRaises(client.ApiError):
            self.run_tool("--context", "1200", "--reply-tokens", "40", "--streams", "2", window=999)

    def test_serialized_server_fails_actual_active_check(self):
        code, out, _ = self.run_tool("--fixture", "--fixture-tokens", "400", "--streams", "4", serialize=True)
        self.assertEqual(code, client.FAIL, out)
        self.assertIn("did not all run at once", out)

    def test_misrouted_code_fails_that_request(self):
        code, out, _ = self.run_tool("--fixture", "--fixture-tokens", "400", "--streams", "8", swap=True, burst=8)
        self.assertEqual(code, client.FAIL, out)
        self.assertIn("expected", out)

    def test_busy_server_and_too_few_lanes_are_refused(self):
        with self.assertRaises(client.ApiError):
            self.run_tool("--fixture", "--streams", "2", busy=1)
        with self.assertRaises(client.ApiError):
            self.run_tool("--fixture", "--streams", "4", lanes=2)

    def test_draft_off_difference_fails(self):
        code, out, _ = self.run_tool("--fixture", "--fixture-tokens", "400", "--streams", "2", "--draft-off",
                                     draft_text="CODE=x SQUARE=y CIRCLE=z", burst=2)
        self.assertEqual(code, client.FAIL, out)
        self.assertIn("draft-off", out)

    def test_a_wrong_answer_does_not_enter_the_failure_receipt(self):
        code, out, receipt = self.receipt(*self.FIXTURE, "--draft-off", draft_text="CODE=x SQUARE=private CIRCLE=z", burst=2)
        self.assertEqual(code, client.FAIL, out)
        self.assertNotIn("private", json.dumps(receipt))
        self.assertIn("incorrect square", out)

    def test_draft_off_requires_drafts_false_telemetry(self):
        with patch.object(Handler, "draft_flag", staticmethod(lambda body: None), create=True):
            code, out, _ = self.run_tool("--fixture", "--fixture-tokens", "400", "--streams", "2", "--draft-off", burst=2)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertIn("drafts False for every undrafted reply", out)

    def test_each_spec_has_distinct_code_and_image(self):
        taken = set()
        specs = [cv.Spec(i, 8, taken) for i in range(8)]
        self.assertEqual(len(taken), 8)
        self.assertEqual(len({json.dumps(s.image) for s in specs}), 8)
        self.assertTrue(all(s.square != s.circle for s in specs))

    def test_a_keyed_server_is_asked_its_lanes_counts_and_release_with_the_key(self):
        # With keys /health carries its status alone and is not consulted: lanes and counts come from /v1/load, the
        # release from /api/version, each with the key. The fake records its GET routes.
        code, out, server = self.run_tool("--fixture", "--fixture-tokens", "400", "--parity", "--draft-off", keys=("one", "two"),
                                          version="1.4.2+local", burst=8, env={"API_KEY": "two"})
        self.assertEqual(code, client.PASS, out)
        self.assertIn("peak running 8 (waiting 0, lanes 8, release 1.4.2+local", out)
        self.assertIn("0 sample errors", out)
        self.assertIn(("/api/version", "Bearer two"), server.asked)
        self.assertIn(("/v1/load", "Bearer two"), server.asked)
        self.assertEqual({bearer for _, bearer in server.asked}, {"Bearer two"})

    def test_the_keyless_request_to_a_keyed_server_is_refused_and_names_the_key(self):
        for wrong in ({}, {"API_KEY": "not-a-key"}):
            with self.subTest(env=wrong), self.assertRaises(client.ApiError) as refused:
                self.run_tool("--fixture", "--streams", "2", keys=("one",), burst=2, env=wrong)
            self.assertIn("answered HTTP 401", str(refused.exception))
            self.assertIn("API_KEY", str(refused.exception))
            self.assertNotIn("not-a-key", str(refused.exception))

    def test_a_ledger_without_counts_cannot_claim_the_streams_active(self):
        for keys in ((), ("one",)):
            with self.subTest(keys=keys):
                code, out, _ = self.run_tool("--fixture", "--fixture-tokens", "400", "--streams", "4", counts=False,
                                              burst=4, keys=keys, env={"API_KEY": "one"} if keys else None)
                self.assertEqual(code, client.UNCHECKED, out)
                self.assertIn("peak running None", out)
                self.assertIn("no request counts", out)
                self.assertNotIn("PASS", out)

    def test_queued_requests_prevent_an_idle_benchmark_even_with_zero_running(self):
        with self.assertRaisesRegex(client.ApiError, r"not idle \(running 0, waiting 2\)"):
            self.run_tool("--fixture", "--streams", "2", keys=("one",), waiting=2, env={"API_KEY": "one"})

    def test_a_keyed_server_already_serving_is_refused(self):
        with self.assertRaisesRegex(client.ApiError, r"not idle \(running 1, waiting 0\)"):
            self.run_tool("--fixture", "--streams", "2", keys=("one",), busy=1, env={"API_KEY": "one"})

    # ---- the evidence saved, and what a full-window run may certify ----

    def receipt(self, *args, mem_kib=None, **fake):
        """(exit code, output, receipt dict) of one run that wrote its evidence to a fresh temporary path.
        `mem_kib` is the MemAvailable the run reads, in KiB: a test's own reading, never this host's."""
        pinned = patch.object(cv, "read_meminfo", return_value=mem_kib) if mem_kib is not None else nullcontext()
        with tempfile.TemporaryDirectory() as directory, pinned:
            path = Path(directory, "receipt.json")
            code, out, _ = self.run_tool("--receipt", str(path), *args, **fake)
            self.assertTrue(path.exists(), out)
            return code, out, json.loads(path.read_text())

    WINDOW = ("--context", "1200", "--reply-tokens", "40", "--streams", "3")   # a small full-window run
    FIXTURE = ("--fixture", "--fixture-tokens", "400", "--streams", "2")       # a short diagnostic run

    def test_a_receipt_keeps_hashes_and_scores_but_no_reply_text_and_is_private(self):
        """The evidence is the passphrase each request buried, the token and text hashes, the counts and the
        verdict. What the model replied is never written: neither a preview nor any other free-text response."""
        code, out, receipt = self.receipt(*self.FIXTURE, burst=2)
        self.assertEqual(code, client.PASS, out)
        rows = receipt["phases"]["concurrent"]["requests"]
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertTrue(row["code"] and row["token_sha"] and row["text_sha"], row)
            self.assertEqual(set(row) & {"reply", "content", "text", "reasoning"}, set())
        self.assertNotIn("CODE=", json.dumps(receipt))     # the answer's own wording, anywhere in the evidence
        self.assertEqual(receipt["tool"], "concurrent_vision")

    def test_missing_or_invalid_counts_still_leave_an_unchecked_receipt(self):
        for usage in ({"completion_tokens": 40}, {"prompt_tokens": 1160, "completion_tokens": None},
                      {"prompt_tokens": False, "completion_tokens": "private-value"},
                      {"prompt_tokens": -1, "completion_tokens": {"private-value": 1}}):
            with self.subTest(usage=usage):
                code, out, doc = self.receipt(*self.WINDOW, "--min-mem-gib", "1", burst=3, window=1200,
                                              mem_kib=2 << 20, usage=usage)
                self.assertEqual((code, doc["verdict"], doc["certified"]), (client.UNCHECKED, "UNCHECKED", False))
                self.assertIn("usage lacks prompt/completion tokens", out)
                self.assertNotIn("private-value", out + json.dumps(doc))
                for row in doc["phases"]["concurrent"]["requests"]:
                    for key in ("prompt_tokens", "completion_tokens"):
                        count = usage.get(key)
                        self.assertEqual(row[key], count if type(count) is int and count >= 0 else None)

    def test_malformed_telemetry_never_reaches_tables_parity_or_receipts(self):
        marker = "private-telemetry"
        for bad in ({"token_sha": marker, "drafts": marker, "prefill_seconds": float("inf")},
                    {"token_sha": marker, "drafts": {"note": marker}, "prefill_seconds": True}):
            code, out, doc = self.receipt(*self.FIXTURE, "--parity", burst=2, finish=marker, telemetry=bad)
            self.assertEqual(code, client.UNCHECKED, out)
            self.assertNotIn(marker, out + json.dumps(doc))
            for phase in doc["phases"].values():
                for row in phase["requests"]:
                    for key in ("finish_reason", "token_sha", "drafts", "prefill_seconds"):
                        self.assertIsNone(row[key])
                    self.assertTrue(row["text_sha"])

    def test_a_receipt_replaces_its_destination_privately_without_following_a_symlink(self):
        """The evidence is written to a private temporary file beside the destination and renamed over it. A
        destination an earlier tool left world-readable is private afterwards; one that is a symlink is replaced
        in place, and the file it pointed at is not written through to."""
        with tempfile.TemporaryDirectory() as directory:
            kept = Path(directory, "kept.json")
            kept.write_text('{"keep": true}\n')
            open_receipt = Path(directory, "open.json")
            open_receipt.write_text("{}\n")
            open_receipt.chmod(0o666)
            link = Path(directory, "link.json")
            link.symlink_to(kept)
            for destination in (open_receipt, link):
                with self.subTest(destination=destination.name):
                    code, out, _ = self.run_tool("--receipt", str(destination), *self.FIXTURE, burst=2)
                    self.assertEqual(code, client.PASS, out)
                    self.assertEqual(stat.S_IMODE(destination.lstat().st_mode), 0o600)
                    self.assertEqual(json.loads(destination.read_text())["tool"], "concurrent_vision")
            self.assertFalse(link.is_symlink(), "the destination is a private regular file now, not a link")
            self.assertEqual(kept.read_text(), '{"keep": true}\n', "the symlink's target was written through to")
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["kept.json", "link.json", "open.json"],
                             "a temporary file was left beside the receipt")

    def test_an_interrupted_write_leaves_the_last_valid_receipt_and_no_partial_file(self):
        """A write that fails partway leaves the previous receipt exactly as it was and removes its own partial
        file; the run reports that it could not save its evidence rather than that it passed."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "receipt.json")
            code, out, _ = self.run_tool("--receipt", str(path), *self.FIXTURE, burst=2)
            self.assertEqual(code, client.PASS, out)
            before = path.read_text()

            def cut(data, f, **options):
                f.write('{"verdict": "PASS", "truncated": ')   # a partial document, then the disk is full
                raise OSError(28, "No space left on device")

            with (patch.object(cv.receipts.json, "dump", side_effect=cut),
                  self.assertRaisesRegex(client.ApiError, "cannot write receipt: No space left on device")):
                self.run_tool("--receipt", str(path), *self.FIXTURE, burst=2)   # client.run exits this as 2
            self.assertEqual(path.read_text(), before, "a failed write changed the last valid receipt")
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["receipt.json"], "a partial file was left")

    def test_a_full_window_run_certifies_nothing_without_an_explicit_memory_floor(self):
        """--min-mem-gib is optional for a diagnostic fixture. For a full-window run it is the floor the capacity
        claim rests on: without one the run is UNCHECKED, with every request correct and the window filled."""
        code, out, receipt = self.receipt(*self.WINDOW, burst=3, window=1200)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertEqual(receipt["verdict"], "UNCHECKED")
        self.assertFalse(receipt["certified"])
        self.assertIsNone(receipt["min_memory_floor_gib"])
        self.assertEqual(receipt["failures"], [])
        self.assertTrue(any("--min-mem-gib" in reason for reason in receipt["unchecked"]))
        code, out, receipt = self.receipt(*self.WINDOW, "--min-mem-gib", "1", burst=3, window=1200,
                                          mem_kib=20 * 1024 ** 2)
        self.assertEqual(code, client.PASS, out)
        self.assertTrue(receipt["certified"])

    def test_successful_memory_samples_outside_the_concurrent_requests_are_not_coverage(self):
        phase = cv.phase

        def no_memory_during_burst(specs, budget, draft, concurrent):
            with patch.object(cv, "read_meminfo", return_value=None) if concurrent else nullcontext():
                return phase(specs, budget, draft, concurrent)

        with patch.object(cv, "phase", no_memory_during_burst):
            code, out, doc = self.receipt(*self.WINDOW, "--parity", "--min-mem-gib", "1",
                                          burst=3, window=1200, mem_kib=2 << 20)
        self.assertEqual((code, doc["verdict"], doc["certified"]), (client.UNCHECKED, "UNCHECKED", False), out)
        self.assertGreater(doc["min_memory_samples"], 0)
        self.assertEqual(doc["phases"]["concurrent"]["peak_active"], 3)
        self.assertEqual(doc["phases"]["concurrent"]["memory_samples"], 0)
        self.assertIn("MemAvailable", out)

    def test_the_memory_floor_is_compared_in_kib_before_rounding(self):
        """MemAvailable is read in KiB and compared in KiB. One KiB under the floor FAILS although the headline,
        rounded to hundredths of a GiB, is exactly the floor; the floor itself, and one KiB above it, pass."""
        gib = 1024 ** 2                                      # KiB in a GiB
        meminfo = lambda kib: (f"MemTotal:       200000000 kB\nMemFree:   50000000 kB\n"
                               f"MemAvailable:   {kib} kB\nBuffers:            0 kB\n")
        for kib, verdict in ((40 * gib - 1, client.FAIL), (40 * gib, client.PASS), (40 * gib + 1, client.PASS)):
            with self.subTest(kib=kib - 40 * gib), patch.object(cv, "read_meminfo", return_value=kib, create=True):
                code, out, receipt = self.receipt(*self.WINDOW, "--min-mem-gib", "40", burst=3, window=1200)
            self.assertEqual(code, verdict, out)
            self.assertEqual(receipt["verdict"], "FAIL" if verdict == client.FAIL else "PASS")
            self.assertEqual((receipt["min_memory_gib"], receipt["min_memory_floor_gib"]), (40.0, 40.0))
            self.assertEqual(receipt["min_memory_kib"], kib)   # the reading compared, unrounded
            self.assertEqual("below --min-mem-gib" in out, verdict == client.FAIL, out)
        for text, kib in ((meminfo(40 * gib - 1), 40 * gib - 1), ("MemAvailable:  123 kB\n", 123),
                          ("MemFree:  1 kB\n", None), ("MemAvailable:  many kB\n", None), ("", None)):
            with self.subTest(meminfo=text), patch("builtins.open", mock_open(read_data=text)):
                self.assertEqual(cv.read_meminfo(), kib)

    def test_the_memory_floor_must_be_a_finite_positive_number(self):
        for floor in ("nan", "inf", "-inf", "0", "-1"):
            with self.subTest(floor=floor), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                self.run_tool(*self.FIXTURE, f"--min-mem-gib={floor}", burst=2)
            self.assertEqual(stopped.exception.code, 2)      # a usage error: nothing was sent, no receipt written

    def test_certification_needs_zero_cache_funding_and_an_explicit_zero_reused_on_every_reply(self):
        """A full-window capacity run claims the work was done cold. A server that funded a prompt cache FAILS, and
        so does a reply that reused prompt tokens; a server that will not say, or a reply with no cached count,
        leaves it UNCHECKED. None of them is a PASS, and the verdict is decided after the evidence is."""
        run = (*self.WINDOW, "--min-mem-gib", "1")
        memory = {"mem_kib": 20 * 1024 ** 2}                 # 20 GiB available: never the reason a case decides
        cases = ((dict(budget_bytes=8 << 30), client.FAIL, "funded a prompt cache"),
                 (dict(budget_bytes=None), client.UNCHECKED, "prompt-cache"),
                 (dict(memory={"prompt_cache_plan": {}}), client.UNCHECKED, "prompt-cache"),
                 (dict(memory={"prompt_cache_plan": {"budget_bytes": True}}), client.UNCHECKED, "prompt-cache"),
                 (dict(memory=[]), client.UNCHECKED, "prompt-cache"),
                 (dict(cached=12), client.FAIL, "came from the prompt cache"),
                 (dict(cached=False), client.UNCHECKED, "no cached-token count"),
                 (dict(cached=None), client.UNCHECKED, "no cached-token count"))
        for fake, code, message in cases:
            with self.subTest(fake=fake):
                got, out, receipt = self.receipt(*run, burst=3, window=1200, **fake, **memory)
                self.assertEqual(got, code, out)
                self.assertEqual(receipt["verdict"], {client.FAIL: "FAIL", client.UNCHECKED: "UNCHECKED"}[code])
                self.assertFalse(receipt["certified"])
                self.assertIs(receipt["cold_cache"], False if code == client.FAIL else None)
                listed = receipt["failures"] if code == client.FAIL else receipt["unchecked"]
                self.assertTrue(any(message in line for line in listed), listed)
        # a funded cache and reused tokens together: both are failures, and a contradiction outranks any gap
        got, out, receipt = self.receipt(*run, burst=3, window=1200, budget_bytes=8 << 30, cached=12, **memory)
        self.assertEqual(got, client.FAIL, out)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertIs(receipt["cold_cache"], False)
        code, out, receipt = self.receipt(*run, burst=3, window=1200, **memory)
        self.assertEqual(code, client.PASS, out)
        self.assertTrue(receipt["certified"])
        self.assertIs(receipt["cold_cache"], True)
        self.assertEqual(receipt["cache_budget_bytes"], 0)
        self.assertEqual([r["cached_tokens"] for r in receipt["phases"]["concurrent"]["requests"]], [0, 0, 0])
        # the claim names what it rests on: the floor, the reading, how many memory and load samples, the peak
        concurrent = receipt["phases"]["concurrent"]
        self.assertEqual((receipt["min_memory_floor_gib"], receipt["min_memory_floor_gib"] <= receipt["min_memory_gib"]),
                         (1.0, True))
        self.assertGreater(receipt["min_memory_samples"], 0)
        self.assertEqual(concurrent["peak_active"], 3)
        self.assertGreater(concurrent["load_samples"], 0)
        self.assertGreater(concurrent["memory_samples"], 0)
        self.assertEqual(receipt["failures"], [])
        self.assertEqual(receipt["unchecked"], [])

    def test_a_fixture_is_a_diagnostic_run_and_never_a_window_or_capacity_claim(self):
        """--fixture asks for short prompts to debug with. Its receipt says so, claims no window fill and no
        capacity, and needs no floor; a server that does not say what it funded does not hold it up. It still
        FAILS on what it did measure, and is never certified."""
        code, out, receipt = self.receipt(*self.FIXTURE, burst=2, budget_bytes=None)
        self.assertEqual(code, client.PASS, out)
        self.assertEqual((receipt["fixture"], receipt["certified"]), (True, False))
        self.assertNotIn("min_memory_floor_gib", receipt)
        self.assertIn("FIXTURE (not a window run)", out)
        code, out, receipt = self.receipt("--fixture", "--fixture-tokens", "400", "--streams", "8", burst=8, swap=True)
        self.assertEqual(code, client.FAIL, out)
        self.assertEqual(receipt["verdict"], "FAIL")
        self.assertFalse(receipt["certified"])

    def test_counts_that_are_not_whole_numbers_are_never_idle_and_never_a_concurrency_claim(self):
        """A ledger whose counts are booleans is not a ledger of whole numbers: false is not zero running. The run
        may proceed as a diagnostic, but nothing is certified from it and the reason names what was wrong."""
        code, out, receipt = self.receipt(*self.FIXTURE, counts="bool", burst=2)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertIsNone(receipt["phases"]["concurrent"]["peak_active"])
        self.assertTrue(any("not non-negative whole numbers (running is bool" in u for u in receipt["unchecked"]),
                        receipt["unchecked"])
        with patch.object(cv, "read_meminfo", return_value=64 * 1024 ** 2, create=True):
            code, out, receipt = self.receipt(*self.WINDOW, "--min-mem-gib", "12", counts="bool", window=1200, burst=3)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertFalse(receipt["certified"])
        self.assertIsNone(receipt["phases"]["concurrent"]["peak_active"])

    def test_durations_offsets_and_sample_windows_use_the_monotonic_clock(self):
        # Changing wall-clock time must not affect client durations or overlap windows.
        with patch.object(time, "time", return_value=1_700_000_000):
            code, out, receipt = self.receipt(*self.FIXTURE, "--streams", "3", burst=3)
        self.assertEqual(code, client.PASS, out)
        concurrent = receipt["phases"]["concurrent"]
        self.assertEqual(concurrent["peak_active"], 3, "the samples that prove concurrency were lost")
        self.assertGreaterEqual(concurrent["wall_s"], 0)
        self.assertTrue(receipt["output_overlap"]["all"], receipt["output_overlap"])
        self.assertGreaterEqual(receipt["output_overlap"]["gap_s"], 0)
        for row in concurrent["requests"]:
            self.assertGreaterEqual(row["start_s"], 0)
            self.assertGreaterEqual(row["elapsed_s"], 0)
            self.assertGreater(row["start_s"] + row["elapsed_s"], 0)


if __name__ == "__main__":
    unittest.main()
