"""bench_eight against an in-process fake server: eight really running, the two sampling modes, the rates it reports,
draft counts by position, a draft-disabled baseline, and what is missing evidence rather than a pass."""
import base64
import contextlib
import functools
import hashlib
import io
import json
import os
import re
import stat
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import bench_eight as be
import client

COLOURS = {rgb: name for name, rgb in be.PALETTE}
KEY = "eight-test-key-7f3a"        # a wrong bearer is refused, and the right one never reaches stdout or the receipt
REPLY = "MODEL-OUTPUT-SENTINEL-9d1c"
CLOCK = 2100                       # MHz: one reading on every query, so the minimum equals the maximum
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
BURSTS = (("warmup", 1), ("measured", 1), ("measured", 2))     # the default warmup and two measured bursts
MISSING = object()                  # a fake reply leaves this speculative member out
DEPTH = [([2, 3], [2, 1]), ([4, 4, 2], [3, 2, 0]), ([1], [0]), ([5], [5]), ([3, 3, 3], [1, 1, 1]),
         ([2], [2]), ([6, 1], [4, 0]), ([1, 1], [1, 1])]       # story -> (offered, accepted) by position


def pixel(png: bytes, x: int, y: int) -> tuple:
    """The RGB of one pixel of the fixture's PNG: its own colour pair, read back from what the request carried."""
    pos, idat = 8, b""
    while pos < len(png):
        n, kind = struct.unpack(">I4s", png[pos:pos + 8])
        if kind == b"IDAT":
            idat += png[pos + 8:pos + 8 + n]
        pos += 12 + n
    width = struct.unpack(">I", png[16:20])[0]
    i = y * (1 + 3 * width) + 1 + 3 * x
    return tuple(zlib.decompress(idat)[i:i + 3])


def fake_nvidia_smi(args, **_):
    """nvidia-smi's read-only clock query as the tool sends it: one MHz row a GPU. Any other invocation, above all
    one that would set a clock or a power limit, is refused: the tool may only ask."""
    if args[1:] == ["--query-gpu=clocks.current.graphics", "--format=csv,noheader,nounits"]:
        return subprocess.CompletedProcess(args, 0, f"{CLOCK}\n", "")
    return subprocess.CompletedProcess(args, 6, "", "a query that reads the current clock is the only one allowed\n")


class Fake(ThreadingHTTPServer):
    """The keyed 1.4.2 routes and nothing else: /health names nothing, /v1/load counts the requests running and
    waiting, /api/version names the release. There is no dashboard, so /stats does not exist.

    `lanes` is what /v1/load reports and `serve` is how many requests decode at once, so either below 8 is a server
    whose eighth request queues. A burst (`burst`) holds its lanes until /v1/load has once been read with all of
    them busy, so a sampler that only looks while requests run sees the full count, whatever its polling order.
    """

    daemon_threads = True
    request_queue_size = 64

    def __init__(self, *, lanes=8, serve=8, keys=(), burst=True, busy=0, sampling="exact", cached=0, cache_ledger=0,
                 telemetry=True, short=(), broken=(), idle_counts=None, stream_s=None, drafts=True, depth=None, spec=None,
                 vary=None):
        super().__init__(("127.0.0.1", 0), Handler)
        self.lanes, self.serve, self.keys, self.burst = lanes, serve, set(keys), burst
        self.sampling, self.cached, self.cache_ledger, self.telemetry = sampling, cached, cache_ledger, telemetry
        self.short, self.broken, self.idle_counts = set(short), set(broken), idle_counts
        # `drafts` is the drafts flag of a reply (None: the server does not say). `depth` is the pair of per-position
        # arrays a story's reply carries (None: the engine sends none); its sums are the drafted and accepted counts.
        # `spec`, a dict or story number -> dict, replaces speculative members last, so a reply can contradict itself.
        self.drafts, self.depth, self.spec = drafts, depth, spec
        # `vary`, (burst number, story index) -> dict or None, overrides a reply's content or token_sha (MISSING: none),
        # or makes that one reply short ({"short": True}: one token under its budget, finish stop). Bursts are numbered
        # 0, 1, 2 (text: warmup, measured, measured) then 3, 4, 5 (image).
        self.vary = vary
        self.stream_s = stream_s                     # seconds a request streams, by story number (None: a fixed 0.04)
        self.gate = threading.Semaphore(serve)
        self.lock = threading.Lock()
        self.full = threading.Condition(self.lock)   # waited on and notified under the server's own lock
        # A burst is a rendezvous of the next eight requests to arrive. Its members wait until all eight are present
        # and /v1/load has been read with every lane busy, and are then released together; so a sampler that looks
        # only while requests run sees the full count whatever its polling order, and never a straddling burst.
        self.running, self.waiting, self.cache_tokens, self.bearers, self.sent = busy, 0, 0, [], []
        self.bursts = {}            # burst number -> {"present": admitted and not finished, "read": a full ledger read}
        self.full_reads = 0         # ledger reads that found a whole burst present with every lane busy

    def authorized(self, handler):
        return not self.keys or handler.headers.get("Authorization") in {"Bearer " + k for k in self.keys}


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
        s.bearers.append(self.headers.get("Authorization"))
        if self.path == "/health":
            return self.send({"status": "ok"})
        if not s.authorized(self):
            # An error page can repeat the headers of the request it refuses; the tool must not repeat that.
            return self.send({"error": {"message": f"denied {self.headers.get('Authorization')}"}}, 401)
        if self.path == "/v1/load":
            counts = (s.idle_counts if s.idle_counts is not None and s.running == 0
                      else {"running": s.running, "waiting": s.waiting})
            with s.lock:
                live = [b for b in s.bursts.values() if b["present"]]
                if s.running == s.serve and any(b["present"] == 8 for b in live):
                    for b in live:
                        if b["present"] == 8 and not b["read"]:
                            b["read"], s.full_reads = True, s.full_reads + 1
                    s.full.notify_all()
                return self.send({"model": "m", "parked": False, "lanes": s.lanes, **counts,
                                  "tokens": {"prefill_cache": s.cache_tokens, "decode": 1}})
        routes = {"/api/version": {"version": "1.4.2"},
                  "/v1/models": {"data": [{"id": "m", "input_types": ["text", "image"]}]}}
        if self.path in routes:
            self.send(routes[self.path])
        else:
            self.send({"error": {"message": f"unknown path {self.path}"}}, 404)

    def do_POST(self):
        s = self.server
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s.bearers.append(self.headers.get("Authorization"))
        if not s.authorized(self):
            return self.send({"error": {"message": "denied"}}, 401)
        if self.path != "/v1/chat/completions":
            return self.send({"error": {"message": f"unknown path {self.path}"}}, 404)
        content = body["messages"][0]["content"]
        # The tool's fixtures open with "Story N." for N = 1..8: the request's own number, whatever order it arrives in.
        story = re.match(r"Story (\d+)\.", content if isinstance(content, str) else content[-1]["text"])
        index = int(story[1]) - 1 if story else len(s.sent)
        if isinstance(content, str):
            kind, colours, size = "text", "", len(content.split())
        else:
            url = next(p["image_url"]["url"] for p in content if p["type"] == "image_url")
            png = base64.b64decode(url.split(",", 1)[1])
            kind = "image"
            colours = "-" + "-".join(COLOURS[pixel(png, x, y)] for x, y in ((100, 100), (345, 120)))
            size = len(next(p["text"] for p in content if p["type"] == "text").split())
        with s.lock:
            s.sent.append(body)
            number = (len(s.sent) - 1) // 8                  # the eighth request to arrive completes a burst
            mine = s.bursts.setdefault(number, {"present": 0, "read": False})
            mine["present"], s.waiting = mine["present"] + 1, s.waiting + 1
        with s.gate:                                   # a lane; a request without one counts as waiting
            with s.lock:
                s.waiting, s.running = s.waiting - 1, s.running + 1
            try:
                if s.burst:
                    with s.lock:
                        # all eight present, every lane busy, and the ledger read that way once before any answers
                        s.full.wait_for(lambda: mine["read"], timeout=15)
                if index in s.broken:
                    self.close_connection = True
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"cut')
                    self.wfile.flush()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                budget = body["max_tokens"]
                change = s.vary(number, index) or {} if s.vary else {}
                short = index in s.short or change.get("short") is True
                done, finish = (max(1, budget - 1), "stop") if short else (budget, "length")
                spec = {"drafted": 60, "accepted": 30, "rounds": 20}       # a drafted reply: three tokens a round
                if s.depth is not None:
                    spec |= dict(zip(("offered_by_depth", "accepted_by_depth"), s.depth[index]))
                    spec |= {"drafted": sum(s.depth[index][0]), "accepted": sum(s.depth[index][1])}
                if s.drafts is False:                   # a draft-disabled server: one round a token, nothing drafted
                    spec |= {"drafted": 0, "accepted": 0, "rounds": done}
                if s.spec is not None:                 # MISSING removes a member: a reply that leaves it out
                    for k, v in (s.spec if isinstance(s.spec, dict) else s.spec(index)).items():
                        spec.pop(k, None) if v is MISSING else spec.update({k: v})
                content, token_sha = f"{kind}{colours} {REPLY}", hashlib.sha256(f"{kind}{index}".encode()).hexdigest()[:12]
                ending = " end"                                   # the closing delta, after any change to the reply
                silent = change.get("content") == ""
                if silent:  # a reply with no text: one empty delta carries the finish, so there is nothing to hash
                    content, ending = "", ""
                tensorfold = {"token_sha": change.get("token_sha", token_sha),
                              **({"drafts": s.drafts} if s.drafts is not None else {}),
                              "sampling": s.sampling, "prefill_seconds": 0.05, "seconds": 0.1,
                              "tokens_per_second": done / 0.1}
                if tensorfold["token_sha"] is MISSING:
                    del tensorfold["token_sha"]
                rows = [({"choices": [{"delta": {"content": change.get("content", content)}}]} if not silent else {}),
                        {"choices": [{"delta": {"content": ending}, "finish_reason": finish}],
                         "usage": {"prompt_tokens": size + 5, "completion_tokens": done,
                                   "prompt_tokens_details": {"cached_tokens": s.cached}},
                         "tensorfold": tensorfold, "speculative": spec}]
                if not s.telemetry:                  # usage and counts arrive, the timing and sampling block never does
                    rows[-1]["tensorfold"], rows[-1]["speculative"] = {}, {}
                seconds = s.stream_s[index] if s.stream_s else 0.04
                for n, row in enumerate(rows):           # first event at once, the last `seconds` later
                    self.wfile.write(b"data: " + json.dumps(row).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(seconds / (len(rows) - 1) if n + 1 < len(rows) else 0)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            finally:
                with s.lock:
                    s.running -= 1
                    s.cache_tokens += s.cache_ledger
                    mine["present"] -= 1
                    if mine["present"] == 0:              # the burst is over: the next one starts clean
                        del s.bursts[number]


class BenchEightTest(unittest.TestCase):
    """Runs the tool's main() against one fake server on a loopback port, with the client pointed at it."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.receipt = Path(self.dir.name, "receipt.json")
        self.server = None
        # Building the eight pictures pixel by pixel is the slowest thing here: cache them for this test only, and
        # put the tool's module back as it was, so another suite that imports bench_eight sees no change at all.
        cache = patch.object(be, "shapes_png", functools.cache(be.shapes_png))
        cache.start()
        self.addCleanup(cache.stop)

    def tearDown(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        self.dir.cleanup()

    def run_tool(self, *args, clock=True, api_key=KEY, **fake):
        """(exit code, stdout, receipt dict or None, fake server). clock False: there is no nvidia-smi to run."""
        self.server = server = Fake(**fake)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        out = io.StringIO()
        port = server.server_address[1]
        settings = {"API_URL": f"http://127.0.0.1:{port}", "API_KEY": api_key}
        smi = fake_nvidia_smi if clock else FileNotFoundError(2, "No such file or directory: 'nvidia-smi'")
        with (patch.dict(os.environ, settings), patch.object(client, "API_URL", settings["API_URL"]),
              patch.object(client, "_MODEL", "m"), patch("shutil.which", return_value="/usr/bin/nvidia-smi" if clock else None),
              patch("subprocess.run", side_effect=smi), contextlib.redirect_stdout(out),
              contextlib.redirect_stderr(out)):
            try:
                code = be.main(["--receipt", str(self.receipt), *args])
            except client.ApiError as exc:
                out.write(f"ApiError: {exc}\n")
                code = client.CANNOT_RUN
        return code, out.getvalue(), self.read_receipt(), server

    def read_receipt(self):
        if not self.receipt.exists():
            return None
        self.assertEqual(stat.S_IMODE(self.receipt.stat().st_mode), 0o600, "the receipt is not mode 0600")
        text = self.receipt.read_text()
        self.assertNotIn(KEY, text)                     # the key is the caller's and never evidence
        self.assertNotIn(str(self.receipt.parent), text)
        return json.loads(text)

    @staticmethod
    def rounds(receipt, workload="text", kind="measured"):
        return [r for r in receipt["rounds"] if r["workload"] == workload and r["kind"] == kind]

    def test_sampled_run_reports_the_rate_it_measured_and_never_the_key(self):
        code, out, receipt, server = self.run_tool("--reps", "3", "--tokens", "16", keys=(KEY,))
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(receipt["verdict"], "PASS")
        self.assertEqual((receipt["mode"], receipt["sampling"]), ("sampled", SAMPLING))
        self.assertEqual((receipt["lanes"], receipt["engine_version"], receipt["model"]), (8, "1.4.2", "m"))
        self.assertEqual([len(self.rounds(receipt, w, "warmup")) for w in ("text", "image")], [1, 1],
                         "one warmup burst a workload precedes the measured ones")
        for workload in ("text", "image"):
            rounds = self.rounds(receipt, workload)
            self.assertEqual(len(rounds), 3)
            for r in rounds:
                self.assertEqual((r["peak_running"], r["peak_waiting"]), (8, 0))
                self.assertEqual([q["index"] for q in r["requests"]], list(range(8)))
                for q in r["requests"]:
                    self.assertEqual((q["completion_tokens"], q["finish_reason"], q["cached_tokens"]), (16, "length", 0))
                    self.assertEqual(q["sampling"], "exact")
                self.assertEqual(r["output_tokens"], 8 * 16)
                self.assertAlmostEqual(r["aggregate_tps"], r["output_tokens"] / r["wall_s"], places=3)
                self.assertGreater(r["wall_s"], 0)
                self.assertLessEqual(r["wall_s"], max(q["e2e_s"] for q in r["requests"]) + 0.5)
                self.assertAlmostEqual(r["tokens_per_round"], 16 / 20)
                self.assertGreater(r["clock"]["samples"], 0)
                self.assertEqual((r["clock"]["min_mhz"], r["clock"]["max_mhz"]), (CLOCK, CLOCK))
                self.assertEqual(r["ttft_s"]["max"], max(q["ttft_s"] for q in r["requests"]))
                ordered = sorted(q["ttft_s"] for q in r["requests"])
                self.assertEqual(r["ttft_s"]["p50"], (ordered[3] + ordered[4]) / 2)   # the median of eight
                self.assertEqual(r["ttft_s"]["p95"], ordered[7])
            self.assertAlmostEqual(receipt["summary"][workload]["aggregate_tps"],
                                   sorted(r["aggregate_tps"] for r in rounds)[1], places=3)
        self.assertNotIn(KEY, out)
        self.assertNotIn(REPLY, out)
        self.assertRegex(out, r"(?m)^bench_eight: PASS$")
        self.assertEqual(set(server.bearers), {"Bearer " + KEY}, "every request carried the key, and only the key")
        sent = [b for b in server.sent if b["max_tokens"] == 16]
        self.assertEqual(len(sent), 2 * 4 * 8)
        for body in sent:
            self.assertEqual({k: body[k] for k in SAMPLING} | {"seed": body["seed"]}, SAMPLING | {"seed": 4321})
            self.assertTrue(body["stream"] and body["ignore_eos"])
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])

    def test_aggregate_rate_divides_by_the_burst_wall_time_not_by_one_requests_time(self):
        """Request i streams for 0.06 + 0.05 i seconds. The eight start at one barrier, so the burst's wall time is
        from that start to the slowest request's end: about 0.41 s, not the mean request (0.235 s), the fastest
        (0.06 s) or the eight durations summed (1.88 s). The rate is what eight lanes delivered together.
        Every request's own clock starts at that same barrier, so its wall time equals the longest request's own
        duration by construction: this tells those apart from the other three, not from each other."""
        stream = [0.06 + 0.05 * i for i in range(8)]
        code, out, receipt, _ = self.run_tool("--reps", "3", "--tokens", "8", stream_s=stream)
        self.assertEqual(code, client.PASS, out)
        for r in self.rounds(receipt):
            slowest = max(q["e2e_s"] for q in r["requests"])
            self.assertAlmostEqual(r["output_tokens"] / r["aggregate_tps"], r["wall_s"], places=4)
            # every request began within the burst and the last one to end closed it: the wall time is at least that
            # request's own duration and only a little more, never the mean (0.235 s) or the fastest (0.06 s)
            self.assertGreaterEqual(r["wall_s"], slowest * 0.98, "the burst ended before its slowest request")
            self.assertLess(r["wall_s"], slowest * 1.35, "the wall time is not the burst's own duration")
            self.assertGreaterEqual(slowest, stream[-1] * 0.9, "the slowest fixture request did not stream as designed")
            # eight lanes together delivered about eight times what the slowest lane alone would have
            lanes = r["output_tokens"] / r["wall_s"]
            self.assertGreater(lanes, 8 * (8 / stream[-1]) * 0.7, "the rate is not eight lanes' aggregate")
            self.assertLess(lanes, 8 * (8 / stream[0]) * 0.85, "the rate is above eight of the fastest lane")

    def test_a_failed_request_leaves_no_rate_for_its_burst(self):
        """Request 7 streams longest and its stream breaks at the end, after the other seven answered. The burst is a
        FAIL, its rate is absent rather than a number over seven eighths of the work, and the failed row carries its
        index and the error's kind: no partial count, no reply text, nothing the server said."""
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", broken=(7,), stream_s=[0.06 + 0.05 * i for i in range(8)])
        self.assertEqual(code, client.FAIL, out)
        self.assertEqual(receipt["verdict"], "FAIL")
        for r in receipt["rounds"]:
            failed = [q for q in r["requests"] if "error" in q]
            self.assertEqual([(q["index"], sorted(q), q["error"]) for q in failed],
                             [(7, ["error", "index", "request_sha256"], "unusable chat stream")])
            self.assertIsNone(r["output_tokens"], "a burst with a failed request reports no token total")
            self.assertIsNone(r["aggregate_tps"])
            self.assertIsNone(r["tokens_per_round"])
            self.assertGreater(r["wall_s"], max(q["e2e_s"] for q in r["requests"] if "e2e_s" in q),
                               "the burst's wall time stops before the request that failed last")
        self.assertEqual(receipt["summary"]["text"]["aggregate_tps"], None)
        self.assertNotIn(REPLY, out)

    def test_a_short_reply_is_a_whole_number_that_is_not_the_fixed_work_and_leaves_no_rate(self):
        """A server that stops one reply at 7 of its 8 tokens reports a well-formed integer count. It is not the
        fixed work: the burst FAILS on it, and neither that burst nor its workload reports a rate over the part of
        the work that was done, which would read as a comparable number beside full bursts. What was genuinely
        measured is kept: the short count and finish on the row, the wall time, the lane count, the first tokens."""
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", short=(5,))
        self.assertEqual(code, client.FAIL, out)
        self.assertEqual(receipt["verdict"], "FAIL")
        for r in receipt["rounds"]:
            short = r["requests"][5]
            self.assertEqual((short["completion_tokens"], short["finish_reason"]), (7, "stop"))
            self.assertTrue(all(q["completion_tokens"] == 8 for i, q in enumerate(r["requests"]) if i != 5))
            # the burst is not eight replies of eight tokens, so it has no token total and no rate to compare
            self.assertIsNone(r["output_tokens"])
            self.assertIsNone(r["aggregate_tps"])
            self.assertIsNone(r["tokens_per_round"])
            # its own diagnostics are real measurements and stay
            self.assertGreater(r["wall_s"], 0)
            self.assertEqual(r["peak_running"], 8)
            self.assertIsNotNone(r["ttft_s"])
            self.assertEqual(len(r["requests"]), 8)
        for workload in ("text", "image"):
            summary = receipt["summary"][workload]
            self.assertIsNone(summary["aggregate_tps"])
            self.assertIsNone(summary["tokens_per_round"])
            self.assertIsNotNone(summary["ttft_s"])
        self.assertTrue(all(f.endswith("did not finish the fixed token budget") for f in receipt["failures"]),
                        receipt["failures"])
        self.assertRegex(out, r"(?m)^\w+ (text|image) (warmup|measured) \d: unknown aggregate output tok/s;")
        self.assertNotRegex(out, r"\d+\.\d\d aggregate output tok/s", "a rate was printed for incomplete work")

    def test_one_short_measured_burst_suppresses_the_workload_median(self):
        """Only the second measured burst of each workload is short. The first is full work, but the workload's
        median is taken over its measured bursts, and one of them is not a rate: the median is absent rather than
        the full burst's own rate standing in for two."""
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8",
                                              vary=lambda b, i: {"short": True} if b in (2, 5) and i == 0 else None)
        self.assertEqual(code, client.FAIL, out)
        for workload, rounds in (("text", self.rounds(receipt, "text")), ("image", self.rounds(receipt, "image"))):
            full, short = rounds[0], rounds[1]
            self.assertEqual((full["output_tokens"], full["tokens_per_round"]), (64, 8 / 20))
            self.assertIsNotNone(full["aggregate_tps"])
            self.assertIsNone(short["output_tokens"])
            self.assertIsNone(receipt["summary"][workload]["aggregate_tps"])
            self.assertIsNone(receipt["summary"][workload]["tokens_per_round"])

    def test_greedy_mode_sends_no_sampling_settings_and_is_labelled_greedy(self):
        code, out, receipt, server = self.run_tool("--mode", "greedy", "--reps", "2", "--tokens", "8", sampling="greedy")
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(receipt["mode"], "greedy")
        self.assertEqual(receipt["sampling"], {"temperature": 0.0})
        sent = [b for b in server.sent if b["max_tokens"] == 8]
        self.assertEqual(len(sent), 2 * 3 * 8)
        for body in sent:
            self.assertEqual(body["temperature"], 0.0)
            self.assertNotIn("top_p", body)
            self.assertNotIn("top_k", body)
        self.assertTrue(all(q["sampling"] == "greedy" for r in receipt["rounds"] for q in r["requests"]))

    def test_a_sampled_request_the_server_decoded_greedily_is_not_a_pass(self):
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", sampling="greedy")
        self.assertEqual(code, client.FAIL, out)
        self.assertEqual(len(receipt["rounds"]), 6, "every burst of both workloads was sent and every request is named")
        self.assertEqual(receipt["failures"], [f"{w} {k} {n} request {i}: server did not confirm exact decoding"
                                               for w in ("text", "image") for k, n in (("warmup", 1), ("measured", 1), ("measured", 2))
                                               for i in range(8)])

    def test_the_eight_prompts_are_distinct_and_each_reply_belongs_to_its_own_request(self):
        code, out, receipt, server = self.run_tool("--reps", "2", "--tokens", "8")
        self.assertEqual(code, client.PASS, out)
        for workload in ("text", "image"):
            self.assertEqual(len(set(receipt["fixtures"][workload])), 8, f"{workload}: the request bodies are not distinct")
        self.assertTrue(set(receipt["fixtures"]["text"]).isdisjoint(receipt["fixtures"]["image"]))
        sent = [b for b in server.sent if b["max_tokens"] == 8]
        texts = [b["messages"][0]["content"] for b in sent if isinstance(b["messages"][0]["content"], str)]
        images = [b["messages"][0]["content"][0] for b in sent if not isinstance(b["messages"][0]["content"], str)]
        self.assertEqual((len(set(texts)), len(set(json.dumps(i) for i in images))), (8, 8))
        shas = {q["token_sha"] for r in receipt["rounds"] for q in r["requests"]}
        self.assertEqual(shas, {hashlib.sha256(f"{kind}{i}".encode()).hexdigest()[:12] for kind in ("text", "image")
                                for i in range(8)}, "each of the 16 fixtures was answered by its own reply, every round")
        for r in receipt["rounds"]:                  # the reply recorded under index i is fixture i's, in every round
            self.assertEqual([q["token_sha"] for q in r["requests"]],
                             [hashlib.sha256(f"{r['workload']}{i}".encode()).hexdigest()[:12] for i in range(8)])
        # the same fixed seed and the same request give the same reply in every measured round: 8 of 8 a workload
        self.assertEqual([receipt["summary"][w]["stable_fixtures"] for w in ("text", "image")], [8, 8])
        dumped = json.dumps(receipt)
        for private in (REPLY, "Story 1", "image/png;base64"):
            self.assertNotIn(private, dumped, "the receipt holds a prompt or a model reply")

    def test_a_fixture_whose_measured_replies_disagree_fails(self):
        """The same request must draw the same reply in every measured burst. One that changes its tokens, keeps its
        tokens and changes its text, or does both, is a FAIL naming the fixture and the hash that moved; the workload
        reports it as unstable instead of only a smaller stable count."""
        measured = (1, 2, 4, 5)
        drift = hashlib.sha256(b"drift").hexdigest()[:12]          # another well-formed server hash, the same hex width
        cases = ((lambda b, i: {"token_sha": drift} if i == 3 and b in (1, 4) else None, "token"),
                 (lambda b, i: {"content": "other text"} if i == 3 and b in (1, 4) else None, "content"),
                 (lambda b, i: {"token_sha": drift, "content": "other text"} if i == 3 and b in (1, 4) else None,
                  "token and content"))
        for vary, kind in cases:
            with self.subTest(kind=kind):
                code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", vary=vary)
                self.assertEqual(code, client.FAIL, out)
                self.assertEqual(receipt["verdict"], "FAIL")
                self.assertEqual(receipt["failures"], [f"{w} request 3: repeated measured replies disagree in their {kind} hash"
                                                       for w in ("text", "image")])
                self.assertEqual([receipt["summary"][w]["unstable_fixtures"] for w in ("text", "image")], [[3], [3]])
                self.assertEqual([receipt["summary"][w]["stable_fixtures"] for w in ("text", "image")], [7, 7])
        # only the warmups differ: they are not measured, so nothing is compared and the run still passes
        warm = hashlib.sha256(b"warm").hexdigest()[:12]
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8",
                                              vary=lambda b, i: {"token_sha": warm, "content": "warm"} if b in (0, 3) else None)
        self.assertEqual(code, client.PASS, out)
        self.assertEqual([receipt["summary"][w]["stable_fixtures"] for w in ("text", "image")], [8, 8])
        self.assertEqual(receipt["failures"], [])
        # one measured burst: nothing to compare it with (--reps 1 is still a valid run)
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8",
                                              vary=lambda b, i: {"token_sha": drift} if i == 3 and b in measured else None)
        self.assertEqual(code, client.PASS, out)
        for w in ("text", "image"):
            self.assertEqual((receipt["summary"][w]["stable_fixtures"], receipt["summary"][w]["unstable_fixtures"]), (None, []))

    def test_a_measured_reply_without_a_token_hash_or_text_is_unchecked_never_stable(self):
        # an empty reply also has no first token, so it is named for that as well
        for change, messages in (({"token_sha": MISSING}, ("missing token hash, prompt count or first-token time",)),
                                 ({"content": ""}, ("missing token hash, prompt count or first-token time",
                                                    "no reply text to hash"))):
            with self.subTest(change=change):
                code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8",
                                                      vary=lambda b, i: change if i == 3 and b in (1, 2, 4, 5) else None)
                self.assertEqual(code, client.UNCHECKED, out)
                self.assertEqual(receipt["verdict"], "UNCHECKED")
                self.assertEqual(receipt["unchecked"], [f"{w} measured {n} request 3: {m}"
                                                        for w in ("text", "image") for n in (1, 2) for m in messages])
                # the other seven fixtures are still compared and are stable; the run is not reported as 7 of 8 stable
                self.assertEqual([receipt["summary"][w]["unstable_fixtures"] for w in ("text", "image")], [[], []])
                self.assertEqual([receipt["summary"][w]["stable_fixtures"] for w in ("text", "image")], [None, None])

    def test_a_queued_eighth_request_is_not_counted_as_running(self):
        """Seven lanes: /v1/load says 7 running and 1 waiting, and eight client threads cannot make that 8."""
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", serve=7)
        self.assertEqual(code, client.FAIL, out)
        self.assertEqual(receipt["verdict"], "FAIL")
        measured = [r for r in receipt["rounds"] if r["kind"] == "measured"]
        self.assertEqual([(r["peak_running"], r["peak_waiting"]) for r in measured], [(7, 1), (7, 1)])
        self.assertEqual(receipt["failures"], ["text measured 1: observed peak running 7, not 8",
                                               "image measured 1: observed peak running 7, not 8"])
        self.assertEqual(len(receipt["rounds"]), 4, "all eight replies were still accounted")

    def test_a_serializing_server_is_reported_by_what_ran_not_by_what_was_sent(self):
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", serve=1)
        self.assertEqual(code, client.FAIL, out)
        measured = [r for r in receipt["rounds"] if r["kind"] == "measured"]
        self.assertEqual([r["peak_running"] for r in measured], [1, 1])
        # only 4 or 5 ledger reads fall inside so short a burst and early requests are done before all eight are
        # admitted, so the queued peak varies 5..7 across runs: the evidence is that seven never ran together
        self.assertTrue(all(5 <= r["peak_waiting"] <= 7 for r in measured), "the other requests waited for the one lane")
        self.assertEqual(receipt["failures"], ["text measured 1: observed peak running 1, not 8",
                                               "image measured 1: observed peak running 1, not 8"])

    def test_cached_tokens_short_replies_and_broken_streams_fail(self):
        cases = (({"cached": 12}, "reused 12 prompt tokens (require cache off)"),
                 ({"short": (3,)}, "did not finish the fixed token budget"),
                 ({"broken": (3,)}, "chat request failed (unusable chat stream)"))
        for fake, message in cases:
            with self.subTest(**fake):
                code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", **fake)
                self.assertEqual(code, client.FAIL, out)
                self.assertEqual(receipt["verdict"], "FAIL")
                self.assertNotIn(REPLY, out)
                self.assertTrue(all(f.endswith(message) for f in receipt["failures"]), receipt["failures"])
                # a server-wide fault names every request of every burst; a request's own fault names only that one
                wanted = range(8) if fake.get("cached") else (3,)
                self.assertEqual(receipt["failures"], [f"{w} {k} {n} request {i}: {message}"
                                                       for w in ("text", "image") for k, n in BURSTS for i in wanted])
                self.assertEqual([q["index"] for r in receipt["rounds"] for q in r["requests"] if "error" in q],
                                 [3] * 6 if fake.get("broken") else [], "a broken stream is recorded against its own request")

    def test_a_missing_clock_or_missing_telemetry_is_unchecked_never_a_pass(self):
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", clock=False)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertEqual(receipt["verdict"], "UNCHECKED")
        self.assertTrue(any("clock" in u for u in receipt["unchecked"]), receipt["unchecked"])
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", telemetry=False)
        self.assertEqual(code, client.FAIL, out)       # no sampling label is a contradiction, not absent evidence
        self.assertIn("server did not confirm exact decoding", receipt["failures"][0])

    def test_a_busy_server_or_one_without_eight_lanes_cannot_be_measured(self):
        code, out, receipt, _ = self.run_tool("--reps", "2", busy=1)
        self.assertEqual((code, receipt), (client.CANNOT_RUN, None))
        self.assertIn("idle", out)
        code, out, receipt, server = self.run_tool("--reps", "2", lanes=4, serve=4)
        self.assertEqual((code, receipt), (client.CANNOT_RUN, None))
        self.assertIn("exactly eight lanes", out)
        self.assertEqual(server.sent, [], "a server without eight lanes is refused before any request is sent")

    def test_a_parked_engine_is_unknown_not_idle(self):
        code, out, receipt, _ = self.run_tool("--reps", "2", idle_counts={})
        self.assertEqual((code, receipt), (client.CANNOT_RUN, None))
        self.assertIn("counts", out)

    def test_a_wrong_key_is_not_retried_and_names_no_server_text(self):
        code, out, receipt, server = self.run_tool("--reps", "2", keys=(KEY,), api_key="wrong-key")
        self.assertEqual((code, receipt), (client.CANNOT_RUN, None))
        self.assertIn("401", out)
        self.assertNotIn(KEY, out)
        self.assertEqual(server.sent, [])

    def test_activity_is_the_ledger_s_count_with_all_eight_running(self):
        code, out, receipt, server = self.run_tool("--reps", "2", "--tokens", "8")
        self.assertEqual(code, client.PASS, out)
        # one warmup and two measured bursts a workload, each read at least once with all eight running
        self.assertGreaterEqual(server.full_reads, 2 * 3, "no /v1/load read saw all eight requests running")
        self.assertEqual([r["load_samples"] > 0 for r in receipt["rounds"]], [True] * 6)

    def test_drafts_off_measures_a_draft_disabled_server_from_what_each_reply_reports(self):
        """The same requests as a drafted run, with no "draft" field: the server is configured, not asked per request.
        A plain reply still counts one round a token, so rounds is 8 here, not 0: what makes it undrafted is drafts
        false with nothing drafted or accepted. The old engine sends no arrays; the new one sends an empty pair, or
        one padded with zeros, which --require-depth needs."""
        empty = {"requests": 16, "offered": [], "accepted": [], "frequency": [], "acceptance": []}
        zeros = {"requests": 16, "offered": [0, 0], "accepted": [0, 0], "frequency": [None, None], "acceptance": [None, None]}
        cases = (((), dict(drafts=False), ("sampled", SAMPLING, "off", False), None),
                 (("--mode", "greedy", "--require-depth"), dict(drafts=False, sampling="greedy", depth=[([], [])] * 8),
                  ("greedy", {"temperature": 0.0}, "off", True), empty),
                 (("--require-depth",), dict(drafts=False, depth=[([0, 0], [0, 0])] * 8), ("sampled", SAMPLING, "off", True), zeros))
        for args, fake, labels, by_depth in cases:
            with self.subTest(args=args, depth=fake.get("depth")):
                code, out, receipt, server = self.run_tool("--drafts", "off", "--reps", "2", "--tokens", "8", *args, **fake)
                self.assertEqual(code, client.PASS, out)
                self.assertEqual((receipt["mode"], receipt["sampling"], receipt["drafts"], receipt["require_depth"]), labels)
                for r in receipt["rounds"]:
                    self.assertAlmostEqual(r["tokens_per_round"], 1.0)
                    for q in r["requests"]:
                        self.assertEqual((q["drafts"], q["drafted"], q["accepted"], q["rounds"]), (False, 0, 0, 8))
                self.assertEqual([receipt["summary"][w]["by_depth"] for w in ("text", "image")], [by_depth, by_depth])
                self.assertTrue(all("draft" not in b for b in server.sent), "a request asked the server not to draft")
                self.assertRegex(out, r"(?m)^sampled drafts-off text \(measured\): |^greedy drafts-off text \(measured\): ")

    def test_drafts_off_refuses_a_server_that_drafts_or_does_not_say(self):
        """A drafting server under --drafts off, one that drafts while it says it does not, one that sends arrays
        with counts it did not draft: each is a FAIL naming every request. A server that does not say, or sends no
        round count or no arrays under --require-depth, is UNCHECKED, never a pass. The default run does not take a
        draft-disabled server as drafted evidence either."""
        cases = (((), dict(drafts=True), client.FAIL, "server drafted this request (require a draft-disabled server)"),
                 ((), dict(drafts=False, spec={"drafted": 60, "accepted": 30}), client.FAIL,
                  "drafted 60 and accepted 30 tokens on a draft-disabled run"),
                 ((), dict(drafts=False, depth=[([2, 3], [2, 1])] * 8), client.FAIL, "offered_by_depth sums to 5, not drafted 0"),
                 ((), dict(drafts=None, spec={"drafted": 0, "accepted": 0}), client.UNCHECKED, "no drafts-off confirmation"),
                 ((), dict(drafts=False, spec={"drafted": MISSING}), client.UNCHECKED, "no draft counts"),
                 ((), dict(drafts=False, spec={"rounds": MISSING}), client.UNCHECKED, "no round count"),
                 ((), dict(drafts=False, spec={"rounds": 0}), client.UNCHECKED, "no round count"),
                 (("--require-depth",), dict(drafts=False), client.UNCHECKED, "no offered_by_depth and accepted_by_depth arrays"))
        for flag, fake, code, message in cases:
            with self.subTest(message=message):
                got, out, receipt, _ = self.run_tool("--drafts", "off", "--reps", "1", "--tokens", "8", *flag, **fake)
                self.assertEqual(got, code, out)
                self.assertEqual(receipt["verdict"], "FAIL" if code == client.FAIL else "UNCHECKED")
                listed = receipt["failures"] if code == client.FAIL else receipt["unchecked"]
                self.assertEqual(listed, [f"{w} {k} 1 request {i}: {message}"
                                          for w in ("text", "image") for k in ("warmup", "measured") for i in range(8)])
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", drafts=False)
        self.assertEqual(code, client.UNCHECKED, out)
        self.assertEqual(receipt["unchecked"], [f"{w} {k} 1 request {i}: no confirmed drafting/round counts"
                                                for w in ("text", "image") for k in ("warmup", "measured") for i in range(8)])

    def test_depth_arrays_are_kept_per_request_and_summed_over_measured_requests_by_workload(self):
        """Offered counts every verified row, so a tree's siblings may lift a later position ([2, 3]); accepted is
        the one kept path and only falls. Each request keeps its own pair. The sums are a workload's 16 measured
        replies (two bursts of eight), not its warmup: 2 x (24, 12, 5) offered and 2 x (18, 5, 1) accepted, the
        short arrays padded with zeros."""
        code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", "--require-depth", depth=DEPTH)
        self.assertEqual(code, client.PASS, out)
        self.assertTrue(receipt["require_depth"])
        for r in receipt["rounds"]:
            for q in r["requests"]:
                self.assertEqual((q["offered_by_depth"], q["accepted_by_depth"]), tuple(DEPTH[q["index"]]))
                self.assertEqual((q["drafted"], q["accepted"]), (sum(DEPTH[q["index"]][0]), sum(DEPTH[q["index"]][1])))
        depth = {"requests": 16, "offered": [48, 24, 10], "accepted": [36, 10, 2],
                 "frequency": [48 / 82, 24 / 82, 10 / 82], "acceptance": [0.75, 10 / 24, 0.2]}
        self.assertEqual([receipt["summary"][w]["by_depth"] for w in ("text", "image")], [depth, depth])
        for w in ("text", "image"):
            self.assertAlmostEqual(receipt["summary"][w]["tokens_per_round"], 8 / 20)   # the server's own rounds
            self.assertEqual(receipt["summary"][w]["stable_fixtures"], 8)

    def test_require_depth_needs_both_arrays_from_every_reply(self):
        """No arrays at all is missing evidence: UNCHECKED, also without --require-depth on an engine that has none.
        Half a pair is a server contradicting itself: FAIL, with or without the flag."""
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", "--require-depth")
        self.assertEqual(code, client.UNCHECKED, out)
        message = "no offered_by_depth and accepted_by_depth arrays"
        self.assertEqual(receipt["unchecked"], [f"{w} {k} 1 request {i}: {message}"
                                                for w in ("text", "image") for k in ("warmup", "measured") for i in range(8)])
        self.assertEqual([receipt["summary"][w]["by_depth"] for w in ("text", "image")], [None, None])
        for flag in ((), ("--require-depth",)):
            for member, message in (("accepted_by_depth", "no accepted_by_depth array"), ("offered_by_depth", "no offered_by_depth array")):
                with self.subTest(flag=flag, message=message):
                    code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", *flag, depth=DEPTH, spec={member: MISSING})
                    self.assertEqual(code, client.FAIL, out)
                    self.assertEqual(receipt["failures"], [f"{w} {k} 1 request {i}: {message}"
                                                           for w in ("text", "image") for k in ("warmup", "measured") for i in range(8)])
                    self.assertEqual([receipt["summary"][w]["by_depth"] for w in ("text", "image")], [None, None],
                                     "a partial pair is summed as if it were the reply's counts")
                    self.assertTrue(all(q["offered_by_depth"] is None and q["accepted_by_depth"] is None
                                        for r in receipt["rounds"] for q in r["requests"]))

    def test_depth_arrays_that_cannot_be_the_engine_s_counts_fail_and_are_not_kept(self):
        """A pair is kept only when it can be what the engine counted: two arrays of at most 64 counts, as long as
        each other, accepted no above offered at a position and never rising, summing to drafted and accepted.
        Anything else fails every request that carried it, and the server's own values, above all a text it may put
        there, reach neither the receipt nor the terminal."""
        sentinel = "DEPTH-SENTINEL-9d1c"
        cases = [({"offered_by_depth": [61], "accepted_by_depth": [30]}, "offered_by_depth sums to 61, not drafted 60"),
                 ({"offered_by_depth": [60], "accepted_by_depth": [31]}, "accepted_by_depth sums to 31, not accepted 30"),
                 ({"offered_by_depth": [10, 50], "accepted_by_depth": [30, 0]}, "accepted_by_depth exceeds offered_by_depth at position 1"),
                 ({"offered_by_depth": [30, 30], "accepted_by_depth": [10, 20]}, "accepted_by_depth rises at position 2"),
                 ({"offered_by_depth": [60], "accepted_by_depth": [20, 10]}, "offered_by_depth and accepted_by_depth differ in length"),
                 ({"offered_by_depth": [59, None], "accepted_by_depth": [0, 30]}, "offered_by_depth is not an array of at most 64 counts"),
                 ({"offered_by_depth": [59, sentinel], "accepted_by_depth": [0, 30]}, "offered_by_depth is not an array of at most 64 counts"),
                 ({"offered_by_depth": [40, 20], "accepted_by_depth": [20, True]}, "accepted_by_depth is not an array of at most 64 counts"),
                 ({"offered_by_depth": [1] * 65, "accepted_by_depth": [0] * 65}, "offered_by_depth is not an array of at most 64 counts")]
        cases += [({"offered_by_depth": v, "accepted_by_depth": [0, 30]}, "offered_by_depth is not an array of at most 64 counts")
                  for v in ([59, 0.5], [59, True], [-1, 61], {0: 60})]
        for spec, message in cases:
            with self.subTest(spec=spec, message=message):
                code, out, receipt, _ = self.run_tool("--reps", "2", "--tokens", "8", spec=spec)
                self.assertEqual(code, client.FAIL, out)
                self.assertEqual(receipt["failures"], [f"{w} {k} {n} request {i}: {message}"
                                                       for w in ("text", "image") for k, n in BURSTS for i in range(8)])
                self.assertTrue(all(q["offered_by_depth"] is None and q["accepted_by_depth"] is None
                                    for r in receipt["rounds"] for q in r["requests"]), "a contradicted pair was kept")
                self.assertEqual([receipt["summary"][w]["by_depth"] for w in ("text", "image")], [None, None])
                self.assertNotIn(sentinel, out + json.dumps(receipt))

    def test_the_folded_last_position_may_rise_and_an_unoffered_position_has_no_acceptance(self):
        """Rows deeper than 64 fold into the last position, so its accepted count may top the one before it. A rise
        anywhere else is not a folded tail. A position nobody offered has no acceptance rather than a number."""
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", "--require-depth",
                                              depth=[([1] * 63 + [7], [1] * 63 + [5])] * 8)
        self.assertEqual(code, client.PASS, out)
        depth = receipt["summary"]["text"]["by_depth"]
        self.assertEqual((depth["requests"], len(depth["offered"]), len(depth["acceptance"])), (8, 64, 64))
        self.assertEqual((depth["offered"][-2:], depth["accepted"][-2:], depth["acceptance"][-2:]), ([8, 56], [8, 40], [1.0, 5 / 7]))
        # position 63 is not the folded bin, so a rise there is a fault even though position 64 may rise (here the
        # offered count rises with it, so the fault is the rise and not an accepted count above the offered one)
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", depth=[([1] * 62 + [3, 7], [1] * 62 + [2, 1])] * 8)
        self.assertEqual(code, client.FAIL, out)
        self.assertTrue(all(f.endswith("accepted_by_depth rises at position 63") for f in receipt["failures"]), receipt["failures"])
        # the exemption belongs to the folded last bin only: a shorter array that rises anywhere is not a folded tail
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", depth=[([30, 30], [10, 20])] * 8)
        self.assertEqual(code, client.FAIL, out)
        self.assertTrue(all(f.endswith("accepted_by_depth rises at position 2") for f in receipt["failures"]), receipt["failures"])
        code, out, receipt, _ = self.run_tool("--reps", "1", "--tokens", "8", depth=[([5, 0, 0], [3, 0, 0])] * 8)
        self.assertEqual(code, client.PASS, out)
        self.assertEqual(receipt["summary"]["image"]["by_depth"],
                         {"requests": 8, "offered": [40, 0, 0], "accepted": [24, 0, 0], "frequency": [1.0, 0.0, 0.0],
                          "acceptance": [0.6, None, None]})


if __name__ == "__main__":
    unittest.main()
