#!/usr/bin/env python3
"""tools/bench.py reads the stats of a 1.0.0 stream (issue #38), against a local fake server.

1.0.0 sends the `tensorfold` stats object in one chunk and `usage` in a later one, with the 1.0.0 field names
(`prefill_seconds`, `tokens_per_second`, `usage.prompt_tokens_details.cached_tokens`). The 0.6.x layout (one chunk,
`prefill_s`, `cached`) must keep working. Also checks that a prompt-cache hit is still caught, and that the 44 tokens of the chat template's opening, which v1.1.4 resumes from for
every prompt, are not taken for one (issue #86): tools/bench_streams.py's prefill pass runs to the end on such a server and divides by the tokens prefilled.
Against a server that requires an API key, both tools send API_KEY as the bearer token, and without it they name API_KEY.

Usage: tools/test_bench_stats.py        (no GPU, no Docker, no model)
"""
import http.server
import json
import os
import subprocess
import sys
import threading
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

LAYOUTS = {
    "Hyperflare": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16,
                                  "prompt_tokens_details": {"cached_tokens": 44}},
         "timings": {"cache_n": 44, "prompt_n": 956, "prompt_ms": 2000.0, "predicted_n": 16,
                     "predicted_ms": 300.0, "predicted_per_second": 50.0}},
    ],
    "1.0.0": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
         "tensorfold": {"prefill_seconds": 2.0, "tokens_per_second": 50.0, "seconds": 0.32, "time_to_first_token": 2.1}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16, "total_tokens": 1016,
                                  "prompt_tokens_details": {"cached_tokens": 0}}},
    ],
    "0.6.x": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
         "tensorfold": {"prefill_s": 2.0, "decode_tps": 50.0, "cached": 0},
         "usage": {"prompt_tokens": 1000, "completion_tokens": 16}},
    ],
    "1.1.4 shared template prefix": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
         "tensorfold": {"prefill_seconds": 2.0, "tokens_per_second": 50.0}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16,
                                  "prompt_tokens_details": {"cached_tokens": 44}}},
    ],
    "1.0.0 cache hit": [
        {"choices": [{"index": 0, "delta": {"content": "hi"}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
         "tensorfold": {"prefill_seconds": 0.1, "tokens_per_second": 50.0}},
        {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 16,
                                  "prompt_tokens_details": {"cached_tokens": 900}}},
    ],
}

# Frames the server really writes besides the plain `data: {json}` ones (server/sse.zig), around a good reply.
KEEPALIVE = b": keepalive\n\n"
TYPED = b'event: message\ndata: {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}\n\n'


def serve(frames, key=None, done=True, models=False, *, flare=None):
    """A fake server writing `frames` as an event stream: `data: {chunk}` + blank line per dict (bytes go as they are,
    for keepalive comments, typed events and cut frames), then `data: [DONE]` unless `done` is False, as a connection
    the server or a proxy cut does; with `key` it answers 401 as the engine does unless that bearer token is sent.
    POST only, as the server is in most of these checks (MODEL then names the model), unless `models`: then it also
    answers GET /v1/models with one id, `discovered-model`, and optional `flare` metadata. Every request is recorded
    as (method, path, bearer, body)."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            server.requests.append(("GET", self.path, self.headers.get("Authorization"), None))
            if key and self.headers.get("Authorization") != "Bearer " + key:  # as for a completion
                return self.reply(401, {"error": {"message": "A valid API key is required", "code": "invalid_api_key"}})
            if models and self.path == "/v1/models":
                card = {"id": "discovered-model"}
                if flare is not None:
                    card["flare"] = flare
                return self.reply(200, {"data": [card]})
            self.reply(404, {"error": {"message": "unknown path " + self.path}})

        def do_POST(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            server.requests.append(("POST", self.path, self.headers.get("Authorization"), body))
            if key and self.headers.get("Authorization") != "Bearer " + key:
                return self.reply(401, {"error": {"message": "A valid API key is required", "code": "invalid_api_key"}})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for frame in frames:
                    self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n" if isinstance(frame, dict) else frame)
                    self.wfile.flush()
                if done:
                    self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                pass                                   # a reader that refused the stream stopped reading: expected
            self.close_connection = True

        def reply(self, code, payload):
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    server.requests = []
    threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
    return server


def main() -> int:
    failures = 0
    for name in ("MODEL", "API_KEY"):  # this shell's settings are not this check's: each case sets what it means
        os.environ.pop(name, None)
    for name, chunks in LAYOUTS.items():
        server = serve(chunks)
        bench, _ = against(f"http://127.0.0.1:{server.server_address[1]}")  # the fixture answers POST only: MODEL names it
        try:
            r = bench.run("hello", 16)
            want = {"prompt_tokens": 1000, "prefill_s": 2.0 if name != "1.0.0 cache hit" else 0.1, "decode_tps": 50.0,
                    "cached": {"1.0.0 cache hit": 900, "1.1.4 shared template prefix": 44, "Hyperflare": 44}.get(name, 0)}
            if name == 'Hyperflare':
                want['decode_s'] = 0.3
            bad = {k: (r.get(k), v) for k, v in want.items() if r.get(k) != v}
            print(("ok  " if not bad else "FAIL") + f" {name}: " + (str(bad) if bad else "stats read"))
            failures += bool(bad)
        finally:
            server.shutdown()
            server.server_close()
    failures += framing()
    failures += broken_streams()
    failures += fresh_counts()
    failures += prefill_pass()
    failures += keyed_server()
    failures += model_discovery()
    failures += single_sampling()
    failures += sampling_summary()
    failures += single_prefill_median()
    failures += native_decode_interval()
    return 1 if failures else 0


def against(url):
    """Name the model explicitly for fixtures that serve only POST."""
    import bench
    import client
    os.environ["MODEL"] = "bench-model"
    client.API_URL = url
    return bench, client


def report(ok, name, detail=""):
    print(("ok  " if ok else "FAIL") + f" {name}" + (f": {detail}" if detail else ""))
    return not ok


def framing():
    """The frames the server writes around a reply (server/sse.zig): a keepalive comment, a typed event, a data
    frame split over two lines and the usage-only tail after the finish chunk are all read, by bench and client alike."""
    first, finish, tail = LAYOUTS["1.0.0"]
    cases = (
        ("keepalive and typed events", [KEEPALIVE, TYPED, first, KEEPALIVE, finish, tail], {"prompt_tokens": 1000, "cached": 0}),
        ("a split data frame", [first, b'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],\n'
                               b'data: "tensorfold": {"prefill_seconds": 2.0, "tokens_per_second": 50.0}}\n\n', tail],
         {"prefill_s": 2.0, "decode_tps": 50.0, "prompt_tokens": 1000, "cached": 0}),
        ("the usage tail after a finish chunk without stats", [first, {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
                                                              KEEPALIVE, tail], {"prompt_tokens": 1000, "cached": 0}))
    failures = 0
    for name, frames, want in cases:
        server = serve(frames)
        try:
            bench, client = against(f"http://127.0.0.1:{server.server_address[1]}")
            got = bench.run("hello", 16)
            r = client.chat([{"role": "user", "content": "hello"}], stream=True)
            bad = {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v}
            ok = (not bad and r.finish_reason == "length" and r.content == "hi"
                  and (r.prompt_tokens, r.cached_tokens) == (got["prompt_tokens"], got["cached"]))
            failures += report(ok, f"bench and client, {name}", "read" if ok else f"{bad} client {r.finish_reason}")
        finally:
            server.shutdown()
            server.server_close()
    return failures


# Each a stream that looks like a reply up to the point it is not: none may become a timing or a checked reply.
FIRST = LAYOUTS["1.0.0"][0]
BROKEN = {
    "no events": ([], False),
    "a frame that is not JSON": ([b'data: {"choices": [{"delta": {"content": "MARKER-hi"}]}\n\n', *LAYOUTS["1.0.0"][1:]], False),
    "a frame that is not an object": ([b'data: [1, "MARKER-2"]\n\n', *LAYOUTS["1.0.0"]], False),
    "a malformed choice": ([{"choices": ["MARKER"]}, *LAYOUTS["1.0.0"]], False),
    "a typed error after the finish": ([*LAYOUTS["1.0.0"], b'event: error\ndata: {"message":"MARKER"}\n\n'], False),
    "unfinished event before DONE": ([*LAYOUTS["1.0.0"], b'data: {"error":"MARKER"}\n'], False),
    "a non-text finish reason": ([FIRST, {"choices": [{"finish_reason": True}]}], False),
    "an error after the reply began": ([FIRST, {"error": {"message": "MARKER-the-reply-failed", "type": "server_error"}}], False),
    "a cut before [DONE]": ([FIRST, b'data: {"choices": [{"index": 0, "delta": {"content": "MARKER-partial'], True),
    "EOF after the finish, without [DONE]": (LAYOUTS["1.0.0"], True),
    "no finish reason": ([FIRST, {"choices": [], "usage": {"prompt_tokens": 1000}}], False),
}


def broken_streams():
    """bench.run and client's streamed chat refuse each broken stream with one line that leaks no raw event, and
    tools/client.py exits 2 on one. The second item of each entry: the connection closes without [DONE]."""
    failures = 0
    for name, (frames, cut) in BROKEN.items():
        server = serve(frames, done=not cut)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            bench, client = against(url)
            calls = []
            for tool, call in (("bench.run", lambda: bench.run("hello", 16)),
                               ("client stream", lambda: client.chat([{"role": "user", "content": "hello"}], stream=True))):
                try:
                    call()
                except (SystemExit, client.ApiError) as exc:
                    calls.append((tool, str(exc)))
                else:
                    calls.append((tool, "no error raised"))
            r = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve().parent / "client.py"), "--stream", "hello"],
                               capture_output=True, text=True, timeout=30,
                               env={**os.environ, "API_URL": url, "MODEL": "named", "API_KEY": "stream-test-secret"})
            out = r.stdout + r.stderr
            said = " ".join(s for _, s in calls) + out
            ok = (all(s != "no error raised" for _, s in calls) and r.returncode == client.CANNOT_RUN
                  and not any(t in said for t in ("MARKER", "stream-test-secret", "Traceback"))
                  and not r.stdout.strip())
            failures += report(ok, f"broken stream, {name}", "; ".join(s for _, s in calls)[:140] if ok else f"{calls} exit {r.returncode} {out[-160:]}")
        finally:
            server.shutdown()
            server.server_close()
    return failures


def fresh_counts():
    """bench.check_fresh holds under `python -O`, and a cached count that is missing or not a whole number is refused."""
    failures = 0
    here = Path(__file__).resolve().parent
    rows = lambda cached: [{"cached": c, "prompt_tokens": 1000} for c in cached]
    for name, rs, want in (("a cache hit", rows([0, 900]), "prompt cache hit (900"),
                            ("a missing count", rows([None]), "invalid prompt/cache counts"),
                            ("a boolean count", rows([True]), "invalid prompt/cache counts"),
                            ("a negative count", rows([-1]), "invalid prompt/cache counts"),
                            ("more cached than prompted", [{"cached": 44, "prompt_tokens": 12}], "invalid prompt/cache counts"),
                            ("a shared template prefix", rows([0, 44]), None)):
        code = ("import bench, sys; bench.check_fresh(" + repr(rs) + "); print('fresh')")
        r = subprocess.run([sys.executable, "-O", "-B", "-c", code], capture_output=True, text=True, timeout=30, cwd=here,
                           env={**os.environ, "PYTHONPATH": str(here)})
        out = r.stdout + r.stderr
        ok = (r.returncode == 0 and out.strip() == "fresh") if want is None else (r.returncode != 0 and want in out and "Traceback" not in out)
        failures += report(ok, f"check_fresh under -O, {name}", out.strip().splitlines()[-1][:120])
    return failures


def keyed_server() -> int:
    """Both tools against a server that requires a key: API_KEY is sent as the token with every request, the
    listing included; without it the very first request is refused and the refusal names API_KEY."""
    failures = 0
    tools = Path(__file__).resolve().parent
    secret = "bench-test-secret"
    server = serve(LAYOUTS["1.0.0"], key=secret, models=True)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "API_URL", "PORT", "MODEL")}
    try:
        for name, cmd in (("bench.py", [str(tools / "bench.py")]),
                          ("bench_streams.py", [str(tools / "bench_streams.py"), url, "--prefill-only", "--sizes", "50", "--reps", "1"])):
            for key in (secret, None):
                r = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=60,
                                   env={**env, "API_URL": url, "DECODE_ONLY": "1", **({"API_KEY": key} if key else {})})
                out = r.stdout + r.stderr
                if key:
                    good = r.returncode == 0 and "50.0 tok/s" in out if name == "bench.py" else r.returncode == 0 and "prefill" in out
                else:
                    good = r.returncode != 0 and "401" in out and "API_KEY" in out and "Traceback" not in out
                good = good and secret not in out
                print(("ok  " if good else "FAIL") + f" {name} against a keyed server, {'with' if key else 'without'} API_KEY: "
                      + (out.strip().splitlines() or ["no output"])[-1][:110])
                failures += not good
    finally:
        server.shutdown()
        server.server_close()
    return failures


def model_discovery() -> int:
    """Without MODEL, the model is the server's listing, asked once per process before the first timed request, and
    it is what every request then names: for bench.py, bench_streams.py and client.py alike."""
    here = Path(__file__).resolve().parent
    failures = 0
    tools = ("bench.py", "client.py")
    for tool in tools:
        server = serve(LAYOUTS["1.0.0"], models=True)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            env = {k: v for k, v in os.environ.items() if k not in ("API_KEY", "API_URL", "PORT", "MODEL")}
            args = [sys.executable, "-B", str(here / tool), *([] if tool == "bench.py" else ["--stream", "hello"])]
            r = subprocess.run(args, capture_output=True, text=True, timeout=60, env={**env, "API_URL": url, "DECODE_ONLY": "1"})
        finally:
            server.shutdown()
            server.server_close()
        out = r.stdout + r.stderr
        listing = [path for method, path, _, _ in server.requests if method == "GET"]
        posts = [(bearer, json.loads(body)["model"]) for method, _, bearer, body in server.requests if method == "POST"]
        good = (r.returncode == 0 and listing == ["/v1/models"] and posts and server.requests[0][0] == "GET"
                and {model for _, model in posts} == {"discovered-model"} and {bearer for bearer, _ in posts} == {None}
                and "Traceback" not in out)
        if tool == "bench.py":
            good = good and all(f"sampling advertised {kind}: unknown" in out for kind in ("defaults", "ranges"))
        print(("ok  " if good else "FAIL") + f" {tool} discovers the model before the first request: "
              + (f"{len(posts)} timed requests, model discovered-model" if good else f"exit {r.returncode} {out[-160:]}"))
        failures += not good
    server = serve(LAYOUTS["1.1.4 shared template prefix"], models=True)
    url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        r = subprocess.run([sys.executable, "-B", str(here / "bench_streams.py"), url + "/v1", "--prefill-only",
                            "--sizes", "50", "--reps", "2"], capture_output=True, text=True, timeout=60,
                           env={**env, "API_URL": url})
    finally:
        server.shutdown()
        server.server_close()
    out = r.stdout + r.stderr
    models = {json.loads(body)["model"] for method, _, _, body in server.requests if method == "POST"}
    good = (r.returncode == 0 and " 478 tok/s" in out and models == {"discovered-model"}
            and [m for m, _, _, _ in server.requests].count("GET") == 1)
    print(("ok  " if good else "FAIL") + " bench_streams.py discovers the model once, with or without /v1: "
          + ("model discovered-model" if good else f"exit {r.returncode} {out[-160:]}"))
    return failures + (0 if good else 1)


def single_sampling() -> int:
    """Check sampling receipts and capture all the CLI's prefill and decode bodies."""
    flare = {"sampling_defaults": {"temperature": 1.0, "top_p": True, "top_k": 10**500, "fixture-extra": 42},
             "sampling_ranges": {"temperature": {"min": 0.7, "max": 1.0},
                                 "top_p": {"min": 0, "max": float("inf")}, "top_k": {"min": 20, "max": 1}},
             "fixture-extra": "fixture-text\x1b[31m"}
    server = serve(LAYOUTS["Hyperflare"], models=True, flare=flare)
    path = str(Path(__file__).resolve().with_name("bench.py"))
    env = {k: v for k, v in os.environ.items() if k not in ("MODEL", "API_KEY", "API_URL", "PORT", "DECODE_ONLY")}
    env["API_URL"] = f"http://127.0.0.1:{server.server_address[1]}"

    def cli(*args, decode_only=False, model=None):
        start = len(server.requests)
        r = subprocess.run([sys.executable, "-B", path, *args], capture_output=True, text=True, timeout=60,
                           env={**env, **({"DECODE_ONLY": "1"} if decode_only else {}), **({"MODEL": model} if model else {})})
        requests = server.requests[start:]
        posts = [json.loads(body) for method, _, _, body in requests if method == "POST"]
        one_listing = ([(m, route, bearer) for m, route, bearer, _ in requests]
                       == [("GET", "/v1/models", None)] + [("POST", "/v1/chat/completions", None)] * len(posts))
        return r, posts, one_listing, requests

    failures = 0
    try:
        r, posts, listed, _ = cli("clamped", decode_only=True)
        lines = r.stdout.splitlines()
        ok = (r.returncode == 0 and listed and len(posts) == 10 and r.stdout.startswith("== clamped\n")
              and "sampling advertised defaults: temperature=1.0" in lines
              and "sampling advertised ranges: temperature=[0.7, 1.0]" in lines
              and any("code" in line and "temperature=0.7 (clamped)" in line for line in lines)
              and any("chat" in line and "temperature=1.0 (default)" in line for line in lines)
              and any("top_p=unknown" in line for line in lines)
              and "greedy" not in r.stdout.lower() and "fixture-" not in r.stdout and "\x1b" not in r.stdout
              and "TTFT" in r.stdout and "content or reasoning" in r.stdout and "inter-token" in r.stdout
              and all(b.get("temperature") == 0 for b in posts[:5])
              and all("temperature" not in b for b in posts[5:])
              and all(not {"seed", "top_p", "top_k"}.intersection(b) for b in posts)
              and all(b.get("chat_template_kwargs", {}).get("enable_thinking") is False for b in posts))
        failures += report(ok, "bench.py distinguishes a temperature-zero request from a clamped server range")

        r, posts, listed, _ = cli("--seed", "0", "matched")
        repeat, repeated_posts, repeated_listing, _ = cli("matched", "--seed", "0")
        prefill = posts[:4]
        prefixes = {" ".join(b["messages"][0]["content"].split(maxsplit=16)[:16]) for b in prefill}
        sent = [(b.get("max_tokens"), b.get("temperature"), b.get("seed")) for b in posts]
        expected = ([(16, 1.0, 0)] * 4 + [(256, 0.7, i) for i in range(5)] + [(256, 1.0, i) for i in range(5)])
        prompts = [b["messages"][0]["content"] for b in posts[4:]]
        ok = (r.returncode == repeat.returncode == 0 and listed and repeated_listing and r.stdout.startswith("== matched\n")
              and "top_p=0.95" in r.stdout and "top_k=20" in r.stdout and "seed=0" in r.stdout
              and "prefill and decode" in r.stdout and "clients in the same burst share a seed" in r.stdout
              and "cold prompt cache" in r.stdout
              and sent == expected and posts == repeated_posts and len(prefixes) == 4
              and prompts == (["Write a Python quicksort with docstring and tests."] * 5
                              + ["Explain why the sky is blue in a few paragraphs."] * 5)
              and all(type(b.get("seed")) is int and type(b.get("top_k")) is int and b["top_k"] == 20
                      and b.get("top_p") == 0.95 and b.get("chat_template_kwargs", {}).get("enable_thinking") is False
                      for b in posts))
        failures += report(ok, "bench.py sends matched settings and distinct, reproducible prefill prefixes")

        r, _, _, requests = cli("--strict-sampling", decode_only=True)
        failures += report(r.returncode != 0 and "temperature=0" in r.stderr and "clamp" in r.stderr
                           and [m for m, *_ in requests] == ["GET"],
                           "bench.py strict sampling refuses a known clamp before prefill and decode")
        r, _, _, requests = cli("--strict-sampling", "--seed", "0", decode_only=True)
        failures += report(r.returncode != 0 and "cannot verify" in r.stderr and "top_p, top_k" in r.stderr
                           and [m for m, *_ in requests] == ["GET"],
                           "bench.py strict sampling refuses malformed bounds instead of guessing")

        r, posts, _, requests = cli("override", decode_only=True, model="not-listed")
        failures += report(r.returncode == 0 and len(posts) == 10 and all(m == "POST" for m, *_ in requests)
                           and "temperature=unknown" in r.stdout and "(clamped)" not in r.stdout,
                           "bench.py does not infer override metadata or fetch it unless checking is requested")

        r, _, _, requests = cli("--seed", "-1", decode_only=True)
        failures += report(r.returncode == 2 and "nonnegative" in r.stderr and not requests,
                           "bench.py refuses a negative seed before discovery")
    finally:
        server.shutdown()
        server.server_close()
    return failures


def sampling_summary() -> int:
    import client

    metadata = {'sampling_defaults': {'temperature': 1.0, 'top_k': 12, 'top_p': .95},
                'sampling_ranges': {'temperature': {'min': .7, 'max': 1.0}, 'top_k': None,
                                    'top_p': {'min': .99, 'max': .9}}}
    rows = client.sampling_summary({'temperature': .69999999, 'top_k': 32, 'top_p': .95, 'seed': 0,
                                   'min_p': 'fixture-secret', 'messages': 'fixture-secret'}, metadata=metadata)
    selected = {key: (row['requested'], row['implied'], row['status']) for key, row in rows.items()}
    expected = {'temperature': (.69999999, .7, 'unchanged'), 'top_p': (.95, None, 'unknown'),
                'top_k': (32, 12, 'clamped'),
                'min_p': (None, None, 'invalid'), 'repetition_penalty': (None, None, 'unknown'),
                'presence_penalty': (None, None, 'unknown'), 'frequency_penalty': (None, None, 'unknown'),
                'seed': (0, 0, 'request-controlled')}
    return report(selected == expected and 'fixture-secret' not in repr(rows),
                  'shared sampling summary handles FP32 boundaries, fixed fields and malformed metadata safely')


def single_prefill_median() -> int:
    """The single-client summary takes the median of per-request uncached rates."""
    import bench

    rows = [{"prompt_tokens": 344, "completion_tokens": 16, "cached": 44, "prefill_s": seconds,
             "decode_tps": 50.0, "decode_s": 0.3, "ttft": seconds} for seconds in (1.0, 3.0)]
    out = StringIO()
    with (patch.object(bench, "SIZES", [(8, 2)]), patch.object(sys, "argv", ["bench.py"]),
          patch.dict(os.environ, {"DECODE_ONLY": ""}), patch.object(bench.client, "model_id", return_value="fixture"),
          patch.object(bench.client, "model_sampling", return_value={}),
          patch.object(bench, "run", side_effect=rows + [rows[0]] * 10), redirect_stdout(out)):
        bench.main()
    line = next((line for line in out.getvalue().splitlines() if line.startswith("prefill ")), "")
    # 300 uncached tokens at 1 s and 3 s yield 300 and 100 tok/s, not 300 / 2 = 150 tok/s.
    return report("2.00 s     200 tok/s" in line and "2 runs, each 1.00, 3.00 s" in line,
                  "bench.py reports the median of per-request uncached prefill rates", line)


def native_decode_interval() -> int:
    """Compute a missing native rate over the inter-token intervals, not all output tokens."""
    stats = {"choices": [], "usage": {"completion_tokens": 17},
             "timings": {"cache_n": 44, "prompt_ms": 2000.0, "predicted_n": 16, "predicted_ms": 300.0}}
    server = serve([{"choices": [{"index": 0, "delta": {"reasoning": "first token"}}]},
                    LAYOUTS["Hyperflare"][1], stats])
    try:
        bench, _ = against(f"http://127.0.0.1:{server.server_address[1]}")
        r = bench.run("hello", 16)
        return report(r["decode_tps"] == 50 and r["decode_s"] == 0.3 and r["completion_tokens"] == 17 and r["ttft"] > 0,
                      "native reasoning contributes to TTFT and 16 tokens have 15 decode intervals")
    finally:
        server.shutdown()
        server.server_close()


def prefill_pass() -> int:
    """tools/bench_streams.py --prefill-only against a fake server: a shared template prefix is not a cache hit, a resumed prompt is."""
    failures = 0
    for name, ok, want in (("Hyperflare", True, "(44 cached)"), ("1.1.4 shared template prefix", True, "(44 cached)"),
                           ("1.0.0 cache hit", False, "prompt cache hit")):
        server = serve(LAYOUTS[name])
        try:
            r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "bench_streams.py"),
                                f"http://127.0.0.1:{server.server_address[1]}", "--prefill-only", "--sizes", "50", "--reps", "2"],
                               capture_output=True, text=True, timeout=60)
        finally:
            server.shutdown()
            server.server_close()
        out = r.stdout + r.stderr
        good = (r.returncode == 0) == ok and want in out
        if ok:   # 1,000 prompt tokens, 44 cached, 2.0 s: (1000 - 44) / 2.0 = 478 tok/s
            good = good and " 478 tok/s" in out
        print(("ok  " if good else "FAIL") + f" bench_streams prefill, {name}: " + (out.strip().splitlines() or ["no output"])[-1][:120])
        failures += not good
    return failures


if __name__ == "__main__":
    sys.exit(main())
