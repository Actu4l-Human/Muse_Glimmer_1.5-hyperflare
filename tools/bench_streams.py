#!/usr/bin/env python3
"""Decode and prefill speeds against a server, using tools/bench.py for requests and stats.

Usage: bench_streams.py URL [--streams 1,2] [--sizes 5000,10000,...] [--tokens 256] [--seed N]
URL is the server's base address, with or without /v1, as tools/client.py checks it: HTTP(S), no user info, and
API_KEY is sent over plain HTTP only to loopback, directly (no proxy) and never after a redirect.
Decode: --streams counts clients, not active server lanes. Aggregate output tok/s includes queueing and prefill;
mean server decode tok/s and median client TTFT are separate. Each column is the median across --reps bursts.
Prefill: distinct prose per request, allowing the chat template's shared opening to be cached. Reusing --seed
against the same server requires a cold prompt cache. Each column is a separate median across requests;
each rate uses that request's uncached tokens divided by its server prefill seconds.
"""
import argparse
import math
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench as B  # noqa: E402
import client  # noqa: E402

now = time.perf_counter  # monotonic

PROSE = "Explain why the sky is blue in a few paragraphs."
CODE = "Write a Python quicksort with docstring and tests."


def decode(prompt, clients, tokens, *, seed=None):
    """Release the clients together; measure through the last reply, not through thread teardown."""
    start = None

    def release():
        nonlocal start
        start = now()

    gate = threading.Barrier(clients, action=release, timeout=15)

    def one(_):
        gate.wait()
        result = B.run(prompt, tokens, 0) if seed is None else B.run(prompt, tokens, 0.7, seed=seed)
        return now(), result

    try:
        with ThreadPoolExecutor(max_workers=clients) as pool:
            # Collecting futures propagates bench.run's SystemExit from a failed worker.
            replies = list(pool.map(one, range(clients)))
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
        sys.exit(f"decode request failed ({type(exc).__name__})")  # never echo the server's raw reply

    wall = max(end for end, _ in replies) - start
    output, rates, ttfts = 0, [], []
    for _, r in replies:
        count, rate = r["completion_tokens"], r["decode_tps"]
        if type(count) is not int or count <= 0:
            sys.exit("decode: missing or invalid completion token count")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            sys.exit("decode: missing or invalid per-request decode speed")
        output += count
        rates.append(rate)
        ttfts.append(r["ttft"])
    return {"output": output, "wall": wall, "aggregate_tps": output / wall,
            "decode_tps": statistics.mean(rates), "ttft": statistics.median(ttfts)}


def _prefill_medians(rows):
    B.check_fresh(rows)
    uncached, rates = [], []
    for row in rows:
        elapsed, ttft = row.get('prefill_s'), row.get('ttft')
        if type(elapsed) not in (int, float) or not 0 < elapsed <= sys.float_info.max:
            sys.exit('prefill: missing or invalid server timing')
        if type(ttft) not in (int, float) or not 0 <= ttft <= sys.float_info.max:
            sys.exit('prefill: missing or invalid client TTFT')
        tokens = B.prefilled(row)
        if not tokens:
            sys.exit('prefill: no uncached prompt tokens')
        try:
            rate = tokens / elapsed
        except OverflowError:
            sys.exit('prefill: invalid uncached rate')
        if not math.isfinite(rate):
            sys.exit('prefill: invalid uncached rate')
        uncached.append(tokens)
        rates.append(rate)
    return (statistics.median(row['prompt_tokens'] for row in rows),
            statistics.median(row['prefill_s'] for row in rows), statistics.median(rates),
            statistics.median(row['ttft'] for row in rows), statistics.median(uncached),
            statistics.median(row['cached'] for row in rows))


def _format_count(count):
    return f'{count:,}'.removesuffix('.0')


def main():
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("--decode-only", action="store_true")
    p.add_argument("--prefill-only", action="store_true")
    p.add_argument("--streams", default="1,2",
                   help="requests started together in a decode burst: a client count, not proof the server ran them at once")
    p.add_argument("--tokens", type=int, default=256, help="reply tokens a decode request asks for (at least 2)")
    p.add_argument("--sizes", default="5000,10000,20000,40000")
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seed", type=int, metavar="N",
                   help="replay prefill prose and use matched sampling with seed N + repetition index per workload")
    p.add_argument('--ratchet', choices=('tune', 'heldout', 'prefill', 'prefill-heldout'),
                   help='emit fixed-work single-stream JSONL trials (diagnostic unless --local-trial is given)')
    p.add_argument('--profile', help='label for the effective server profile in ratchet results')
    p.add_argument('--build', help='recipe build label for ratchet results')
    p.add_argument('--local-trial', action='store_true',
                   help='bind trials to the local qualification container and measure host memory; required to score')
    p.add_argument('--sampled', action='store_true',
                   help='ratchet trials at the served sampling defaults (temperature 1.0, top_p 0.95, top_k 20), fixed seed')
    a = p.parse_args()
    if a.seed is not None:
        if a.seed < 0:
            p.error('--seed must be nonnegative')
        if a.ratchet:
            p.error('--seed cannot be used with --ratchet; ratchet trials use their own fixed seed')
    if a.ratchet:
        if not a.profile or not a.build or a.tokens < 2 or a.reps < 1 or a.decode_only or a.prefill_only:
            p.error('--ratchet requires --profile, --build, at least two tokens and one repetition, and no phase selector')
        import bench_ratchet
        bench_ratchet.client.run(lambda: bench_ratchet.run(a))
        return
    if a.profile or a.build or a.sampled or a.local_trial:
        p.error('--profile, --build, --sampled and --local-trial require --ratchet')
    if a.decode_only and a.prefill_only:
        p.error('--decode-only with --prefill-only leaves nothing to run')

    def whole(text, option):
        try:
            n = int(text)
        except ValueError:
            n = 0
        if n < 1:
            p.error(f"{option} must list whole numbers of at least 1, not {text!r}")
        return n

    streams = [whole(s, "--streams") for s in a.streams.split(",")]
    sizes = [whole(s, "--sizes") for s in a.sizes.split(",")]
    if a.reps < 1:
        p.error("--reps must be at least 1")
    if not a.prefill_only and a.tokens < 2:
        p.error("--tokens must be at least 2: a one-token reply has no decode to time")
    # The address is checked (and the model listed) before the first request, never inside a timed burst.
    client.API_URL = a.url
    try:
        client.model_id()
    except client.ApiError as exc:
        sys.exit(str(exc))  # one line, exit 1: as bench.run reports a failed request
    B.print_sampling(a.seed)
    if not a.prefill_only:
        for name, prompt in (("prose", PROSE), ("code", CODE)):
            if a.seed is None:
                decode(prompt, 1, 16)  # warm up
            else:
                decode(prompt, 1, 16, seed=a.seed)
            for s in streams:
                if a.seed is None:
                    bursts = [decode(prompt, s, a.tokens) for _ in range(a.reps)]
                else:
                    bursts = [decode(prompt, s, a.tokens, seed=a.seed + k) for k in range(a.reps)]
                m = {key: statistics.median(r[key] for r in bursts) for key in bursts[0]}
                print(f"decode {name:5s} {s} client{'s' if s > 1 else ''}: {m['aggregate_tps']:6.1f} tok/s aggregate"
                      f" (queueing and prefill included), {m['decode_tps']:5.1f} decode tok/s per request,"
                      f" TTFT {m['ttft'] * 1000:5.0f} ms, {m['output']:g} output tokens, {m['wall']:.3f} s wall"
                      f" (medians of {a.reps} bursts)", flush=True)
    if not a.decode_only:
        prose_seed = time.time_ns() if a.seed is None else a.seed
        for n in sizes:
            samples = []
            for k in range(a.reps):
                prompt = B.prose(n, prose_seed) + "\n\nSummarize the text above in one sentence."
                prose_seed += 1
                if a.seed is None:
                    samples.append(B.run(prompt, 16))
                else:
                    samples.append(B.run(prompt, 16, 1.0, seed=a.seed + k))
            total, elapsed, rate, ttft, uncached, cached = _prefill_medians(samples)
            rate_text = f'{rate:.2f}'.rstrip('0').rstrip('.')
            print(f"prefill {_format_count(total):>7} tok: {elapsed:7.2f} s  {rate_text:>6} tok/s"
                  f"  TTFT {ttft:6.2f} s  ({_format_count(cached)} cached), {_format_count(uncached)} uncached tok"
                  f" (medians of {a.reps} request{'s' if a.reps > 1 else ''})", flush=True)


if __name__ == "__main__":
    main()
