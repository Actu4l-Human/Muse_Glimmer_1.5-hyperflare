#!/usr/bin/env python3
"""Concurrent native prefix restores alongside an already-decoding request.

Use a fresh disk-only store and private (0700) session directory per binary.
Run --phase prime, cleanly restart to drain writes and drop GPU residency,
then --phase restore and --phase isolated with the same session and options.
Use separate receipts. Client counts exclude the decoder: eight simultaneous
arrivals on eight lanes necessarily queue at least one request. No store is
cleared. Native inter-token histograms measure committing steps, not individual
drafted tokens. Client gaps measure nonempty content deltas, which may batch.

--phase control measures the same cold requests without disk retention.
--vision baseline|cached adds one reversed image pair per burst after an
untimed encoder warmup. Lookups and images have independent private salts.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

import bench_prefill as bp
import bench_image_replay as images
import bench_media
from bench_prefix_store import fixture, SAMPLING
from cache_scope import namespace
import client
from receipts import write_receipt


def histogram():
    text = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=10).decode()
    completed = re.search(r'^flare_requests_completed_total (\d+)$', text, re.M)
    if not completed:
        raise client.ApiError('missing native completion count')
    buckets = {le: int(n) for le, n in re.findall(
        r'^flare_inter_token_latency_seconds_bucket\{le="([0-9.]+|\+Inf)"\} (\d+)$', text, re.M)}
    return int(completed[1]), buckets


def native_gaps(before, after):
    if not before and not after:
        return None  # Flare 0.7.5 has no inter-token histogram. Still measure SSE gaps.
    if before.keys() != after.keys() or '+Inf' not in before:
        raise client.ApiError('missing native inter-token histogram')
    counts = {le: after[le] - before[le] for le in sorted(before, key=float)}
    n = counts['+Inf']
    if n <= 0 or list(counts.values()) != sorted(counts.values()) or min(counts.values()) < 0:
        raise client.ApiError('invalid native inter-token histogram delta')

    def bound(p):
        upper = next(le for le, count in counts.items() if count >= math.ceil(p * n))
        return None if upper == '+Inf' else float(upper)

    return dict(n=n, p95_upper_s=bound(.95), p99_upper_s=bound(.99), cumulative=counts)


def window_gaps(times, start, stop):
    # Include the stall spanning the first arrival and the one spanning last TTFT.
    gaps = sorted(b - a for a, b in zip(times, times[1:]) if b > start and a < stop)
    if not gaps:
        return None
    return {**bp.distribution(gaps), 'p99': gaps[math.ceil(.99 * len(gaps)) - 1]}


def confirm(phase, cached, size, metrics):
    if metrics.get('host_cache_fetch_failed') != 0 or metrics.get('host_cache_store_failed') != 0:
        return False
    if phase == 'restore':
        used = metrics.get('host_reused_tokens') or 0
        return (metrics.get('host_cache_hits') == len(cached)
                and (metrics.get('host_cache_fetched') or 0) >= len(cached)
                and (metrics.get('host_cache_bytes_in') or 0) > 0
                and all(.9 * size <= n <= size for n in cached)
                and .9 * size * len(cached) <= used <= sum(cached))
    return (all(n == 0 for n in cached) and metrics.get('host_cache_hits') == 0
            and metrics.get('host_reused_tokens') == 0 and metrics.get('host_cache_bytes_in') == 0
            and (phase != 'prime' or (metrics.get('host_cache_stored') or 0) > 0))


def visual_prompt(seed, reverse):
    pair = [images.panel((255, 0, 0), 320, 320), images.panel((0, 0, 255), 512, 288)]
    if reverse:
        pair.reverse()
    return [dict(role='user', content=[
        dict(type='text', text=f'{"Audit" if reverse else "Setup"} {seed}.\n'),
        *pair, dict(type='text', text='Name the two panel colors in order. Reply only with two color names.'),
    ])]


def visual_evidence(phase, cached, stats):
    hits, misses = (stats.get('vision_embedding_cache_' + name) for name in ('hits', 'misses'))
    if not cached:
        return hits in (None, 0) and misses in (None, 0)
    return (hits, misses) == ((0, 2) if phase == 'isolated' else (2, 0))


def visual_lookup(model, seed, salt, barrier=None):
    reverse = barrier is not None
    prompt = visual_prompt(seed, reverse)
    if barrier is not None:
        barrier.wait(timeout=10)
    start = time.perf_counter()
    reply = bp.server_call(client.chat, prompt, model=model, seed=seed, stream=True, **SAMPLING,
                           max_tokens=24, cache_salt=salt, timeout=600)
    want = ('blue', 'red') if reverse else ('red', 'blue')
    return start, dict(bench_media.measurements(reply, 0, 2), prompt_sha256=bp.digest(prompt),
                       correct=reply.finish_reason == 'stop' and not reply.tool_calls
                       and images.correct(reply.content, want))


def decoder(model, seed, count, started):
    messages = [dict(role='user', content='Count from 1 to 10000 in order, one integer per line. No commentary.')]
    body = client.chat_body(messages, model=model, stream=True, seed=seed, **SAMPLING,
                            max_tokens=count, ignore_eos=True, cache_salt=secrets.token_hex(32))
    times = []
    usage = finish = None
    try:
        with bp.server_call(client._open, bp.CHAT, body, 600, status_only=True) as response:
            for event in client.stream_events(bp.CHAT, response):
                if event.get('usage'):
                    usage = event['usage']
                for choice in event.get('choices', []):
                    if (choice.get('delta') or {}).get('content'):
                        times.append(time.perf_counter())
                        if len(times) == 8:
                            started.set()
                    if choice.get('finish_reason'):
                        finish = choice['finish_reason']
    except (OSError, http.client.HTTPException) as exc:
        raise client.ApiError(f'decoder stream failed ({type(exc).__name__})') from None
    finally:
        started.set()
    usage = bp.exact_usage(usage)
    if finish != 'length' or usage['completion_tokens'] != count or usage['cached_tokens'] != 0 or len(times) < 9:
        raise client.ApiError('incomplete or non-cold concurrent decoder')
    return times, usage


def lookup(job, barrier, model, size):
    messages, answer, seed, salt = job
    barrier.wait(timeout=10)
    start = time.perf_counter()
    reply = bp.server_call(client.chat, messages, model=model, seed=seed, stream=True, **SAMPLING,
                           max_tokens=24, cache_salt=salt, timeout=600)
    if (reply.prompt_tokens != size or reply.cached_tokens is None or not 0 <= reply.cached_tokens <= size
            or reply.first_visible_s is None or not 0 <= reply.first_visible_s <= reply.seconds):
        raise client.ApiError('incomplete restore timing or usage')
    return start, dict(seed=seed, prompt_sha256=bp.digest(messages), prompt_tokens=size,
                       cached_tokens=reply.cached_tokens, ttft_s=reply.first_visible_s, wall_s=reply.seconds,
                       correct=reply.finish_reason == 'stop' and not reply.tool_calls and reply.content.strip() == answer)


def burst(args, model, clients, rep, key):
    seed = args.seed + rep * 100 + clients * 10
    jobs = []
    for i in range(clients):
        salt = hashlib.blake2b(f'{args.tokens}:{seed+i}'.encode(), key=key, digest_size=32).hexdigest()
        jobs.append((*fixture(model, args.tokens, seed + i), seed + i, salt))
    with_images = args.vision != 'off'
    if with_images:
        scope = secrets.token_hex(32)
        _, warm = visual_lookup(model, seed, scope)
        if args.phase == 'isolated':
            scope = secrets.token_hex(32)
    before = bp.require_idle(previous_burst=with_images)
    count0, initial = histogram()
    started = threading.Event()
    arrivals = clients + int(with_images)
    barrier = threading.Barrier(arrivals)
    with ThreadPoolExecutor(max_workers=arrivals + 1) as pool:
        active = pool.submit(decoder, model, seed + 9, args.decode, started)
        if not started.wait(timeout=60):
            raise client.ApiError('decoder did not start')
        if active.done():
            active.result()
            raise client.ApiError('decoder ended before dispatch')
        if with_images:
            visual = pool.submit(visual_lookup, model, seed, scope, barrier)
        lookups = [pool.submit(lookup, job, barrier, model, args.tokens) for job in jobs]
        results = [f.result() for f in lookups]
        if with_images:
            visual_start, image = visual.result()
        # The runtime merges each request's histogram at completion, not per
        # step. A scrape between the two completions isolates the decoder.
        count1, middle = histogram()
        mid_time = time.perf_counter()
        times, usage = active.result()
    delta = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    count2, final = histogram()
    if count2 - count0 != arrivals + 1:
        raise client.ApiError('native completion count does not match dedicated load')
    native = native_gaps(initial, final)
    # Include the image arrival too; a pending lookup would pollute the decoder tail.
    decoder_native = (native_gaps(middle, final)
                      if count1 - count0 == arrivals and mid_time < times[-1] else None)
    start = min(t for t, _ in results)
    stop = max(t + row['ttft_s'] for t, row in results)
    finished = max(t + row['wall_s'] for t, row in results)
    overlap = sum(times[0] < t and t + row['ttft_s'] < times[-1] for t, row in results)
    verified = confirm(args.phase, [row['cached_tokens'] for _, row in results], args.tokens, delta)
    visual_row = None
    if with_images:
        start = min(start, visual_start)
        finish_ttft = visual_start + image['ttft_s']
        stop = max(stop, finish_ttft)
        finished = max(finished, visual_start + image['elapsed_s'])
        overlap += int(times[0] < visual_start and finish_ttft < times[-1])
        active_cache = args.vision == 'cached'
        matched = visual_evidence(args.phase, active_cache, delta)
        verified &= matched
        visual_row = dict(image, preheat_correct=warm['correct'], counters_confirmed=matched,
                          dispatch_s=visual_start-start)
    rows = [dict(row, dispatch_s=t-start) for t, row in results]
    return dict(clients=clients, arrivals=arrivals, rep=rep, lookups=rows, decoder=usage, confirmed=verified,
                visual=visual_row, overlapped_through_ttft=overlap, last_ttft_s=stop-start,
                burst_wall_s=finished - start,
                ttft_s=bp.distribution(row['ttft_s'] for row in rows),
                decoder_arrival_gaps_s=window_gaps(times, start, stop),
                decoder_all_gaps_s=window_gaps(times, times[0], times[-1]),
                native_all_step_gaps=native, native_decoder_step_gaps=decoder_native,
                counters={k: v for k, v in delta.items() if v is not None})


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('control', 'prime', 'restore', 'isolated'), required=True)
    p.add_argument('--session', type=Path, help='private file shared across prime/restore/isolated processes')
    p.add_argument('--vision', choices=('off', 'baseline', 'cached'), default='off')
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--clients', default='1,4,8')
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--tokens', type=int, default=8192)
    p.add_argument('--seed', type=int, default=72719)
    p.add_argument('--decode', type=int, default=1024)
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if (args.phase == 'control') != (args.session is None):
        p.error('supply --session only for prime, restore and isolated')
    if (args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir()
            or args.session and args.receipt.resolve() == args.session.resolve()):
        p.error('choose a new receipt separate from the session in an existing directory')
    if args.phase == 'prime' and (args.session.exists() or args.session.is_symlink()):
        p.error('prime requires a fresh session file')
    if not re.fullmatch(r'[148](?:,[148]){0,2}', args.clients):
        p.error('use comma-separated client counts from 1,4,8')
    counts = list(map(int, args.clients.split(',')))
    if not (len(set(counts)) == len(counts) and 1 <= args.reps <= 32 and 1024 <= args.tokens <= 131072
            and 0 <= args.seed < 2**31 - 4096 and 64 <= args.decode <= 32768):
        p.error('use unique counts, 1..32 repetitions, 1024..131072 tokens, 64..32768 decode and a nonnegative seed')
    model, lanes = bp.preflight(max(counts))
    key = (secrets.token_bytes(32) if args.phase == 'control'
           else bytes.fromhex(namespace(args.session, create=args.phase == 'prime')))
    if args.phase == 'isolated':
        key = secrets.token_bytes(32)
    rows = []
    for rep in range(args.reps):
        for clients in counts:
            row = burst(args, model, clients, rep, key)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ('clients', 'rep', 'confirmed', 'overlapped_through_ttft',
                                                   'ttft_s', 'decoder_arrival_gaps_s')}), flush=True)
    summary = dict(bursts=len(rows), confirmed=sum(row['confirmed'] for row in rows),
                   fully_overlapped=sum(row['overlapped_through_ttft'] == row['arrivals'] for row in rows),
                   correct=sum(job['correct'] for row in rows for job in row['lookups']), requests=sum(counts)*args.reps)
    if args.vision != 'off':
        summary['visual_correct'] = sum(row['visual']['correct'] for row in rows)
        summary['preheat_correct'] = sum(row['visual']['preheat_correct'] for row in rows)
    write_receipt(args.receipt, dict(schema='restore-load-v1', phase=args.phase, vision=args.vision, model=model, lanes=lanes,
                  seed=args.seed, decode=args.decode, tokens=args.tokens, rows=rows, summary=summary))
    print(json.dumps(summary))
    visual_ok = args.vision == 'off' or summary['visual_correct'] == summary['preheat_correct'] == len(rows)
    return (client.PASS if visual_ok and summary['correct'] == summary['requests'] and
            summary['confirmed'] == summary['fully_overlapped'] == len(rows) else client.FAIL)


if __name__ == '__main__':
    client.run(main)
