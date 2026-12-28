#!/usr/bin/env python3
"""Measure one shared KV capacity with simultaneous cold long-prompt waves.

Start a fresh dedicated loopback server for each capacity, for example
./start.sh --context 393216, and repeat every capacity with the same seeds.
Each wave runs once with a 64-token reasoning budget and once without one:
one 256K prompt; 32K + 4K; two 64K + two 4K; four 64K + four 8K; eight 16K.
Every prompt asks for three six-digit values placed at 5%, 50% and 95% of a
synthetic inventory. The hundreds digit of --seed alternates wave and budget
order. Exit 1 when any reply omits the requested values in order.
"""
from concurrent.futures import ThreadPoolExecutor, wait
import json
from pathlib import Path
import random
import re
import secrets
import threading
import time
from urllib.parse import urlsplit

import bench_prefill as bp
from bench_prefix_store import SAMPLING
import client
from receipts import write_receipt


WAVES = {1: (256,), 2: (32, 4), 4: (64, 4, 64, 4), 8: (64, 8) * 4, 9: (16,) * 8}
BUDGET = 64
MAX_TOKENS = 384
GAUGES = ('active_requests', 'pending_requests', 'free_kv_pages', 'snapshot_backing_pages', 'free_snapshots')
COUNTERS = ('preemptions_total', 'reasoning_budget_cuts_total', 'requests_cancelled_total')
METRIC = re.compile(rb'^flare_(' + b'|'.join(k.encode() for k in GAUGES + COUNTERS) + rb') ([0-9]+)$', re.M)


def inventory(model, size, seed):
    """A chat body near size KiB tokens, its rendered IDs and the ordered answer."""
    target = size * 1024 - 512
    rows = target // 23
    for _ in range(4):
        rng = random.Random(seed)
        codes = rng.sample(range(100000, 999999), rows * 2)
        lines = [f'Parcel {x} / zone {rng.randrange(10, 100)} / shelf {y}\n' for x, y in zip(codes[:rows], codes[rows:])]
        where = [round(rows * p) for p in (.05, .5, .95)]
        order = (1, 2, 0) if seed % 2 else (2, 0, 1)
        names = ', '.join(str(codes[where[i]]) for i in order)
        expected = [str(codes[rows + where[i]]) for i in order]
        content = ('Warehouse inventory\n' + ''.join(lines) + f'\nWhich shelves hold parcels {names}, in that order? '
                   'Return only the three six-digit shelf numbers separated by spaces.')
        body = dict(model=model, messages=[dict(role='user', content=content)],
                    chat_template_kwargs={'enable_thinking': True}, max_tokens=MAX_TOKENS)
        ids = bp._token_ids(bp._tokenization(body))
        if not ids:
            raise client.ApiError('need rendered token IDs to size the inventory')
        if abs(len(ids) - target) < 32:
            return body, ids, expected
        rows = round(rows * target / len(ids))
    raise client.ApiError(f'could not size a {size}K inventory')


def scrape():
    text = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=5)
    found = {k.decode(): int(v) for k, v in METRIC.findall(text)}
    if found.keys() != set(GAUGES + COUNTERS):
        raise client.ApiError('/metrics lacks KV pressure gauges')
    found['mem_available_kib'] = int(re.search(r'^MemAvailable:\s+(\d+)', Path('/proc/meminfo').read_text(), re.M)[1])
    return found


def ask(prompt, budget, gate):
    body, ids, expected, seed = prompt
    extra = {'thinking_token_budget': budget} if budget else {}
    gate.wait()
    start = time.monotonic()
    r = bp.server_call(client.chat, stream=True, seed=seed, cache_salt=secrets.token_hex(32), timeout=600,
                       **body, **SAMPLING, **extra)
    end = time.monotonic()
    if (r.prompt_tokens != len(ids) or r.cached_tokens != 0 or r.tool_calls or r.reasoning_tokens is None
            or (budget and r.reasoning_tokens > budget + 1)):
        raise client.ApiError('reply lacks cold, bounded reasoning usage')
    text = r.content.strip()
    return dict(seed=seed, prompt_tokens=len(ids), prompt_sha256=bp.digest(ids), expected=expected, answer=text,
                finish_reason=r.finish_reason, exact=r.finish_reason == 'stop' and text == ' '.join(expected),
                ordered=' '.join(expected) in text, completion_tokens=r.completion_tokens,
                reasoning_tokens=r.reasoning_tokens, ttft_s=r.first_token_s, first_visible_s=r.first_visible_s,
                wall_s=r.seconds, start=start, end=end)


def wave(prompts, budget):
    gate = threading.Barrier(len(prompts) + 1, timeout=30)
    with ThreadPoolExecutor(len(prompts)) as pool:
        before = bp.require_idle()
        samples = [scrape()]
        futures = [pool.submit(ask, p, budget, gate) for p in prompts]
        gate.wait()
        while wait(futures, timeout=0.1).not_done:
            samples.append(scrape())
        rows = [f.result() for f in futures]
    delta = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    samples.append(scrape())
    if delta['prefill_tokens'] is None or delta['generated_tokens'] != sum(r['completion_tokens'] for r in rows):
        raise client.ApiError('incomplete native work counters')
    counters = {k: v for k, v in delta.items() if v is not None}
    counters.update({k: samples[-1][k] - samples[0][k] for k in COUNTERS})
    if counters['requests_cancelled_total']:
        raise client.ApiError('the server cancelled a request')
    start = min(r.pop('start') for r in rows)
    wall = max(r.pop('end') for r in rows) - start
    low = {k: min(s[k] for s in samples) for k in samples[0]}
    high = {k: max(s[k] for s in samples) for k in samples[0]}
    return dict(budget=budget, wall_s=wall, low=low, high=high, counters=counters, rows=rows,
                summary=dict(exact=sum(r['exact'] for r in rows), ordered=sum(r['ordered'] for r in rows),
                             requests=len(rows), peak_active=high['active_requests'],
                             repeated_prefill=counters['prefill_tokens'] - sum(r['prompt_tokens'] for r in rows),
                             storage_skips=counters.get('checkpoint_skips_storage'),
                             budget_cuts=counters['reasoning_budget_cuts_total']))


def schedule(seed):
    flip = seed // 100
    order = list(WAVES) if flip % 2 == 0 else list(reversed(WAVES))
    return [(c, budget) for c in order for budget in ((BUDGET, 0) if (flip + c + 1) % 2 else (0, BUDGET))]


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--seed', type=int, default=86200, help='request seeds are SEED + 10 * wave + index')
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        p.error('choose a new receipt in an existing directory')
    if not 0 <= args.seed <= 2**31 - 100:
        p.error('use a nonnegative seed below 2**31 - 100')
    model, lanes = bp.preflight(8)
    window = client.window()
    if window is None or window < 262144:
        raise client.ApiError('need a server with at least 262144 shared KV tokens')
    waves = []
    for c, budget in schedule(args.seed):
        prompts = [(*inventory(model, size, args.seed + 10 * c + i), args.seed + 10 * c + i)
                   for i, size in enumerate(WAVES[c])]
        waves.append(dict(wave=c, sizes=WAVES[c], **wave(prompts, budget)))
        s = waves[-1]['summary']
        print(f"wave {c} budget {budget}: {s['ordered']}/{s['requests']} ordered, {waves[-1]['wall_s']:.2f} s, "
              f"{s['repeated_prefill']} repeated prefill, {s['storage_skips']} storage skips", flush=True)
    total = dict(wall_s=sum(w['wall_s'] for w in waves), requests=sum(w['summary']['requests'] for w in waves),
                 exact=sum(w['summary']['exact'] for w in waves), ordered=sum(w['summary']['ordered'] for w in waves),
                 repeated_prefill=sum(w['summary']['repeated_prefill'] for w in waves))
    write_receipt(args.receipt, dict(schema='kv-capacity-v1', model=model, lanes=lanes, window=window, seed=args.seed,
                                     sampling=SAMPLING, waves=waves, summary=total))
    print(json.dumps(total))
    return client.PASS if total['ordered'] == total['requests'] else client.FAIL


if __name__ == '__main__':
    client.run(main)
