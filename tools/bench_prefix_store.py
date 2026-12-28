#!/usr/bin/env python3
"""Measure repeated synthetic long lookups across fresh Flare processes, without resetting an active cache.

Run prime, restart the disk-only service, then run restore with the same private
session file. The isolated control repeats the inputs with a new namespace.
Only a host-store hit with inbound bytes and near-complete reuse qualifies.
"""
import hashlib
import json
from pathlib import Path
import random
import re
import secrets
from urllib.parse import urlsplit

import bench_prefill as bp
from cache_scope import namespace
import client
from receipts import write_receipt


SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20)
COUNTERS = ('host_cache_hits_total', 'host_cache_reused_tokens_total', 'host_cache_bytes_in_total',
            'host_cache_fetched_total',
            'host_cache_stored_total', 'host_cache_fetch_failed_total', 'host_cache_store_failed_total',
            'snapshot_evictions_total', 'snapshot_publications_total')


def counters():
    text = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=10).decode()
    return {name: int(value) for name, value in re.findall(r'^flare_(\w+) (\d+)$', text, re.M)
            if name in COUNTERS}


def classify(row):
    stats = row['counters']
    hits = stats.get('host_cache_hits_total')
    used = stats.get('host_cache_reused_tokens_total')
    read = stats.get('host_cache_bytes_in_total')
    cached = row['cached_tokens']
    if cached == 0 and hits == 0:
        return 'cold'
    if None in (hits, used, read, cached):
        return 'unknown'
    if (hits == 1 and read > 0 and stats.get('host_cache_fetch_failed_total', 0) == 0
            and row['prompt_tokens'] * 0.90 <= used <= cached):
        return 'restored'
    return 'partial' if hits else 'no_host_hit'


def fixture(model, size, seed):
    rng = random.Random(seed)
    answer = str(rng.randrange(1000000, 10000000))
    text = f'Archive {rng.getrandbits(96):024x}. Remember the warehouse code for the final lookup.\n'
    text += ' '.join(client.sentence(rng) for _ in range(size // 17))
    pos = text.rfind(' ', 0, len(text) // 2)
    text = text[:pos] + f'\nYour seven-digit warehouse code is {answer}.\n' + text[pos:]
    user = 'What is the warehouse code? Reply only with the seven digits.'
    messages = [dict(role='system', content=text), dict(role='user', content=user)]
    for _ in range(3):
        length = bp.tokenize(model=model, messages=messages, max_tokens=24,
                             chat_template_kwargs={'enable_thinking': False})
        if length == size:
            return messages, answer
        if length > size:
            break
        messages[0]['content'] += ' ' + ' '.join(rng.choices(('red', 'blue', 'green', 'gold'), k=size - length))
    raise client.ApiError('failed to size the synthetic prefix with the server tokenizer')


def probe(model, size, seed, salt):
    messages, expected = fixture(model, size, seed)
    # An earlier size must not contribute a template-only hit to a cold control.
    salt = hashlib.blake2b(f'{size}:{seed}'.encode(), key=bytes.fromhex(salt), digest_size=32).hexdigest()
    before = counters()
    reply = bp.server_call(client.chat, messages, stream=True, seed=seed, max_tokens=24,
                           **SAMPLING, cache_salt=salt, timeout=300)
    bp.require_idle(previous_burst=True)
    after = counters()
    delta = {k: after[k] - before[k] for k in before.keys() & after.keys() if after[k] >= before[k]}
    if (reply.prompt_tokens != size or reply.cached_tokens is None or reply.first_visible_s is None
            or not 0 <= reply.cached_tokens <= size or not 0 <= reply.first_visible_s <= reply.seconds):
        raise client.ApiError('incomplete prompt, reuse or timing evidence')
    row = dict(seed=seed, prompt_tokens=size, cached_tokens=reply.cached_tokens, prompt_sha256=bp.digest(messages),
               first_visible_s=reply.first_visible_s, ttft_s=reply.first_token_s, wall_s=reply.seconds,
               counters=delta, correct=reply.finish_reason == 'stop' and not reply.tool_calls
               and reply.content.strip() == expected)
    row['reuse'] = classify(row)
    return row


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=('prime', 'restore', 'isolated'), required=True)
    p.add_argument('--session', type=Path, required=True, help='private namespace file, not a transcript')
    p.add_argument('--tokens', default='8192,32768,128392')
    p.add_argument('--reps', type=int, default=1)
    p.add_argument('--seed', type=int, default=72359)
    p.add_argument('--receipt', type=Path, required=True)
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if args.receipt.exists() or args.receipt.is_symlink() or args.receipt.resolve() == args.session.resolve():
        p.error('choose a new receipt separate from the session file')
    if not re.fullmatch(r'\d{1,7}(?:,\d{1,7}){0,15}', args.tokens):
        p.error('use a comma-separated list of prompt sizes')
    sizes = [int(n) for n in args.tokens.split(',')]
    if (not all(1024 <= n <= 1000000 for n in sizes) or len(set(sizes)) != len(sizes)
            or not 1 <= args.reps <= 32 or not 0 <= args.seed <= 2**31 - 512):
        p.error('use distinct sizes 1024..1000000, 1..32 repetitions and a nonnegative seed')
    model, _ = bp.preflight(1)
    salt = namespace(args.session, create=args.phase == 'prime')
    if args.phase == 'isolated':
        salt = secrets.token_hex(32)
    rows = [probe(model, size, args.seed + i * len(sizes) + j, salt)
            for i in range(args.reps) for j, size in enumerate(sizes)]
    expected = 'restored' if args.phase == 'restore' else 'cold'
    ok = sum(row['reuse'] == expected for row in rows)
    exact = sum(row['correct'] for row in rows)
    summary = dict(expected=expected, confirmed=ok, requests=len(rows), correct=exact,
                   wall_s=sum(row['wall_s'] for row in rows))
    sampling = client.sampling_summary(SAMPLING, metadata=client.model_sampling(model))
    write_receipt(args.receipt, dict(model=model, phase=args.phase, seed=args.seed, rows=rows, summary=summary,
                                     sampling_summary=sampling))
    print(json.dumps(summary))
    return client.PASS if ok == exact == len(rows) else client.FAIL


if __name__ == '__main__':
    client.run(main)
