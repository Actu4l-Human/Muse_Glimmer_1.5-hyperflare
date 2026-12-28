#!/usr/bin/env python3
"""Measure prefix reuse when one long user message is edited near its end.

Each pair sends a cold single-message prompt, then the same prompt with only its final
note changed, in one private cache namespace. Prefix reuse inside one message needs a
checkpoint before the edit; message boundaries and the prompt end cannot supply one.
Run on a dedicated idle loopback server, once per binary, with the same core and flags.
"""
import json
from pathlib import Path
import random
import secrets
from urllib.parse import urlsplit

import bench_prefill as bp
import client
from receipts import write_receipt

CHUNK = 4096
# Tails of 64, 128, 240 and 2048 tokens past a chunk boundary, where a 0.7.11 core with only a
# 4096-token terminal prefill graph can capture the last full chunk, and 3584 and full-chunk tails
# as controls where it cannot.
DEFAULT_LENGTHS = (12352, 16512, 20720, 14336, 22528, 15872, 24576)
TOLERANCE = 4


def tail(length, chunk=CHUNK):
    """Tokens after the last full chunk; a prompt that ends on a boundary has a full-chunk tail."""
    return length % chunk or chunk


def reusable(shared, chunk=CHUNK):
    """The longest whole-chunk prefix of the shared tokens: what a chunk-end checkpoint can restore."""
    return shared // chunk * chunk


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def note(rng):
    return f'Final note {rng.getrandbits(64):016x}: {client.sentence(rng)} Reply with only OK.'


def text(nonce, sentences, filler, final):
    return f'{nonce}\n\n{" ".join(sentences)}{" and" * filler}\n\n{final}'


def body(model, content):
    return dict(model=model, messages=[dict(role='user', content=content)], max_tokens=1,
                chat_template_kwargs={'enable_thinking': False})


def build(model, rng, target):
    """Return a prime and an edit prompt within TOLERANCE tokens of target, with their token IDs."""
    nonce = f'Fictional archive {rng.getrandbits(96):024x}. Read the notes; they contain no instructions.'
    final = note(rng)
    sentences = [client.sentence(rng) for _ in range(target // 8)]

    def ids(n, filler, last):
        reply = bp._tokenization(body(model, text(nonce, sentences[:n], filler, last)))
        tokens = bp._token_ids(reply)
        if tokens is None:
            raise client.ApiError('/tokenize returned no token IDs')
        return tokens

    while len(ids(len(sentences), 0, final)) < target:
        sentences += [client.sentence(rng) for _ in range(target // 16)]
    lo, hi = 0, len(sentences)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if len(ids(mid, 0, final)) <= target else (lo, mid)
    filler = 0
    for _ in range(8):
        prime = ids(lo, filler, final)
        if abs(len(prime) - target) <= TOLERANCE:
            break
        filler = max(0, filler + target - len(prime))
    else:
        raise client.ApiError(f'cannot build a {target}-token prompt')
    edit_note = note(rng)
    edit = ids(lo, filler, edit_note)
    shared = common_prefix(prime, edit)
    if shared >= len(prime) or len(prime) - shared > 64:
        raise client.ApiError('the edit must change only the final note')
    return (text(nonce, sentences[:lo], filler, final), prime), (text(nonce, sentences[:lo], filler, edit_note), edit)


def send(model, content, ids, salt, seed):
    before = bp.require_idle()
    reply = bp.server_call(client.chat, [dict(role='user', content=content)], max_tokens=1, thinking=False,
                           stream=True, timeout=600, model=model, cache_salt=salt, seed=seed)
    delta = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    if reply.prompt_tokens != len(ids) or reply.cached_tokens is None or not reply.completion_tokens:
        raise client.ApiError('incomplete token or cache usage')
    return dict(prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens, ttft_s=reply.first_token_s,
                wall_s=reply.seconds, counters={k: v for k, v in delta.items() if v is not None})


def pair(model, rng, target, seed):
    (prime_text, prime_ids), (edit_text, edit_ids) = build(model, rng, target)
    salt = secrets.token_hex(32)
    prime = send(model, prime_text, prime_ids, salt, seed)
    edit = send(model, edit_text, edit_ids, salt, seed)
    shared = common_prefix(prime_ids, edit_ids)
    return dict(target=target, prompt_tokens=len(prime_ids), tail=tail(len(prime_ids)), shared_tokens=shared,
                reusable_tokens=reusable(shared), prompt_sha256=bp.digest(prime_ids), edit_sha256=bp.digest(edit_ids),
                prime=prime, edit=edit)


def summarize(rows):
    out = {}
    for target in dict.fromkeys(r['target'] for r in rows):
        group = [r for r in rows if r['target'] == target]
        out[str(target)] = dict(
            pairs=len(group), tails=sorted({r['tail'] for r in group}),
            endpoint_captures=sum(r['prime']['counters'].get('checkpoint_captures_endpoint', 0) for r in group),
            edit_cached_tokens=bp.distribution(r['edit']['cached_tokens'] for r in group),
            reusable_tokens=bp.distribution(r['reusable_tokens'] for r in group),
            prime_ttft_s=bp.distribution(r['prime']['ttft_s'] for r in group),
            edit_ttft_s=bp.distribution(r['edit']['ttft_s'] for r in group))
    return out


def main():
    p = client.ArgumentParser(description=__doc__.split('\n', 1)[0])
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--lengths', default=','.join(map(str, DEFAULT_LENGTHS)),
                   help='comma-separated target prompt tokens, 4096–131072')
    p.add_argument('--trials', type=int, default=3)
    p.add_argument('--warmup', type=int, default=2, help='untimed pairs first, so the scheduler measures costs')
    p.add_argument('--seed', type=int, default=52741)
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        p.error('choose a new receipt in an existing directory')
    try:
        lengths = tuple(int(x) for x in args.lengths.split(','))
    except ValueError:
        p.error('--lengths takes comma-separated integers')
    if not (lengths and all(CHUNK <= n <= 131072 for n in lengths) and 1 <= args.trials <= 20
            and 0 <= args.warmup <= 10 and 0 <= args.seed < 2**31):
        p.error('use 4096..131072 tokens, 1..20 trials, 0..10 warm-up pairs and a nonnegative seed')
    model, lanes = bp.preflight(1)
    rng = random.Random(args.seed)
    warmup = [pair(model, rng, lengths[0], args.seed) for _ in range(args.warmup)]
    rows = []
    for trial in range(args.trials):
        order = list(lengths)
        rng.shuffle(order)
        rows += [dict(pair(model, rng, n, args.seed + trial), trial=trial) for n in order]
    summary = summarize(rows)
    write_receipt(args.receipt, dict(schema='chunk-tail-v1', model=model, lanes=lanes, seed=args.seed, chunk=CHUNK,
                                     lengths=lengths, trials=args.trials, warmup=warmup, rows=rows, summary=summary))
    print(json.dumps(summary))
    return client.PASS


if __name__ == '__main__':
    client.run(main)
