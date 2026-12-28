#!/usr/bin/env python3
"""Measure divergent single-message prefixes or exact image reuse on a dedicated Flare service.

For branches use a 65,536-token pool to apply pressure. For images use the
media environment and a signed embedding-cache core. Run on fresh processes
with and without the optimization. Only --require-hits requires the new
native counters; all runs grade answers and check salt isolation.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import secrets
import statistics
from urllib.parse import urlsplit

import bench_media
import bench_prefill as bp
import client
from receipts import write_receipt


@dataclass(frozen=True)
class Probe:
    role: str
    messages: list
    want: str
    salt: str | None


SAMPLING = dict(temperature=.7, top_p=.95, top_k=20)


def branches(seed, sentences=2050):
    rng = random.Random(seed)
    salt = secrets.token_hex(16)
    stem = bp.long_system(rng, sentences) + '\n\n'

    def lookup(role, which, prefix, namespace):
        code = str(rng.randrange(1000000, 10000000))
        # The differing token lies inside a user message, not at the end of a system message.
        suffix = f'{which} locker: {code}. Reply with the locker code only. No punctuation.'
        return Probe(role, [dict(role='user', content=prefix + suffix)], code, namespace)

    first = lookup('prime', 'Red', stem, salt)
    yield first
    yield lookup('learn', 'Blue', stem, salt)
    yield lookup('fork', 'Orange', stem, salt)
    yield lookup('fork', 'Yellow', stem, salt)
    for color in ('White', 'Green', 'Black'):
        yield lookup('pressure', color, bp.long_system(rng, sentences * 4 // 5) + '\n\n', secrets.token_hex(16))
        yield lookup('retained', color, stem, salt)
    yield Probe('isolated', first.messages, first.want, secrets.token_hex(16))


def images(seed):
    import media_cases
    salt = secrets.token_hex(16)
    image = next(media_cases.cases(seed, ('image',)))
    replacement = next(media_cases.cases(seed + 1, ('image',)))
    if image.data == replacement.data or len(image.expected) != 4 or len(replacement.expected) != 4:
        raise client.ApiError('need distinct four-shape inputs')
    original, other = (bench_media.prepare(case, 'auto', 8)[0] for case in (image, replacement))

    def probe(role, index, namespace=salt, *, change=False, two=False):
        case, part = (replacement, other) if change else (image, original)
        header = f'Inspection {seed}-{role}. ' + 'See the attached picture. ' * (index + 1)
        ordinal = ('first', 'second', 'third', 'fourth')[index]
        ask = f'What color is the {ordinal} shape from the left in the first picture? Reply with the color only.'
        parts = [dict(type='text', text=header), part]
        if two:
            parts.append(other)
        parts.append(dict(type='text', text='\n' + ask))
        return Probe(role, [dict(role='user', content=parts)], case.expected[index], namespace)

    yield probe('prime', 0)
    shifted = probe('shifted', 1)
    yield shifted
    yield probe('shifted', 2)
    yield Probe('isolated', shifted.messages, shifted.want, secrets.token_hex(16))
    yield probe('replacement', 0, change=True)
    yield probe('shifted', 3)
    yield probe('unsalted', 0, None)
    yield probe('pair', 1, two=True)


def confirmed(mode, row):
    """A speedup or a template hit alone does not prove use of either mechanism."""
    stats, role = row['counters'], row['role']
    cached, prompt = row['cached_tokens'], row['prompt_tokens']
    if mode == 'images':
        hits = stats.get('vision_embedding_cache_hits')
        misses = stats.get('vision_embedding_cache_misses')
        if role == 'shifted':
            return hits == 1 and misses == 0 and cached + row['image_tokens'] <= prompt
        return hits == 0 and misses == int(role not in ('unsalted', 'pair'))
    if role in ('fork', 'retained'):
        return stats.get('checkpoint_shared_prefix_restores') == 1 and cached >= .90 * prompt
    if role == 'learn':
        return (stats.get('checkpoint_shared_prefix_captures') or 0) > 0
    return not cached and stats.get('checkpoint_shared_prefix_restores') == 0


def measure(probe, seed, mode):
    opts = {} if probe.salt is None else {'cache_salt': probe.salt}
    before = bp.require_idle()
    reply = bp.server_call(client.chat, probe.messages, max_tokens=32, seed=seed, stream=True,
                           timeout=180, **SAMPLING, **opts)
    counters = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    if (not reply.prompt_tokens or reply.cached_tokens is None or not 0 <= reply.cached_tokens <= reply.prompt_tokens
            or not reply.first_token_s or not 0 < reply.first_token_s <= reply.seconds or not reply.completion_tokens):
        raise client.ApiError('incomplete prompt or timing evidence')
    if mode == 'images':
        row = bench_media.measurements(reply, 0, 2 if probe.role == 'pair' else 1)
    else:
        row = dict(prompt_tokens=reply.prompt_tokens, cached_tokens=reply.cached_tokens,
                   ttft_s=reply.first_token_s, elapsed_s=reply.seconds, output_tokens=reply.completion_tokens)
    row.update(role=probe.role, seed=seed, counters=counters, request_sha256=bp.digest(probe.messages),
               answer_sha256=hashlib.sha256(reply.content.encode()).hexdigest(),
               correct=reply.finish_reason == 'stop' and not reply.tool_calls
               and reply.content.strip().removesuffix('.').casefold() == probe.want.casefold())
    row['confirmed'] = confirmed(mode, row)
    return row


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('branches', 'images'), required=True)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--seed', type=int, default=48921)
    parser.add_argument('--require-hits', action='store_true')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback service')
    if not 1 <= args.reps <= 64 or not 0 <= args.seed <= 2**31 - 2048:
        parser.error('use 1–64 repetitions and a nonnegative 31-bit seed with room for offsets')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt')
    model, _ = bp.preflight(1)
    factory = branches if args.mode == 'branches' else images
    rows = []
    for rep in range(args.reps):
        seed = args.seed + rep * 32
        for i, probe in enumerate(factory(seed)):
            rows.append(dict(rep=rep, **measure(probe, seed + i, args.mode)))
    summary = {}
    for role in sorted({r['role'] for r in rows}):
        group = [r for r in rows if r['role'] == role]
        summary[role] = dict(requests=len(group), correct=sum(r['correct'] for r in group),
                             confirmed=sum(r['confirmed'] for r in group),
                             median_ttft_s=statistics.median(r['ttft_s'] for r in group),
                             elapsed_s=sum(r['elapsed_s'] for r in group))
    passed = all(row['correct'] and (row['role'] != 'isolated' or not (
        row['cached_tokens'] or row['counters'].get('vision_embedding_cache_hits')
        or row['counters'].get('checkpoint_shared_prefix_restores'))) for row in rows)
    if args.require_hits:
        passed &= all(r['confirmed'] for r in rows)
    write_receipt(args.receipt, dict(schema='bench-reuse-v1', model=client._one_line(model), mode=args.mode,
                                     sampling_summary=client.sampling_summary(SAMPLING, metadata=client.model_sampling()),
                                     seed=args.seed, require_hits=args.require_hits, passed=passed, rows=rows, summary=summary))
    print(json.dumps(summary))
    return client.PASS if passed else client.FAIL


if __name__ == '__main__':
    client.run(main)
