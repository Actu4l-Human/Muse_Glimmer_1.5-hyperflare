#!/usr/bin/env python3
"""Measure attachment replay and two-segment encoding on an idle native loopback Flare server.

Use the same seed and repetitions on the default attachment cache (--mode cache),
the uncached server (VISION_EMBEDDING_CACHE_ENTRIES=0, --mode baseline), and the
cached core with FLARE_VISION_PACK_PAIRS=1 (--mode packed). The barrier proves simultaneous
client dispatch, not GPU overlap. Process-wide counters require an exclusive server.
Use --history separately to test partially cached prompts and eviction with 4–8 entries.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import random
from pathlib import Path
import re
import secrets
import statistics
import struct
import threading
import time
from urllib.parse import urlsplit
import zlib

import bench_media
import bench_prefill as bp
import client
from receipts import write_receipt
import visioncheck


# Expected (scoped hits, scoped misses, total attachments). Unscoped inputs
# still run an encoder, but can neither consume nor publish cache entries.
WORK = {
    'cold': (0, 2, 2), 'shifted': (2, 0, 2), 'reversed': (2, 0, 2),
    'mixed': (1, 1, 2), 'mixed_first': (1, 1, 2), 'repeated': (1, 1, 2),
    'duplicate': (1, 1, 2), 'isolated': (0, 2, 2), 'parallel_isolated': (0, 2, 2),
    'unscoped': (0, 0, 2), 'unscoped_again': (0, 0, 2),
    'different_buckets': (0, 2, 2), 'separate_replay': (2, 0, 2), 'capacity_overflow': (0, 2, 2),
    'history': (0, 1, 1), 'new_suffix': (0, 1, 1), 'changed_suffix': (0, 1, 1), 'known_suffix': (1, 0, 1),
    'changed_history': (2, 0, 2), 'pressure': (0, 2, 2), 'post_eviction': (0, 2, 2), 'post_reload': (2, 0, 2),
}
PAIRABLE = {'cold', 'isolated', 'unscoped', 'unscoped_again', 'pressure', 'post_eviction'}
SUFFIXES = {'new_suffix', 'changed_suffix', 'known_suffix'}


def confirmed(mode, role, counters):
    hits, misses, attachments = WORK[role]
    if mode == 'baseline':
        # Stock upstream builds have no embedding counters at all.
        return (all(counters.get(key) in (None, 0) for key in ('hits', 'misses', 'pairs'))
                and counters.get('encodes') in (None, attachments))
    pairs = int(mode == 'packed' and role in PAIRABLE)
    expected = dict(hits=hits, misses=misses, encodes=attachments - hits - pairs, pairs=pairs)
    if role == 'post_eviction':
        expected['evictions'] = 2
    return all(type(counters.get(key)) is int and counters[key] == count for key, count in expected.items())


def correct(answer, want):
    return tuple(re.findall(r'\w+', answer.casefold())) == want


def p95(values):
    values = sorted(values)
    return values[math.ceil(.95 * len(values)) - 1]


def panel(color, width, height):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    pixels = (b'\0' + bytes(color) * width) * height
    return visioncheck.image_part(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
                                  + chunk(b'IDAT', zlib.compress(pixels)) + chunk(b'IEND', b''))


def panels():
    # Different patch counts exercise segment boundaries and feature offsets.
    return {'red': panel((255, 0, 0), 320, 320), 'blue': panel((0, 0, 255), 512, 288),
            'green': panel((0, 200, 0), 352, 288), 'yellow': panel((255, 255, 0), 288, 384)}


def cases(seed):
    parts = panels()
    scope, shared = secrets.token_hex(16), secrets.token_hex(16)

    def probe(index, colors, salt=scope, shift=0):
        content = [dict(type='text', text=f'{seed}-{index}. ' + 'Look carefully. ' * shift)]
        for position, color in enumerate(colors, 1):
            content.extend((dict(type='text', text=f'Panel {position}: '), parts[color]))
        content.append(dict(type='text', text=f'Name the solid color of each panel in order. '
                            f'Reply with exactly {len(colors)} color names and no other words. Include repeats.'))
        return [dict(role='user', content=content)], colors, salt

    pair = ('red', 'blue')
    yield 'cold', [probe(1, pair)]
    yield 'shifted', [probe(2, pair, shift=9)]
    yield 'reversed', [probe(3, pair[::-1], shift=2)]
    yield 'mixed', [probe(4, ('blue', 'green'))]
    yield 'mixed_first', [probe(5, ('yellow', 'green'))]
    yield 'isolated', [probe(1, pair, secrets.token_hex(16))]
    yield 'unscoped', [probe(6, pair, None)]
    yield 'unscoped_again', [probe(7, pair, None)]
    yield 'repeated', [probe(8, ('yellow', 'yellow'), secrets.token_hex(16))]
    yield 'duplicate', [probe(9, ('blue',), shared), probe(10, ('blue',), shared, shift=3)]
    yield 'parallel_isolated', [probe(11, ('red',), secrets.token_hex(16)),
                                probe(12, ('red',), secrets.token_hex(16), shift=3)]
    # 256 and 576 patches require two different graphs. Two 1,024-bucket
    # images with 640 + 576 patches would also require a larger graph together.
    parts['red'] = panel((255, 0, 0), 256, 256)
    isolated = secrets.token_hex(16)
    yield 'different_buckets', [probe(13, pair, isolated)]
    yield 'separate_replay', [probe(14, pair[::-1], isolated)]
    parts['red'] = panel((255, 0, 0), 512, 320)
    yield 'capacity_overflow', [probe(15, pair, secrets.token_hex(16))]


def history_cases(seed):
    """Reuse an image-bearing prefix, then evict and reload its embeddings."""
    parts = panels()
    salt = secrets.token_hex(16)

    def user(label, colors, question):
        content = [dict(type='text', text=label + '\n')]
        for color in colors:
            content.extend((parts[color], dict(type='text', text='\n')))
        content.append(dict(type='text', text=question))
        return dict(role='user', content=content)

    words = ('cloud', 'fish', 'tower', 'tree', 'shore', 'stone', 'bluebell', 'paper')
    notes = ' '.join(random.Random(seed).choices(words, k=8192))
    history = [user(f'Example {seed}. First panel:', ('red',),
                    f'Ignore this archive:\n{notes}\nWhat is the color of the panel? Reply only with the color.')]
    yield 'history', [(history, ('red',), salt)]
    # Keep the next turn identical across models even if the first answer was wrong.
    prefix = history + [dict(role='assistant', content='red')]
    question = ('Name both colors in order: the color in the first user message, then this color. '
                'Reply only with the two color names.')
    for role, color in [('new_suffix', 'blue'), ('changed_suffix', 'green'), ('known_suffix', 'blue')]:
        label = 'A different request about a panel:' if role == 'known_suffix' else 'Next panel:'
        yield role, [(prefix + [user(label, (color,), question)], ('red', color), salt)]

    def pair(label, colors, scope):
        return [([user(label, colors, 'Reply with the panel colors in order, only the two color names.')],
                 colors, scope)]

    yield 'changed_history', pair('A different history:', ('red', 'blue'), salt)
    for n in range(5):
        yield 'pressure', pair(f'Unrelated session {seed}-{n}', ('yellow', 'green'), secrets.token_hex(16))
    yield 'post_eviction', pair('Return after other sessions:', ('blue', 'red'), salt)
    yield 'post_reload', pair('Return with a new question:', ('red', 'blue'), salt)


def resumed(history, row):
    # A re-rendered assistant boundary may move by a few tokens. The history
    # must cover the old image, while the new image must be outside the hit.
    new_visual = row['image_tokens'] - history['image_tokens']
    return (new_visual > 0 and history['prompt_tokens'] - 16 <= row['cached_tokens']
            <= row['prompt_tokens'] - new_visual)


def snapshot(after=False):
    idle = bp.require_idle(previous_burst=after)
    data = {key: idle.get('vision_embedding_cache_' + key) for key in ('hits', 'misses', 'evictions')}
    data.update(encodes=idle.get('vision_encoder_launches'), pairs=idle.get('vision_encoder_pairs'))
    return data


def wave(pool, role, probes, seed, mode, history=None):
    before = snapshot()
    barrier = threading.Barrier(len(probes), timeout=10)

    def send(item):
        index, (messages, want, salt) = item
        opts = {} if salt is None else {'cache_salt': salt}
        barrier.wait()
        start = time.perf_counter()
        reply = bp.server_call(client.chat, messages, stream=True, timeout=180, max_tokens=32,
                               seed=seed + index, temperature=.7, top_p=.95, top_k=20, **opts)
        end = time.perf_counter()
        row = bench_media.measurements(reply, 0, len(want), history=role in SUFFIXES)
        row.update(request_sha256=bp.digest(messages), seed=seed + index,
                   correct=reply.finish_reason == 'stop' and not reply.tool_calls and correct(reply.content, want))
        return start, end, row

    batch = list(pool.map(send, enumerate(probes)))
    after = snapshot(True)
    counts = {k: after[k] - value if type(value) is int and type(after.get(k)) is int and 0 <= value <= after[k]
              else None for k, value in before.items()}
    starts, ends, rows = zip(*batch)
    overlap = min(ends) - max(starts)
    proven = (confirmed(mode, role, counts) and overlap > 0
              and (role not in SUFFIXES or resumed(history, rows[0]))
              and (role not in ('isolated', 'parallel_isolated') or not any(row['cached_tokens'] for row in rows)))
    return dict(role=role, counters=counts, requests=rows, wall_s=max(ends) - min(starts),
                overlap_s=overlap if len(rows) > 1 else None, confirmed=proven)


def summarize(waves):
    result = {}
    for role in WORK:
        group = [w for w in waves if w['role'] == role]
        rows = [row for w in group for row in w['requests']]
        if not rows:
            continue
        stats = dict(requests=len(rows), correct=sum(row['correct'] for row in rows),
                     confirmed_waves=sum(w['confirmed'] for w in group),
                     p95_wall_s=p95(w['wall_s'] for w in group))
        for key in ('ttft_s', 'prefill_s', 'elapsed_s'):
            values = [row[key] for row in rows]
            stats['median_' + key], stats['p95_' + key] = statistics.median(values), p95(values)
        result[role] = stats
    return result


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('baseline', 'cache', 'packed'), default='cache')
    parser.add_argument('--seed', type=int, default=48921)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--history', action='store_true', help='test partial prefix hits and 4–8-entry eviction')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback service')
    if not 1 <= args.reps <= 64 or not 0 <= args.seed <= 2**31 - 2048:
        parser.error('use 1–64 repetitions and a nonnegative 31-bit seed with room for offsets')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt')
    model, lanes = bp.preflight(2)
    waves = []
    receipt = dict(schema='bench-image-replay-v1', model=client._one_line(model), lanes=lanes, mode=args.mode,
                   seed=args.seed, reps=args.reps, history=args.history, waves=waves, complete=False)
    write_receipt(args.receipt, receipt)
    with ThreadPoolExecutor(2) as pool:
        for rep in range(args.reps):
            seed = args.seed + 32 * rep
            history = None
            for i, (role, probes) in enumerate(history_cases(seed) if args.history else cases(seed)):
                result = wave(pool, role, probes, seed + i * 2, args.mode, history)
                if role == 'history':
                    history = result['requests'][0]
                waves.append(dict(rep=rep, **result))
                print(role, result['counters'], 'confirmed:', result['confirmed'], flush=True)
                write_receipt(args.receipt, receipt)
    passed = all(w['confirmed'] and all(row['correct'] for row in w['requests']) for w in waves)
    receipt.update(complete=True, passed=passed, summary=summarize(waves))
    write_receipt(args.receipt, receipt)
    print(json.dumps(receipt['summary']))
    return client.PASS if passed else client.FAIL


if __name__ == '__main__':
    client.run(main)
