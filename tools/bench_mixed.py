#!/usr/bin/env python3
"""Replay prepared text, images, clips and PDFs on an idle native loopback Flare server.

full: the published 504-request four/eight-client schedule. screen: 128 eight-client
requests. context: cold and warm 128K, 256K and ~980K multimodal lookups on a
1M server. Media conversion is outside timed intervals. Receipts contain no content.
"""
import hashlib
import json
import math
import random
import secrets
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import bench
import bench_media
import bench_prefill
import client
import media_cases
from receipts import write_receipt


TEXT = (
    'Write a Python heap sort demonstration with a docstring and tests.',
    'Explain convex and concave lenses with examples from everyday life.',
    'Implement a queue using two stacks with TypeScript and explain runtime complexity.',
    'Write an engaging short narrative about a museum opening a maritime exhibition.',
    'Implement a binary search tree lookup and insert in modern C++ with tests.',
    'Explain how wind forms and how weather stations measure it.',
    'Create a Go function to merge two sorted lists with tests and full comments.',
    'Describe the history of the telegraph and the impact on communication.',
)
PANELS = {
    'full': (6, (4, 8), ('media', 'mixed', 'long', 'text', 'stills', 'scans', 'clips')),
    'screen': (4, (8,), ('media', 'mixed', 'text', 'stills')),
}
KINDS = {'stills': 'image', 'clips': 'video', 'scans': 'pdf'}
SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20)


def schedule(panel, seed):
    reps, lanes, modes = PANELS[panel]
    for rep in range(reps):
        order = [(mode, index, n) for index, mode in enumerate(modes) for n in lanes]
        random.Random(seed + rep).shuffle(order)
        for mode, index, n in order:
            yield rep, mode, index, n


def fixtures(seed):
    prepared = []
    for case in media_cases.cases(seed):
        if case.name == 'pdf-page-codes':  # This PDF is text-only in auto mode.
            continue
        mode = 'scene' if case.kind == 'video' else 'auto'
        parts = bench_media.prepare(case, mode, 8)
        prepared.append((case, parts, hashlib.sha256(case.data).hexdigest()))
    return prepared


def text(value):
    return {'type': 'text', 'text': value}


def inputs(rep, mode, index, n, media, seed):
    choices = [m for m in media if m[0].kind == KINDS[mode]] if mode in KINDS else media
    for lane in range(n):
        tag = f'Input {seed * 1000000 + index * 100000 + rep * 1000 + n * 10 + lane:010d}.\n'
        sample = seed + rep * 41 + lane
        if mode == 'text' or (mode in ('mixed', 'long') and lane % 2 == 0):
            question = TEXT[(lane + rep) % len(TEXT)]
            if mode == 'long':
                question = (bench.prose(8000, sample) + '\n\nWrite a long coherent story based on the passage, '
                            'using a small selection of the phrases.')
            content = tag + question
            yield content, None, hashlib.sha256(content.encode()).hexdigest(), sample
        else:
            position = rep + lane if mode in KINDS else rep * n + lane
            case, parts, sha = choices[position % len(choices)]
            yield [text(tag), *parts, text('\n' + case.question)], case, sha, sample


def ask(messages, limit, seed, timeout=300, *, salt=None):
    scope = {} if salt is None else {'cache_salt': salt}
    return bench_prefill.server_call(client.chat, messages, max_tokens=limit, seed=seed, timeout=timeout,
                                     stream=True, **SAMPLING, **scope)


def burst(pool, group, rep, mode, n, *, salt=None):
    started = None

    def release():
        nonlocal started
        started = time.perf_counter()

    gate = threading.Barrier(n, timeout=20, action=release)

    def one(item):
        lane, (body, case, digest, sample) = item
        images = sum(part['type'] == 'image_url' for part in body) if case else 0
        messages = [dict(role='user', content=body)]
        gate.wait()
        submitted = time.perf_counter()
        reply = ask(messages, 96 if case else 192, sample, salt=salt)
        finished = time.perf_counter()
        row = bench_media.measurements(reply, 0, images)
        if (type(row['output_tokens']) is not int or row['output_tokens'] <= 0 or bool(case) != bool(images)
                or reply.finish_reason not in ('stop', 'length') or not reply.content or client.degenerate(reply.content)):
            raise client.ApiError('incomplete reply or inconsistent multimodal token accounting')
        exact = None if case is None else (reply.finish_reason == 'stop' and not reply.tool_calls
                                           and case.correct(reply.content))
        row.update(case=case.name if case else 'text', lane=lane, seed=sample, source_hash=digest,
                   exact=exact, finish=reply.finish_reason, elapsed_s=finished - started)
        row['ttft_s'] += submitted - started
        return row

    rows = list(pool.map(one, enumerate(group)))
    return dict(task=mode, rep=rep, n=n, wall_s=max(r['elapsed_s'] for r in rows), rows=rows,
                correct=sum(r['exact'] is True for r in rows), graded=sum(r['exact'] is not None for r in rows))


def aggregate(bursts):
    for task, n in sorted({(b['task'], b['n']) for b in bursts}):
        selected = [b for b in bursts if b['task'] == task and b['n'] == n]
        first = [r['ttft_s'] for b in selected for r in b['rows']]
        yield dict(task=task, clients=n, requests=len(first), correct=sum(b['correct'] for b in selected),
                   graded=sum(b['graded'] for b in selected), p50_s=statistics.median(first),
                   p95_s=sorted(first)[math.ceil(len(first) * .95) - 1],
                   req_s=statistics.median(n / b['wall_s'] for b in selected),
                   tok_s=statistics.median(sum(r['output_tokens'] for r in b['rows']) / b['wall_s'] for b in selected))


def context_input(size, seed):
    codes = [str(i) for i in random.Random(seed).sample(range(10000, 99999), 3)]
    words = bench.prose(round(size * 1000 / .786), seed).split(' ')
    for key, pos, code in zip(('ORBIT', 'LAKE', 'CANOPY'), (.052, .51, .945), codes):
        words[int(len(words) * pos)] = f'\n\nDirectory entry {key}: the unlock code is {code}.\n\n'
    page = next(media_cases.cases(seed, ('pdf',)))
    image = next(media_cases.cases(seed, ('image',)))
    question = ('Find the unlock codes for CANOPY, ORBIT and LAKE in that order. Then include the CODE printed on '
                'document page 2. Then include the color of the leftmost shape in the picture. '
                'Reply with only the requested values, comma separated.')
    body = [text(f'Record batch {seed}.\n'), *bench_media.prepare(page, 'auto', 8), text('\n' + ' '.join(words) + '\n'),
            *bench_media.prepare(image, 'low', 8), text('\n' + question)]
    return [dict(role='user', content=body)], [codes[2], codes[0], codes[1], page.expected[1], image.expected[0]]


def grade_context(answer, finish, expected):
    parts = [s.strip() for s in answer.strip().removesuffix('.').casefold().split(',')]
    hits = [i < len(parts) and value.casefold() == parts[i] for i, value in enumerate(expected)]
    return hits, all(hits) and len(parts) == len(expected) and finish == 'stop'


def context_row(reply, size, previous, expected):
    prompt, cached = reply.prompt_tokens, reply.cached_tokens
    if (type(prompt) is not int or abs(prompt - size * 1000) > 4096 or type(cached) is not int
            or not 0 <= cached <= prompt or (previous is None and cached > 64)
            or (previous is not None and previous != prompt) or not reply.first_token_s
            or reply.prefill_seconds is None or not reply.content or reply.finish_reason not in ('stop', 'length')):
        raise client.ApiError('incomplete or mismatched context evidence; use a fresh server')
    hits, exact = grade_context(reply.content, reply.finish_reason, expected)
    return dict(nominal_k=size, mode='cold' if previous is None else 'replay', prompt_tokens=prompt,
                cached_tokens=cached, ttft_s=reply.first_token_s, prefill_s=reply.prefill_seconds,
                elapsed_s=reply.seconds, hits=hits, exact=exact and not reply.tool_calls)


def run_context(seed):
    # Keep the historical seed offsets when selecting three sizes from the old eight-size sweep.
    for size, offset in ((128, 2), (256, 3), (980, 7)):
        messages, expected = context_input(size, seed + offset)
        digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
        previous = None
        for _ in range(2):
            reply = ask(messages, 96, seed + offset, timeout=1200)
            row = context_row(reply, size, previous, expected)
            previous = row['prompt_tokens']
            yield dict(row, request_sha256=digest, seed=seed + offset)


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--panel', choices=(*PANELS, 'context'), required=True)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--shared-namespace', action='store_true',
                        help='one fresh, explicit cache salt across this trusted synthetic full/screen panel')
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback Flare server')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt path')
    context = args.panel == 'context'
    if context and args.shared_namespace:
        parser.error('--shared-namespace applies to full and screen only')
    seed = args.seed if args.seed is not None else (72295 if context else 9308)
    if not 0 <= seed < 2**31 - 1000:
        parser.error('seed must be a nonnegative 31-bit number with room for offsets')
    model, lanes = bench_prefill.preflight(1 if context else 8)
    rows = []
    receipt = dict(schema='flare-mixed-v1', panel=args.panel, seed=seed, model=model, lanes=lanes,
                   sampling_summary=client.sampling_summary(SAMPLING, metadata=client.model_sampling(model, lookup=True)),
                   complete=False, rows=rows)
    write_receipt(args.receipt, receipt)
    if context:
        if (client.window() or 0) < 984096:
            raise client.ApiError('context panel requires a 1M server; use --context 1048576')
        for row in run_context(seed):
            rows.append(row)
            print(row['mode'], row['prompt_tokens'], row['cached_tokens'], f"{row['ttft_s']:.3f}s", row['hits'], flush=True)
            write_receipt(args.receipt, receipt)
        passed = all(r['exact'] for r in rows)
    else:
        prepared = [fixtures(seed + i) for i in range(PANELS[args.panel][0])]
        ask([dict(role='user', content='Give three properties of copper.')], 96, 1)
        salt = secrets.token_hex(16) if args.shared_namespace else None
        receipt['shared_namespace'] = args.shared_namespace
        before = bench_prefill.require_idle(previous_burst=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            for rep, mode, index, n in schedule(args.panel, seed):
                group = list(inputs(rep, mode, index, n, prepared[rep], seed))
                rows.append(burst(pool, group, rep, mode, n, salt=salt))
        after = bench_prefill.require_idle(previous_burst=True)
        receipt['server_counter_deltas'] = bench_prefill.metric_deltas(before, after)
        receipt.update(summary=list(aggregate(rows)), total_burst_s=sum(b['wall_s'] for b in rows))
        print(json.dumps(receipt['summary'], indent=2))
        passed = all(b['correct'] == b['graded'] for b in rows)
    receipt.update(complete=True, passed=passed)
    write_receipt(args.receipt, receipt)
    return client.PASS if passed else client.FAIL


if __name__ == '__main__':
    client.run(main)
