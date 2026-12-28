#!/usr/bin/env python3
"""Replay the same synthetic conversation with full history or ephemeral HTTP response IDs.

Only the root is stored; sibling requests never inherit each other's questions.
Use --mode stateless on 0.7.5. The live 0.7.7 comparison checks GET, DELETE,
non-retention and deleted-parent errors. The receipt contains no prompts, replies or IDs.
"""
import argparse
import json
import random
import re
import secrets
import statistics
import time
from pathlib import Path
from urllib.parse import urlsplit

import bench
import client
from receipts import write_receipt


PATH = '/v1/responses'


def response_id(reply):
    value = reply.get('id')
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,256}', value):
        raise client.ApiError('invalid response ID')
    return value


def text(reply):
    return ''.join(part['text'] for item in reply['output'] if item['type'] == 'message'
                   for part in item['content'] if part['type'] == 'output_text')


def measure(reply, seconds, size, expected):
    usage = reply['usage']
    prompt, output = usage['input_tokens'], usage['output_tokens']
    cached = (usage.get('input_tokens_details') or {}).get('cached_tokens')
    if (any(type(n) is not int for n in (prompt, output, cached)) or prompt <= 0
            or output < 0 or not 0 <= cached <= prompt):
        raise client.ApiError('invalid response token counts')
    return dict(wall_s=seconds, input_tokens=prompt, cached_tokens=cached, output_tokens=output,
                request_bytes=size, correct=reply['status'] == 'completed' and text(reply).strip() == expected)


def _expect_missing(fn, status):
    try:
        fn()
    except client.ApiError as e:
        if getattr(e, 'status', None) == status:
            return
        raise
    raise client.ApiError('unexpectedly recovered a response that should not be stored')


def trial(mode, seed, prompt, questions):
    stored = mode == 'chained'
    rows = []
    base = dict(model=client.model_id(), max_output_tokens=24, reasoning={'effort': 'none'},
                temperature=0.7, cache_salt=f'responses-{mode}-{seed}-{secrets.token_hex(8)}')

    def send(body):
        size = len(json.dumps(body, allow_nan=False).encode())
        start = time.perf_counter()
        reply = client.post_json(PATH, body, 90)
        return reply, time.perf_counter() - start, size

    first = dict(role='user', content=prompt)
    body = dict(base, input=[first], seed=seed)
    if stored:
        body['store'] = True
    root, elapsed, size = send(body)
    parent = response_id(root) if stored else None
    try:
        rows.append(measure(root, elapsed, size, 'OK'))
        if rows[0]['cached_tokens']:
            raise client.ApiError('root already cached; use a fresh seed or restart the server')
        if stored:
            saved = client.get_json(f'{PATH}/{parent}')
            if not root.get('store') or saved.get('id') != parent or saved.get('output') != root['output']:
                raise client.ApiError('stored response differs from the returned response')
        for i, (question, expected) in enumerate(questions, 1):
            message = dict(role='user', content=question)
            if stored:
                body = dict(base, input=[message], previous_response_id=parent, store=False, seed=seed + i)
            else:
                body = dict(base, input=[first, dict(role='assistant', content=text(root)), message], seed=seed + i)
            reply, elapsed, size = send(body)
            rows.append(measure(reply, elapsed, size, expected))
            if stored:
                if reply.get('previous_response_id') != parent or reply.get('store') is not False:
                    raise client.ApiError('server did not honor the requested response chain')
                branch = response_id(reply)
                _expect_missing(lambda: client.get_json(f'{PATH}/{branch}'), 404)
    finally:
        if stored:
            result = client.delete_response(parent)
            if (result.get('object') != 'response.deleted' or result.get('id') != parent
                    or result.get('deleted') is not True):
                raise client.ApiError('response deletion not confirmed')
    if stored:
        _expect_missing(lambda: client.get_json(f'{PATH}/{parent}'), 404)
        _expect_missing(lambda: client.post_json(PATH, dict(base, previous_response_id=parent, input='OK'), 30), 400)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('both', 'stateless', 'chained'), default='both')
    parser.add_argument('--reps', type=int, default=4)
    parser.add_argument('--seed', type=int, default=15873)
    parser.add_argument('--receipt', type=Path)
    args = parser.parse_args()
    if not 1 <= args.reps <= 32 or not 0 <= args.seed < 2**31 - 40:
        parser.error('use 1–32 repetitions and a nonnegative 31-bit seed')
    if urlsplit(client.endpoint()).hostname not in ('127.0.0.1', '::1'):
        parser.error('requires a dedicated numeric loopback API_URL')
    modes = ['stateless', 'chained'] if args.mode == 'both' else [args.mode]
    results = {mode: [] for mode in modes}
    model = client.model_id()
    for i in range(args.reps):
        seed = args.seed + i
        values = dict(zip(('BLUE', 'RED', 'GREEN', 'YELLOW'), random.Random(seed).sample(range(10000, 99999), 4)))
        prompt = (bench.prose(12000, seed) + '\nReference codes: ' + json.dumps(values)
                  + '. Remember the codes. For now answer with just OK.')
        questions = [(f'What was the {color} code? Reply with only the digits.', str(code))
                     for color, code in values.items()]
        for mode in modes:
            results[mode].append(trial(mode, seed, prompt, questions))
        modes.reverse()
    summary = {}
    for mode, trials in results.items():
        rows = [row for group in trials for row in group[1:]]
        summary[mode] = dict(roots_correct=sum(g[0]['correct'] for g in trials), branches=len(rows),
                             exact=sum(r['correct'] for r in rows), median_branch_s=statistics.median(r['wall_s'] for r in rows),
                             branch_bytes=sum(r['request_bytes'] for r in rows),
                             cached_fraction=sum(r['cached_tokens'] for r in rows) / sum(r['input_tokens'] for r in rows),
                             generation_wall_s=sum(r['wall_s'] for group in trials for r in group))
    if args.receipt:
        write_receipt(args.receipt, dict(model=model, seed=args.seed, trials=results, summary=summary))
    print(json.dumps(summary, indent=2))
    return int(any(s['exact'] != s['branches'] or s['roots_correct'] != args.reps for s in summary.values()))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (client.ApiError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f'Could not verify response replay ({type(exc).__name__})')
        raise SystemExit(2)
