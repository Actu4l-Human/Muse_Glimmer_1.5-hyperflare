#!/usr/bin/env python3
"""Compare native Flare thinking tiers on fixed synthetic tasks or pinned public subsets over loopback HTTP.

Coding answers are restricted integer expressions graded on hidden inputs, not
literal edits. No returned code is compiled, run, replayed or written. Receipts
contain case IDs, hashes, controls, grades and measurements, never model text.
"""
import argparse
import ast
import hashlib
import ipaddress
import itertools
import json
import math
import operator
import os
import random
import statistics
import sys
import time
import uuid
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import client

TIERS = {'off': 'none', 'low': 'low', 'high': 'high', 'xhigh': 'xhigh'}
SUITES = ('coding', 'reasoning', 'instruction')
SAMPLING = {'temperature': 0.7, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0,
            'repetition_penalty': 1.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0}
CHAT = '/v1/chat/completions'
MAX_OUTPUT_BYTES = 4 * 1024 * 1024
MAX_EXPRESSION = 1024
MAX_INTEGER = (1 << 63) - 1


@dataclass(frozen=True)
class Case:
    suite: str
    prompt: str
    expected: object = None
    names: tuple = ()
    samples: object = None
    grader: Callable | None = None


EXPRESSION_FORMAT = '''Replace only the right-hand-side expression. Reply with a JSON object with one key,
"expression", whose string value is the replacement Python expression. No Markdown. Use only parameters,
integer/bool literals, + - * // % comparisons, and/or/not, conditional expressions and min, max or abs.
No imports, statements, containers, attributes or subscripts. Keep integer magnitudes below 2**63.'''


def window_samples():
    edges = (-7, -3, 0, 1, 4, 11)
    windows = tuple(itertools.combinations_with_replacement(edges, 2))
    for (start, end), (lo, hi) in itertools.product(windows, repeat=2):
        expected = sum(start <= point < end and lo <= point < hi for point in range(-7, 11))
        yield (start, end, lo, hi), expected
    yield (10**12, 10**12 + 700, 10**12 - 17, 10**12 + 250), 250


def page_samples():
    for total, size, requested in itertools.product(
        (0, 1, 2, 3, 7, 8, 9, 24, 25, 26, 100), (1, 2, 3, 8, 10, 29), (-51, -1, 0, 1, 2, 8, 9, 24, 25, 26, 100, 997)
    ):
        starts = range(0, total, size)
        expected = max((start for start in starts if start <= requested), default=0)
        yield (total, size, requested), expected
    yield (2**50 + 3, 8, 2**51), 2**50


CASES = {
    'window-overlap': Case('coding', '''Fix the regression in this function:

def covered(start, end, lo, hi):
    return max(0, end - lo)

covered returns the size of the intersection of the two half-open intervals [start,end) and [lo,hi).
All endpoints are integers, can be negative, and start <= end and lo <= hi. Touching or empty intervals yield zero.
''' + EXPRESSION_FORMAT, names=('start', 'end', 'lo', 'hi'), samples=window_samples),
    'page-start': Case('coding', '''Fix the regression in this function:

def page_start(total, size, requested):
    return min(requested, total - size)

An integer requested row offset must snap down to the start of its page (pages start at 0, size, 2*size, ...).
Clamp requests below zero to the first page and requests at or beyond total to the start of the last existing page,
including when that last page is partial. An empty collection returns 0. total >= 0 and size > 0; all inputs are integers.
''' + EXPRESSION_FORMAT, names=('total', 'size', 'requested'), samples=page_samples),
    'digit-lock': Case('reasoning', '''A lock accepts six-digit codes made from distinct digits chosen from 0 through 7.
The first digit cannot be zero, exactly two of the six digits must be odd, and the number formed by the last two digits
must be divisible by four (a leading zero is allowed in those two digits). If both 7 and 2 appear, 7 must come before 2.
How many codes are accepted? Return only a JSON object {"count": integer}; no explanation or Markdown.''',
                       {'count': 1008}),
    'interval-plan': Case('reasoning', '''Select exactly three of these jobs (ID, start, end, score):
A 0 3 8; B 2 5 11; C 3 6 10; D 5 8 12; E 6 9 13; F 8 11 14; G 9 12 15; H 11 13 8.
Jobs cannot overlap, but a job may start exactly when another ends. The first selected job must be A or B,
and F may only be selected if B is also selected. Maximize total score. Return only a JSON object with keys
"jobs" (list of IDs in time order) and "score" (integer). No explanation or Markdown.''',
                           {'jobs': ['B', 'E', 'G'], 'score': 39}),
    'release-notice': Case('instruction', '''Format this synthetic release handoff as exactly three plain-text lines.
Line 1 is SHIP if and only if all required checks are green, otherwise HOLD. Line 2 is "risks: " followed by
failed required check IDs in alphabetical order, comma-space separated, or "none". Line 3 is "next: " followed
by the owner of the earliest failed required check (or the release lead if none fail). Preserve case exactly.
Do not include optional checks, commentary, Markdown, or blank lines.
Release lead: Priya. Checks (ID, required?, result, time, owner):
ui no fail 09:00 Lee; db yes fail 09:13 Sal; docs yes pass 09:01 Priya; auth yes fail 09:08 Mira; perf no fail 09:05 Jules.''',
                           'HOLD\nrisks: auth, db\nnext: Mira'),
    'inventory-release': Case('instruction', '''Convert these synthetic records (id, region, status, tags, contact) into a public list.
Only include records with status ready that do not have the embargo tag. Sort by region alphabetically, then ID
numerically ascending (IDs are integers). Each entry must have exactly two keys: id (integer) and region (original string).
Do not include contacts, tags, status, extra keys, surrounding prose, or Markdown. Reply with the JSON array only.
11 west ready beta Rae; 4 east hold beta Ana; 7 east ready embargo Sol; 21 east ready beta Ken;
3 east ready public Kim; 2 west ready public Ari; 5 west ready embargo Jon.''',
                              [{'id': 3, 'region': 'east'}, {'id': 21, 'region': 'east'},
                               {'id': 2, 'region': 'west'}, {'id': 11, 'region': 'west'}]),
}


def repair_cases():
    """Additional opt-in integer edits, graded on boundary inputs rather than strings."""
    import calendar
    from decimal import Decimal, ROUND_HALF_UP

    cases = {name: case for name, case in CASES.items() if case.suite == 'coding'}

    def add(name, function, args, broken, requirement, domains, oracle):
        def samples():
            for values in itertools.product(*domains):
                yield values, oracle(*values)
        prompt = (f'Fix the regression in this integer function:\n\ndef {function}({args}):\n    return {broken}\n\n'
                  f'{requirement}\n{EXPRESSION_FORMAT}')
        cases[name] = Case('coding', prompt, names=tuple(args.split(', ')), samples=samples)

    signed = (-105, -60, -17, -8, -3, -1, 0, 1, 2, 5, 11, 19, 128)
    sizes = (1, 2, 3, 4, 7, 10, 16, 29)
    counts = (0, 1, 2, 3, 5, 9, 16, 24, 29, 41)
    minutes = (0, 1, 5, 60, 143, 720, 1439)
    add('ceiling', 'ceil_ratio', 'n, d', 'n // d',
        'Return the mathematical ceiling of n divided by d. n may be negative and d is positive.',
        (signed, sizes), lambda n, d: math.ceil(Decimal(n) / d))
    add('wrap-minute', 'minutes_until', 'now, target', 'abs(target - now)',
        'Both inputs are minutes since midnight, 0 through 1439. Return minutes forward to target, '
        'crossing midnight when necessary. Return zero when equal.',
        (minutes, minutes), lambda n, t: t - n if t >= n else 1440 + t - n)
    add('last-chunk', 'final_size', 'n, size', 'n % size',
        'Split n >= 0 items into consecutive chunks of positive size. Return the length of the last '
        'nonempty chunk, or zero if there are no items.',
        (counts, sizes), lambda n, s: len(range(n)[(n - 1) // s * s:]))
    add('round-away', 'nearest', 'n, d', '(n + d // 2) // d',
        'Round n/d to the nearest integer, rounding exact halves away from zero. d > 0 and n can be negative.',
        (signed, sizes), lambda n, d: int((Decimal(n) / d).to_integral_value(rounding=ROUND_HALF_UP)))
    add('stride', 'num_steps', 'start, stop, step', '(stop - start) // step',
        'Return the length of range(start, stop, step) for positive step and arbitrary integers start and stop.',
        (signed, signed, sizes), lambda a, b, s: len(range(a, b, s)))
    add('byte-offset', 'slice_start', 'i, n', 'max(0, min(n, i))',
        'Return the normalized start offset of bytes[i:] for a buffer of length n >= 0. Negative offsets '
        'count from the end; out-of-bounds starts clamp, as for Python slices.',
        (signed, counts), lambda i, n: slice(i, None).indices(n)[0])
    add('batches', 'new_batches', 'items, spare, width', 'max(0, items - spare) // width',
        'Use spare existing slots first. Return the minimum number of additional batches of width > 0 '
        'needed for all items. items and spare are nonnegative.',
        (counts, counts, sizes), lambda n, s, w: len(range(s, n, w)))
    add('rotate', 'new_index', 'index, shift, width', 'abs(index + shift) % width',
        'Advance index by shift positions around a circular buffer of positive width. Both index and shift '
        'may be negative and span multiple revolutions. Return the zero-based index.',
        (signed, signed, sizes), lambda i, s, w: divmod(i + s, w)[1])
    add('leap', 'days_in_february', 'year', '29 if year % 4 == 0 else 28',
        'Return the number of days in February for Gregorian years 1 through 9999.',
        ((1, 4, 100, 400, 1200, 1700, 1900, 1996, 2000, 2011, 2100, 2400, 9999),),
        lambda y: calendar.monthrange(y, 2)[1])
    add('symmetric', 'ring_distance', 'a, b, size', 'abs(a - b)',
        'Return the shortest distance in whole steps in either direction between two coordinates on a '
        'ring of size > 0. Both coordinates can be negative or exceed the circumference.',
        (signed, signed, sizes), lambda a, b, s: min(abs((a % s) - (b % s) + k * s) for k in (-1, 0, 1)))
    return cases


# Interpret only an explicitly bounded integer language, never Python bytecode.
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
CALLS = {'min': min, 'max': max, 'abs': abs}


def bounded_int(value):
    if abs(value) > MAX_INTEGER:
        raise ValueError
    return value


def validate_expr(tree, names):
    """Validate all branches, including ones no fixture reaches."""
    for i, node in enumerate(ast.walk(tree), 1):
        if i > 128:
            raise ValueError
        kind = type(node)
        if kind is ast.Constant and type(node.value) in (int, bool):
            bounded_int(node.value)
        elif kind is ast.Name and node.id in names + tuple(CALLS):
            continue
        elif kind is ast.Call and (type(node.func) is ast.Name and node.func.id in CALLS and not node.keywords
                                   and (len(node.args) == 1 if node.func.id == 'abs' else 2 <= len(node.args) <= 8)):
            continue
        elif kind in (ast.BinOp, ast.UnaryOp, ast.IfExp, ast.Compare, ast.BoolOp, ast.Load,
                      ast.And, ast.Or) or kind in BINARY or kind in UNARY or kind in COMPARE:
            continue
        else:
            raise ValueError
    # Function names are allowed only in the callee position, not as values.
    callees = {node.func for node in ast.walk(tree) if type(node) is ast.Call}
    if any(type(node) is ast.Name and node.id not in names and node not in callees for node in ast.walk(tree)):
        raise ValueError


def evaluate(node, values):
    kind = type(node)
    if kind is ast.Name:
        return values[node.id]
    if kind is ast.Constant:
        return node.value
    if kind is ast.BinOp:
        return bounded_int(BINARY[type(node.op)](evaluate(node.left, values), evaluate(node.right, values)))
    if kind is ast.UnaryOp:
        return UNARY[type(node.op)](evaluate(node.operand, values))
    if kind is ast.IfExp:
        return evaluate(node.body if evaluate(node.test, values) else node.orelse, values)
    if kind is ast.Compare:
        left = evaluate(node.left, values)
        for op, child in zip(node.ops, node.comparators):
            right = evaluate(child, values)
            if not COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if kind is ast.BoolOp:
        conjunction = type(node.op) is ast.And
        for child in node.values:
            value = evaluate(child, values)
            if bool(value) != conjunction:
                break
        return value
    # The tree was already validated; the callee is a name in CALLS.
    return CALLS[node.func.id](*(evaluate(arg, values) for arg in node.args))


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def same(value, expected):
    if type(value) is not type(expected):
        return False
    if isinstance(expected, list):
        return len(value) == len(expected) and all(same(a, b) for a, b in zip(value, expected))
    if isinstance(expected, dict):
        return value.keys() == expected.keys() and all(same(value[k], v) for k, v in expected.items())
    return value == expected


def grade(case, text):
    if not text.strip():
        return False
    if case.grader is not None:
        try:
            return case.grader(text, []) is None
        except (ValueError, RecursionError):
            return False
    if len(text) > 8192:
        return False
    if isinstance(case.expected, str):
        return text.removesuffix('\n') == case.expected
    try:
        answer = json.loads(text, object_pairs_hook=unique_object)
        if case.samples is None:
            return same(answer, case.expected)
        if not isinstance(answer, dict) or answer.keys() != {'expression'}:
            return False
        expression = answer['expression']
        if not isinstance(expression, str) or not 0 < len(expression) <= MAX_EXPRESSION:
            return False
        # Python's parser can emit warnings quoting untrusted source text.
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', SyntaxWarning)
            warnings.simplefilter('ignore', DeprecationWarning)
            tree = ast.parse(expression.strip(), mode='eval').body
        validate_expr(tree, case.names)
        for inputs, expected in case.samples():
            value = evaluate(tree, dict(zip(case.names, inputs)))
            if type(value) is not int or value != expected:
                return False
        return True
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return False


def address(url):
    if (not all(33 <= ord(c) <= 126 for c in url) or any(c in url for c in '@?#%\\')):
        raise ValueError
    parts = urlsplit(url)
    host, port = parts.hostname, parts.port
    if (parts.scheme != 'http' or not host or port == 0 or parts.netloc.endswith(':')
            or parts.path not in ('', '/', '/v1', '/v1/')):
        raise ValueError
    # Do not resolve localhost through DNS or let HTTP consult proxies or redirects.
    ip = ipaddress.ip_address('127.0.0.1' if host == 'localhost' else host)
    literal = f'[{host}]' if ip.version == 6 else host
    if not ip.is_loopback or parts.netloc.lower() != literal + (f':{port}' if port is not None else ''):
        raise ValueError
    return str(ip), port or 80


def request(endpoint, path, body, timeout):
    host, port = endpoint
    origin = f'http://[{host}]:{port}' if ':' in host else f'http://{host}:{port}'
    return client._open(path, body, timeout, url=origin, anonymous=True, status_only=True)


def open_chat(endpoint, body, timeout):
    return request(endpoint, CHAT, body, timeout)


def discover_model(endpoint, timeout):
    with request(endpoint, '/v1/models', None, timeout) as response:
        if response.status != 200:
            raise StreamError('model-discovery-http')
        raw = b''.join(client._chunks('/v1/models', response, client.JSON_LIMIT, response.deadline))
        value = object_or_empty(json.loads(raw)).get('data')
        if not isinstance(value, list) or len(value) != 1:
            raise StreamError('model-discovery-ambiguous')
        model = object_or_empty(value[0]).get('id')
        if not isinstance(model, str) or not model.strip() or len(model) > 1024:
            raise StreamError('model-discovery-invalid')
        return model, value[0].get('flare')


class StreamError(ValueError):
    pass


def object_or_empty(value):
    return value if isinstance(value, dict) else {}


def count(value, upper=(1 << 64) - 1):
    return value if type(value) is int and 0 <= value <= upper else None


def usage_fields(row, usage):
    details = object_or_empty(usage.get('completion_tokens_details'))
    completion = count(usage.get('completion_tokens'))
    prompt = count(usage.get('prompt_tokens'))
    upper = completion if completion is not None else (1 << 64) - 1
    row.update(prompt_tokens=prompt, completion_tokens=completion,
               reasoning_tokens=count(details.get('reasoning_tokens'), upper),
               visible_tokens=count(details.get('visible_tokens'), upper),
               cached_tokens=count(object_or_empty(usage.get('prompt_tokens_details')).get('cached_tokens'),
                                   prompt if prompt is not None else (1 << 64) - 1))


def attempt(endpoint, body, case, timeout, tokenizer):
    start = time.monotonic()
    finish, error, usage, status = None, None, {}, None
    first_native, first_text, first_visible = None, None, None
    visible, reasoning, text_bytes = [], [], 0
    try:
        with open_chat(endpoint, body, timeout) as response:
            if response.status != 200:
                status = response.status
                raise StreamError('http-error')
            for event in client.stream_events(CHAT, response):
                seen_at = time.monotonic() - start
                if isinstance(event.get('usage'), dict):
                    usage = event['usage']
                choices = event.get('choices', [])
                if choices == []:
                    continue
                if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict) or finish is not None:
                    raise StreamError('invalid-stream')
                choice = choices[0]
                if type(choice.get('index')) is not int or choice['index'] != 0:
                    raise StreamError('invalid-stream')
                delta = choice.get('delta')
                if delta is None:
                    delta = {}
                if not isinstance(delta, dict):
                    raise StreamError('invalid-stream')
                answer = delta.get('content')
                thought = delta.get('reasoning_content') or delta.get('reasoning')
                if any(value is not None and not isinstance(value, str) for value in (answer, thought)):
                    raise StreamError('invalid-stream')
                token_ids = choice.get('token_ids')
                if first_native is None and isinstance(token_ids, list) and token_ids and type(token_ids[0]) is int:
                    first_native = seen_at
                if first_text is None and (answer or thought):
                    first_text = seen_at
                if first_visible is None and answer and answer.strip():
                    first_visible = seen_at
                if answer:
                    text_bytes += len(answer.encode('utf-8'))
                    visible.append(answer)
                if thought:
                    text_bytes += len(thought.encode('utf-8'))
                    if tokenizer is not None:
                        reasoning.append(thought)
                if text_bytes > MAX_OUTPUT_BYTES:
                    raise StreamError('output-too-large')
                reason = choice.get('finish_reason')
                if reason is not None:
                    finish = reason if reason in ('stop', 'length', 'content_filter', 'tool_calls') else 'other'
            if finish not in ('stop', 'length'):
                raise StreamError('unexpected-finish')
    except StreamError as exc:
        error = str(exc)
    except client._HttpError as exc:
        error, status = 'http-error', exc.status
    except client.ApiError:
        if time.monotonic() - start >= timeout:
            error = 'timeout'
        else:
            error = 'stream-incomplete' if finish is not None else 'transport-or-stream-error'
    except (UnicodeError, ValueError, RecursionError):
        error = 'invalid-stream'
    wall = time.monotonic() - start
    answer = ''.join(visible)
    row = dict(wall_s=wall, ttft_s=first_native if first_native is not None else first_text,
               ttft_source='native-token-event' if first_native is not None else 'stream-text' if first_text is not None else None,
               first_visible_s=first_visible, finish=finish, empty=first_visible is None, truncated=finish == 'length',
               error=error, http_status=status, correct=error is None and finish == 'stop' and grade(case, answer))
    usage_fields(row, usage)
    # Re-encoded counts describe text only, not the sampled token IDs (e.g. EOS/control tokens).
    row.update(visible_reencoded_tokens=None, reasoning_reencoded_tokens=None, tokenizer_failed=False)
    if tokenizer is not None:
        for kind, text in (('visible', answer if visible or error is None else None),
                           ('reasoning', ''.join(reasoning) if reasoning else None)):
            if text is not None:
                try:
                    row[f'{kind}_reencoded_tokens'] = len(tokenizer.encode(text, add_special_tokens=False).ids)
                except Exception:  # The Rust binding uses a generic Exception and may include input text.
                    row['tokenizer_failed'] = True
    return row


def summarize(rows):
    wall = sum(row['wall_s'] for row in rows)
    correct = sum(row['correct'] for row in rows)
    result = dict(attempts=len(rows), correct=correct, incorrect=len(rows) - correct,
                  failures=sum(row['error'] is not None for row in rows), empty=sum(row['empty'] for row in rows),
                  truncated=sum(row['truncated'] for row in rows), total_attempt_wall_s=wall,
                  tokenizer_failures=sum(bool(row.get('tokenizer_failed')) for row in rows),
                  cached_attempts=sum((row.get('cached_tokens') or 0) > 0 for row in rows),
                  seconds_per_correct=wall / correct if correct else None)
    for key in ('wall_s', 'ttft_s', 'first_visible_s', 'completion_tokens', 'reasoning_tokens', 'visible_tokens',
                'reasoning_reencoded_tokens', 'visible_reencoded_tokens'):
        samples = [row[key] for row in rows if row.get(key) is not None]
        result['median_' + key] = statistics.median(samples) if samples else None
        result[key + '_samples'] = len(samples)
    result['ttft_sources'] = {source: sum(row.get('ttft_source') == source for row in rows)
                              for source in ('native-token-event', 'stream-text')}
    return result


def prompt_digest(case):
    return hashlib.sha256(case.prompt.encode()).hexdigest()


def seeded_value(seed, label, rep):
    digest = hashlib.sha256(f'{seed}:{label}:{rep}'.encode()).digest()
    return int.from_bytes(digest[:4], 'big')


def run(args, endpoint, cases, budgets, model, tokenizer, registry):
    rows = []
    namespace = uuid.uuid4().hex  # Keep timings cold even for repeated invocations with the same seed.
    start = time.monotonic()
    for rep in range(args.reps):
        order = list(registry)
        random.Random(seeded_value(args.seed, 'order', rep)).shuffle(order)
        for position, name in enumerate(order):
            if name not in cases:
                continue
            case = registry[name]
            seed = seeded_value(args.seed, name, rep)
            digest = prompt_digest(case)
            # Rotate on the full suite before subsetting: matched cells keep the same generation settings.
            tiers = tuple(TIERS)
            offset = (position + rep) % len(tiers)
            for tier in tiers[offset:] + tiers[:offset]:
                if tier not in budgets:
                    continue
                budget = budgets[tier]
                body = dict(model=model, messages=[{'role': 'user', 'content': case.prompt}],
                            max_tokens=args.max_tokens, stream=True, stream_options={'include_usage': True},
                            return_token_ids=True, seed=seed, cache_salt=f'bench-tasks:{namespace}:{rep}:{name}:{tier}',
                            reasoning_effort=TIERS[tier], chat_template_kwargs={'enable_thinking': tier != 'off'}, **SAMPLING)
                if budget is not None:
                    body['thinking_token_budget'] = budget
                row = attempt(endpoint, body, case, args.timeout, tokenizer)
                rows.append(dict(case=name, suite=case.suite, tier=tier, repetition=rep + 1, seed=seed,
                                 prompt_sha256=digest, thinking_token_budget=budget, **row))
    wall = time.monotonic() - start
    tiers = {}
    for tier in budgets:
        group = [r for r in rows if r['tier'] == tier]
        tiers[tier] = summarize(group)
        tiers[tier]['suites'] = {suite: summarize([r for r in group if r['suite'] == suite])
                                 for suite in sorted({r['suite'] for r in group})}
    return rows, tiers, wall


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, epilog=(
        'Default: 6 tasks (two per suite) × 4 thinking tiers = 24 sequential requests. Use an idle native Flare server. '
        'TTFT uses native token events (stream-text fallback); first visible ignores role headers and whitespace. '
        'Timing includes failed attempts; a per-attempt HTTP/stream error exits 2 after writing the receipt. '
        'Sampling controls are requested settings; use the same core sampling ranges on each server. '
        'Use a trusted checkpoint tokenizer.json to re-encode emitted text locally, without network access.'))
    p.add_argument('--url', required=True, help='direct loopback HTTP origin, optionally with /v1')
    p.add_argument('--model', help='served model ID; default discovers exactly one model from /v1/models')
    p.add_argument('--receipt', type=Path, required=True, help='new mode-0600 JSON report, no prompt or reply text')
    p.add_argument('--public', type=Path, metavar='DIR',
                   help='instead use academic_cases.py’s 36 verified GSM8K, MATH-500 and IFEval cases (no downloads)')
    p.add_argument('--suite', choices=('all', *SUITES, 'repairs', 'gsm8k', 'math-500', 'ifeval'), default='all',
                   help='repairs selects 12 functional code edits; all uses the six core cases or all --public cases')
    p.add_argument('--case', action='append', help='restrict to these task IDs (repeatable)')
    p.add_argument('--tiers', default=','.join(TIERS), help='comma-separated subset of off,low,high,xhigh')
    p.add_argument('--low-budget', type=int, default=128)
    p.add_argument('--high-budget', type=int, default=512)
    p.add_argument('--xhigh-budget', type=int, default=2048)
    p.add_argument('--max-tokens', type=int, default=3072, help='same total reasoning + answer token limit for every request')
    p.add_argument('--seed', type=int, default=61937, help='fixed root seed for case ordering and matched generation')
    p.add_argument('--reps', type=int, default=1, help='repeat the matched matrix, with a new fixed seed per case/repetition')
    p.add_argument('--timeout', type=float, default=150, help='seconds per HTTP request, including streaming')
    p.add_argument('--tokenizer', type=Path, help='optional matching local tokenizer.json; requires Python tokenizers')
    args = p.parse_args(argv)
    try:
        endpoint = address(args.url)
    except ValueError:
        p.error('--url must be direct loopback HTTP without credentials, query, fragment or custom path')
    tiers = args.tiers.split(',')
    if len(set(tiers)) != len(tiers) or any(tier not in TIERS for tier in tiers):
        p.error('--tiers must list distinct values from off,low,high,xhigh')
    budgets = {tier: None if tier == 'off' else getattr(args, tier + '_budget') for tier in TIERS if tier in tiers}
    active = [budget for budget in budgets.values() if budget is not None]
    if (not 1 <= args.max_tokens < (1 << 31) or active != sorted(set(active))
            or any(not 0 < budget < args.max_tokens - 1 for budget in active)):
        p.error('selected thinking budgets must be positive, strictly ascending and leave room for a close and answer')
    if not 0 <= args.seed < (1 << 64) or args.reps < 1 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 86400:
        p.error('--seed must be an unsigned 64-bit integer; --reps and --timeout must be positive (timeout <= 86400 s)')
    if args.suite == 'repairs' and args.public:
        p.error('repairs cannot be combined with --public')
    registry = repair_cases() if args.suite == 'repairs' else CASES
    if args.public:
        import academic_cases
        try:
            registry = {c.id: Case(c.category, c.messages[0]['content'], grader=c.grade)
                        for c in academic_cases.cases(args.public)}
        except client.ApiError as exc:
            p.error(str(exc))
    selected = set(args.case or ())
    cases = [name for name, case in registry.items() if (args.suite in ('all', 'repairs') or case.suite == args.suite)
             and (not selected or name in selected)]
    if not cases or selected - set(cases):
        p.error('--case and --suite must select compatible cases')
    tokenizer = None
    if args.tokenizer is not None:
        try:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(args.tokenizer))
            tokenizer.no_truncation()
            tokenizer.no_padding()
        except Exception:
            p.error('cannot load local tokenizer.json with Python tokenizers')

    try:
        receipt = open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600))
    except OSError:
        p.error('--receipt must be a new, writable file')
    error = None
    wall, rows, summary = None, [], {}
    metadata = None
    with receipt:
        try:
            model, metadata = (args.model, None) if args.model else discover_model(endpoint, args.timeout)
        except StreamError as exc:
            error = str(exc)
        except client._HttpError as exc:
            error = f'model-discovery-http-{exc.status}'
        except (client.ApiError, ValueError, RecursionError):
            error = 'model-discovery-failed'
        else:
            rows, summary, wall = run(args, endpoint, cases, budgets, model, tokenizer, registry)
        workload = 'academic-subsets' if args.public else 'synthetic-graded-tasks'
        result = dict(version=1, workload=workload, seed=args.seed, cases=cases, repetitions=args.reps,
                      max_tokens=args.max_tokens, thinking_token_budgets=budgets, sampling=SAMPLING, timeout_s=args.timeout,
                      sampling_summary=client.sampling_summary(SAMPLING, metadata=metadata),
                      cache_policy='unique-per-attempt', local_tokenizer=tokenizer is not None, wall_s=wall,
                      complete=error is None and all(row['error'] is None for row in rows), error=error,
                      summary=summary, rows=rows)
        try:
            json.dump(result, receipt, indent=2, allow_nan=False)
            receipt.write('\n')
            receipt.flush()
        except OSError:
            p.error('could not write the receipt')
    if error:
        print(f'graded tasks: {error}', file=sys.stderr)
    for tier, stats in summary.items():
        seconds = stats['seconds_per_correct']
        rate = f'{seconds:.3f} s/correct' if seconds is not None else 'n/a s/correct'
        print(f"{tier}: {stats['correct']}/{stats['attempts']} correct, {stats['failures']} request failures, "
              f"{stats['empty']} empty, {stats['truncated']} truncated, {rate}, "
              f"{stats['total_attempt_wall_s']:.3f} s total requests")
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    sys.exit(main())
