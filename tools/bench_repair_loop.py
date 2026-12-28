#!/usr/bin/env python3
"""Measure synthetic expression repairs in a tool loop on a dedicated native Flare server.

Run once per checkpoint/configuration on an otherwise idle server. Pair receipts by
(case, repetition, seed) and compare successes before comparing resource costs.
This is not SWE-bench, repository execution, or an OMP session.

The receipt counts all attempts in the success denominator, including failed requests.
Token totals are null if any corresponding meter is missing; observed subtotals
are not full costs. Model wall includes failed requests but excludes local grading.
Exit 2 signals discovery or chat request failure, not an incorrect repair.
"""
import json
import math
import os
import random
import re
import secrets
import sys
import time
from collections import Counter
from pathlib import Path

import bench_tasks
import client
from request_policy import EFFORTS, MAX_OUTPUT_TOKENS, wire_reasoning

MAX_TURNS = 6
MAX_TOOL_CALLS = 8
MAX_CALLS_PER_TURN = 3
MAX_ARGUMENT_CHARS = 128
CALL_ID = re.compile(r'[A-Za-z0-9_-]{1,128}')
TOOLS = [
    {'type': 'function', 'function': {'name': name, 'description': description,
     'parameters': {'type': 'object', 'properties': {}, 'additionalProperties': False}}}
    for name, description in (
        ('read_spec', 'Read the required behavior for the assigned function.'),
        ('read_source', 'Read the current buggy function, including its parameter names.'),
        ('read_diagnostic', 'Read one visible failing input with actual and expected results.'),
    )
]
SYSTEM = (
    'Resolve one synthetic regression. Use the read-only tools to get only the evidence you need for the assigned '
    'task. Each tool takes an empty JSON object. Submit the repair in a final message without any tool calls.\n'
    + bench_tasks.EXPRESSION_FORMAT
)
# Hand-picked visible examples, separate from the inputs used by the hidden grader.
# Each entry is (inputs in function order, original result, required result).
DIAGNOSTICS = {
    'window-overlap': ((3, 15, 4, 6), 11, 2),
    'page-start': ((14, 5, 999), 9, 10),
    'ceiling': ((22, 6), 3, 4),
    'wrap-minute': ((1190, 100), 1090, 350),
    'last-chunk': ((12, 6), 0, 6),
    'round-away': ((-14, 4), -3, -4),
    'stride': ((3, 17, 5), 2, 3),
    'byte-offset': ((-4, 13), 0, 9),
    'batches': ((14, 2, 5), 2, 3),
    'rotate': ((-20, 1, 6), 1, 5),
    'leap': ((1800,), 29, 28),
    'symmetric': ((3, 10, 8), 7, 1),
}


def materials(name, case):
    _, source, spec = case.prompt.split('\n\n', 2)
    inputs, actual, expected = DIAGNOSTICS[name]
    return {
        'read_spec': spec.removesuffix(bench_tasks.EXPRESSION_FORMAT).strip(),
        'read_source': source,
        'read_diagnostic': json.dumps({'inputs': dict(zip(case.names, inputs, strict=True)),
                                       'actual': actual, 'expected': expected}),
    }


def tool_messages(calls, evidence):
    assistant_calls, results, ids = [], [], set()
    for call in calls:
        ident, name, args = call['id'], call['name'], call['arguments']
        if (ident is None or not CALL_ID.fullmatch(ident) or ident in ids or name not in evidence
                or len(args) > MAX_ARGUMENT_CHARS):
            return None
        try:
            value = json.loads(args)
        except ValueError:
            return None
        if value != {}:
            return None
        ids.add(ident)
        assistant_calls.append({'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': '{}'}})
        results.append({'role': 'tool', 'tool_call_id': ident, 'name': name, 'content': evidence[name]})
    # Never replay model reasoning or side commentary; only canonical tool proposals enter the history.
    return [{'role': 'assistant', 'content': '', 'tool_calls': assistant_calls}, *results]


def is_timeout(error):
    # The shared transport wraps socket timeouts in ApiError, not a dedicated timeout type.
    # Never classify arbitrary HTTP response text as a local timeout.
    text = str(error)
    return isinstance(error, TimeoutError) or (not isinstance(error, client._HttpError) and (
        text.startswith('timed out after ') or text.endswith((
            ': timed out waiting for the reply', ': timed out while reading the reply',
            ' (TimeoutError): is the server running?'))))


def token_count(value):
    return value if type(value) is int and 0 <= value < (1 << 64) else None


def attempt(name, case, *, model, seed, reasoning, max_tokens, timeout):
    evidence = materials(name, case)
    history = [{'role': 'system', 'content': SYSTEM},
               {'role': 'user', 'content': f'Work order: {name}. Repair the assigned function.'}]
    salt = secrets.token_hex(16)
    options = dict(model=model, seed=seed, cache_salt=salt, max_tokens=max_tokens,
                   tools=TOOLS, tool_choice='auto', timeout=timeout, **reasoning, **bench_tasks.SAMPLING)
    wall, calls, served = 0.0, 0, 0
    completion_observed, total_observed = 0, 0
    completion_turns, total_turns = 0, 0
    for turn in range(1, MAX_TURNS + 1):
        start = time.monotonic()
        try:
            reply = client.chat(history, **options)
        except (client.ApiError, TimeoutError) as error:
            status = 'timeout' if is_timeout(error) else 'request_error'
            break
        finally:
            wall += time.monotonic() - start
        completion = token_count(reply.completion_tokens)
        total = token_count(reply.usage.get('total_tokens')) if isinstance(reply.usage, dict) else None
        if completion is not None:
            completion_turns += 1
            completion_observed += completion
        if total is not None and (completion is None or total >= completion):
            total_turns += 1
            total_observed += total
        proposed = len(reply.tool_calls)
        calls += proposed
        if reply.finish_reason == 'length':
            status = 'truncated'
            break
        if not proposed and reply.finish_reason == 'stop':
            status = 'success' if bench_tasks.grade(case, reply.content) else 'incorrect'
            break
        if not proposed or reply.finish_reason != 'tool_calls':
            status = ('invalid_tool_call' if proposed or reply.finish_reason == 'tool_calls' else 'invalid_finish')
            break
        if calls > MAX_TOOL_CALLS or proposed > MAX_CALLS_PER_TURN:
            status = 'tool_limit'
            break
        # client.Reply flattens calls, so inspect the original types before serving them.
        wire_calls = reply.raw['choices'][0]['message']['tool_calls']
        if any(call.get('type', 'function') != 'function' for call in wire_calls):
            status = 'invalid_tool_call'
            break
        messages = tool_messages(reply.tool_calls, evidence)
        if messages is None:
            status = 'invalid_tool_call'
            break
        if turn == MAX_TURNS:
            status = 'turn_limit'
            break
        served += proposed
        history = [*history, *messages]
    return dict(status=status, success=status == 'success', turns=turn, tool_calls=calls, tool_calls_served=served,
                model_wall_s=wall, completion_tokens=completion_observed if completion_turns == turn else None,
                total_tokens=total_observed if total_turns == turn else None,
                completion_tokens_observed=completion_observed, total_tokens_observed=total_observed,
                completion_tokens_measured_turns=completion_turns, total_tokens_measured_turns=total_turns)


def summarize(rows):
    attempts = len(rows)
    successes = sum(row['success'] for row in rows)
    result = dict(attempts=attempts, successes=successes, success_rate=successes / attempts if attempts else None,
                  outcomes=dict(Counter(row['status'] for row in rows)))
    for key in ('model_wall_s', 'tool_calls', 'tool_calls_served'):
        result[key] = sum(row[key] for row in rows)
        result[key + '_per_success'] = result[key] / successes if successes else None
    for key in ('completion_tokens', 'total_tokens'):
        observed = sum(row[key + '_observed'] for row in rows)
        measured = sum(row[key] is not None for row in rows)
        # A failed or missing meter is not zero cost. Keep its known partial usage separate.
        complete = attempts > 0 and measured == attempts
        result.update({key: observed if complete else None, key + '_observed': observed,
                       key + '_measured_attempts': measured,
                       key + '_per_success': observed / successes if complete and successes else None})
    return result


def run(args, cases, model, reasoning):
    rows = []
    for rep in range(args.reps):
        order = list(cases)
        random.Random(bench_tasks.seeded_value(args.seed, 'order', rep)).shuffle(order)
        for name in order:
            seed = bench_tasks.seeded_value(args.seed, name, rep)
            row = attempt(name, cases[name], model=model, seed=seed, reasoning=reasoning,
                          max_tokens=args.max_tokens, timeout=args.timeout)
            rows.append(dict(case=name, repetition=rep + 1, seed=seed, **row))
    return rows


def main(argv=None):
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='dedicated anonymous loopback HTTP origin (optional /v1)')
    parser.add_argument('--receipt', required=True, type=Path, help='new mode-0600 JSON receipt without transcripts')
    parser.add_argument('--seed', type=int, default=61937, help='root of case/repetition seeds and case order')
    parser.add_argument('--reps', type=int, default=1, help='repeat all 12 cases with new paired seeds')
    parser.add_argument('--effort', choices=EFFORTS, default='xhigh')
    parser.add_argument('--thinking-budget', type=int, help='reasoning cap for each turn (default 2048 unless off)')
    parser.add_argument('--max-tokens', type=int, default=3072, help='total reasoning + answer limit on each turn')
    parser.add_argument('--timeout', type=float, default=150, help='seconds per chat request (default 150)')
    args = parser.parse_args(argv)
    try:
        endpoint = bench_tasks.address(args.url)
    except ValueError:
        parser.error('--url must be direct loopback HTTP without credentials, query, fragment or custom path')
    host, port = endpoint
    origin = f'http://[{host}]:{port}' if ':' in host else f'http://{host}:{port}'
    budget = args.thinking_budget
    if budget is None and args.effort != 'off':
        budget = 2048
    if not 1 <= args.max_tokens <= MAX_OUTPUT_TOKENS or (budget is not None and not 0 < budget < args.max_tokens - 1):
        parser.error('--max-tokens must be positive and leave room for the reasoning close and an answer')
    try:
        reasoning = wire_reasoning(args.effort, budget)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.seed < (1 << 64) or args.reps < 1 or not math.isfinite(args.timeout) or not 0 < args.timeout <= 86400:
        parser.error('--seed must be unsigned 64-bit; --reps and --timeout must be positive (timeout <= 86400 s)')
    try:
        receipt = open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600))
    except OSError:
        parser.error('--receipt must be a new, writable file')
    cases, rows, metadata, error = bench_tasks.repair_cases(), [], None, None
    with receipt:
        try:
            model, metadata = bench_tasks.discover_model(endpoint, args.timeout)
        except (bench_tasks.StreamError, client.ApiError, TimeoutError, ValueError, RecursionError) as exc:
            error = 'model_discovery_timeout' if is_timeout(exc) else 'model_discovery_failed'
        else:
            previous_url = client.API_URL
            try:
                client.API_URL = origin
                with client.using_key(''):
                    rows = run(args, cases, model, reasoning)
            finally:
                client.API_URL = previous_url
        summary = summarize(rows)
        complete = error is None and all(row['status'] not in ('request_error', 'timeout') for row in rows)
        sampling_summary = client.sampling_summary(bench_tasks.SAMPLING, metadata=metadata)
        result = dict(version=1, workload='synthetic-graded-repair-loop', seed=args.seed, cases=list(cases),
                      planned_attempts=len(cases) * args.reps, repetitions=args.reps, effort=args.effort,
                      thinking_token_budget=budget, max_tokens=args.max_tokens,
                      timeout_s=args.timeout, limits=dict(turns=MAX_TURNS, tool_calls=MAX_TOOL_CALLS,
                          tool_calls_per_turn=MAX_CALLS_PER_TURN, argument_chars=MAX_ARGUMENT_CHARS),
                      sampling=bench_tasks.SAMPLING, sampling_summary=sampling_summary,
                      cache_policy='unique-per-conversation', complete=complete, error=error, summary=summary,
                      by_task={name: summarize([row for row in rows if row['case'] == name]) for name in cases}, rows=rows)
        try:
            json.dump(result, receipt, indent=2, allow_nan=False)
            receipt.write('\n')
            receipt.flush()
        except OSError:
            parser.error('could not write the receipt')
    if error:
        print(f'repair loop: {error}', file=sys.stderr)
    print(f"repair loop: {summary['successes']}/{summary['attempts']} solved, "
          f"{summary['tool_calls']} proposed tool calls, {summary['model_wall_s']:.3f} s chat wall")
    return 0 if complete else 2


if __name__ == '__main__':
    sys.exit(main())
