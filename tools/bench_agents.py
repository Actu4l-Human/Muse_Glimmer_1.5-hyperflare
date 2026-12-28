#!/usr/bin/env python3
"""Two streamed requests per synthetic coding case; the edit turn replays fixture calls/results.

Timing validity is independent of output validity and exact grade. Edits are compared by
expression AST, not by execution or semantic equivalence. Nothing returned by the model
is executed, replayed, or written. Optional /metrics deltas are process-wide: use an
otherwise idle server. No bearer credentials are sent. The receipt path must not exist.
"""
import ast
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import warnings
from pathlib import Path
from urllib.parse import urlsplit

if __name__ == '__main__':
    sys.dont_write_bytecode = True
    if sys.argv[1:2] == ['--tasks']:
        import bench_tasks

        sys.exit(bench_tasks.main(sys.argv[2:]))

import client
from quality_cases import parse_json, same, tool_def

VERSION = 1
TOOLS = [tool_def(name, description, {k: {'type': t} for k, t in fields.items()}, list(fields))
         for name, description, fields in (
             ('read_file', 'Read an inclusive line range from a fixture file.', dict(path='string', start='integer', end='integer')),
             ('find_symbol', 'Locate a definition and show its source in a fixture file.', dict(path='string', symbol='string')),
             ('test_report', 'Retrieve a previously recorded test failure without running tests.', dict(suite='string', case='string')))]
for tool in TOOLS:
    tool['function']['strict'] = True
    tool['function']['parameters']['additionalProperties'] = False
SHAPES = {t['function']['name']: t['function']['parameters']['properties'] for t in TOOLS}
TYPES = {'string': str, 'integer': int}


def fixture(i, rng):
    k, ticket = rng.randrange(3, 10), f'{i + 1}-{rng.randrange(1000, 9999)}'
    kind = ('span', 'fallback', 'tags', 'stock')[i % 4]
    if kind == 'span':
        source = 'def span(start, stop):\n    """Size of the half-open item window."""\n    return stop - start'
        requirement = ('Clamp negative window lengths to zero. Replace the return expression with a max call '
                       'whose first argument is zero and whose second argument is the original difference.')
        edit, probes = 'max(0, stop - start)', [[k, 1], [1, k + 1], [k, k], [-k, 0]]
        outputs, lookup, report = [0, k, 0, k], 'read_file', None
    elif kind == 'fallback':
        source = 'def resolve(value, default):\n    """Use the configured value whenever present."""\n    return value or default'
        requirement = ('Replace the return expression with a conditional expression testing whether value is None. '
                       'In that case use default; otherwise keep value, even when it is falsy.')
        edit, probes = 'default if value is None else value', [[None, k], [0, k], ['', k], [False, k]]
        outputs, lookup, report = [k, 0, '', False], 'find_symbol', None
    elif kind == 'tags':
        source = 'def tags(raw):\n    """Parse a comma-separated filter list."""\n    return raw.split(",")'
        requirement = ('Replace the return expression with a list comprehension over raw.split(","), using part as the '
                       'loop variable. Strip then lowercase each part; filter on the truthiness of the stripped part. '
                       'Preserve order and duplicates.')
        edit = '[part.strip().lower() for part in raw.split(",") if part.strip()]'
        probes, outputs = [[f'A{k} , , B'], [' '], ['Blue,BLUE,green,']], [[f'a{k}', 'b'], [], ['blue', 'blue', 'green']]
        lookup, report = 'read_file', 'A list containing a whitespace-only field unexpectedly retained an empty tag.'
    else:
        source = 'def add_quantity(totals, name, qty):\n    updated = totals.copy()\n    updated[name] = qty\n    return updated'
        requirement = ('Replace the right-hand side of updated[name] = qty. Get the old quantity with updated.get '
                       'and a zero default, then add qty to that result. Do not change the copy or return statements.')
        edit = 'updated.get(name, 0) + qty'
        probes = [[{'nut': k}, 'nut', 2], [{}, 'bolt', k], [{'nut': k, 'bolt': 1}, 'nut', -k]]
        outputs, lookup, report = [{'nut': k + 2}, {'bolt': k}, {'nut': 0, 'bolt': 1}], 'find_symbol', 'A second shipment replaced the earlier quantity instead of adding to it.'
    path = f'fixture/{kind}_{ticket.replace("-", "_")}.py'
    symbol = source.split('(', 1)[0].removeprefix('def ')
    args = dict(path=path, start=5, end=5 + source.count('\n')) if lookup == 'read_file' else dict(path=path, symbol=symbol)
    inspect = (f'Read only lines {args["start"]}–{args["end"]} of {path}.' if lookup == 'read_file'
               else f'Look up the definition of {symbol} in {path} by symbol, not by line range.')
    calls, results = [(lookup, args)], [f'{path}, line 5:\n{source}']
    if report:
        inspect += f' Also fetch the recorded test report for suite {kind}_regression, case issue-{ticket}.'
        calls.append(('test_report', dict(suite=f'{kind}_regression', case=f'issue-{ticket}')))
        results.append(report)
    messages = [{'role': 'system', 'content': 'You are a coding assistant working on a small synthetic repository.'},
                {'role': 'user', 'content': f'Issue {ticket}: {requirement} First gather only the requested evidence. {inspect} '
                                            'Make the tool calls now; do not propose the edit until results arrive.'}]
    ids = [f'call_fixture_{j}' for j in range(len(calls))]
    replay = [{'role': 'assistant', 'tool_calls': [
        {'id': id_, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
        for id_, (name, args) in zip(ids, calls)]},
        *[{'role': 'tool', 'tool_call_id': id_, 'content': result} for id_, result in zip(ids, results)],
        {'role': 'user', 'content': f'Make the requested single-expression edit. Predict the full return value for each '
                                   f'argument list in order (JSON notation): {json.dumps(probes)}. '
                                   'Return only one JSON object with keys "replacement" (a Python expression string) '
                                   'and "regression_outputs" (array). No extra calls or Markdown.'}]
    return kind, messages, replay, calls, {'replacement': edit, 'regression_outputs': outputs}


def grade_tools(reply, want):
    if reply.finish_reason != 'tool_calls' or not reply.tool_calls:
        return False, 'no-complete-call'
    got, ids = [], set()
    for call in reply.tool_calls:
        name, args, id_ = call['name'], call['arguments'], call['id']
        if name not in SHAPES or not id_ or id_ in ids:
            return False, 'bad-call-identity'
        ids.add(id_)
        try:
            value = parse_json(args)
        except ValueError:
            return False, 'bad-arguments-json'
        shape = SHAPES[name]
        if type(value) is not dict or value.keys() != shape.keys() or any(
                type(value[k]) is not TYPES[field['type']] for k, field in shape.items()):
            return False, 'bad-arguments-shape'
        got.append((name, value))
    if sorted(n for n, _ in got) != sorted(n for n, _ in want):
        return True, 'wrong-tools'
    return True, None if same(dict(got), dict(want)) else 'wrong-arguments'


def grade_edit(reply, want):
    if reply.finish_reason != 'stop' or reply.tool_calls:
        return False, 'no-complete-edit'
    try:
        got = parse_json(reply.content)
    except ValueError:
        return False, 'bad-edit-json'
    outputs = got.get('regression_outputs') if type(got) is dict else None
    replacement = got.get('replacement') if type(got) is dict else None
    if (type(replacement) is not str or len(replacement) > 1024 or type(outputs) is not list
            or got.keys() != want.keys() or len(outputs) != len(want['regression_outputs'])
            or any(type(g) is not type(w) for g, w in zip(outputs, want['regression_outputs']))):
        return False, 'bad-edit-shape'

    def expression(text):
        with warnings.catch_warnings():
            warnings.simplefilter('error', SyntaxWarning)
            warnings.simplefilter('error', DeprecationWarning)
            return ast.dump(ast.parse(text.strip(), mode='eval'))
    try:
        edit = expression(replacement)
    except (SyntaxError, SyntaxWarning, DeprecationWarning, ValueError, RecursionError):
        return False, 'bad-edit-expression'
    exact = edit == expression(want['replacement']) and same(outputs, want['regression_outputs'])
    return True, None if exact else 'wrong-edit'


def number(value):
    try:
        return value if type(value) in (int, float) and 0 <= value and math.isfinite(value) else None
    except OverflowError:
        return None


def timing(reply):
    prompt, output, cached = reply.prompt_tokens, reply.usage.get('completion_tokens'), reply.cached_tokens
    prompt = prompt if type(prompt) is int and prompt > 0 else None
    output = output if type(output) is int and output > 0 else None
    wall, first = number(reply.seconds), number(reply.first_token_s)
    valid = bool(prompt and output and wall and first is not None and first <= wall)
    return dict(valid=valid, prompt_tokens=prompt, completion_tokens=output,
                cached_tokens=cached if prompt is not None and cached is not None and 0 <= cached <= prompt else None,
                wall_s=wall, first_delta_s=first, prefill_s=number(reply.prefill_seconds),
                server_decode_tps=number(reply.timings.get('predicted_per_second')))


COUNTERS = {'rounds': 'rounds', 'wide_rounds': 'rounds', 'offered_drafts': 'offered_drafts', 'accepted_drafts': 'accepted_drafts'}


def counters():
    try:
        text = client.response_bytes('/metrics?format=prometheus', timeout=10).decode()
    except (client.ApiError, UnicodeError, OSError):
        return {}
    out = {}
    for line in text.splitlines():
        declared = re.fullmatch(r'# TYPE flare_speculative_(rounds|offered_drafts|accepted_drafts)_total counter', line)
        if declared:
            out.setdefault(declared[1], {})
        sample = re.fullmatch(r'flare_speculative_(rounds|offered_drafts|accepted_drafts)_total'
                              r'\{batch="([0-9]+)",width="([0-9]+)"\} ([0-9]{1,20})', line)
        if sample:
            out.setdefault(sample[1], {})[(sample[2], int(sample[3]))] = int(sample[4])
    return out


def counter_delta(before, after):
    out = dict.fromkeys(COUNTERS)
    for label, key in COUNTERS.items():
        a, b = before.get(key), after.get(key)
        if a is not None and b is not None and all(b.get(k, -1) >= v for k, v in a.items()):
            out[label] = sum(v - a.get(k, 0) for k, v in b.items() if label != 'wide_rounds' or k[1] > 1)
    return out


SAMPLING = dict(temperature=0.7, top_p=0.95, top_k=20)


def run_cases(args, rows):
    client.model_id()  # Preflight discovery is outside timed chat requests.
    rng = random.Random(args.seed)
    tools = TOOLS
    if args.auto_tools:
        tools = [dict(tool, function=dict(tool['function'], strict=False)) for tool in TOOLS]
    for i in range(args.cases):
        kind, messages, replay, calls, edit = fixture(i, rng)
        for phase, history, budget, choice, grade, want in (
            ('tools', messages, 256, 'auto' if args.auto_tools else 'required', grade_tools, calls),
            ('edit_replay', messages + replay, 384, 'none', grade_edit, edit),
        ):
            request = dict(messages=history, max_tokens=budget, **SAMPLING,
                           seed=rng.getrandbits(32), thinking=False, stream=True,
                           tools=tools if phase == 'tools' else TOOLS,
                           tool_choice=choice, parallel_tool_calls=len(calls) > 1)
            # Fixture generation and both seeds still advance. Never replace
            # a failed sample or condition a replay on the generated answer.
            if 2 * i + int(phase == 'edit_replay') < args.skip_turns:
                continue
            row = dict(case=i + 1, kind=kind, phase=phase, seed=request['seed'],
                       request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest())
            rows.append(row)
            before = counters() if args.metrics else None
            try:
                reply = client.chat(timeout=150, **request)
            except client.ApiError:
                row['error'] = 'request-failed'
                if not args.continue_on_error:
                    raise
                continue
            after = counters() if args.metrics else None
            valid, reason = grade(reply, want)
            finish = reply.finish_reason if reply.finish_reason in ('stop', 'tool_calls', 'length', 'content_filter') else 'other'
            row.update(finish=finish, valid=valid, exact=valid and reason is None, reason=reason, timing=timing(reply),
                       metrics=counter_delta(before, after) if args.metrics else None)


def phase_stats(rows):
    """Keep complete timings even for wrong answers; never substitute missing rates with zero."""
    result = {}
    for name in ('tools', 'edit_replay'):
        group = [r for r in rows if r['phase'] == name]
        timed = [r['timing'] for r in group if r.get('timing', {}).get('valid')]
        rates = [t['server_decode_tps'] for t in timed if t['server_decode_tps']]
        result[name] = dict(timed=len(timed), exact=sum(bool(r.get('exact')) for r in group), total=len(group),
                            median_wall_s=statistics.median(t['wall_s'] for t in timed) if timed else None,
                            median_decode_tps=statistics.median(rates) if rates and len(rates) == len(timed) else None)
    return result


def main(argv=None):
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--cases', type=int, default=16)
    parser.add_argument('--seed', type=int, default=61937)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--metrics', action='store_true', help='sample native process-wide speculative counters around each turn')
    parser.add_argument('--auto-tools', action='store_true',
                        help='allow non-strict automatic tool selection; still require exact names and arguments to pass')
    parser.add_argument('--skip-turns', type=int, default=0,
                        help='resume at the next unsent turn with the same seed and case count; use a new receipt')
    parser.add_argument('--continue-on-error', action='store_true',
                        help='attempt remaining independent turns after a failed request; never retry it; still exit 2')
    args = parser.parse_args(argv)
    if args.cases < 1 or args.seed < 0:
        parser.error('--cases must be positive and --seed nonnegative')
    if not 0 <= args.skip_turns < 2 * args.cases:
        parser.error('--skip-turns must leave at least one turn')
    client.API_URL = client.normalize_api_url(args.url)
    if not client._is_loopback(urlsplit(client.API_URL).hostname):
        parser.error('use a dedicated loopback Flare endpoint')
    rows, failed = [], False
    try:
        with open(args.receipt, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as file, \
                client.using_key(''):
            try:
                run_cases(args, rows)
            except client.ApiError:
                failed = True
            errors = sum('error' in row for row in rows)
            failed = failed or bool(errors)
            summary = dict(phases=phase_stats(rows), timed_turns=sum(bool(r.get('timing', {}).get('valid')) for r in rows),
                           valid_turns=sum(bool(r.get('valid')) for r in rows), exact_turns=sum(bool(r.get('exact')) for r in rows))
            json.dump(dict(version=VERSION, workload='synthetic-agent-replay', seed=args.seed, cases=args.cases,
                           skipped_turns=args.skip_turns, failed_requests=errors, auto_tools=args.auto_tools,
                           sampling_summary=client.sampling_summary(SAMPLING, metadata=client.model_sampling()),
                           complete=not failed, error='request-failed' if failed else None, metrics_enabled=args.metrics,
                           summary=summary, rows=rows), file, indent=2, allow_nan=False)
            file.write('\n')
    except OSError:
        raise client.ApiError('could not write receipt (path must be new and writable)') from None
    print(f"agent replay: {'request failed' if failed else 'complete'}, "
          f"{summary['timed_turns']} timed, {summary['valid_turns']} valid, {summary['exact_turns']} exact / "
          f"{2 * args.cases - args.skip_turns} turns" + (f", {args.skip_turns} skipped" if args.skip_turns else ''))
    if not failed:
        for name, phase in summary['phases'].items():
            wall, rate = phase['median_wall_s'], phase['median_decode_tps']
            print(f"{name}: {phase['exact']}/{phase['total']} exact, {phase['timed']} timed"
                  + (f", median {wall:.3f} s" if wall is not None else "")
                  + (f", median {rate:.2f} decode tok/s" if rate is not None else ""))
    return 2 if failed else 0


if __name__ == '__main__':
    client.run(main)
