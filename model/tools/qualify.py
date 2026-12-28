"""Run synthetic task-level qualification against a loopback serving endpoint."""
import argparse
import ast
from dataclasses import dataclass, field
import json
import operator
import os
from pathlib import Path
import random
import re
import sys

from glimmer_checkpoint import TARGET
from glimmer_client import Client, ClientError, EFFORTS, safe_row
from numerical import NUMERICAL_MODES, TARGET_PROFILES
from glimmer_receipts import write_receipt
import sampling_policy


SUITE = 'glimmer-behavior-v2'
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}
DEFAULT_SIZES = (1024, 8192, 32768)
QUICK_SIZES = (512,)
MAX_SIZE = 262144
MAX_RESULTS = 2048
PROFILES = ('unspecified', 'native', 'speculative')
POSITIONS = ('start', 'middle', 'end')


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    kind: str
    answer: object
    options: dict = field(default_factory=dict)
    size: int | None = None


def read_json(source):
    def object_from_pairs(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError('duplicate JSON key')
        return values

    def reject_constant(_):
        raise ValueError('invalid JSON numeric constant')

    return json.loads(source, object_pairs_hook=object_from_pairs, parse_constant=reject_constant)


def answer_object(source):
    if not isinstance(source, str) or len(source) > 8192:
        return {}
    try:
        result = read_json(source)
    except (ValueError, RecursionError):
        return {}
    return result if isinstance(result, dict) else {}


def object_checks(actual, expected):
    return {'fields': actual.keys() == expected.keys(), **{
        key: type(actual.get(key)) is type(want) and actual[key] == want
        for key, want in expected.items()
    }}


_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
                ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CODE_FENCE = re.compile(r'```(?:python|py)?\s*\n(.*?)\n```', re.DOTALL)


def integer_formula(output):
    """Parse a bounded single-return integer DSL; never compile or execute model code."""
    if len(output) > 2048:
        raise ValueError('formula too long')
    source = output.strip()
    fence = _CODE_FENCE.fullmatch(source)
    if fence:
        source = fence[1]
    tree = ast.parse(source, mode='exec')
    if sum(1 for _ in ast.walk(tree)) > 96 or len(tree.body) != 1:
        raise ValueError('expected one small function')
    fn = tree.body[0]
    if not isinstance(fn, ast.FunctionDef) or fn.name != 'score' or fn.decorator_list or fn.returns \
            or fn.type_params or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return):
        raise ValueError('expected a plain score function returning one expression')
    args = fn.args
    if (args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg
            or len(args.args) != 1 or args.args[0].arg != 'n' or args.args[0].annotation):
        raise ValueError('expected score(n)')

    def interpret(node):
        # Build only our own integer operations and predicates. Validate both branches,
        # including ones that none of the grading inputs would reach.
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1 << 32:
            return lambda n: node.value
        if isinstance(node, ast.Name) and node.id == 'n':
            return lambda n: n
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            op, value = _UNARY[type(node.op)], interpret(node.operand)
            return lambda n: op(value(n))
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            op = _ARITHMETIC[type(node.op)]
            left, right = interpret(node.left), interpret(node.right)

            def binary(n):
                result = op(left(n), right(n))
                if result.bit_length() > 128:
                    raise ValueError('integer operation exceeds bound')
                return result

            return binary
        if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare):
            test = node.test
            if len(test.ops) == 1 and type(test.ops[0]) in _COMPARISONS:
                op = _COMPARISONS[type(test.ops[0])]
                left, right = interpret(test.left), interpret(test.comparators[0])
                yes, no = interpret(node.body), interpret(node.orelse)
                return lambda n: yes(n) if op(left(n), right(n)) else no(n)
        raise ValueError('unsupported formula syntax')

    return interpret(fn.body[0].value)


def grade(case, reply):
    content, calls = reply['content'], reply['tool_calls']
    if case.kind == 'tool':
        call = calls[0] if len(calls) == 1 and isinstance(calls[0], dict) else {}
        function = call.get('function')
        if not isinstance(function, dict):
            function = {}
        return {'single_call': call.get('type') == 'function' and isinstance(call.get('id'), str)
                and bool(call['id'].strip()), 'tool_name': function.get('name') == 'reserve_room',
                'tool_finish': reply['finish'] == 'tool_calls',
                **object_checks(answer_object(function.get('arguments')), case.answer)}
    checks = {'no_tool_calls': not calls, 'stop_finish': reply['finish'] == 'stop'}
    if case.kind in ('json', 'retrieval', 'chain'):
        fields = object_checks(answer_object(content), case.answer)
        if case.kind == 'retrieval':
            for position, key in zip(POSITIONS, case.options['keys_by_position']):
                checks[position] = fields.pop(key)
        checks.update(fields)
    elif case.kind == 'code':
        try:
            formula = integer_formula(content)
        except (ValueError, SyntaxError, RecursionError):
            checks.update(safe_formula=False, correct_values=False)
        else:
            checks['safe_formula'] = True
            try:
                checks['correct_values'] = all(formula(n) == want for n, want in case.answer)
            except (ValueError, ArithmeticError):
                checks['correct_values'] = False
    else:
        checks['exact'] = content.strip() == case.answer
    return checks


def schema(properties):
    return {'type': 'object', 'properties': {k: {'type': v} for k, v in properties.items()},
            'required': list(properties), 'additionalProperties': False}


def station_case(backend):
    response = {'station': 'Kestrel', 'count': 4, 'ready': False}
    prompt = ('Kestrel station has four crates but is not ready. Reply only with a JSON object '
              'with keys station (string), count (integer), and ready (boolean).')
    if backend != 'hyperflare':
        return Case('plain-json', prompt, 'json', response)
    options = {'response_format': {'type': 'json_schema', 'json_schema': {
        'name': 'status', 'strict': True, 'schema': schema({'station': 'string', 'count': 'integer',
                                                           'ready': 'boolean'})}}}
    return Case('schema', prompt, 'json', response, options)


def make_cases(seed, sizes, *, quick, backend):
    rng = random.Random(seed)
    divisor, factor, offset, deduction = (rng.randrange(3, 8), rng.randrange(3, 9),
                                          rng.randrange(2, 10), rng.randrange(2, 20))
    inputs = (*range(-40, 41), *(rng.randrange(-100_000, 100_001) for _ in range(12)),
              -1_000_001, -1_000_000, 1_000_000, 1_000_001)
    expected = [(n, factor * n + offset if n % divisor == 0 else n*n - deduction) for n in inputs]
    nonce = f'LANTERN-{rng.randrange(10000, 99999)}'
    first, second = rng.randrange(13, 27), rng.randrange(9, 17)
    cases = [
        Case('exact', f'Reply with exactly {nonce} and nothing else.', 'exact', nonce),
        Case('arithmetic', f'A shop packs {first} trays with {second} buns per tray. 17 buns are sold, '
             'then 9 are made. How many buns remain? Reply only with the integer.',
             'exact', str(first * second - 17 + 9)),
        Case('code', 'Write just a Python function named score taking one integer n. Use one return '
             'expression with an inline if/else; do not use calls, imports, annotations or assignments. '
             f'For n divisible by {divisor}, return {factor} times n plus {offset}; otherwise return '
             f'n squared minus {deduction}. Use n*n for squaring. The expression must work for '
             'negative, zero and positive inputs. Return no example calls.',
             'code', expected),
    ]
    if not quick:
        cases.append(Case('calendar-math', 'A 72-minute event starts at 23:38. At what time does it '
                          'end, on a 24-hour clock? Reply only with HH:MM.', 'exact', '00:50'))
    cases.append(station_case(backend))
    if backend == 'hyperflare':
        # Flare 0.7.7 rejects strict:true for Glimmer's ATEM syntax. Require the named
        # function and validate the complete argument object in grade() instead.
        cases.append(Case('named-tool', 'Use the room tool to reserve a room in Oslo for three '
                          'nights, with a quiet room requested.', 'tool',
                          {'city': 'Oslo', 'nights': 3, 'quiet': True}, {
                              'tools': [{'type': 'function', 'function': {'name': 'reserve_room',
                                         'description': 'Reserve lodging for the given city and nights.',
                                         'parameters': schema({'city': 'string',
                                         'nights': 'integer', 'quiet': 'boolean'})}}],
                              'tool_choice': {'type': 'function', 'function': {'name': 'reserve_room'}},
                              'parallel_tool_calls': False,
                          }))
    for size in sizes:
        for style in ('literal', 'paraphrased'):
            records, decoys, clues, codes = retrieval_keys(rng, style)
            # Randomize question order without revealing the answer positions by key name.
            keys = ('a', 'b', 'c')
            indices = rng.sample(range(3), 3)
            # Never ask in ledger order; there are also near matches with in-format codes.
            if indices == [0, 1, 2]:
                indices.reverse()
            question = 'Return only one JSON object with keys a, b, c, and these values: '
            question += '; '.join(f'{key}: {clues[i]}' for key, i in zip(keys, indices)) + '.'
            cases.append(Case(f'retrieval-{style}-{size}', question, 'retrieval',
                              {key: codes[i] for key, i in zip(keys, indices)},
                              {'records': records, 'decoys': decoys, 'codes': frozenset(codes),
                               'keys_by_position': tuple(keys[indices.index(i)] for i in range(3)),
                               'filler_seed': rng.getrandbits(63)}, size))
        if not quick:
            cases.append(chain_case(rng, size))
    return cases


def chain_case(rng, size):
    # Follow a ticket to two different lots, then aggregate their quantities.
    tickets = rng.sample(range(1000, 10000), 2)
    lots = rng.sample(range(10000, 100000), 4)
    counts = rng.sample(range(12, 90), 4)
    routes = [f'Ticket T{tickets[i]} covers lots L{lots[2*i]} and L{lots[2*i+1]}.' for i in range(2)]
    entries = [f'Lot L{lot} contains {count} units.' for lot, count in zip(lots, counts)]
    target = rng.randrange(2)
    pairs = [(routes[i], *entries[2*i:2*i+2]) for i in range(2)]
    # Shuffle the two chains independently; decoys can precede the relevant ticket.
    records, decoys = (rng.sample(pair, 3) for pair in (pairs[target], pairs[1-target]))
    prompt = (f'Which two lots does ticket T{tickets[target]} cover, and how many units are in those lots combined? '
              'Reply only with a JSON object with string fields first and second (lot IDs including L, sorted '
              'ascending), and integer field total.')
    first, second = sorted(lots[2*target:2*target+2])
    return Case(f'chain-{size}', prompt, 'chain',
                {'first': f'L{first}', 'second': f'L{second}', 'total': sum(counts[2*target:2*target+2])},
                {'records': records, 'decoys': decoys, 'codes': (), 'filler_seed': rng.getrandbits(63)}, size)


def retrieval_keys(rng, style):
    codes = [f'R{n:06d}' for n in rng.sample(range(1_000_000), 6)]
    if style == 'literal':
        labels = ('cedar-bridge', 'granite-market', 'marsh-depot')
        other = ('cedar-railing', 'granite-kitchen', 'marsh-shed')
        notes = tuple(f'Task {label}' for label in (*labels, *other))
        clues = [f'verification code for task {label}' for label in labels]
    else:
        notes = ('Crew moved rescued seedlings into a heated glasshouse before dawn',
                 'The baker donated the unsold loaves to the homeless shelter after closing',
                 'The flood-damaged manuscript was frozen to stop mold growth',
                 'Crew moved young shrubs into a cool shade tent to limit wilting',
                 'The baker gave unsold cakes to the animal rescue next door',
                 'The archivist dried the flooded newspaper under a lamp')
        clues = ('verification code for relocating young plants to a warm greenhouse',
                 'verification code for giving surplus bread to a refuge for people without housing',
                 'verification code for preventing fungus on a waterlogged document using cold')
    records = tuple(f'{note}; the clerk assigned verification code {code}.' for note, code in zip(notes, codes))
    return records[:3], records[3:], clues, codes[:3]


def user_message(text):
    return [{'role': 'user', 'content': text}]


def retrieval_messages(case, num_lines):
    rng = random.Random(case.options['filler_seed'])
    # Percentiles refer to distractor rows; measure the entire prepared prompt with
    # /tokenize rather than claiming exact token offsets for the inserted records.
    lines = []
    records = {}
    for percent, text in zip((1, 5, 9, 3, 4, 8), (*case.options['records'], *case.options['decoys'])):
        records.setdefault(num_lines * percent // 10, []).append(text)
    for i in range(num_lines + 1):
        lines.extend(records.get(i, ()))
        if i < num_lines:
            code = f'R{rng.randrange(1_000_000):06d}'
            while code in case.options['codes']:
                code = f'R{rng.randrange(1_000_000):06d}'
            lines.append(f'Audit entry {i}: received {rng.randrange(2, 99)} boxes of {rng.choice(_SUPPLIES)} '
                         f'at warehouse {rng.randrange(10, 99)}; filing code {code}.')
    return user_message('Use only the ledger below.\n\n' + '\n'.join(lines) + '\n\n' + case.prompt)


_SUPPLIES = ('bolts', 'plates', 'wires', 'tiles', 'gaskets', 'spacers', 'sleeves', 'paper')


def fit_retrieval(client, case, effort):
    # Probe a short complete prompt, then extrapolate and recheck. Keep every
    # returned prompt in the specified size budget, with all three positions.
    minimum = 4
    count_msgs = client.count
    messages = retrieval_messages(case, minimum)
    count = count_msgs(messages, effort=effort)
    if count > case.size:
        raise ValueError('size cannot hold retrieval fixtures')
    best = messages, count
    baseline = count
    lines = min(MAX_SIZE, minimum + (case.size - count) // 24)
    for _ in range(4):
        if lines <= minimum:
            break
        messages = retrieval_messages(case, lines)
        count = count_msgs(messages, effort=effort)
        if best[1] < count <= case.size:
            best = messages, count
        if 0 <= case.size - count <= 32:
            break
        scale = (count - baseline) / (lines - minimum)
        if scale <= 0:
            raise ValueError('tokenization did not count distractor rows')
        next_lines = min(MAX_SIZE, minimum + int((case.size - baseline) / scale))
        if next_lines == lines:
            next_lines += -1 if count > case.size else 1
        lines = next_lines
    if case.size - best[1] > max(32, case.size // 100):
        raise ValueError('could not fit retrieval prompt near requested size')
    return best


def summarize(rows):
    return {name: sum(bool(row.get(name)) for row in rows)
            for name in ('passed', 'blank', 'truncated', 'error')} | {
                'total': len(rows), 'failed': sum(not row['passed'] for row in rows)}


def qualify(client, *, backend, profile, sizes, effort, tokens, reps, seed, quick, sampling=None):
    policy = SAMPLING | (sampling or {})
    rows = []
    for rep in range(reps):
        trial_seed = (seed + rep) % (1 << 32)
        for case in make_cases(trial_seed, sizes, quick=quick, backend=backend):
            row = {'case': case.name, 'rep': rep, 'seed': trial_seed, 'size': case.size,
                   'passed': False, 'blank': False, 'truncated': False}
            if case.size is not None:
                try:
                    messages, row['prepared_prompt_tokens'] = fit_retrieval(client, case, effort)
                except ClientError:
                    rows.append(row | {'error': 'tokenize_request'})
                    continue
                except ValueError:
                    rows.append(row | {'error': 'prompt_sizing'})
                    continue
                options = {}
            else:
                messages, options = user_message(case.prompt), case.options
            try:
                reply = client.chat(messages, effort=effort, max_tokens=tokens, seed=trial_seed, **policy,
                                    **options)
            except ClientError:
                rows.append(row | {'error': 'chat_request'})
                continue
            checks = grade(case, reply)
            if case.size is not None:
                checks['prompt_tokens_agree'] = row['prepared_prompt_tokens'] == reply['prompt']
            row.update(metrics=safe_row(reply), checks=checks,
                       blank=not reply['content'].strip() and not reply['tool_calls'],
                       truncated=reply['finish'] in ('length', 'max_tokens', 'max_output_tokens'))
            row['passed'] = not (row['blank'] or row['truncated']) and all(checks.values())
            rows.append(row)
    retrieval = [row for row in rows if row['case'].startswith('retrieval-')]
    return {'suite': SUITE, 'checkpoint_revision_expected': TARGET.revision, 'served_checkpoint_verified': False,
            'backend': backend, 'operator_profile': profile, 'served_execution_mode_verified': False,
            'settings': {'sizes': list(sizes), 'effort': effort, 'tokens': tokens, 'reps': reps,
                         'seed': seed, 'quick': quick, 'sampling': policy},
            'skipped': ['named-tool', 'schema'] if backend == 'sglang' else [],
            'summary': summarize(rows), 'retrieval_positions': {
                'attempted': len(retrieval),
                'correct': {position: sum(row.get('checks', {}).get(position, False) for row in retrieval)
                            for position in POSITIONS}}, 'rows': rows}


def comparison(native, speculative):
    columns = []
    for receipt, profile in ((native, 'native'), (speculative, 'speculative')):
        if (not isinstance(receipt, dict) or receipt.get('suite') != SUITE
                or receipt.get('backend') != 'hyperflare' or receipt.get('operator_profile') != profile
                or receipt.get('checkpoint_revision_expected') != TARGET.revision):
            raise ValueError(f'expected a {profile} Hyperflare qualification receipt for this suite')
        rows = receipt.get('rows')
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_RESULTS:
            raise ValueError('missing or oversized task results')
        indexed = {}
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get('case'), str)
                    or not re.fullmatch(r'[a-z0-9-]{1,64}', row['case']) or type(row.get('rep')) is not int
                    or type(row.get('seed')) is not int or type(row.get('passed')) is not bool):
                raise ValueError('malformed qualification row')
            key = row['case'], row['rep'], row['seed']
            if key in indexed:
                raise ValueError('duplicate qualification row')
            indexed[key] = row
        columns.append(indexed)
    left, right = columns
    if (not isinstance(native.get('settings'), dict) or native['settings'] != speculative.get('settings')
            or left.keys() != right.keys()):
        raise ValueError('qualification settings and matched tasks must agree')
    changes = []
    outcomes = dict.fromkeys(('both_passed', 'both_failed', 'improved', 'regressed'), 0)
    for (name, rep, seed), base in left.items():
        candidate = right[name, rep, seed]
        before, after = base['passed'], candidate['passed']
        outcome = ('both_passed' if before else 'both_failed') if before == after else (
            'improved' if after else 'regressed')
        outcomes[outcome] += 1
        changes.append({'case': name, 'rep': rep, 'seed': seed, 'outcome': outcome,
                        'native': {key: bool(base.get(key)) for key in ('blank', 'truncated', 'error')},
                        'speculative': {key: bool(candidate.get(key)) for key in ('blank', 'truncated', 'error')}})
    return {'suite': SUITE, 'comparison': 'task_outcomes_for_operator_labeled_profiles',
            'served_execution_mode_verified': False, 'served_checkpoint_verified': False,
            'token_identity_checked': False, 'passed': outcomes['both_passed'] == len(changes),
            'outcomes': outcomes, 'rows': changes}


def read_receipt(path):
    with path.open('rb') as source:
        data = source.read(8 << 20)
        if source.read(1):
            raise ValueError('comparison receipt exceeds 8 MiB')
    return read_json(data)


def positive(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError('expected a positive integer') from None
    if number < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return number


def parse_sizes(value):
    sizes = tuple(positive(part) for part in value.split(','))
    if any(not 256 <= size <= MAX_SIZE for size in sizes) or len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError(f'expected distinct sizes between 256 and {MAX_SIZE}')
    return sizes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--compare', nargs=2, type=Path, metavar=('NATIVE', 'SPECULATIVE'),
                      help='compare two Hyperflare receipts; accepts operator labels, not token identity')
    mode.add_argument('--numerical', action='store_true', help='opt in to real GPU target-only logits checks; '
                      'stop serving first and use the installed exporter and verified local checkpoint')
    p.add_argument('--numerical-mode', choices=NUMERICAL_MODES,
                   help='trace adds first-row layer diagnostics to the strict short checks')
    p.add_argument('--numerical-profile', choices=TARGET_PROFILES,
                   help='target kernel overlay, not a compiled or speculative graph (default: control)')
    p.add_argument('--quick', action='store_true', help='small suite with 512-token retrieval by default')
    p.add_argument('--sizes', type=parse_sizes, help='comma-separated prepared prompt-token budgets')
    p.add_argument('--effort', choices=EFFORTS, default='low')
    sampling_policy.add_arguments(p)
    p.add_argument('--tokens', type=positive, default=512, help='generation limit per trial')
    p.add_argument('--reps', type=positive, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--port', type=positive, help='loopback API port (otherwise use client default)')
    p.add_argument('--backend', choices=('hyperflare', 'sglang'), default='hyperflare')
    p.add_argument('--profile', choices=PROFILES, default='unspecified', help='operator label, not measured mode')
    p.add_argument('--receipt', type=Path, help='write a private JSON receipt; refuses overwrite')
    p.add_argument('--dry-run', action='store_true', help='describe the selected mode without writing or running it')
    args = p.parse_args(argv)
    sampling = sampling_policy.parameters(p, args)
    if sampling and (args.numerical or args.compare):
        p.error('sampling options require behavioral qualification')
    sizes = args.sizes or (QUICK_SIZES if args.quick else DEFAULT_SIZES)
    if args.numerical_mode and not args.numerical:
        p.error('--numerical-mode requires --numerical')
    if args.numerical_profile and not args.numerical:
        p.error('--numerical-profile requires --numerical')
    if args.numerical_mode == 'trace' and args.numerical_profile not in (None, 'control'):
        p.error('trace requires the original control layer boundaries')
    if not 0 <= args.seed < 1 << 32:
        p.error('--seed must fit an unsigned 32-bit integer')
    if args.port and args.port > 65535:
        p.error('--port must be at most 65535')
    base_cases = (5 if args.backend == 'hyperflare' else 4) + (not args.quick)
    per_size = 2 if args.quick else 3
    if not (args.compare or args.numerical) and (base_cases + per_size * len(sizes)) * args.reps > MAX_RESULTS:
        p.error(f'qualification is limited to {MAX_RESULTS} requests; reduce --sizes or --reps')
    if args.dry_run or os.environ.get('DRY_RUN') == '1':
        print('Would run', 'numerical qualification (trace)' if args.numerical_mode == 'trace' else
              'numerical qualification' if args.numerical else 'receipt comparison' if args.compare else
              f'{args.backend} behavioral qualification')
        return 0
    try:
        if args.numerical:
            from numerical import launch
            return launch(args.numerical_mode or 'both', args.receipt, args.numerical_profile or 'control')
        if args.compare:
            report = comparison(*(read_receipt(path) for path in args.compare))
            failed = not report['passed']
        else:
            endpoint = Client(port=args.port, backend=args.backend)
            if sampling:
                endpoint.check_sampling(SAMPLING | sampling)
            report = qualify(endpoint, backend=args.backend, profile=args.profile, sizes=sizes, effort=args.effort,
                             tokens=args.tokens, reps=args.reps, seed=args.seed, quick=args.quick, sampling=sampling)
            failed = report['summary']['failed'] > 0
        if args.receipt:
            write_receipt(args.receipt, report)
        print(json.dumps(report, indent=2, allow_nan=False))
        return int(failed)
    except ClientError:
        print('qualification: failed to configure the client', file=sys.stderr)
        return 1
    except (OSError, RuntimeError, ValueError, RecursionError) as error:
        print(f'qualification: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
