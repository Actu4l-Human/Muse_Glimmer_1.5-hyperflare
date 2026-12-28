"""Paired strict-JSON quality and latency workload for one Hyperflare client."""
from collections import Counter
from dataclasses import dataclass, replace
from uuid import uuid4

from benchmark import chat_options, measurement, request_summary, summary, user
from qualify import Case, read_json, station_case


PHASES = ('fresh', 'reuse')
PAIR_METRICS = ('token_first_s', 'first_s', 'visible_s', 'wall_s', 'server_prefill_s', 'server_decode_s')
SCALAR_TYPES = {'string': str, 'integer': int, 'boolean': bool}
JSON_TYPES = SCALAR_TYPES | {'object': dict, 'array': list}


def closed_object(**properties):
    return {'type': 'object', 'properties': {field: {'type': node} if isinstance(node, str) else node
                                              for field, node in properties.items()},
            'required': list(properties), 'additionalProperties': False}


def case(name, prompt, answer, **properties):
    return Case(name, prompt, 'json', answer, {'response_format': {'type': 'json_schema', 'json_schema': {
        'name': name.replace('-', '_'), 'strict': True, 'schema': closed_object(**properties)}}})


station = station_case('hyperflare')
CASES = (
    replace(station, name='station-original'),
    replace(station, name='station-explicit', prompt=station.prompt +
            ' For the station field, copy only the proper name before the word "station" in the first sentence. '
            'Preserve its spelling and capitalization; do not include the word "station".'),
    case('dispatch-lookup',
         'Dispatch log: Boreal-7 held 18 cartons and was signed off. Boreal-07 held 11 cartons and was not '
         'signed off. boreal-07 was a training entry with 12 cartons. Use Boreal-07 from the real log. '
         'Return only JSON with runCode (exact case), cartons (integer), and signedOff (boolean).',
         {'runCode': 'Boreal-07', 'cartons': 11, 'signedOff': False},
         runCode='string', cartons='integer', signedOff='boolean'),
    case('coldroom-reading',
         'The west bay reported +8 last night. The north bay display read +7 before recalibration, then -6 at '
         'sign-off. North was not cleared for loading. Use only the north bay sign-off record. Return only JSON '
         'with bay (lowercase bay name) and reading (object with degrees_c, an integer, and cleared, a boolean).',
         {'bay': 'north', 'reading': {'degrees_c': -6, 'cleared': False}},
         bay='string', reading=closed_object(degrees_c='integer', cleared='boolean')),
    case('ordered-picklist',
         'Requested labels in order: mx-2, Q7, mx-2, Q1. Q7 was canceled; repeated labels are separate picks. '
         'Return only JSON with pick_list (array of exact labels in remaining order, preserving case and repeats) '
         'and picks (integer count).',
         {'pick_list': ['mx-2', 'mx-2', 'Q1'], 'picks': 3},
         pick_list={'type': 'array', 'items': {'type': 'string'}}, picks='integer'),
    case('stock-reconciliation',
         'Opening balance for bin R-9: 12. Four pieces shipped; a planned return of three was canceled. '
         'Bin R-09 is a different bin with a balance of 15. Reorder when fewer than 10 pieces remain. '
         'Return only JSON with bin_id (exact bin code), on_hand (integer after actual movements), and reorder '
         '(boolean).',
         {'bin_id': 'R-9', 'on_hand': 8, 'reorder': True},
         bin_id='string', on_hand='integer', reorder='boolean'),
)


@dataclass(frozen=True)
class PrimeState:
    salts: dict
    requests: list
    grading: list


def _check_object(obj, expected, spec, failures, prefix=''):
    properties = spec['properties']
    extra = sum(field not in properties for field in obj)
    for field, child in properties.items():
        path = prefix + field
        if field not in obj:
            failures[path] = 'missing_field'
            continue
        value, wanted, kind = obj[field], expected[field], child['type']
        if type(value) is not JSON_TYPES[kind]:
            failures[path] = 'wrong_type'
        elif kind == 'object':
            extra += _check_object(value, wanted, child, failures, path + '.')
        elif kind == 'array' and any(type(item) is not SCALAR_TYPES[child['items']['type']] for item in value):
            failures[path] = 'wrong_type'
        elif value != wanted:
            failures[path] = 'value_mismatch'
    return extra


def grade(task, reply):
    errors = []
    if reply['finish'] != 'stop':
        errors.append('bad_finish')
    if reply['tool_calls']:
        errors.append('tool_calls')

    failures = {}
    extra = 0
    source = reply['content']
    if len(source) > 8192:
        errors.append('oversize_json')
    else:
        try:
            obj = read_json(source)
        except (ValueError, RecursionError) as exc:
            errors.append('duplicate_key' if exc.args == ('duplicate JSON key',) else 'malformed_json')
        else:
            if not isinstance(obj, dict):
                errors.append('not_object')
            else:
                spec = task.options['response_format']['json_schema']['schema']
                extra = _check_object(obj, task.answer, spec, failures)
                errors.extend(sorted(set(failures.values()) - {'value_mismatch'}))
                if extra:
                    errors.append('unexpected_field')
    return {'schema_valid': not errors, 'exact': not (errors or failures), 'errors': errors,
            'field_failures': failures, 'unexpected_fields': extra}


def _settings(args):
    return dict(effort=args.effort or 'low', max_tokens=args.tokens or 512, **chat_options(args))


def _request(client, task, settings, seed, salt):
    reply = client.chat(user(task.prompt), seed=seed, cache_salt=salt, **task.options, **settings)
    return measurement(reply), grade(task, reply)


def prime(client, args):
    """Prime each reuse namespace once, before timed or counter-sampled work."""
    settings = _settings(args)
    seed = args.seed + args.reps
    salts, rows, grades = {}, [], []
    for task in CASES:
        salt = salts[task.name] = uuid4().hex
        row, result = _request(client, task, settings, seed, salt)
        labels = {'case': task.name, 'seed': seed, 'phase': 'prime'}
        rows.append(labels | row)
        grades.append(labels | result | {'cache_observed': row.get('cached') == 0})
    return PrimeState(salts, rows, grades)


def _counts(grades):
    fields = {}
    for row in grades:
        for field, error in row['field_failures'].items():
            fields.setdefault(field, Counter())[error] += 1
    return {key: sum(row[key] for row in grades) for key in ('schema_valid', 'exact', 'cache_observed')} | {
        'total': len(grades), 'valid_nonexact': sum(row['schema_valid'] and not row['exact'] for row in grades),
        'errors': dict(Counter(error for row in grades for error in row['errors'])),
        'field_failures': {field: dict(counts) for field, counts in fields.items()},
        'unexpected_fields': sum(row['unexpected_fields'] for row in grades),
    }


def _phase_summaries(rows, summarize):
    return {phase: summarize([row for row in rows if row['phase'] == phase]) for phase in PHASES}


def _paired_summary(pairs):
    return {'pairs': len(pairs), 'cache_observed': sum(pair['cache_observed'] for pair in pairs),
            'reuse_minus_fresh': {key: summary(pair['reuse_minus_fresh'].get(key) for pair in pairs)
                                  for key in PAIR_METRICS}}


def run(client, args, state):
    settings = _settings(args)
    rows, grades, pairs = [], [], []
    for rep in range(args.reps):
        seed = args.seed + rep
        order = PHASES if rep % 2 == 0 else PHASES[::-1]
        tasks = CASES if rep % 2 == 0 else reversed(CASES)
        for task in tasks:
            labels = {'case': task.name, 'rep': rep + 1, 'seed': seed}
            by_phase = {}
            for phase in order:
                salt = uuid4().hex if phase == 'fresh' else state.salts[task.name]
                row, result = _request(client, task, settings, seed, salt)
                cached = row.get('cached')
                hit = cached == 0 if phase == 'fresh' else cached is not None and cached > 0
                rows.append(labels | {'phase': phase} | row)
                grades.append(labels | {'phase': phase} | result | {'cache_observed': hit})
                by_phase[phase] = row, hit
            (fresh, fresh_ok), (reuse, reuse_ok) = (by_phase[phase] for phase in PHASES)
            observed = fresh_ok and reuse_ok
            deltas = {key: reuse[key] - fresh[key] for key in PAIR_METRICS
                      if fresh.get(key) is not None and reuse.get(key) is not None} if observed else {}
            pairs.append(labels | {'cache_observed': observed, 'reuse_minus_fresh': deltas})

    performance = {'requests': rows, 'phases': _phase_summaries(rows, request_summary), 'pairs': pairs,
                   'pair_deltas': _paired_summary(pairs),
                   'excluded_prime': {'requests': state.requests, 'grading': state.grading}, 'by_case': {}}
    grading = {'cases': grades, 'counts': _counts(grades), 'by_case': {}}
    for task in CASES:
        name = task.name
        performance['by_case'][name] = {
            'phases': _phase_summaries([row for row in rows if row['case'] == name], request_summary),
            'pair_deltas': _paired_summary([pair for pair in pairs if pair['case'] == name]),
        }
        grading['by_case'][name] = _phase_summaries([row for row in grades if row['case'] == name], _counts)
    return performance, grading
