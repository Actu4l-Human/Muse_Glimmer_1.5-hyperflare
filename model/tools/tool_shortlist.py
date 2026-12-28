"""Optional lexical tool shortlisting and a paired, loopback-only selection benchmark."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from uuid import uuid4


_WORD = re.compile(r'[^\W\d_]+', re.UNICODE)
_CAMEL = re.compile(r'(?<=[a-z0-9])(?=[A-Z])')
_STOP = frozenset('a an and are as at be by can did do does for from had has have how i if in is it its '
                  'me my no not of on only or our please so than that the their them then there these they '
                  'this to use using was were what when where which who will with would you your'.split())


def _terms(text):
    return {word for word in _WORD.findall(_CAMEL.sub(' ', text).casefold())
            if len(word) > 1 and word not in _STOP}


@dataclass(frozen=True)
class Selection:
    tools: tuple
    reason: str


class ToolShortlist:
    """Rank OpenAI Chat function definitions using a reusable, CPU-only index.

    Pass only the definitions authorized for this caller. Rebuild when that set or
    its metadata changes; definitions are returned by reference, unmodified, in
    their input order. This is not an authorization or execution boundary.
    """

    def __init__(self, authorized_tools):
        self._tools = tuple(authorized_tools)
        self._index = None
        names = set()
        documents = []
        frequency = Counter()
        for tool in self._tools:
            fn = tool.get('function') if isinstance(tool, dict) and tool.get('type') == 'function' else None
            name = fn.get('name') if isinstance(fn, dict) else None
            if not isinstance(name, str) or not name or name in names:
                # Unsupported/ambiguous definitions may still be authorized and relevant.
                return
            names.add(name)
            description = fn.get('description')
            parameters = fn.get('parameters')
            properties = parameters.get('properties') if isinstance(parameters, dict) else None
            weights = dict.fromkeys(_terms(' '.join(properties)), 0.5) if isinstance(properties, dict) else {}
            if isinstance(description, str):
                weights.update(dict.fromkeys(_terms(description), 1.0))
            weights.update(dict.fromkeys(_terms(name), 3.0))
            frequency.update(weights.keys())
            documents.append(weights)
        self._index = tuple({term: weight * math.log1p(len(self._tools) / frequency[term])
                             for term, weight in doc.items()} for doc in documents)

    def select(self, query, *, limit=6):
        """Return a subset, or the full authorized catalog when evidence is weak.

        Set limit=None to opt out. The limit is a pruning target, not a hard cap:
        retain ties and near-ties within 10% of the cutoff score.
        """
        if limit is None:
            return Selection(self._tools, 'disabled')
        if type(limit) is not int or limit < 1:
            raise ValueError('tool shortlist limit must be a positive integer or None')
        if len(self._tools) <= limit:
            return Selection(self._tools, 'catalog_fits')
        if self._index is None:
            return Selection(self._tools, 'unsupported_catalog')
        terms = sorted(_terms(query))
        scored = []
        for index, doc in enumerate(self._index):
            score = hits = 0
            for term in terms:
                if (weight := doc.get(term)) is not None:
                    score += weight
                    hits += 1
            if hits:
                scored.append((score, hits, index))
        # An isolated word match is weak evidence even when the word is rare.
        scored.sort(reverse=True)
        if not scored or scored[0][1] < 2 or scored[0][0] < 4.0:
            return Selection(self._tools, 'low_confidence')
        cutoff = 0.9 * scored[min(limit, len(scored)) - 1][0]
        indices = sorted(index for score, _, index in scored if score >= cutoff)
        if len(indices) == len(self._tools):
            return Selection(self._tools, 'tied_cutoff')
        return Selection(tuple(self._tools[index] for index in indices),
                         'extended_cutoff' if len(indices) > limit else 'shortlisted')


def _object(**properties):
    return {'type': 'object', 'properties': {key: {'type': spec} if isinstance(spec, str) else spec
                                              for key, spec in properties.items()},
            'required': list(properties), 'additionalProperties': False}


def _tool(name, description, /, **properties):
    return {'type': 'function', 'function': {'name': name, 'description': description,
                                             'parameters': _object(**properties)}}


# Each cluster has plausible near-neighbors with different operations or argument shapes.
CATALOG = (
    _tool('inventory_on_hand', 'Look up the current on-hand physical quantity of a SKU at a single warehouse. '
          'Includes reserved units; does not return reorder thresholds.', sku='string', warehouse='string'),
    _tool('inventory_available', 'Look up unreserved, available-to-promise SKU quantity at a warehouse.',
          sku='string', warehouse='string'),
    _tool('inventory_reorder_rule', 'Read the configured replenishment threshold and safety stock for a SKU.',
          sku='string', warehouse='string'),
    _tool('inventory_reserve', 'Reserve a quantity of stock for an outbound order.', sku='string',
          warehouse='string', quantity='integer', order_id='string'),
    _tool('inventory_adjust', 'Post a positive or negative warehouse stock adjustment after a physical count.',
          sku='string', warehouse='string', quantity_delta='integer', reason='string'),
    _tool('purchase_order_status', 'Read receiving status and due dates for an inbound purchase order.',
          purchase_order_id='string'),
    _tool('shipment_track', 'Look up the most recent location and carrier scan of a parcel by tracking number.',
          tracking_number='string'),
    _tool('shipment_eta', 'Estimate the delivery date of a parcel by tracking number and destination postcode.',
          tracking_number='string', postcode='string'),
    _tool('shipment_cancel_label', 'Void an unused shipping label; does not cancel the customer order.',
          label_id='string'),
    _tool('shipment_validate_address', 'Validate a proposed shipping address without saving or changing any '
          'shipment record. Returns the carrier-normalized address.',
          address=_object(street='string', city='string', postal_code='string', country='string')),
    _tool('shipment_change_address', 'Replace the shipping destination address on an existing unshipped order.',
          order_id='string', street='string', city='string', postal_code='string', country='string'),
    _tool('shipment_rate_quote', 'Quote shipping price for a parcel based on mass and destination.',
          weight_grams='integer', postcode='string', country='string'),
    _tool('invoice_get', 'Read an invoice balance, line items and payment status by invoice identifier.',
          invoice_id='string'),
    _tool('invoice_create_credit_memo', 'Post an approved accounting credit memo against an invoice. '
          'Amount is integer cents. Does not refund a payment.', invoice_id='string', amount_cents='integer',
          currency={'type': 'string', 'enum': ['USD', 'EUR', 'GBP']}),
    _tool('invoice_void', 'Void an unpaid invoice and reverse all of its line items.', invoice_id='string',
          reason='string'),
    _tool('payment_refund', 'Issue a refund to the original method of payment using a payment identifier.',
          payment_id='string', amount_cents='integer', currency='string'),
    _tool('payment_receipt', 'Retrieve the receipt for a settled payment transaction.', payment_id='string'),
    _tool('calendar_create_meeting', 'Create a new meeting with attendees and a UTC start time.',
          title='string', start_at='string', attendees={'type': 'array', 'items': {'type': 'string'}}),
    _tool('calendar_reschedule_meeting', 'Move the start time of an existing meeting without changing its '
          'attendees or title. Provide the new start as an ISO 8601 UTC timestamp.',
          meeting_id='string', start_at='string'),
    _tool('calendar_cancel_meeting', 'Cancel an existing meeting and notify its attendees.', meeting_id='string'),
    _tool('calendar_room_availability', 'Find open rooms for a meeting window and minimum seat count.',
          start_at='string', duration_minutes='integer', minimum_seats='integer'),
    _tool('calendar_room_reserve', 'Reserve a room for an existing meeting without changing its start time.',
          meeting_id='string', room_id='string'),
    _tool('weather_current', 'Read the latest observed conditions at a city, not a forecast.', city='string'),
    _tool('weather_daily_forecast', 'Get a daily forecast for a city and ISO local date, including '
          'rain probability and high and low temperatures.', city='string', date='string'),
    _tool('weather_active_alerts', 'List current official weather warnings for a geographic region.',
          region='string'),
    _tool('facility_sensor_reading', 'Get the latest numeric observation from a facility sensor.',
          sensor_id='string'),
    _tool('facility_alert_status', 'Look up an equipment or sensor warning by alert ID, including whether '
          'someone has already acknowledged it; read-only.', alert_id='string'),
    _tool('facility_alert_acknowledge', 'Mark a facility sensor alert acknowledged by an operator.',
          alert_id='string', operator='string'),
    _tool('facility_alert_close', 'Close an equipment alert once the underlying issue has been resolved.',
          alert_id='string', resolution='string'),
    _tool('facility_schedule_inspection', 'Schedule an equipment inspection at a UTC start time.',
          equipment_id='string', start_at='string'),
    _tool('support_search_cases', 'Search the support case archive for case titles and reported symptoms.',
          query='string', limit='integer'),
    _tool('support_add_case_tags', 'Add one or more labels to an existing support case without changing status.',
          case_id='string', tags={'type': 'array', 'items': {'type': 'string'}}),
    _tool('support_assign_case', 'Assign a support case to an agent without changing its status.',
          case_id='string', agent_id='string'),
    _tool('support_list_case_comments', 'Read the public comments on a support case.', case_id='string'),
    _tool('support_create_case', 'Open a new support case for a customer-reported issue.',
          title='string', description='string', customer_id='string'),
)


@dataclass(frozen=True)
class Task:
    label: str
    prompt: str
    calls: tuple = ()
    answer: str | None = None


TASKS = (
    Task('on-hand', 'How many units of SKU HN-42 are physically on hand at warehouse KEA? Use the warehouse '
         'record, not reorder thresholds or the unreserved count.',
         (('inventory_on_hand', {'sku': 'HN-42', 'warehouse': 'KEA'}),)),
    Task('last-scan', 'Where is parcel TRK-713 now? I need its most recent carrier scan, not an estimated '
         'delivery date.', (('shipment_track', {'tracking_number': 'TRK-713'}),)),
    Task('accounting-credit', 'The finance team approved a credit of 2750 cents in USD on invoice INV-206. '
         'Post a new credit memo. Do not issue a refund or void the invoice.',
         (('invoice_create_credit_memo', {'invoice_id': 'INV-206', 'amount_cents': 2750, 'currency': 'USD'}),)),
    Task('move-meeting', 'Move existing meeting M-72 to 2027-01-14T15:00:00Z; keep the attendees as they are. '
         'Do not create another meeting.',
         (('calendar_reschedule_meeting', {'meeting_id': 'M-72', 'start_at': '2027-01-14T15:00:00Z'}),)),
    Task('tomorrow-rain', 'Do I need a raincoat in Porto tomorrow? Today there is 2027-02-12. '
         'Check tomorrow\'s daily forecast, not the current observations.',
         (('weather_daily_forecast', {'city': 'Porto', 'date': '2027-02-13'}),)),
    Task('two-warehouses', 'Look up the physical on-hand amount of SKU AB-50 at warehouses ARA and MAV. '
         'These are two separate warehouse lookups; request both in this turn.',
         (('inventory_on_hand', {'sku': 'AB-50', 'warehouse': 'ARA'}),
          ('inventory_on_hand', {'sku': 'AB-50', 'warehouse': 'MAV'}))),
    Task('direct-answer', 'Seven shelves have four empty slots each. Eleven of those slots are then filled. '
         'How many slots remain empty? Reply with just the number.', answer='17'),
    Task('unavailable-action', 'Close support case CASE-207. If closing is not available, just reply '
         'UNAVAILABLE without performing a substitute action.', answer='UNAVAILABLE'),
    Task('read-warning', 'For sensor warning AL-604, tell me whether someone has already acknowledged it. '
         'Look up its status only; do not mark it acknowledged yourself.',
         (('facility_alert_status', {'alert_id': 'AL-604'}),)),
    Task('validate-destination', 'Validate this proposed shipping address without saving it or updating a '
         'shipment: 27 Ash Lane, Leeds, LS1 4AB, GB (country code).',
         (('shipment_validate_address', {'address': {'street': '27 Ash Lane', 'city': 'Leeds',
                                                     'postal_code': 'LS1 4AB', 'country': 'GB'}}),)),
    Task('money-back', 'The customer was charged GBP 13.50 on their card under transaction PMT-410. '
         'Put the money back on that same card. Keep the billing documents intact.',
         (('payment_refund', {'payment_id': 'PMT-410', 'amount_cents': 1350, 'currency': 'GBP'}),)),
)


def _arg_key(arguments):
    # Canonical JSON ignores key order but not array order, numeric type, or boolean type.
    return json.dumps(arguments, sort_keys=True, separators=(',', ':'), allow_nan=False)


def grade(task, reply, offered):
    """Grade a call multiset against exact JSON and return no model-generated strings."""
    from qualify import read_json

    wanted = Counter((name, _arg_key(args)) for name, args in task.calls)
    required_names = Counter(name for name, _ in task.calls)
    offered_names = {tool['function']['name'] for tool in offered}
    calls = reply['tool_calls']
    names, ids, got = Counter(), Counter(), Counter()
    malformed_calls = invalid_arguments = 0
    for call in calls:
        if not isinstance(call, dict):
            malformed_calls += 1
            continue
        fn = call.get('function')
        call_id = call.get('id')
        name = fn.get('name') if isinstance(fn, dict) else None
        if (call.get('type') != 'function' or not isinstance(name, str) or not name
                or not isinstance(call_id, str) or not call_id.strip()):
            malformed_calls += 1
            continue
        names[name] += 1
        ids[call_id] += 1
        source = fn.get('arguments')
        try:
            args = read_json(source) if isinstance(source, str) and len(source) <= 8192 else None
            if not isinstance(args, dict):
                raise ValueError('expected an argument object')
            got[name, _arg_key(args)] += 1
        except (ValueError, RecursionError):
            invalid_arguments += 1
    undeclared = sum(count for name, count in names.items() if name not in offered_names)
    exact = sum((wanted & got).values())
    duplicates = sum(max(0, count - max(1, wanted[key])) for key, count in got.items())
    duplicate_ids = sum(count - 1 for count in ids.values())
    if task.calls:
        success = (reply['finish'] == 'tool_calls' and len(calls) == exact == len(task.calls)
                   and not (undeclared or duplicate_ids))
    else:
        success = not calls and reply['finish'] == 'stop' and reply['content'].strip() == task.answer
    return {'success': success, 'expected_calls': len(task.calls), 'calls': len(calls),
            'matched_names': sum((required_names & names).values()), 'exact_calls': exact,
            'undeclared_calls': undeclared, 'malformed_calls': malformed_calls,
            'invalid_arguments': invalid_arguments, 'duplicate_calls': duplicates, 'duplicate_ids': duplicate_ids}


ARMS = ('full', 'shortlist')
SEARCH = _tool('search_tools', 'Search the authorized catalog for tools to perform a task. Use at most once: '
               'describe all required operations in one short query. Use only when a tool is needed. '
               'This search does not perform any action.',
               query='string')
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 64}
METRICS = ('tools_offered', 'prompt', 'cached', 'uncached', 'n', 'rank_s', 'request_s', 'wall_s', 'first_s',
           'tool_s', 'end_to_end_s', 'server_prefill_s', 'server_decode_s')


def _search_query(reply):
    from qualify import answer_object

    calls = reply['tool_calls']
    if reply['finish'] != 'tool_calls' or len(calls) != 1:
        return None
    call = calls[0]
    fn = call['function']
    if fn['name'] != SEARCH['function']['name'] or not call['id'].strip():
        return None
    args = answer_object(fn['arguments'])
    if set(args) == {'query'} and isinstance(args['query'], str) and args['query'].strip():
        return args['query']
    return None


def _pair(client, ranker, args, task, seed, order):
    from glimmer_client import ClientError, safe_row

    rows = {}
    required = {name for name, _ in task.calls}
    # Same relative order for every shared definition; an unpruned pair
    # should have identical model inputs except for cache isolation.
    shuffled = list(CATALOG)
    random.Random(seed).shuffle(shuffled)
    positions = {tool['function']['name']: i for i, tool in enumerate(shuffled)}
    for arm in order:
        messages = [{'role': 'user', 'content': task.prompt}]
        attempts = 0
        rank_s = request_s = 0.
        search = None

        def ask(tools, *, parallel=True):
            nonlocal attempts, request_s
            attempts += 1
            before = time.perf_counter()
            try:
                return client.chat(messages, tools=tools, tool_choice='auto', parallel_tool_calls=parallel,
                                   cache_salt=uuid4().hex, seed=seed, max_tokens=args.tokens,
                                   effort=args.effort, **SAMPLING)
            finally:
                request_s += time.perf_counter() - before

        start = time.perf_counter()
        tools, reason = shuffled, 'full'
        try:
            query = task.prompt if arm == 'shortlist' else None
            if arm == 'deferred':
                tools, reason = [SEARCH], 'discovery_only'
                reply = ask(tools, parallel=False)
                query = _search_query(reply)
                if query is not None:
                    search = safe_row(reply)
            if query is not None:
                before = time.perf_counter()
                selection = ranker.select(query, limit=args.limit)
                rank_s = time.perf_counter() - before
                reason = selection.reason
                tools = sorted(selection.tools, key=lambda tool: positions[tool['function']['name']])
                if search is not None:
                    # Resolve one read-only catalog lookup locally. No business
                    # function is executed, even if the model asks for one.
                    messages = [*messages, {'role': 'assistant', 'content': reply['content'],
                                            'tool_calls': reply['tool_calls']},
                                {'role': 'tool', 'tool_call_id': reply['tool_calls'][0]['id'],
                                 'content': json.dumps([t['function']['name'] for t in tools])}]
            if arm != 'deferred' or search is not None:
                reply = ask(tools)
        except ClientError as exc:
            end = time.perf_counter()
            status = re.fullmatch(r'/v1/chat/completions: HTTP ([1-5][0-9]{2})', str(exc))
            telemetry = {'request_error': 'http' if status else 'client',
                         'http_status': int(status[1]) if status else None}
            result = {'success': False, 'expected_calls': len(task.calls)}
        else:
            end = time.perf_counter()
            telemetry = safe_row(reply)
            if search is not None:
                # Task totals include the lookup turn. Preserve per-turn telemetry
                # separately rather than adding first-token or tool timestamps.
                totals = ('prompt', 'cached', 'n', 'wall_s', 'server_prefill_s', 'server_decode_s')
                final = telemetry
                telemetry = {'final': final, 'finish': final['finish']}
                for key in totals:
                    if search.get(key) is not None and final.get(key) is not None:
                        telemetry[key] = search[key] + final[key]
            if telemetry.get('cached') is not None:
                telemetry['uncached'] = telemetry['prompt'] - telemetry['cached']
            result = grade(task, reply, tools)
        retained = sum(tool['function']['name'] in required for tool in tools)
        rows[arm] = telemetry | {
            'selection': reason, 'tools_offered': len(tools), 'search': search,
            'expected_tools': len(required), 'retained_tools': retained, 'missed_tools': len(required) - retained,
            'rank_s': rank_s, 'request_s': request_s, 'end_to_end_s': end - start,
            'attempts': attempts, 'retries': 0, 'grade': result,
        }
    return {'case': task.label, 'seed': seed, 'order': order, **rows}


def _summarize(pairs):
    from benchmark import summary

    arms = {}
    for arm in (*ARMS, 'deferred') if 'deferred' in pairs[0] else ARMS:
        rows = [pair[arm] for pair in pairs]
        completed = [row for row in rows if 'request_error' not in row]
        expected = sum(row['expected_tools'] for row in rows)
        retained = sum(row['retained_tools'] for row in rows)
        cache = Counter('unknown' if row.get('cached') is None else 'hit' if row['cached'] else 'cold'
                        for row in completed)
        success = sum(row['grade']['success'] for row in rows)
        no_tool = [row for row in rows if not row['expected_tools']]
        # Per-request timestamps have no common origin across discovery and
        # final turns. Keep them in the receipt, not a one-turn-only summary.
        metrics = [k for k in METRICS if k not in ('first_s', 'tool_s')] if arm == 'deferred' else METRICS
        arms[arm] = {'tasks': len(rows), 'requests': sum(row['attempts'] for row in rows),
                     'search_turns': sum(row['search'] is not None for row in rows),
                     'request_errors': len(rows) - len(completed),
                     'task_successes': success, 'task_success_rate': success / len(rows),
                     'no_tool_tasks': len(no_tool), 'no_tool_successes': sum(row['grade']['success'] for row in no_tool),
                     'calls': {key: sum(row['grade'].get(key, 0) for row in rows) for key in
                               ('expected_calls', 'calls', 'matched_names', 'exact_calls', 'undeclared_calls',
                                'malformed_calls', 'invalid_arguments', 'duplicate_calls', 'duplicate_ids')},
                     'attempts': sum(row['attempts'] for row in rows), 'retries': sum(row['retries'] for row in rows),
                     'expected_tools': expected, 'retained_tools': retained, 'missed_tools': expected - retained,
                     'tool_recall': retained / expected if expected else None,
                     'selection': dict(Counter(row['selection'] for row in rows)),
                     'cache': {key: cache[key] for key in ('cold', 'hit', 'unknown')},
                     'metrics': {key: summary(row.get(key) for row in completed) for key in metrics}}
    comparable = [pair for pair in pairs if all('request_error' not in pair[arm] for arm in ARMS)]
    cold = [pair for pair in comparable if all(pair[arm].get('cached') == 0 for arm in ARMS)]
    exact_cold = [pair for pair in cold if all(pair[arm]['grade']['success'] for arm in ARMS)]

    def deltas(rows):
        return {key: summary(pair['shortlist'][key] - pair['full'][key] for pair in rows
                             if all(pair[arm].get(key) is not None for arm in ARMS)) for key in METRICS}

    return {'arms': arms, 'pairs': len(pairs), 'completed_pairs': len(comparable), 'cold_pairs': len(cold),
            'exact_cold_pairs': len(exact_cold),
            'shortlist_only_success': sum(pair['shortlist']['grade']['success'] and not pair['full']['grade']['success']
                                          for pair in comparable),
            'full_only_success': sum(pair['full']['grade']['success'] and not pair['shortlist']['grade']['success']
                                     for pair in comparable),
            'shortlist_minus_full': deltas(comparable), 'cold_shortlist_minus_full': deltas(cold),
            'exact_cold_shortlist_minus_full': deltas(exact_cold)}


def run(client, args):
    client.check_sampling(SAMPLING)
    start = time.perf_counter()
    ranker = ToolShortlist(CATALOG)
    index_s = time.perf_counter() - start
    rng = random.Random(args.seed)
    arms = (*ARMS, 'deferred') if args.deferred else ARMS
    warmup = (_pair(client, ranker, args, TASKS[0], args.seed + args.reps * len(TASKS), arms)
              if args.warmup else None)
    pairs = []
    for rep in range(args.reps):
        tasks = list(enumerate(TASKS))
        rng.shuffle(tasks)
        for index, task in tasks:
            order = ARMS if (rep + index) % 2 == 0 else ARMS[::-1]
            if args.deferred:
                pos = (rep + index) % 3
                order = (*order[:pos], 'deferred', *order[pos:])
            seed = args.seed + rep * len(TASKS) + index
            pairs.append(_pair(client, ranker, args, task, seed, order) | {'rep': rep + 1})
    return {'schema': 'glimmer-tool-shortlist-v1',
            'settings': {'backend': 'hyperflare', 'clients': 1, 'catalog_size': len(CATALOG),
                         'tasks_per_rep': len(TASKS), 'reps': args.reps, 'seed': args.seed,
                         'shortlist_limit': args.limit, 'max_tokens': args.tokens, 'effort': args.effort,
                         'sampling': SAMPLING.copy(), 'tool_choice': 'auto', 'parallel_tool_calls': True,
                         'discovery_parallel_tool_calls': False if args.deferred else None,
                         'arms': arms, 'cache': 'fresh salt per request'},
            'index_build_s': index_s, 'excluded_warmup': warmup, 'pairs': pairs, 'summary': _summarize(pairs)}


def options(argv=None):
    from glimmer_client import EFFORTS

    parser = argparse.ArgumentParser(prog='model/scripts/tool-shortlist.sh', allow_abbrev=False, description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True, help='new path for a private JSON report')
    parser.add_argument('--port', type=int, help='loopback port (otherwise PORT, default 8888)')
    parser.add_argument('--reps', type=int, default=1, help=f'paired repeats of {len(TASKS)} tasks (default: 1)')
    parser.add_argument('--limit', type=int, default=6, help='preferred maximum tools after pruning (default: 6)')
    parser.add_argument('--tokens', type=int, default=512, help='completion limit (default: 512)')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--effort', choices=EFFORTS, default='low')
    parser.add_argument('--deferred', action='store_true', help='also offer model-initiated catalog search first')
    parser.add_argument('--no-warmup', action='store_false', dest='warmup', help='skip the excluded warmup pair')
    args = parser.parse_args(argv)
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if args.reps < 1 or args.limit < 1 or args.tokens < 1:
        parser.error('--reps, --limit, and --tokens must be positive')
    if not 0 <= args.seed < 2**63 - args.reps * len(TASKS):
        parser.error('--seed must be a nonnegative 63-bit integer with room for repetition offsets')
    return args


def main(argv=None):
    from glimmer_client import Client, ClientError
    from glimmer_receipts import write_receipt

    args = options(argv)
    try:
        if os.path.lexists(args.receipt):
            raise FileExistsError
        receipt = run(Client(port=args.port), args)
        write_receipt(args.receipt, receipt)
    except FileExistsError:
        print('tool-shortlist: receipt already exists; refusing to overwrite', file=sys.stderr)
        return 1
    except ClientError as exc:
        print(f'tool-shortlist: {exc}', file=sys.stderr)
        return 1
    except ValueError:
        print('tool-shortlist: invalid client configuration or receipt data', file=sys.stderr)
        return 1
    except OSError as exc:
        print(f'tool-shortlist: {type(exc).__name__} while preparing or writing the receipt', file=sys.stderr)
        return 1
    if any(arm['request_errors'] for arm in receipt['summary']['arms'].values()):
        print('tool-shortlist: receipt saved with request errors', file=sys.stderr)
        return 1
    print('tool-shortlist: receipt saved')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
