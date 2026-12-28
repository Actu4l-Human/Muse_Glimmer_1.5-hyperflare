import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from glimmer_client import ClientError
from tool_shortlist import CATALOG, TASKS, Task, ToolShortlist, grade, main, options, run


def tool(name, description):
    return {'type': 'function', 'function': {'name': name, 'description': description,
            'strict': True, 'parameters': {'$ref': '#/$defs/nested', '$defs': {'nested': {'type': 'object'}}}}}


def call(name, arguments, call_id='call-1'):
    return {'type': 'function', 'id': call_id, 'function': {'name': name, 'arguments': arguments}}


def reply(calls=(), finish='tool_calls', content='private response text'):
    return {'tool_calls': calls, 'finish': finish, 'content': content}


class ShortlistTests(unittest.TestCase):
    def test_subsets_authorized_definitions_without_rewriting_schemas_or_order(self):
        status = tool('case_status', 'Report an existing case status, not a new case')
        lookup = tool('case_search', 'Search the archive by case title')
        weather = tool('city_weather', 'Get a temperature')
        unauthorized = tool('case_status_private', 'Return archive case status and private notes')
        allowed = (weather, lookup, status)
        original = json.dumps(allowed)
        ranker = ToolShortlist(iter(allowed))
        chosen = ranker.select('Get the status of an existing case, or search the archive by title.', limit=2)
        self.assertEqual(chosen.tools, (lookup, status))
        self.assertIs(chosen.tools[1], status)
        self.assertNotIn(unauthorized, chosen.tools)
        self.assertEqual(json.dumps(allowed), original)
        self.assertEqual(ranker.select('Get case status', limit=None).tools, allowed)

    def test_keeps_ties_and_falls_back_for_weak_or_unsupported_metadata(self):
        first = tool('alpha', 'Read the rolling sensor alert history')
        second = tool('beta', 'Read the rolling sensor alert history')
        other = tool('unrelated', 'Look up a holiday calendar')
        authorized = (second, other, first)
        ranker = ToolShortlist(authorized)
        tied = ranker.select('Read rolling sensor alert history', limit=1)
        self.assertEqual(tied.tools, (second, first))
        self.assertEqual(ranker.select('sensor', limit=1).tools, authorized)
        self.assertEqual(ranker.select('without matching vocabulary', limit=1).tools, authorized)
        self.assertEqual(ToolShortlist([first, first, other]).select('sensor alert history', limit=1).tools,
                         (first, first, other))
        custom = {'type': 'custom', 'custom': {'name': 'editor'}}
        self.assertEqual(ToolShortlist([custom, first, other]).select('sensor alert history', limit=1).tools,
                         (custom, first, other))
        self.assertEqual(ToolShortlist([]).select('sensor alert history').tools, ())

    def test_call_multiset_allows_distinct_same_name_calls_but_not_duplicates(self):
        task = next(task for task in TASKS if task.label == 'two-warehouses')
        name, first = task.calls[0]
        _, second = task.calls[1]
        a = call(name, json.dumps(dict(reversed(list(first.items())))))
        b = call(name, json.dumps(second), call_id='call-2')
        result = grade(task, reply([b, a]), CATALOG)
        self.assertTrue(result['success'])
        self.assertEqual(result['exact_calls'], 2)
        result = grade(task, reply([a, a | {'id': 'call-3'}]), CATALOG)
        self.assertFalse(result['success'])
        self.assertEqual(result['exact_calls'], 1)
        self.assertEqual(result['duplicate_calls'], 1)
        self.assertEqual(result['matched_names'], 2)
        result = grade(task, reply([a, b | {'id': 'call-1'}]), CATALOG)
        self.assertFalse(result['success'])
        self.assertEqual(result['duplicate_ids'], 1)

    def test_grade_rejects_wrong_types_values_shapes_and_unoffered_calls(self):
        task = next(task for task in TASKS if task.label == 'accounting-credit')
        (name, args), = task.calls
        for bad in (json.dumps(args | {'amount_cents': 2750.0}), json.dumps(args | {'amount_cents': True}),
                    json.dumps(args | {'amount_cents': 2751}), json.dumps(args | {'unexpected': 1}),
                    json.dumps(args | {'currency': 'usd'})):
            with self.subTest(bad=bad):
                result = grade(task, reply([call(name, bad)]), CATALOG)
                self.assertFalse(result['success'])
                self.assertEqual((result['matched_names'], result['invalid_arguments']), (1, 0))
        for bad in ('{"invoice_id":"INV-206","amount_cents":2750,"currency":"USD","currency":"USD"}',
                    '{"currency":NaN}', '[]', 'broken secret argument'):
            with self.subTest(bad=bad):
                result = grade(task, reply([call(name, bad)]), CATALOG)
                self.assertFalse(result['success'])
                self.assertEqual(result['invalid_arguments'], 1)
                self.assertNotIn(bad, json.dumps(result))
        self.assertFalse(grade(task, reply([call(name, json.dumps(args))], finish='length'), CATALOG)['success'])
        result = grade(task, reply([call(name, json.dumps(args))]), ())
        self.assertFalse(result['success'])
        self.assertEqual(result['undeclared_calls'], 1)
        task = next(task for task in TASKS if task.label == 'direct-answer')
        self.assertTrue(grade(task, reply(finish='stop', content=' 17\n'), CATALOG)['success'])
        self.assertFalse(grade(task, reply(finish='stop', content='18'), CATALOG)['success'])
        self.assertFalse(grade(task, reply([call('private-tool-name', '{}')], finish='stop', content='17'),
                               CATALOG)['success'])


class FakeClient:
    def __init__(self):
        self.requests = []

    def check_sampling(self, settings):
        pass

    def chat(self, messages, **kwargs):
        self.requests.append((messages, kwargs))
        task = next(task for task in TASKS if task.prompt == messages[0]['content'])
        calls = [call(name, json.dumps(arguments), call_id=f'private-call-{i}')
                 for i, (name, arguments) in enumerate(task.calls)]
        result = reply(calls, content='private response text') if calls else reply(finish='stop', content=task.answer)
        return result | {'prompt': 100 * len(kwargs['tools']), 'cached': 0, 'n': 5, 'wall_s': 0,
                         'first_s': 0, 'some_unknown_key': 'private extra'}


class BenchmarkTests(unittest.TestCase):
    def test_pairs_are_balanced_isolated_end_to_end_and_redacted(self):
        client = FakeClient()
        args = options(['--receipt', 'unused', '--reps', '2'])
        report = run(client, args)
        warmup, *pairs = zip(client.requests[::2], client.requests[1::2])
        self.assertEqual(len(pairs), 2 * len(TASKS))
        self.assertIsNotNone(report['excluded_warmup'])
        salts = {kwargs['cache_salt'] for _, kwargs in client.requests}
        self.assertEqual(len(salts), len(client.requests))
        for (first, second), row in zip(pairs, report['pairs'], strict=True):
            first_messages, one = first
            second_messages, two = second
            self.assertEqual(first_messages, second_messages)
            self.assertEqual(one['seed'], two['seed'])
            self.assertEqual(one['tool_choice'], 'auto')
            self.assertEqual(two['tool_choice'], 'auto')
            self.assertTrue(one['parallel_tool_calls'] and two['parallel_tool_calls'])
            full, selected = (one, two) if row['order'][0] == 'full' else (two, one)
            self.assertCountEqual(full['tools'], CATALOG)
            self.assertTrue(all(any(item is tool for tool in CATALOG) for item in selected['tools']))
            self.assertGreaterEqual(row['shortlist']['end_to_end_s'], row['shortlist']['request_s'])
            self.assertGreaterEqual(row['shortlist']['end_to_end_s'], row['shortlist']['rank_s'])
            self.assertEqual(selected['tools'], [t for t in full['tools'] if t in selected['tools']])
        aggregate = report['summary']
        self.assertEqual(aggregate['cold_pairs'], len(pairs))
        self.assertLess(aggregate['cold_shortlist_minus_full']['prompt']['p50'], 0)
        for task in TASKS:
            first_arms = [pair['order'][0] for pair in report['pairs'] if pair['case'] == task.label]
            self.assertCountEqual(first_arms, ['full', 'shortlist'])
        self.assertEqual(aggregate['arms']['shortlist']['no_tool_successes'], 4)
        serialized = json.dumps(report, allow_nan=False)
        for secret in ('private response text', 'private-call-', 'private extra', 'HN-42', 'inventory_on_hand',
                       TASKS[0].prompt, *(kwargs['cache_salt'] for _, kwargs in warmup)):
            self.assertNotIn(secret, serialized)

    def test_deferred_discovery_counts_real_turns_and_rejects_unexpected_searches(self):
        task = TASKS[0]

        class SearchClient(FakeClient):
            def chat(self, messages, **kwargs):
                if kwargs['tools'][0]['function']['name'] == 'search_tools':
                    self.requests.append((messages, kwargs))
                    return reply([call('search_tools', value, f'call-{i}')
                                  for i, value in enumerate(self.queries, 1)]) | {
                        'prompt': 20, 'cached': 0, 'n': 2, 'first_s': 0.1, 'tool_s': 0.2}
                return super().chat(messages, **kwargs)

        with patch('tool_shortlist.TASKS', (task,)):
            query = '{"query":"physical on hand warehouse quantity"}'
            for queries, calls in (((query,), 2), ((query, '{"query":"other"}'), 1),
                                   (('{"query":"physical on hand", "tool":"inventory_adjust"}',), 1)):
                with self.subTest(queries=queries):
                    client = SearchClient()
                    client.queries = queries
                    data = run(client, options(['--receipt', 'unused', '--deferred', '--no-warmup']))
                    row = data['pairs'][0]['deferred']
                    deferred = data['summary']['arms']['deferred']
                    self.assertEqual(deferred['requests'], calls)
                    self.assertNotIn('first_s', deferred['metrics'])
                    self.assertNotIn('tool_s', deferred['metrics'])
                    self.assertEqual((row['search'] or row)['tool_s'], 0.2)
                    self.assertEqual(len(client.requests), 2 + calls)
                    for _, options_sent in client.requests:
                        names = [t['function']['name'] for t in options_sent['tools']]
                        self.assertEqual(options_sent['parallel_tool_calls'], names != ['search_tools'])
                    self.assertEqual(row['grade']['success'], calls == 2)
                    if calls == 2:
                        self.assertEqual(row['prompt'], 20 + row['final']['prompt'])
                        self.assertEqual(row['n'], 7)
                        continuation, = [m for m, _ in client.requests if len(m) > 1]
                        self.assertEqual(continuation[-1]['tool_call_id'], 'call-1')
                    self.assertNotIn('physical on hand', json.dumps(data))

    def test_request_failure_has_no_retry_and_is_not_counted_as_cold(self):
        class Errors(FakeClient):
            def chat(self, messages, **kwargs):
                response = super().chat(messages, **kwargs)
                if len(self.requests) == 1:
                    raise ClientError('/v1/chat/completions: HTTP 500')
                if len(self.requests) == 2:
                    return response | {'cached': None}
                return response

        client = Errors()
        report = run(client, options(['--receipt', 'unused', '--no-warmup']))
        self.assertEqual(len(client.requests), 2 * len(TASKS))
        pair = report['pairs'][0]
        row = pair[pair['order'][0]]
        self.assertEqual(row['http_status'], 500)
        self.assertFalse(row['grade']['success'])
        self.assertEqual(row['retries'], 0)
        self.assertEqual(report['summary']['cold_pairs'], len(TASKS) - 1)
        self.assertEqual(report['summary']['arms'][pair['order'][1]]['cache']['unknown'], 1)

    def test_reports_selector_miss_even_if_server_returns_an_unoffered_call(self):
        catalog = (tool('search_active_tasks', 'Search active tasks by title'),
                   tool('reactivate_archived_task', 'Reopen an archived item by ID'))
        task = Task('miss', 'Return this to my active tasks; title is Blue Moon.',
                    (('reactivate_archived_task', {'id': 'test-1'}),))

        class ReturnsUnoffered(FakeClient):
            def chat(self, messages, **kwargs):
                return reply([call('reactivate_archived_task', '{"id":"test-1"}')]) | {
                    'prompt': 100, 'cached': 0, 'n': 5, 'wall_s': 0}

        with patch('tool_shortlist.CATALOG', catalog), patch('tool_shortlist.TASKS', (task,)):
            report = run(ReturnsUnoffered(), options(['--receipt', 'unused', '--no-warmup', '--limit', '1']))
        full, short = (report['summary']['arms'][arm] for arm in ('full', 'shortlist'))
        self.assertEqual((full['task_successes'], short['task_successes']), (1, 0))
        self.assertEqual((short['missed_tools'], short['tool_recall']), (1, 0.0))
        self.assertEqual(short['calls']['undeclared_calls'], 1)

    def test_cli_writes_private_receipt_and_refuses_to_overwrite(self):
        with TemporaryDirectory() as root:
            path = Path(root) / 'receipt.json'
            args = ['--receipt', str(path), '--no-warmup']
            with patch('glimmer_client.Client', return_value=FakeClient()) as client, patch('builtins.print'):
                self.assertEqual(main(args), 0)
                saved = path.read_bytes()
                self.assertEqual(json.loads(saved)['schema'], 'glimmer-tool-shortlist-v1')
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                self.assertEqual(main(args), 1)
                self.assertEqual(path.read_bytes(), saved)
                self.assertEqual(client.call_count, 1)
