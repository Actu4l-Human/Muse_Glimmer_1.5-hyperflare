"""Offline tests of native chat wire handling and synthetic repair accounting."""
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_repair_loop as loop
import bench_tasks
import client


FIX = '{"expression":"max(0, min(end, hi) - max(start, lo))"}'


def call(name, arguments='{}', ident='call_1'):
    return {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': arguments}}


def reply(finish='stop', content=FIX, *, calls=(), completion=32, total=128):
    message = dict(role='assistant', content=content, reasoning_content='private reasoning')
    if calls:
        message['tool_calls'] = list(calls)
    return {'id': 'private reply id', 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}],
            'usage': {'completion_tokens': completion, 'total_tokens': total}}


class RepairLoopTests(unittest.TestCase):
    def run_attempt(self, *responses, effort='xhigh', budget=2048):
        case = bench_tasks.repair_cases()['window-overlap']
        with patch.object(client, 'post_json', side_effect=responses) as post:
            result = loop.attempt('window-overlap', case, model='model', seed=831,
                                  reasoning=client.wire_reasoning(effort, budget), max_tokens=3072, timeout=5)
        return result, post.call_args_list

    def test_multiturn_reads_only_requested_material_and_sums_usage(self):
        result, requests = self.run_attempt(
            reply('tool_calls', 'do not replay', calls=[call('read_diagnostic', ' { } '),
                                                       call('read_spec', ident='call_2')]),
            reply('tool_calls', None, calls=[call('read_source', ident='call_3')]),
            reply(completion=20, total=400))
        self.assertTrue(result['success'])
        self.assertEqual((result['turns'], result['tool_calls']), (3, 3))
        self.assertEqual((result['completion_tokens'], result['total_tokens']), (84, 656))
        bodies = [request.args[1] for request in requests]
        self.assertNotIn('def covered', json.dumps(bodies[0]))
        self.assertNotIn('Touching or empty intervals', json.dumps(bodies[0]))
        self.assertIn('window-overlap', bodies[0]['messages'][-1]['content'])
        assistant, diagnostic, spec = bodies[1]['messages'][-3:]
        self.assertEqual(assistant['tool_calls'], [call('read_diagnostic'), call('read_spec', ident='call_2')])
        self.assertEqual((diagnostic['tool_call_id'], spec['tool_call_id']), ('call_1', 'call_2'))
        self.assertEqual(json.loads(diagnostic['content']),
                         {'inputs': {'start': 3, 'end': 15, 'lo': 4, 'hi': 6}, 'actual': 11, 'expected': 2})
        self.assertIn('Touching or empty intervals', spec['content'])
        self.assertIn('def covered', bodies[2]['messages'][-1]['content'])
        self.assertNotIn('private reasoning', json.dumps(bodies))
        self.assertNotIn('do not replay', json.dumps(bodies))
        for request, body in zip(requests, bodies):
            self.assertEqual((request.args[0], request.args[2]), ('/v1/chat/completions', 5))
            self.assertEqual(body['cache_salt'], bodies[0]['cache_salt'])
            self.assertTrue(body['cache_salt'])
            self.assertEqual(body['reasoning_effort'], 'xhigh')
            self.assertEqual(body['max_tokens'], 3072)
            self.assertEqual(body['thinking_token_budget'], 2048)
            self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': True})
            self.assertEqual(body['seed'], 831)
            self.assertEqual(body['temperature'], 0.7)
            self.assertEqual(body['top_k'], 20)

    def test_stop_is_the_only_submission_and_hidden_regressions_fail(self):
        visible_only = '{"expression":"2 if start == 3 and end == 15 and lo == 4 and hi == 6 else 0"}'
        for response, status in (
            (reply(content=visible_only), 'incorrect'),
            (reply(content='```json\n' + FIX + '\n```'), 'incorrect'),
            (reply(content='{"expression":"__import__(\\"os\\") if False else 0"}'), 'incorrect'),
            (reply('length'), 'truncated'),
            (reply('stop', calls=[call('read_spec')]), 'invalid_tool_call'),
            (reply('tool_calls'), 'invalid_tool_call'),
            (reply('unexpected finish reason'), 'invalid_finish'),
        ):
            with self.subTest(status=status):
                result, _ = self.run_attempt(response)
                self.assertEqual((result['status'], result['success'], result['turns']), (status, False, 1))

    def test_tool_validation_rejects_entire_batch_without_continuing(self):
        for invalid in [call('read_source', '{"path":"../../private"}', 'bad'),
                        call('read_source', '[]', 'bad'), call('read_source', '{} ' * 200, 'bad'),
                        call('unlisted', ident='bad'), call('read_source', ident=''),
                        call('read_source', ident='../path'), call('read_source', ident='call_1')]:
            with self.subTest(invalid=invalid):
                first = reply('tool_calls', None, calls=[call('read_spec'), invalid])
                result, requests = self.run_attempt(first, reply())
                self.assertEqual(len(requests), 1)
                self.assertEqual((result['status'], result['tool_calls']), ('invalid_tool_call', 2))

    def test_explicit_nonfunction_call_cannot_receive_a_result(self):
        not_function = dict(call('read_source'), type='other')
        result, requests = self.run_attempt(reply('tool_calls', None, calls=[not_function]), reply())
        self.assertEqual((result['status'], result['tool_calls_served'], len(requests)), ('invalid_tool_call', 0, 1))

    def test_bounds_stop_repeat_loops_and_overfull_call_batches(self):
        recurring = [reply('tool_calls', None, calls=[call('read_spec', ident=f'call_{i}')]) for i in range(16)]
        result, requests = self.run_attempt(*recurring)
        self.assertEqual(result['status'], 'turn_limit')
        self.assertEqual((result['turns'], result['tool_calls'], len(requests)), (6, 6, 6))
        batches = [reply('tool_calls', None, calls=[call(name, ident=f'call_{i}_{j}') for j, name in
                   enumerate(('read_spec', 'read_source', 'read_diagnostic'))]) for i in range(3)]
        result, requests = self.run_attempt(*batches)
        self.assertEqual((result['status'], result['tool_calls'], len(requests)), ('tool_limit', 9, 3))
        result, requests = self.run_attempt(reply('tool_calls', calls=[call('read_spec', ident=f'call_{i}')
                                                                       for i in range(4)]))
        self.assertEqual((result['status'], len(requests)), ('tool_limit', 1))

    def test_timeouts_and_missing_usage_do_not_become_zero_cost(self):
        result, _ = self.run_attempt(reply('tool_calls', calls=[call('read_spec')]),
                                     client.ApiError('/v1/chat/completions: timed out while reading the reply'))
        self.assertEqual((result['status'], result['turns'], result['success']), ('timeout', 2, False))
        self.assertIsNone(result['completion_tokens'])
        self.assertIsNone(result['total_tokens'])
        self.assertEqual((result['completion_tokens_observed'], result['total_tokens_observed']), (32, 128))
        good, requests = self.run_attempt(reply(completion=True, total=16), effort='off', budget=None)
        self.assertTrue(good['success'])
        body = requests[0].args[1]
        self.assertEqual(body['chat_template_kwargs'], {'enable_thinking': False})
        self.assertNotIn('thinking_token_budget', body)
        self.assertNotIn('reasoning_effort', body)
        self.assertIsNone(good['completion_tokens'])
        self.assertEqual(good['total_tokens'], 16)
        wrong, _ = self.run_attempt(reply(content='{"expression":"1"}'))
        stats = loop.summarize([result, good, wrong])
        self.assertEqual((stats['attempts'], stats['successes'], stats['success_rate']), (3, 1, 1 / 3))
        self.assertEqual(stats['total_tokens_measured_attempts'], 2)
        self.assertEqual(stats['total_tokens_observed'], 272)
        self.assertIsNone(stats['total_tokens_per_success'])
        self.assertEqual(stats['tool_calls_per_success'], 1)

    def test_cost_per_success_charges_wrong_and_truncated_attempts(self):
        clock = SimpleNamespace(monotonic=iter([0., 3., 4., 9., 10., 12.]).__next__)
        with patch.object(loop, 'time', clock):
            good, _ = self.run_attempt(reply(completion=8, total=26))
            wrong, _ = self.run_attempt(reply(content='{"expression":"1"}', completion=16, total=39))
            truncated, _ = self.run_attempt(reply('length', completion=40, total=71))
        stats = loop.summarize([good, wrong, truncated])
        self.assertEqual(stats['completion_tokens_per_success'], 64)
        self.assertEqual(stats['total_tokens_per_success'], 136)
        self.assertEqual(stats['model_wall_s_per_success'], 10)


class ReceiptTests(unittest.TestCase):
    def test_cli_has_paired_rows_with_new_salts_and_no_conversation_data(self):
        calls = []

        def post(path, body, timeout):
            self.assertEqual(client.endpoint(), 'http://127.0.0.1:9123')
            self.assertEqual(client.current_key(), '')
            calls.append((body['seed'], body['cache_salt']))
            if len(calls) == 1:
                raise client._HttpError(503, 'private exception detail')
            if len(calls) == 2:
                return reply('tool_calls', calls=[call('read_spec', ' {\t\t\t} ', 'call_private_id')])
            return reply(content='private expression')

        with tempfile.TemporaryDirectory() as directory, patch.object(client, 'post_json', side_effect=post), \
                patch.object(bench_tasks, 'discover_model', return_value=(
                    'private model id', {'sampling_ranges': {'top_k': {'min': 1, 'max': 10}}})), \
                client.using_key('should not travel'), redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()):
            args = ['--url', 'http://localhost:9123/v1', '--seed', '61937']
            first, second = [Path(directory) / f'{i}.json' for i in range(2)]
            prior_url = client.API_URL
            self.assertEqual(loop.main([*args, '--receipt', str(first)]), 2)
            self.assertEqual(loop.main([*args, '--receipt', str(second)]), 0)
            self.assertEqual(client.API_URL, prior_url)
            self.assertEqual(client.current_key(), 'should not travel')
            self.assertEqual(os.stat(first).st_mode & 0o777, 0o600)
            raw = first.read_text(encoding='utf-8')
            for excluded in ('private expression', 'private reasoning', 'private reply id', 'private model id',
                             'private exception detail', 'call_private_id', '"arguments"', '"messages"',
                             calls[0][1], 'localhost', '9123'):
                self.assertNotIn(excluded, raw)
            receipt, other = json.loads(raw), json.loads(second.read_text(encoding='utf-8'))
            self.assertEqual(receipt['summary']['attempts'], 12)
            self.assertEqual(receipt['summary']['outcomes'], {'incorrect': 11, 'request_error': 1})
            self.assertFalse(receipt['complete'])
            self.assertTrue(other['complete'])
            self.assertEqual(receipt['sampling_summary']['top_k']['implied'], 10)
            keys = lambda rows: [(row['case'], row['repetition'], row['seed']) for row in rows]
            self.assertEqual(keys(receipt['rows']), keys(other['rows']))
            self.assertEqual(calls[1], calls[2])
            self.assertEqual(len({salt for _, salt in calls}), 24)
            self.assertEqual({row['case'] for row in receipt['rows']}, set(bench_tasks.repair_cases()))
            self.assertEqual(len(receipt['by_task']), 12)
            with self.assertRaises(SystemExit):
                loop.main([*args, '--receipt', str(first)])

    def test_failed_discovery_reports_planned_but_unattempted_work(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
                redirect_stderr(io.StringIO()), patch.object(bench_tasks, 'discover_model', side_effect=TimeoutError), \
                patch.object(client, 'post_json', side_effect=AssertionError('no chat after discovery failure')):
            receipt = Path(directory) / 'failed.json'
            self.assertEqual(loop.main(['--url', 'http://127.0.0.1:9123', '--receipt', str(receipt), '--reps', '2']), 2)
            result = json.loads(receipt.read_text(encoding='utf-8'))
            self.assertEqual((result['error'], result['planned_attempts'], result['summary']['attempts']),
                             ('model_discovery_timeout', 24, 0))
            self.assertIsNone(result['summary']['success_rate'])

    def test_cli_rejects_nonloopback_and_invalid_budgets_before_discovery(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(bench_tasks, 'discover_model', side_effect=AssertionError('must not connect')), \
                redirect_stderr(io.StringIO()):
            receipt = Path(directory) / 'never-written.json'
            for extra in (['--url', 'http://127.0.0.1.example'], ['--url', 'http://127.0.0.2@127.0.0.1'],
                          ['--url', 'http://127.0.0.1', '--max-tokens', '2048'],
                          ['--url', 'http://127.0.0.1', '--max-tokens', '2049'],
                          ['--url', 'http://127.0.0.1', '--effort', 'off', '--thinking-budget', '2048']):
                with self.subTest(extra=extra), self.assertRaises(SystemExit) as failure:
                    loop.main(['--receipt', str(receipt), *extra])
                self.assertEqual(failure.exception.code, 2)
            self.assertFalse(receipt.exists())


if __name__ == '__main__':
    unittest.main()
