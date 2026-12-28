"""Offline checks for the synthetic agent benchmark; no socket, model, or tool execution."""
import io
import json
import tempfile
import unittest
import warnings
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import bench_agents as bench
import client


def reply(*, finish='tool_calls', name='read_file', args='{"path":"fixture.py","start":5,"end":9}', text=''):
    r = client.Reply()
    r.finish_reason, r.content = finish, text
    r.tool_calls = [{'id': 'c1', 'name': name, 'arguments': args}] if finish == 'tool_calls' else []
    return r


def frames(delta, finish):
    events = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
              {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
              {"choices": [], "usage": {"prompt_tokens": 65, "completion_tokens": 35,
                                        "prompt_tokens_details": {"cached_tokens": 0}}}]
    lines = [line for event in events for line in (b'data: ' + json.dumps(event).encode(), b'')]
    return nullcontext([*lines, b'data: [DONE]', b''])


class BenchAgentsTests(unittest.TestCase):
    def test_wrong_argument_values_are_valid_but_not_exact(self):
        want = [('read_file', dict(path='fixture.py', start=5, end=9))]
        self.assertEqual(bench.grade_tools(reply(), want), (True, None))
        wrong = reply(args='{"path":"fixture.py","start":5,"end":10}')
        self.assertEqual(bench.grade_tools(wrong, want), (True, 'wrong-arguments'))
        for bad in ('true', '5.0', '5,"start":5'):
            r = reply(args='{"path":"fixture.py","end":9,"start":' + bad + '}')
            with self.subTest(bad=bad):
                self.assertFalse(bench.grade_tools(r, want)[0])

    def test_edit_checks_are_type_strict_and_independent_of_transport(self):
        want = {'replacement': 'max(0, span)', 'regression_outputs': [0, 8]}
        for outputs, outcome in (('[0,8]', (True, None)), ('[0,7]', (True, 'wrong-edit')),
                                 ('[false,8]', (False, 'bad-edit-shape'))):
            with self.subTest(outputs=outputs):
                r = reply(finish='stop', text='{"replacement":"max(0, span)","regression_outputs":' + outputs + '}')
                self.assertEqual(bench.grade_edit(r, want), outcome)

    def test_parser_warnings_do_not_disclose_generated_text(self):
        r = reply(finish='stop', text=json.dumps({'replacement': r"'\q'", 'regression_outputs': [0]}))
        with warnings.catch_warnings(record=True) as observed:
            warnings.simplefilter('always')
            result = bench.grade_edit(r, {'replacement': '0', 'regression_outputs': [0]})
        self.assertEqual(observed, [])
        self.assertEqual(result, (False, 'bad-edit-expression'))

    def test_missing_usage_does_not_become_a_timing_sample(self):
        r = reply()
        r.seconds, r.first_token_s = 1.2, 0.2
        self.assertEqual(bench.timing(r)['wall_s'], 1.2)
        self.assertIsNone(bench.timing(r)['completion_tokens'])
        self.assertFalse(bench.timing(r)['valid'])
        r.usage = {'prompt_tokens': 50, 'completion_tokens': 25}
        self.assertTrue(bench.timing(r)['valid'])

    def test_speed_summary_separates_phases_and_incomplete_timings(self):
        rows = [
            dict(phase='tools', exact=True, timing=dict(valid=True, wall_s=1., server_decode_tps=115.)),
            dict(phase='tools', exact=False, timing=dict(valid=True, wall_s=3., server_decode_tps=85.)),
            dict(phase='tools', exact=True, timing=dict(valid=False, wall_s=0.01, server_decode_tps=999.)),
            dict(phase='edit_replay', exact=False, timing=dict(valid=True, wall_s=4., server_decode_tps=None)),
        ]
        summary = bench.phase_stats(rows)
        self.assertEqual(summary['tools'], dict(timed=2, exact=2, total=3, median_wall_s=2., median_decode_tps=100.))
        self.assertEqual(summary['edit_replay']['median_wall_s'], 4.)
        self.assertIsNone(summary['edit_replay']['median_decode_tps'])

    def test_untrusted_reply_does_not_change_replayed_request_or_receipt(self):
        seen = []
        sentinel = 'UNTRUSTED_OUTPUT_NOT_IN_RECEIPT'

        def open_stream(path, body, timeout):
            self.assertEqual(path, '/v1/chat/completions')
            seen.append(body)
            if body['tool_choice'] == 'required':
                calls = [{'index': 0, 'id': sentinel, 'type': 'function',
                          'function': {'name': 'read_file', 'arguments': '{'}}]
                return frames({'tool_calls': calls}, 'tool_calls')
            return frames({'content': sentinel}, 'stop')

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            receipt = Path(tmp) / 'run.json'
            with (patch.object(client, '_open', side_effect=open_stream), patch.object(client, 'API_URL'),
                  patch.object(client, 'model_id', return_value='synthetic'), redirect_stdout(io.StringIO())):
                code = bench.main(['--url', 'http://localhost:1', '--cases', '4', '--receipt', str(receipt)])
            raw = receipt.read_text()
        self.assertEqual(code, 0)
        self.assertNotIn(sentinel, raw)
        result = json.loads(raw)
        self.assertTrue(result['complete'])
        self.assertEqual(result['summary']['valid_turns'], 0)
        self.assertEqual(result['summary']['timed_turns'], 8)
        for count, first, second in zip((1, 1, 2, 2), seen[::2], seen[1::2]):
            self.assertGreaterEqual(len(first['tools']), 3)
            self.assertTrue(second['stream_options']['include_usage'])
            self.assertEqual(second['messages'][:2], first['messages'])
            assistant, *results, user = second['messages'][2:]
            self.assertEqual((assistant['role'], user['role']), ('assistant', 'user'))
            self.assertEqual([r['role'] for r in results], ['tool'] * count)
            self.assertEqual([c['id'] for c in assistant['tool_calls']], [r['tool_call_id'] for r in results])
            self.assertNotIn(sentinel, json.dumps(second))

    def test_auto_choice_can_decline_a_call_without_changing_the_replay_or_strict_grader(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(flag):
                path = Path(tmp) / ('free' if flag else 'strict')
                argv = ['--url', 'http://localhost:1', '--cases', '1', '--receipt', str(path), *flag]
                with (patch.object(client, 'API_URL'), patch.object(client, 'model_id', return_value='local'),
                      patch.object(client, 'chat', return_value=reply(finish='stop', text='{}')) as post,
                      redirect_stdout(io.StringIO())):
                    self.assertEqual(bench.main(argv), 0)
                return json.loads(path.read_text())['rows'], [c.kwargs for c in post.call_args_list]

            free, sent = run(['--auto-tools'])
            strict, baseline = run([])
            self.assertEqual(sent[0]['tool_choice'], 'auto')
            self.assertFalse(any(t['function']['strict'] for t in sent[0]['tools']))
            self.assertEqual(free[0]['reason'], 'no-complete-call')
            self.assertFalse(free[0]['exact'])
            self.assertNotEqual(free[0]['request_sha256'], strict[0]['request_sha256'])
            self.assertEqual(free[1]['request_sha256'], strict[1]['request_sha256'])
            self.assertEqual(baseline[0]['tool_choice'], 'required')
            self.assertTrue(all(t['function']['strict'] for t in baseline[0]['tools']))

    def test_request_failure_is_not_low_quality_and_receipt_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            receipt = Path(tmp) / 'run.json'
            argv = ['--url', 'http://localhost:1', '--cases', '1', '--receipt', str(receipt)]
            with (patch.object(client, 'API_URL'), patch.object(client, 'model_id', return_value='synthetic'),
                  patch.object(client, 'chat', side_effect=client.ApiError('SERVER_TEXT')), redirect_stdout(io.StringIO())):
                self.assertEqual(bench.main(argv), 2)
            raw = receipt.read_text()
            self.assertNotIn('SERVER_TEXT', raw)
            self.assertFalse(json.loads(raw)['complete'])
            with patch.object(client, 'API_URL'), self.assertRaisesRegex(client.ApiError, 'could not write receipt'):
                bench.main(argv)
            self.assertEqual(receipt.read_text(), raw)

    def test_resume_skips_failed_turn_without_changing_the_remaining_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            def run(name, *, skip, fail):
                output = Path(tmp) / name
                args = ['--url', 'http://127.0.0.1:1', '--cases', '4', '--seed', '71863',
                        '--skip-turns', str(skip), '--continue-on-error', '--receipt', str(output)]
                failed = False

                def send(*args, **kwargs):
                    nonlocal failed
                    if fail and not failed:
                        failed = True
                        raise client.ApiError('DO_NOT_STORE')
                    return reply(finish='stop', text='{}')

                with (patch.object(client, 'API_URL'), patch.object(client, 'model_id', return_value='local'),
                      patch.object(client, 'chat', side_effect=send) as post, redirect_stdout(io.StringIO())):
                    self.assertEqual(bench.main(args), 2 if fail else 0)
                self.assertEqual(post.call_count, 8 - skip)
                self.assertNotIn('DO_NOT_STORE', output.read_text())
                return json.loads(output.read_text())

            baseline = run('all', skip=0, fail=False)
            resumed = run('remaining', skip=3, fail=True)
            self.assertEqual([r['request_sha256'] for r in resumed['rows']],
                             [r['request_sha256'] for r in baseline['rows'][3:]])
            self.assertEqual(resumed['rows'][0]['phase'], 'edit_replay')
            self.assertEqual(resumed['rows'][0]['error'], 'request-failed')
            self.assertNotIn('timing', resumed['rows'][0])
            self.assertNotIn('error', resumed['rows'][-1])
            self.assertEqual(resumed['failed_requests'], 1)
            self.assertFalse(resumed['complete'])

    def test_metrics_keep_native_series_and_reject_counter_resets(self):
        prefix = 'flare_speculative_rounds_total'
        start = f'# TYPE {prefix} counter\n{prefix}{{batch="1",width="1"}} 9007199254740993\n'
        end = (f'# TYPE {prefix} counter\n{prefix}{{batch="1",width="1"}} 9007199254740994\n'
               f'{prefix}{{batch="1",width="4"}} 3\n')
        with patch.object(client, 'response_bytes', side_effect=[start.encode(), end.encode()]):
            before, after = bench.counters(), bench.counters()
        self.assertEqual(bench.counter_delta(before, after)['rounds'], 4)
        self.assertEqual(bench.counter_delta(before, after)['wide_rounds'], 3)
        self.assertIsNone(bench.counter_delta(before, after)['offered_drafts'])
        self.assertIsNone(bench.counter_delta(after, before)['rounds'])


if __name__ == '__main__':
    unittest.main()
