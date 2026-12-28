"""Offline tests for the matched task benchmark; no model is invoked."""
import ast
import io
import json
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_tasks as bench


def events(*events):
    return b''.join(b'data: ' + json.dumps(event).encode() + b'\r\n\r\n' for event in events)


def frame(delta=None, finish=None, **metadata):
    return {'choices': [{'index': 0, 'delta': delta or {}, 'finish_reason': finish, **metadata}]}


class GradingTests(unittest.TestCase):
    def test_alternative_expressions_pass_and_boundary_regression_fails(self):
        case = bench.CASES['window-overlap']
        for expression in (
            'max(0, min(end, hi) - max(start, lo))',
            'min(hi, end) - max(lo, start) if min(hi, end) > max(lo, start) else 0',
        ):
            with self.subTest(expression=expression):
                self.assertTrue(bench.grade(case, json.dumps({'expression': expression})))
        wrong = 'max(0, min(hi, end) - max(lo, start) + 1)'
        self.assertFalse(bench.grade(case, json.dumps({'expression': wrong})))

    def test_partial_last_pages_and_negative_offsets_are_graded(self):
        case = bench.CASES['page-start']
        for expression in ('min(max(0, requested), max(0, total - 1)) // size * size',
                           'max(0, min(requested // size, (total - 1) // size)) * size'):
            self.assertTrue(bench.grade(case, json.dumps({'expression': expression})))
        self.assertFalse(bench.grade(case, '{"expression":"max(0, min(requested, total - size) // size * size)"}'))

    def test_repairs_grade_behavior_not_the_text_of_the_reference(self):
        # The cases use independent enumerations or stdlib operations as their
        # oracle. These formulae can disagree at the boundaries if a fixture is wrong.
        fixes = {
            'ceiling': '-(-n // d)',
            'wrap-minute': '(target - now) % 1440',
            'last-chunk': '(n - 1) % size + 1 if n else 0',
            'round-away': '(1 if n >= 0 else -1) * ((abs(n) * 2 + d) // (2 * d))',
            'stride': 'max(0, (stop - start + step - 1) // step)',
            'byte-offset': 'min(max(0, i + n if i < 0 else i), n)',
            'batches': 'max(0, (items - spare + width - 1) // width)',
            'rotate': '(index + shift) % width',
            'leap': '29 if year % 400 == 0 or year % 4 == 0 and year % 100 != 0 else 28',
            'symmetric': 'min((b - a) % size, (a - b) % size)',
        }
        for name, expression in fixes.items():
            case = bench.repair_cases()[name]
            with self.subTest(name=name):
                self.assertTrue(bench.grade(case, json.dumps({'expression': expression})))
                # The model must see a parseable function, and returning the
                # original expression must fail for its behavior, not syntax.
                code = case.prompt.split('\n\n')[1]
                function, = ast.parse(code).body
                self.assertEqual(tuple(arg.arg for arg in function.args.args), case.names)
                original = function.body[0].value
                bench.validate_expr(original, case.names)
                self.assertFalse(bench.grade(case, json.dumps({'expression': ast.unparse(original)})))

    def test_unsafe_syntax_is_rejected_even_if_never_reached(self):
        case = bench.CASES['window-overlap']
        answer = 'max(0, min(end, hi) - max(start, lo))'
        for expression in (f'{answer} if True else abs.__call__(0)',
                           f'{answer} if True else sum(i for i in ())',
                           f'{answer} if True else 2 ** 10000000',
                           f'{answer} if True else [0][0]', '+' * 5000 + answer):
            self.assertFalse(bench.grade(case, json.dumps({'expression': expression})))

    def test_reasoning_and_instruction_tasks_reject_schema_cheats(self):
        case = bench.CASES['interval-plan']
        self.assertTrue(bench.grade(case, '{"score":39,"jobs":["B","E","G"]}'))
        self.assertFalse(bench.grade(case, '{"score":39.0,"jobs":["B","E","G"]}'))
        self.assertFalse(bench.grade(case, '{"score":38,"jobs":["B","D","G"]}'))
        self.assertFalse(bench.grade(case, '{"score":7,"score":39,"jobs":["B","E","G"]}'))
        case = bench.CASES['release-notice']
        good = 'HOLD\nrisks: auth, db\nnext: Mira'
        self.assertTrue(bench.grade(case, good + '\n'))
        for bad in (good.lower(), f'```\n{good}\n```', good + '\nReason: timeline',
                    good.replace('auth, db', 'db, auth')):
            self.assertFalse(bench.grade(case, bad))


class TimedResponse(io.BytesIO):
    status = 200

    def __init__(self, *pieces):
        super().__init__()
        self.pieces = iter(pieces)
        self.now = 0.0

    def read1(self, _size):
        self.now += 1.0
        return next(self.pieces, b'')


class StreamTests(unittest.TestCase):
    def test_native_ttft_is_distinct_from_rendered_answer_and_role_header(self):
        response = TimedResponse(
            events(frame({'role': 'assistant', 'content': ''})),
            events(frame(token_ids=[9])),
            events(frame({'reasoning_content': 'hidden'})),
            events(frame({'content': '\n'})),
            events(frame({'content': '{"count":1008}'})),
            events(frame(finish='stop'), {'choices': [], 'usage': {
                'completion_tokens': 12, 'completion_tokens_details': {'reasoning_tokens': 4},
                'prompt_tokens': 80, 'prompt_tokens_details': {'cached_tokens': 0},
            }}) + b'data: [DONE]\n\n',
        )
        with patch.object(bench, 'open_chat', return_value=response), patch.object(bench.time, 'monotonic', lambda: response.now):
            row = bench.attempt(('127.0.0.1', 1), {}, bench.CASES['digit-lock'], 9, None)
        self.assertTrue(row['correct'])
        self.assertEqual((row['ttft_s'], row['first_visible_s'], row['wall_s']), (2.0, 5.0, 6.0))
        self.assertEqual(row['ttft_source'], 'native-token-event')
        self.assertEqual((row['completion_tokens'], row['reasoning_tokens'], row['cached_tokens']), (12, 4, 0))
        self.assertIsNone(row['visible_tokens'])  # 12 - 4 includes native control tokens.

    def test_deadline_errors_from_shared_client_are_counted_as_timeouts(self):
        with (patch.object(bench, 'open_chat', side_effect=bench.client.ApiError('private')),
              patch.object(bench.time, 'monotonic', side_effect=[0.0, 3.5, 3.6])):
            row = bench.attempt(('127.0.0.1', 1), {}, bench.CASES['digit-lock'], 3, None)
        self.assertEqual(row['error'], 'timeout')
        self.assertFalse(row['correct'])

    def test_truncated_or_disconnected_correct_json_is_not_success(self):
        for trailer, truncated, error in ((b'data: [DONE]\n\n', True, None), (b'', True, 'stream-incomplete')):
            with self.subTest(trailer=trailer):
                response = TimedResponse(events(frame({'content': '{"count":1008}'}), frame(finish='length')) + trailer)
                with patch.object(bench, 'open_chat', return_value=response):
                    row = bench.attempt(('127.0.0.1', 1), {}, bench.CASES['digit-lock'], 3, None)
                self.assertFalse(row['correct'])
                self.assertEqual((row['truncated'], row['error'], row['empty']), (truncated, error, False))
                self.assertEqual(row['ttft_source'], 'stream-text')
                self.assertIsNone(row['reasoning_tokens'])

    def test_tokenizer_reencodes_full_text_not_individual_deltas(self):
        def encode(text, *, add_special_tokens):
            counts = {'hello': 1, '{"count":1008}': 6}
            self.assertFalse(add_special_tokens)
            return SimpleNamespace(ids=range(counts[text]))

        response = TimedResponse(events(frame({'reasoning_content': 'hel'}), frame({'reasoning': 'lo'}),
                                        frame({'content': '{"cou'}), frame({'content': 'nt":1008}'}),
                                        frame(finish='stop')) + b'data: [DONE]\n\n')
        with patch.object(bench, 'open_chat', return_value=response):
            row = bench.attempt(('127.0.0.1', 1), {}, bench.CASES['digit-lock'], 3, SimpleNamespace(encode=encode))
        self.assertTrue(row['correct'])
        self.assertEqual((row['reasoning_reencoded_tokens'], row['visible_reencoded_tokens']), (1, 6))
        self.assertIsNone(row['reasoning_tokens'])
        self.assertIsNone(row['visible_tokens'])

    def test_local_tokenizer_error_does_not_discard_a_correct_attempt(self):
        def encode(_text, **_):
            raise Exception('UNTRUSTED_TOKENIZER_ERROR_TEXT')

        response = TimedResponse(events(frame({'content': '{"count":1008}'}), frame(finish='stop')) + b'data: [DONE]\n\n')
        with patch.object(bench, 'open_chat', return_value=response):
            row = bench.attempt(('127.0.0.1', 1), {}, bench.CASES['digit-lock'], 3, SimpleNamespace(encode=encode))
        self.assertTrue(row['correct'])
        self.assertIsNone(row['visible_reencoded_tokens'])
        self.assertTrue(row['tokenizer_failed'])
        self.assertNotIn('UNTRUSTED_TOKENIZER_ERROR_TEXT', json.dumps(row))

    def test_elapsed_time_per_success_includes_wrong_empty_truncated_and_failed_attempts(self):
        rows = [dict(wall_s=wall, ttft_s=None, first_visible_s=None, correct=correct,
                     empty=empty, truncated=truncated, error=error)
                for wall, correct, empty, truncated, error in (
                    (2, True, False, False, None), (1, False, False, False, None),
                    (3, False, True, True, None), (4, False, True, False, 'timeout'),
                )]
        self.assertEqual(bench.summarize(rows)['seconds_per_correct'], 10)
        self.assertEqual([bench.summarize(rows)[key] for key in ('failures', 'empty', 'truncated')], [1, 2, 1])
        self.assertIsNone(bench.summarize(rows[1:])['seconds_per_correct'])


class LoopbackTests(unittest.TestCase):
    def test_discovers_model_and_streams_chunked_http_without_credentials_or_redirects(self):
        seen = []
        ready_for_body = threading.Event()
        read_stream = bench.client.stream_events

        def stream_events(path, response):
            ready_for_body.set()
            yield from read_stream(path, response)

        class Handler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, *_):
                pass

            def do_GET(self):
                seen.append((self.command, self.path, self.headers.get('Authorization')))
                payload = b'{"data":[{"id":"fixture-model"}]}'
                self.send_response(200)
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append((self.command, self.path, self.headers.get('Authorization'), request['model']))
                if request.get('stream') is not True:
                    self.send_response(307)
                    self.send_header('Location', '/redirect')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                if not ready_for_body.wait(3):  # Force post-header socket reads in the client.
                    return
                text = events(frame(token_ids=[1]), frame({'content': '{"count":1008}'}), frame(finish='stop'))
                text += b'data: [DONE]\n\n'
                # Divide within SSE fields, so line parsing must survive HTTP chunk boundaries.
                for piece in (text[:3], text[3:73], text[73:]):
                    self.wfile.write(f'{len(piece):x}\r\n'.encode() + piece + b'\r\n')
                self.wfile.write(b'0\r\n\r\n')

        with HTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
            thread.start()
            try:
                model, _ = bench.discover_model(server.server_address, 3)
                case = bench.CASES['digit-lock']
                with patch.object(bench.client, 'stream_events', stream_events):
                    row = bench.attempt(server.server_address, {'model': model, 'stream': True}, case, 3, None)
                self.assertTrue(row['correct'])
                self.assertLessEqual(row['ttft_s'], row['first_visible_s'])
                result = bench.attempt(server.server_address, {'model': model}, case, 3, None)
                self.assertEqual((result['error'], result['http_status']), ('http-error', 307))
            finally:
                server.shutdown()
                thread.join(timeout=3)
        self.assertEqual(seen, [('GET', '/v1/models', None),
                                ('POST', '/v1/chat/completions', None, 'fixture-model'),
                                ('POST', '/v1/chat/completions', None, 'fixture-model')])


class CLITests(unittest.TestCase):
    def test_public_math_uses_pinned_loader_and_counts_wrong_final_answers(self):
        import academic_cases
        math = academic_cases.gsm8k_cases([{'question': 'Count these.', 'answer': '#### 37'}])
        good = TimedResponse(events(frame({'content': 'ANSWER: 37'}), frame(finish='stop')) + b'data: [DONE]\n\n')
        wrong = TimedResponse(events(frame({'content': 'ANSWER: 38'}), frame(finish='stop')) + b'data: [DONE]\n\n')
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / 'out.json'
            argv = ['--url', 'http://127.0.0.1:1', '--model', 'local', '--tiers', 'off,high',
                    '--public', tmp, '--suite', 'gsm8k', '--receipt', str(receipt)]
            with (patch.object(academic_cases, 'cases', return_value=math),
                  patch.object(bench, 'open_chat', side_effect=[good, wrong]), redirect_stdout(io.StringIO())):
                self.assertEqual(bench.main(argv), 0)
            data = json.loads(receipt.read_bytes())
            self.assertEqual([r['correct'] for r in data['rows']], [True, False])
            self.assertEqual(data['sampling_summary']['temperature']['status'], 'unknown')
            self.assertNotIn('seed', data['sampling_summary'])
            self.assertEqual(data['rows'][0]['seed'], data['rows'][1]['seed'])
            self.assertEqual(data['summary']['high']['suites']['gsm8k']['correct'], 0)
            self.assertNotIn('Count these.', receipt.read_text())

    def test_unverified_public_inputs_never_reach_the_server(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench, 'open_chat') as send:
            receipt = Path(tmp) / 'out.json'
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                bench.main(['--url', 'http://127.0.0.1:1', '--model', 'local',
                            '--public', tmp, '--receipt', str(receipt)])
            send.assert_not_called()
            self.assertFalse(receipt.exists())

    def test_forced_reasoning_close_cannot_use_the_last_output_slot(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()):
            path = Path(tmp) / 'unused.json'
            with self.assertRaises(SystemExit):
                bench.main(['--url', 'http://127.0.0.1:1', '--model', 'local', '--tiers', 'low',
                            '--low-budget', '8', '--max-tokens', '9', '--receipt', str(path)])
            self.assertFalse(path.exists())

    def test_off_low_high_xhigh_use_matched_inputs_and_redact_server_text(self):
        requests = []
        private = 'RESPONSE_MUST_NOT_APPEAR_IN_RECEIPT'

        def open_chat(_address, body, _timeout):
            requests.append(body)
            return TimedResponse(events(frame({'content': private}), frame(finish='stop')) + b'data: [DONE]\n\n')

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            receipt = Path(tmp) / 'run.json'
            argv = ['--url', 'http://localhost:8888/v1', '--model', 'local', '--suite', 'coding', '--max-tokens', '900',
                    '--low-budget', '16', '--high-budget', '128', '--xhigh-budget', '512', '--receipt', str(receipt)]
            with patch.object(bench, 'open_chat', side_effect=open_chat), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(bench.main(argv), 0)
            raw = receipt.read_text()
            self.assertNotIn(private, raw + output.getvalue())
            self.assertNotIn(requests[0]['messages'][0]['content'], raw)
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
        result = json.loads(raw)
        self.assertEqual(len(result['rows']), 8)
        self.assertEqual(len({r['cache_salt'] for r in requests}), 8)
        for group in (requests[:4], requests[4:]):
            group.sort(key=lambda request: request.get('thinking_token_budget', 0))
            self.assertEqual([r.get('thinking_token_budget') for r in group], [None, 16, 128, 512])
            self.assertEqual([r['reasoning_effort'] for r in group], ['none', 'low', 'high', 'xhigh'])
            self.assertEqual([r['chat_template_kwargs']['enable_thinking'] for r in group], [False, True, True, True])
            self.assertTrue(all(r['seed'] == group[0]['seed'] and r['messages'] == group[0]['messages'] for r in group))
            self.assertTrue(all(r['max_tokens'] == 900 and r['stream'] for r in group))

    def test_default_suite_is_balanced_and_case_filter_keeps_matched_controls(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            results, requests = [], []

            def open_chat(_address, body, _timeout):
                requests.append(body)
                return TimedResponse(events(frame(finish='stop')) + b'data: [DONE]\n\n')

            argv = ['--url', 'http://127.0.0.1:8888', '--model', 'local']
            with patch.object(bench, 'open_chat', side_effect=open_chat), redirect_stdout(io.StringIO()):
                for index, more in enumerate(([], ['--case', 'page-start', '--tiers', 'off,high'])):
                    receipt = Path(tmp) / f'run-{index}.json'
                    self.assertEqual(bench.main([*argv, '--receipt', str(receipt), *more]), 0)
                    results.append(json.loads(receipt.read_text()))
        default, subset = results
        self.assertEqual(len(default['rows']), 24)
        for tier in ('off', 'low', 'high', 'xhigh'):
            self.assertEqual({suite: stats['attempts'] for suite, stats in default['summary'][tier]['suites'].items()},
                             {'coding': 2, 'reasoning': 2, 'instruction': 2})
        self.assertEqual(len(subset['rows']), 2)
        full = {(r['case'], r['tier']): (r['seed'], r['prompt_sha256']) for r in default['rows']}
        for row in subset['rows']:
            self.assertEqual((row['seed'], row['prompt_sha256']), full[row['case'], row['tier']])
        self.assertTrue(set(r['cache_salt'] for r in requests[:24]).isdisjoint(r['cache_salt'] for r in requests[24:]))

    def test_transport_failure_is_retained_without_losing_other_tier_results(self):
        def open_chat(_address, body, _timeout):
            if body['reasoning_effort'] == 'high':
                raise bench.client.ApiError('UNTRUSTED_FAILURE_WITH_PROMPT')
            return TimedResponse(events(frame({'content': '{"count":1008}'}), frame(finish='stop')) + b'data: [DONE]\n\n')

        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            receipt = Path(tmp) / 'benchmark.json'
            argv = ['--url', 'http://localhost:8888', '--model', 'fixture', '--case', 'digit-lock', '--receipt', str(receipt)]
            with patch.object(bench, 'open_chat', side_effect=open_chat), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(bench.main(argv), 2)
            raw = receipt.read_text()
        self.assertNotIn('UNTRUSTED_FAILURE_WITH_PROMPT', raw + output.getvalue())
        result = json.loads(raw)
        self.assertFalse(result['complete'])
        self.assertEqual(sum(r['correct'] for r in result['rows']), 3)
        failed, = [r for r in result['rows'] if r['error'] is not None]
        self.assertEqual((failed['tier'], failed['error']), ('high', 'transport-or-stream-error'))

    def test_endpoints_cannot_carry_credentials_or_leave_loopback(self):
        self.assertEqual(bench.address('http://localhost:8181/v1/'), ('127.0.0.1', 8181))
        self.assertEqual(bench.address('http://[::1]:8181'), ('::1', 8181))
        for url in ('http://example.test:8181', 'https://localhost:8181', 'http://localhost.evil:8181',
                    'http://secret@127.0.0.1', 'http://127.0.0.1?token=secret', 'http://127.0.0.1/elsewhere',
                    'http://127.0.0.1:0', 'http://127.0.0.1:', 'http://localhost\n:80'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bench.address(url)


if __name__ == '__main__':
    unittest.main()
