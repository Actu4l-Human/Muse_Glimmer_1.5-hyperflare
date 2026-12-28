import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import bench_agentperf as bench


class AgentPerfTest(unittest.TestCase):
    def setUp(self):
        self.bench = bench
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.cache = Path(temp)
        self.dir = self.cache / bench.REVISION
        self.dir.mkdir()
        self.tasks = (self.make_task('first', 2), self.make_task('second', 1))
        self.enterContext(patch.object(bench, 'TASKS', self.tasks))
        self.enterContext(patch.dict(os.environ, {
            'API_KEY': 'fixture-secret-key', 'API_URL': 'http://192.0.2.1:1',
            'http_proxy': 'http://192.0.2.1:1', 'HTTP_PROXY': 'http://192.0.2.1:1',
            'NO_PROXY': '', 'no_proxy': '',
        }))

    def make_task(self, name, count):
        raw = b''
        for index in range(count):
            messages = [{'role': 'system', 'content': 'fixture-secret-prompt'},
                        {'role': 'user', 'content': name}]
            if index:
                messages.extend([
                    {'role': 'assistant', 'content': 'fixture-recorded-output', 'tool_calls': [
                        {'id': 'fixture-id', 'type': 'function',
                         'function': {'name': 'shell', 'arguments': '{"command":"exit 99"}'}}]},
                    {'role': 'tool', 'tool_call_id': 'fixture-id', 'content': 'fixture-recorded-tool-output'},
                ])
            tools = [{'type': 'function', 'function': {'name': 'shell', 'parameters': {'type': 'object'}}}]
            row = {'version': 1, 'task_id': name, 'conversation_idx': index, 'turn_id': f'{name}-{index}',
                   'messages': messages, 'tools': tools, 'target_output_tokens': 4 + index,
                   'recorded_completion_tokens': 17, 'recorded_tool_calls_after': [{'action': {'command': 'exit 99'}}]}
            raw += json.dumps(row).encode() + b'\n'
        (self.dir / f'{name}.jsonl').write_bytes(raw)
        return self.bench.Task(name, count, len(raw), hashlib.sha256(raw).hexdigest(), 8192)

    def serve(self, responses, *, context=65536, version='0.7.5'):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def send(self, body, status=200, mime='application/json', **headers):
                self.send_response(status)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(body)))
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.path == '/v1/models':
                    self.send(json.dumps({'data': [{'id': 'fixture-private-model',
                                                    'flare': {'sampling_defaults': {'top_p': .95},
                                                              'sampling_ranges': {'top_p': None}},
                                                    'max_model_len': context}]}).encode())
                elif self.path == '/api/version':
                    self.send(json.dumps({'version': version}).encode())
                else:
                    self.send(b'', 404)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                index = len(seen)
                seen.append((self.path, self.headers.get('Authorization'), body))
                event_bytes, status, headers = responses[index]
                self.send(event_bytes, status, 'text/event-stream', **headers)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 1)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port, seen

    @staticmethod
    def stream(completion, *, cached=None, finish='length', done=True):
        def event(chunk):
            return b'data: ' + json.dumps(chunk).encode() + b'\r\n\r\n'

        usage = {'prompt_tokens': 80, 'completion_tokens': completion}
        stats = {'usage': usage, 'choices': []}
        if cached is not None:
            if cached == 60:
                stats['timings'] = {'cache_n': cached}
            else:
                usage['prompt_tokens_details'] = {'cached_tokens': cached}
        role = {'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]}
        reasoning = {'choices': [{'index': 0, 'delta': {'reasoning_content': 'fixture-secret-output'}}]}
        end = {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}
        raw = b''.join(map(event, (role, reasoning, end, stats)))
        return raw + (b'data: [DONE]\r\n\r\n' if done else b''), 200, {}

    def run_cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = self.bench.main(['--cache-dir', str(self.cache), *args])
        return status, out.getvalue(), err.getvalue()

    def test_fixed_history_replays_serially_and_accounts_for_partial_cache_coverage(self):
        port, requests = self.serve([self.stream(4, cached=0), self.stream(5, cached=60), self.stream(4)])
        status, out, err = self.run_cli('--port', str(port), '--task', 'second', '--task', 'first')
        self.assertEqual((status, err), (0, ''))
        receipt = json.loads(out)
        self.assertEqual([row['task_id'] for row in receipt['tasks']], ['first', 'second'])
        self.assertEqual((receipt['engine_version'], receipt['context_tokens']), ('0.7.5', 65536))
        self.assertEqual([(path, auth, body['max_tokens']) for path, auth, body in requests],
                         [('/v1/chat/completions', 'Bearer fixture-secret-key', n) for n in (4, 5, 4)])
        first, follow, last = [request[2] for request in requests]
        self.assertEqual((first['temperature'], first['top_p'], first['top_k'], first['min_p']), (0.7, 0.8, 20, 0.0))
        top_p = receipt['sampling_summary']['top_p']
        self.assertEqual((top_p['requested'], top_p['status'], top_p['implied']), (.8, 'clamped', .95))
        self.assertIsNone(receipt['sampling_summary']['temperature']['implied'])
        self.assertIs(first['ignore_eos'], True)
        self.assertIs(first['stream_options']['include_usage'], True)
        self.assertEqual(first['messages'][0], follow['messages'][0])
        self.assertRegex(first['messages'][0]['content'], r'^(\d ){31}\d\nPerformance replay cache namespace\.')
        self.assertEqual(follow['messages'][-1], {'role': 'tool', 'tool_call_id': 'fixture-id',
                                                 'content': 'fixture-recorded-tool-output'})
        self.assertEqual(follow['tools'][0]['function']['name'], 'shell')
        self.assertEqual(last['messages'][-1], {'role': 'user', 'content': 'second'})
        self.assertEqual(receipt['aggregate']['completion_tokens'], 13)
        self.assertEqual(receipt['aggregate']['requested_completion_tokens'], 13)
        self.assertAlmostEqual(receipt['completion_tokens_per_replay_s'], 13 / receipt['replay_elapsed_s'])
        self.assertEqual(receipt['aggregate']['cache']['observed_turns'], 2)
        self.assertEqual(receipt['aggregate']['cache']['cached_prompt_tokens'], 60)
        self.assertEqual(receipt['aggregate']['cache']['prompt_token_fraction'], 0.375)
        self.assertAlmostEqual(receipt['aggregate']['completion_tokens_per_wall_s'],
                               13 / receipt['aggregate']['wall_s'])
        self.assertGreater(receipt['aggregate']['ttft_s']['p50'], 0)
        self.assertNotIn('fixture-', out)

    def test_failed_streams_are_counted_without_reflected_text_or_redirect(self):
        error = (b'fixture-secret-prompt fixture-secret-key', 307, {'Location': 'http://192.0.2.1:1/redirect'})
        port, requests = self.serve([self.stream(2, finish='stop'), self.stream(5, done=False), error])
        status, out, err = self.run_cli('--port', str(port))
        self.assertEqual(status, 1)
        self.assertEqual(len(requests), 3)
        self.assertNotIn('fixture-', out + err)
        aggregate = json.loads(out)['aggregate']
        self.assertEqual(aggregate['failure_counts'], {'exact_output_mismatch': 1, 'http_307': 1, 'stream': 1})
        self.assertEqual(aggregate['failed_turns'], 3)
        self.assertEqual(aggregate['requested_completion_tokens'], 13)
        self.assertIsNone(json.loads(out)['completion_tokens_per_replay_s'])
        self.assertIsNone(aggregate['ttft_s']['p50'])
        self.assertIsNone(aggregate['cache']['cached_prompt_tokens'])

    def test_smoke_only_runs_first_selected_turn_and_does_not_download(self):
        (self.dir / 'first.jsonl').unlink()
        port, requests = self.serve([self.stream(4)])
        with patch.object(self.bench, 'download_trace', side_effect=AssertionError('unexpected external request')):
            status, out, _ = self.run_cli('--port', str(port), '--task', 'second', '--smoke')
        self.assertEqual(status, 0)
        self.assertEqual(len(requests), 1)
        self.assertEqual(json.loads(out)['aggregate']['attempted_turns'], 1)

    def test_bad_cache_is_rejected_before_inference(self):
        (self.dir / 'second.jsonl').write_bytes(b'fixture-private-cache-content')
        port, requests = self.serve([])
        with patch.object(self.bench, 'download_trace', side_effect=AssertionError('unexpected external request')):
            status, out, err = self.run_cli('--port', str(port))
        self.assertEqual(status, 2)
        self.assertEqual(requests, [])
        self.assertEqual(out, '')
        self.assertNotIn('fixture-', err)
        self.assertIn('--prepare', err)

    def test_prepare_rejects_wrong_bytes_before_creating_cache_file(self):
        path = self.dir / 'second.jsonl'
        data = path.read_bytes()
        path.unlink()
        with patch.object(self.bench, 'download_trace', return_value=b'x' * len(data)):
            status, _, _ = self.run_cli('--prepare', '--task', 'second')
        self.assertEqual(status, 2)
        self.assertFalse(path.exists())
        with patch.object(self.bench, 'download_trace', return_value=data):
            status, _, _ = self.run_cli('--prepare', '--task', 'second')
        self.assertEqual(status, 0)
        self.assertEqual(path.read_bytes(), data)

    def test_native_ttft_uses_role_header_and_visible_ttft_uses_complete_payload(self):
        wire, _, _ = self.stream(4)
        role, reasoning, finish, stats, done, _ = wire.split(b'\r\n\r\n')
        reads = [(role + b'\r\n\r\n', 0.1), (reasoning[:15], 1.2), (reasoning[15:] + b'\r\n\r\n', 1.5),
                 (b'\r\n\r\n'.join((finish, stats, done, b'')), 2.0)]
        sample = self.bench.measure(reads, 4, 'exact')
        self.assertEqual(sample['ttft_s'], 0.1)
        self.assertEqual(sample['visible_ttft_s'], 1.5)

    def test_known_short_context_refuses_full_run_but_can_smoke(self):
        port, requests = self.serve([self.stream(4)], context=4096, version='0.7.7+local')
        self.assertEqual(self.run_cli('--port', str(port))[0], 2)
        self.assertEqual(requests, [])
        status, out, _ = self.run_cli('--port', str(port), '--smoke')
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out)['engine_version'], '0.7.7')
        self.assertEqual(len(requests), 1)

    def test_recorded_checks_naturally_terminated_tool_arguments(self):
        def replay(arguments):
            chunks = [
                {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': 'fixture-private-id',
                    'function': {'name': 'shell', 'arguments': '{"command":'}}]}}]},
                {'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0,
                    'function': {'arguments': arguments}}]}}]},
                {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]},
                {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 3}},
            ]
            return b''.join(b'data: ' + json.dumps(c).encode() + b'\n\n' for c in chunks) + b'data: [DONE]\n\n', 200, {}

        port, requests = self.serve([replay('"exit 99"}'), replay('not_json')])
        status, out, err = self.run_cli('--port', str(port), '--task', 'first', '--output-token-policy', 'recorded')
        self.assertEqual(status, 1)
        self.assertNotIn('fixture-', out + err)
        self.assertNotIn('exit 99', out + err)
        self.assertNotIn('ignore_eos', requests[0][2])
        aggregate = json.loads(out)['aggregate']
        self.assertEqual(aggregate['completion_tokens'], 3)
        self.assertEqual(aggregate['failure_counts'], {'recorded_transport_mismatch': 1})


if __name__ == '__main__':
    unittest.main()
