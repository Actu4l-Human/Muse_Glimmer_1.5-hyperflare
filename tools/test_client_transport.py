"""Wire-level checks for the common inference transport. No real server or credentials."""
from decimal import Decimal
import http.server
import io
import json
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import client

TOOLS = Path(__file__).resolve().parent
KEY = 'synthetic-transport-key'
MARKER = 'private-server-text'
DELTA = {'choices': [{'index': 0, 'delta': {'content': 'hi'}}]}
FINISH = {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'stop'}]}
USAGE = {'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}
CHAT = {'choices': [{'message': {'content': 'OK'}, 'finish_reason': 'stop'}]}


def events(*chunks):
    return b''.join(b'data: ' + json.dumps(c).encode() + b'\n\n' for c in chunks) + b'data: [DONE]\n\n'


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self):
        server = self.server
        if self.path in ('/slow-header', '/slow-chunk'):
            self.wfile.write(b'HTTP/1.1 200 OK\r\n')
            if self.path == '/slow-header':
                self.wfile.write(b'X-Note: ')
                end = b'\r\nContent-Length: 2\r\n\r\n{}'
            else:
                self.wfile.write(b'Transfer-Encoding: chunked\r\n\r\n2;info=')
                end = b'\r\n{}\r\n0\r\n\r\n'
            try:
                for _ in range(40):
                    self.wfile.write(b'x')
                    time.sleep(.025)
                self.wfile.write(end)
            except OSError:
                pass  # the client should close without waiting for the line to end
            return
        request = {}
        if self.command == 'POST':
            request = json.loads(self.rfile.read(int(self.headers['Content-Length'])), parse_float=Decimal)
            server.last_post = request
        server.requests.append((self.path, self.headers.get('Authorization'), request.get('model')))
        if self.command == 'DELETE':
            server.deleted.append((self.path, self.headers.get('Authorization'), self.headers.get('Content-Length')))
        body = server.body
        if body is None:
            if self.path.endswith('/models'):
                card = {'id': server.model}
                if server.flare is not None:
                    card['flare'] = server.flare
                body = json.dumps({'data': [card, *server.extra_models]}).encode()
            elif request.get('stream'):
                body = events(DELTA, FINISH, USAGE | {'tensorfold': {'tokens_per_second': 42, 'prefill_seconds': .5},
                                                       'usage': USAGE['usage'] | {'prompt_tokens_details': {'cached_tokens': 0}}})
            else:
                body = json.dumps(CHAT).encode()
        self.send_response(server.status)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        try:
            for start in range(0, len(body), server.chunk):
                self.wfile.write(body[start:start + server.chunk])
                if server.delay:
                    time.sleep(server.delay)
        except OSError:
            pass  # expected if the client rejected the response partway through

    do_GET = do_POST = do_DELETE = answer


class TransportTest(unittest.TestCase):
    def serve(self, model='custom-model'):
        server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        server.model, server.requests, server.deleted = model, [], []
        server.flare = server.last_post = None
        server.extra_models = []
        server.body, server.status, server.chunk, server.delay = None, 200, 65536, 0
        server.url = f'http://127.0.0.1:{server.server_port}'
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.01,), daemon=True).start()
        return server

    def setUp(self):
        self.server = self.serve()
        self.enterContext(patch.dict(os.environ))
        for name in list(os.environ):
            if name in ('API_KEY', 'SECOND_API_KEY', 'MODEL') or name.lower().endswith('_proxy'):
                os.environ.pop(name)
        self.enterContext(patch.object(client, 'API_URL', self.server.url))
        self.enterContext(patch.object(client, '_MODEL', None))
        self.enterContext(patch.object(client, '_MODEL_URL', None))
        self.enterContext(patch.object(client, '_MODEL_CARDS', None))

    def tool(self, *args, **env):
        return subprocess.run([sys.executable, '-B', *args], cwd=TOOLS, capture_output=True, text=True, timeout=10,
                              env={**os.environ, 'API_URL': self.server.url, 'API_KEY': KEY, **env})

    def test_direct_requests_ignore_proxy_without_bypass_and_discover_the_model(self):
        proxy = self.serve('wrong-model')
        for args in (('client.py', 'hello'), ('client.py', '--stream', 'hello'), ('bench.py',),
                     ('bench_streams.py', self.server.url + '/v1/', '--prefill-only', '--sizes', '50', '--reps', '1')):
            with self.subTest(args=args):
                self.server.requests.clear()
                result = self.tool(*args, API_URL=self.server.url + '/v1', http_proxy=proxy.url, DECODE_ONLY='1')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(KEY, result.stdout + result.stderr)
                self.assertFalse(proxy.requests)
                listing, *chats = self.server.requests
                self.assertEqual(listing, ('/v1/models', 'Bearer ' + KEY, None))
                self.assertEqual(set(chats), {('/v1/chat/completions', 'Bearer ' + KEY, self.server.model)})

    def test_prefix_and_model_cache_follow_the_selected_endpoint(self):
        other = self.serve('other')
        for server, suffix in ((self.server, '/gw/v1/'), (other, '/gw/'), (self.server, '/gw')):
            client.API_URL = server.url + suffix
            client.chat([])
            self.assertEqual(server.requests[-1], ('/gw/v1/chat/completions', None, server.model))
        with patch.dict(os.environ, MODEL='override'):
            client.API_URL = other.url
            bench.run('hello', 16)
            self.assertEqual(other.requests[-1], ('/v1/chat/completions', None, 'override'))
            self.assertEqual(len(other.requests), 3)  # no lookup with an explicit override

    def test_sampling_metadata_requires_discovery_for_the_current_endpoint(self):
        defaults = {'temperature': 1.0}
        ranges = {'temperature': {'min': 0.05, 'max': 2.0}}
        self.server.flare = {'sampling_defaults': defaults, 'sampling_ranges': ranges, 'other': 'ignored'}
        other = self.serve('other')
        self.assertEqual(client.model_sampling(), {})
        self.assertEqual(client.model_id(), self.server.model)
        client.API_URL = self.server.url + '/v1/'
        self.assertEqual(client.model_sampling(), {'sampling_defaults': defaults, 'sampling_ranges': ranges})
        with patch.dict(os.environ, MODEL='override'):
            self.assertEqual(client.model_id(), 'override')
            self.assertEqual(client.model_sampling(), {})
        self.assertEqual(self.server.requests, [('/v1/models', None, None)])
        client.API_URL = other.url
        self.assertEqual(client.model_sampling(), {})
        self.assertFalse(other.requests)
        self.assertEqual(client.model_id(), 'other')
        self.assertEqual(client.model_sampling(), {})
        self.assertEqual(other.requests, [('/v1/models', None, None)])

    def test_cli_strict_sampling_refuses_before_streaming_or_extra_choices(self):
        self.server.flare = {'sampling_defaults': {'temperature': 1}, 'sampling_ranges': {'temperature': None}}
        for mode in ([], ['--stream'], ['--choices', '2']):
            with self.subTest(mode=mode):
                self.server.requests.clear()
                result = self.tool('client.py', '--strict-sampling', '--temperature', '0', *mode, 'hello')
                self.assertEqual(result.returncode, client.CANNOT_RUN, result.stderr)
                self.assertIn('temperature=0', result.stderr)
                self.assertIn('clamp', result.stderr)
                self.assertEqual(self.server.requests, [('/v1/models', 'Bearer ' + KEY, None)])

    def test_plain_and_smart_resume_only_the_requested_namespace_and_warn_on_default_clamps(self):
        self.server.flare = {'sampling_ranges': {'temperature': {'min': .7, 'max': 1.0}}}
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'namespace')
            salts = []
            for tool in ('client.py', 'smart_client.py'):
                result = self.tool(tool, '--cache-session', path, 'hello')
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('clamp', result.stderr)
                salt = self.server.last_post['cache_salt']
                self.assertNotIn(salt, result.stderr + result.stdout)
                salts.append(salt)
            self.assertEqual(salts[0], salts[1])
            self.assertEqual(self.tool('client.py', 'hello').returncode, 0)
            self.assertNotIn('cache_salt', self.server.last_post)

    def test_cli_warns_about_clamps_without_rewriting_the_request(self):
        self.server.flare = {'sampling_ranges': {'temperature': {'min': .7, 'max': 1.0}}}
        result = self.tool('client.py', '--stream', '--temperature', '.1', 'hello')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('temperature=0.1', result.stderr)
        self.assertIn('0.7', result.stderr)
        self.assertIn('clamp', result.stderr)
        self.assertNotIn(KEY, result.stdout + result.stderr)
        self.assertEqual(self.server.last_post['temperature'], Decimal('.1'))
        self.assertEqual(len(self.server.requests), 2)

    def test_cli_strict_sampling_matches_override_not_first_model(self):
        self.server.flare = {'sampling_ranges': {'temperature': {'min': .7, 'max': 1.0}}}
        self.server.extra_models = [{'id': 'second', 'flare': {'sampling_ranges': {'temperature': {'min': .1, 'max': .3}}}}]
        result = self.tool('client.py', '--strict-sampling', '--temperature', '.1', 'hello', MODEL='second')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('clamp', result.stderr)
        self.assertEqual(self.server.requests, [('/v1/models', 'Bearer ' + KEY, None),
                                               ('/v1/chat/completions', 'Bearer ' + KEY, 'second')])
        self.server.requests.clear()
        result = self.tool('client.py', '--strict-sampling', '--temperature', '.8', 'hello', MODEL=MARKER)
        self.assertEqual(result.returncode, client.CANNOT_RUN)
        self.assertIn('cannot verify', result.stderr)
        self.assertNotIn(MARKER, result.stderr)
        self.assertEqual(self.server.requests, [('/v1/models', 'Bearer ' + KEY, None)])

    def test_library_sampling_check_uses_body_override_and_reuses_listing(self):
        self.server.flare = {'sampling_ranges': {'top_k': {'min': 1, 'max': 100}}}
        self.server.extra_models = [{'id': 'second', 'flare': {'sampling_defaults': {'top_k': 5},
                                                              'sampling_ranges': {'top_k': None}}}]
        with self.assertRaisesRegex(client.ApiError, 'top_k=20.*5'):
            client.chat([], temperature=None, model='second', top_k=20, strict_sampling=True)
        client.chat([], temperature=None, model='second', top_k=5, strict_sampling=True)
        self.assertEqual(self.server.requests, [('/v1/models', None, None), ('/v1/chat/completions', None, 'second')])
        self.assertEqual(self.server.last_post['top_k'], 5)

    def test_no_sampling_lookup_with_no_nonnull_clampable_controls(self):
        with patch.dict(os.environ, MODEL='unchecked'):
            client.chat([], temperature=None, seed=0, top_p=None, strict_sampling=True)
        self.assertEqual(self.server.requests, [('/v1/chat/completions', None, 'unchecked')])

    def test_sampling_listing_does_not_cross_credentials(self):
        self.server.flare = {'sampling_ranges': {'temperature': {'min': .7, 'max': 1.0}}}
        with client.using_key(KEY):
            self.assertEqual(client.model_id(), self.server.model)
        self.assertEqual(client.model_sampling(), {})
        self.server.flare = {'sampling_ranges': {'temperature': {'min': .1, 'max': .3}}}
        self.server.model = 'second-tenant'
        client.chat([], temperature=.2, strict_sampling=True)
        self.assertEqual(self.server.requests, [('/v1/models', 'Bearer ' + KEY, None),
                                                ('/v1/models', None, None),
                                                ('/v1/chat/completions', None, 'second-tenant')])

    def test_nonfinite_json_is_rejected_before_transport(self):
        path = '/v1/chat/completions'
        floats = [float(value) for value in ('nan', 'inf', '-inf')]
        decimals = [Decimal(value) for value in ('NaN', 'sNaN', 'Infinity', '-Infinity')]
        cases = [[value] for value in floats + decimals] + [[Decimal('1.25'), value] for value in floats]
        messages = set()
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(client.ApiError) as caught:
                    client.post_json(path, {'messages': [{'content': MARKER, 'values': values}]}, timeout=2)
                message = str(caught.exception)
                self.assertIn('JSON', message)
                self.assertNotIn(MARKER, message)
                messages.add(message)
        self.assertEqual(len(messages), 1)
        self.assertFalse(self.server.requests)

    def test_finite_decimals_remain_exact_json_numbers_on_the_wire(self):
        exact = Decimal('0.123456789012345678901234567890')
        path = '/v1/chat/completions'
        for values, expected in (([0.125], [Decimal('0.125')]),
                                 ([0.125, exact], [Decimal('0.125'), exact])):
            with self.subTest(values=values):
                client.post_json(path, {'schema': {'enum': values}}, timeout=2)
                self.assertEqual(self.server.last_post['schema']['enum'], expected)

    def test_invalid_and_unprotected_authorities_are_refused_before_io(self):
        with patch.object(client._OPENER, 'open', side_effect=AssertionError('outbound request')):
            for bad in ('ftp://localhost', 'http:///v1', '127.0.0.1:80', 'http://host:99999', 'http://host:abc',
                        'http://[::1', 'http://host:0', 'http://host:80:81', 'http://localhost/..', 'http://host\\x',
                        ' http://localhost', 'http://localhost/\n', 'http://localhost#' + KEY,
                        'http://user:' + KEY + '@localhost', 'http://localhost/v1?token=' + KEY):
                client.API_URL = bad
                with self.subTest(url=bad), self.assertRaisesRegex(client.ApiError, 'API_URL') as err:
                    client.get_json('/v1/models')
                self.assertNotIn(KEY, str(err.exception))
            for url in ('http://remote.invalid', 'http://192.0.2.10', 'http://[2001:db8::1]', 'http://0.0.0.0',
                        'http://[::ffff:127.0.0.1]'):
                client.API_URL = url
                for key in (client.using_key(KEY), patch.dict(os.environ, API_KEY=KEY)):
                    with self.subTest(url=url), key, self.assertRaisesRegex(client.ApiError, 'clear text'):
                        client.load_status()

    def test_local_and_https_credentials_and_unkeyed_http_are_allowed(self):
        for url, key in (('http://127.0.0.2', KEY), ('http://[::1]', KEY), ('http://localhost', KEY),
                         ('https://remote.invalid/v1', KEY), ('http://remote.invalid', '')):
            client.API_URL = url
            with self.subTest(url=url), client.using_key(key), patch.object(client._OPENER, 'open', return_value=io.BytesIO(b'{}')) as call:
                self.assertEqual(client.get_json('/v1/models'), {})
                self.assertEqual(call.call_args.args[0].get_header('Authorization'), 'Bearer ' + key if key else None)

    def test_invalid_environment_url_fails_without_echo_or_traceback(self):
        for args, status in ((('client.py', 'hello'), 2), (('toolcheck.py',), 2), (('bench.py',), 1)):
            result = self.tool(*args, API_URL='http://user:' + KEY + '@127.0.0.1:1', MODEL='explicit')
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertIn('API_URL', result.stderr)
            self.assertNotIn(KEY, result.stdout + result.stderr)
            self.assertNotIn('Traceback', result.stderr)

    def test_bounded_documents_and_reflected_errors(self):
        self.server.body = json.dumps({'pad': MARKER * 40}).encode()
        with patch.object(client, 'JSON_LIMIT', 120), patch.object(client, 'CHAT_LIMIT', 160):
            for call in (lambda: client.get_json('/v1/models'), lambda: client.post_json('/v1/chat/completions', {}),
                         lambda: client.response_bytes('/metrics')):
                with self.assertRaises(client.ApiError) as err:
                    call()
                self.assertNotIn(MARKER, str(err.exception))
            self.assertIn('pad', client.post_json('/tokenize', {}))
        self.server.status = 403
        self.server.body = b'x' * 290 + KEY.encode() + b'end'
        for limit in (300, 512):  # key crosses the byte limit or the diagnostic display limit
            with client.using_key(KEY), patch.object(client, 'ERROR_LIMIT', limit), self.assertRaisesRegex(client.ApiError, '403') as err:
                client.get_json('/v1/models')
            self.assertNotIn(KEY[:8], str(err.exception))

    def test_trickling_json_error_and_stream_share_the_original_deadline(self):
        self.server.chunk, self.server.delay = 4, .025
        for code, stream in ((200, False), (200, True), (403, False)):
            self.server.status = code
            self.server.body = events(DELTA, FINISH, USAGE) if stream else json.dumps({'pad': 'x' * 240}).encode()
            start = time.monotonic()
            with self.subTest(code=code, stream=stream), patch.dict(os.environ, MODEL='m'), self.assertRaisesRegex(
                    client.ApiError, 'timed out' if code == 200 else 'HTTP 403'):
                client.chat([], stream=stream, timeout=.2)
            self.assertLess(time.monotonic() - start, 1.0)

    def test_deadline_interrupts_slow_headers_and_chunk_size_lines(self):
        # Neither line terminates for a second, but each byte arrives before a socket idle timeout.
        for path in ('/slow-header', '/slow-chunk'):
            with self.subTest(path=path):
                start = time.monotonic()
                with self.assertRaisesRegex(client.ApiError, 'timed out'):
                    client.get_json(path, timeout=.12)
                self.assertLess(time.monotonic() - start, .6)

    def test_deletes_only_an_exact_safe_response_id_without_a_body(self):
        for value in (None, '', '..', 'resp_a/b', 'resp_a%2fb', 'resp_a?b', 'resp_a\n', 'réponse', 'a' * 257):
            with self.subTest(value=value), self.assertRaises(client.ApiError):
                client.delete_response(value)
        self.assertEqual(self.server.requests, [])
        receipt = {'id': 'resp_abc-123', 'object': 'response.deleted', 'deleted': True}
        self.server.body = json.dumps(receipt).encode()
        with patch.dict(os.environ, API_KEY=KEY):
            self.assertEqual(client.delete_response('resp_abc-123'), receipt)
        self.assertEqual(self.server.deleted, [('/v1/responses/resp_abc-123', f'Bearer {KEY}', None)])

    def test_cli_sends_the_thinking_cap_separately_from_the_total(self):
        with patch.dict(os.environ, MODEL=self.server.model), patch.object(
                sys, 'argv', ['client.py', '--effort', 'xhigh', '--thinking-budget', '63', '--max-tokens', '128', 'q']), \
                patch.object(sys, 'stdout', io.StringIO()), patch.object(sys, 'stderr', io.StringIO()):
            self.assertEqual(client._cli(), client.PASS)
        sent = self.server.last_post
        self.assertEqual((sent.get('reasoning_effort'), sent.get('thinking_token_budget'), sent['max_tokens'],
                          sent['chat_template_kwargs']), ('xhigh', 63, 128, {'enable_thinking': True}))
        self.assertNotIn('thinking_budget', sent)

    def test_chat_body_rejects_the_obsolete_budget_field_without_discovering_a_model(self):
        with patch.object(client, 'model_id', side_effect=AssertionError('network')):
            with self.assertRaisesRegex(client.ApiError, 'thinking_token_budget'):
                client.chat_body([], thinking=True, thinking_budget=5)

    def test_cli_rejects_a_budget_without_room_for_an_answer(self):
        for argv in (['--thinking-budget', '1'], ['--think', '--effort', 'off'], ['--think', '--thinking-budget', '0'],
                     ['--effort', 'low', '--thinking-budget', '8', '--max-tokens', '8'],
                     ['--effort', 'low', '--thinking-budget', '8', '--max-tokens', '9'],
                     ['--max-tokens', '0'], ['--max-tokens', str(2 ** 31)]):
            with self.subTest(argv=argv), patch.object(sys, 'argv', ['client.py', *argv, 'q']), \
                    patch.object(sys, 'stderr', io.StringIO()):
                with self.assertRaises(SystemExit) as stop:
                    client._cli()
                self.assertEqual(stop.exception.code, client.CANNOT_RUN)
        self.assertEqual(self.server.requests, [])

    def test_helios_whole_and_stream_preserve_reasoning_usage_and_timings(self):
        # Helios sends null usage until its final, choice-less usage chunk. Timings travel there too.
        usage = {'prompt_tokens': 12, 'completion_tokens': 4, 'total_tokens': 16,
                 'prompt_tokens_details': {'cached_tokens': 8}, 'completion_tokens_details': {'reasoning_tokens': 2}}
        timings = {'cache_n': 8, 'prompt_n': 4, 'prompt_ms': 125.0, 'predicted_n': 4, 'predicted_ms': 50.0}
        envelope = {'id': 'chatcmpl-test', 'created': 1234, 'model': self.server.model}

        def chunk(delta, finish=None):
            return envelope | {'object': 'chat.completion.chunk', 'usage': None,
                               'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}

        whole = envelope | {'object': 'chat.completion', 'usage': usage, 'timings': timings,
                            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                                'role': 'assistant', 'reasoning_content': 'thought', 'content': 'OK'}}]}
        streamed = events(chunk({'role': 'assistant', 'content': ''}), chunk({'reasoning_content': 'thought'}),
                          chunk({'content': '\n'}), chunk({'content': 'OK'}), chunk({}, 'stop'), envelope | {
                              'object': 'chat.completion.chunk', 'choices': [], 'usage': usage, 'timings': timings})
        for stream, data in ((False, json.dumps(whole).encode()), (True, streamed)):
            with self.subTest(stream=stream), patch.dict(os.environ, MODEL=self.server.model):
                self.server.body = data
                reply = client.chat([{'role': 'user', 'content': 'hi'}], thinking=True, stream=stream)
                self.assertEqual((reply.content, reply.reasoning, reply.finish_reason),
                                 ('\nOK' if stream else 'OK', 'thought', 'stop'))
                self.assertEqual((reply.prompt_tokens, reply.cached_tokens), (12, 8))
                self.assertEqual((reply.completion_tokens, reply.reasoning_tokens, reply.non_reasoning_tokens), (4, 2, 2))
                self.assertEqual(reply.prefill_seconds, .125)
                if stream:
                    self.assertEqual(reply.first_reasoning_s, reply.first_token_s)
                    self.assertTrue(0 < reply.first_chunk_s < reply.first_reasoning_s < reply.first_visible_s
                                    <= reply.last_token_s <= reply.seconds)
                else:
                    self.assertIsNone(reply.first_visible_s)
                    self.assertIsNone(reply.last_token_s)

    def test_first_visible_ignores_whitespace_chunks_and_the_final_usage_event(self):
        def delta(**value):
            return {'choices': [{'delta': value}]}
        data = events(delta(role='assistant', content=''), delta(reasoning_content='think'), delta(content='\n '),
                      delta(content='Hi'), delta(content=' there'), FINISH, USAGE)
        with patch.dict(os.environ, MODEL='m'), patch.object(client, '_open', return_value=io.BytesIO(data)), \
                patch.object(client.time, 'monotonic', side_effect=(10, 11, 12, 13, 14, 15, 16, 17, 18)):
            reply = client.chat([], stream=True)
        self.assertEqual((reply.first_chunk_s, reply.first_token_s, reply.first_visible_s, reply.last_token_s,
                          reply.seconds), (1, 2, 4, 5, 8))
        self.assertEqual(reply.content, '\n Hi there')

    def test_unreported_or_contradictory_reasoning_usage_never_implies_a_split(self):
        for detail in (None, {}, {'reasoning_tokens': True}, {'reasoning_tokens': -1}, {'reasoning_tokens': 5}):
            raw = CHAT | {'usage': {'completion_tokens': 4, 'completion_tokens_details': detail}}
            self.assertIsNone(client._parse_whole(raw).non_reasoning_tokens)
        raw = CHAT | {'usage': {'completion_tokens': 4, 'completion_tokens_details': {'reasoning_tokens': 0}}}
        self.assertEqual(client._parse_whole(raw).non_reasoning_tokens, 4)

    def test_cli_shares_one_buffered_request_and_prints_choices_in_order(self):
        choices = [{'index': i, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': text}}
                   for i, text in ((1, 'second'), (0, 'first'))]
        usage = {'prompt_tokens': 8, 'completion_tokens': 6, 'completion_tokens_details': {'reasoning_tokens': 2}}
        self.server.body = json.dumps({'choices': choices, 'usage': usage}).encode()
        with patch.dict(os.environ, MODEL=self.server.model), patch.object(
                sys, 'argv', ['client.py', '--choices', '2', 'hello']), patch.object(
                sys, 'stdout', new_callable=io.StringIO) as out, patch.object(sys, 'stderr', new_callable=io.StringIO) as err:
            self.assertEqual(client._cli(), client.PASS)
        self.assertEqual(self.server.last_post['n'], 2)
        self.assertEqual(out.getvalue().splitlines(), ['[choice 1]', 'first', '[choice 2]', 'second'])
        self.assertIn('6 total reply tokens', err.getvalue())
        self.assertIn('reasoning 2 tok, non-reasoning 4 tok', err.getvalue())
        self.assertNotIn('tok/s', err.getvalue())

    def test_clock_steps_do_not_change_elapsed_or_first_token_time(self):
        for stream in (False, True):
            with patch.object(client.time, 'time', return_value=1_700_000_000):
                reply = client.chat([], stream=stream)
            self.assertGreater(reply.seconds, 0)
            if stream:
                self.assertTrue(0 < reply.first_token_s <= reply.seconds)


class ReplyTest(unittest.TestCase):
    def test_whole_reply_rejects_ambiguous_and_malformed_data_without_echo(self):
        good = CHAT['choices'][0]
        malformed = [[], MARKER, {'choices': [good, good]}, {'choices': [MARKER]}, {'choices': {}},
                     CHAT | {'usage': MARKER}, CHAT | {'tensorfold': []}, CHAT | {'speculative': MARKER}]
        for field in ({'index': 1}, {'message': MARKER}, {'message': {'content': [MARKER]}},
                      {'finish_reason': True}, {'finish_reason': ' '}):
            malformed.append({'choices': [good | field]})
        for calls in ([MARKER], {}, [{'function': MARKER}], [{'function': {}}], [{'function': {'name': 'f', 'arguments': []}}]):
            malformed.append({'choices': [good | {'message': {'tool_calls': calls}}]})
        for raw in malformed:
            with self.subTest(raw=raw), self.assertRaises(client.ApiError) as err:
                client._parse_whole(raw)
            self.assertNotIn(MARKER, str(err.exception))
        msg = {'content': None, 'reasoning_content': 'thinking', 'tool_calls': [
            {'id': 'c', 'function': {'name': 'add', 'arguments': '{}'}}]}
        reply = client._parse_whole({'choices': [{'message': msg, 'finish_reason': 'tool_calls'}]})
        self.assertEqual((reply.reasoning, reply.tool_calls[0]['name']), ('thinking', 'add'))

    def test_incomplete_or_invalid_sibling_refuses_the_entire_choice_set(self):
        good = {'index': 0, 'message': {'role': 'assistant', 'content': MARKER}, 'finish_reason': 'stop'}
        for changes in ({'index': True}, {'index': 0}, {'index': 2}, {'finish_reason': None},
                        {'message': {'role': 'assistant', 'tool_calls': [False]}}):
            with self.subTest(changes=changes), self.assertRaises(client.ApiError) as error:
                client.completion_choices({'choices': [good, good | {'index': 1} | changes]}, 2)
            self.assertNotIn(MARKER, str(error.exception))
        with patch.object(sys, 'argv', ['client.py', '--stream', '--choices', '2', 'hi']), \
                patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit) as error:
            client._cli()
        self.assertEqual(error.exception.code, client.CANNOT_RUN)

    def test_chat_requires_a_finish_reason_even_if_the_message_is_readable(self):
        for fields in ({}, {'finish_reason': None}):
            raw = {'choices': [{'message': {'content': MARKER}, **fields}]}
            with patch.dict(os.environ, MODEL='m'), patch.object(client, 'post_json', return_value=raw), \
                    self.assertRaisesRegex(client.ApiError, 'finish reason') as error:
                client.chat([])
            self.assertNotIn(MARKER, str(error.exception))

    def test_stream_rejects_mixed_choices_and_post_finish_data(self):
        for chunk in ({'choices': [DELTA['choices'][0]] * 2}, {'choices': [{'index': 1}]}, {'choices': [{'index': True}]},
                      {'choices': [{'delta': {'content': [MARKER]}}]}, {'choices': [{'delta': {'reasoning': {}}}]},
                      {'choices': [{'finish_reason': ' '}]}, {'usage': MARKER}, {'tensorfold': [MARKER]}):
            with self.subTest(chunk=chunk), self.assertRaises(client.ApiError) as err:
                list(client.stream_events('/chat', io.BytesIO(events(DELTA, chunk, FINISH))))
            self.assertNotIn(MARKER, str(err.exception))
        for call in (MARKER, {'index': -1}, {'index': True}, {'index': '0'}, {'function': MARKER},
                     {'function': {'name': []}}, {'function': {}, 'id': 7}):
            with self.subTest(call=call), self.assertRaises(client.ApiError):
                list(client.stream_events('/chat', io.BytesIO(events({'choices': [{'delta': {'tool_calls': [call]}}]}, FINISH))))
        for extra in (DELTA, FINISH, {'error': {'message': MARKER}}):
            with self.assertRaises(client.ApiError):
                list(client.stream_events('/chat', io.BytesIO(events(DELTA, FINISH, extra))))
        self.assertEqual(list(client.stream_events('/chat', io.BytesIO(events(DELTA, FINISH, USAGE))))[-1]['usage'], USAGE['usage'])

    def test_limits_count_wire_bytes_before_decoding_and_bound_split_events(self):
        with patch.object(client, 'EVENT_LIMIT', 100):
            for data in (b'data: ' + 'Ж'.encode() * 60 + b'\n\n', b'data: \n' * 30 + b'\n', b':' + b'x' * 101 + b'\n'):
                with self.assertRaisesRegex(client.ApiError, 'exceeded'):
                    list(client.stream_events('/chat', io.BytesIO(data)))
        with patch.object(client, 'STREAM_LIMIT', 100), self.assertRaisesRegex(client.ApiError, 'stream exceeded'):
            list(client.stream_events('/chat', io.BytesIO(events(DELTA, FINISH, USAGE))))

    def test_split_tool_deltas_keep_their_indexes(self):
        def calls(*parts):
            return {'choices': [{'delta': {'tool_calls': list(parts)}}]}
        data = events(calls({'index': 1, 'id': 'b', 'function': {'name': 'f', 'arguments': '{'}}),
                      calls({'index': 0, 'id': 'a', 'function': {'name': 'g', 'arguments': '{}'}},
                            {'index': 1, 'function': {'arguments': '"x":1}'}}),
                      {'choices': [{'finish_reason': 'tool_calls'}]}, USAGE)
        with patch.object(client, '_open', return_value=io.BytesIO(data)), patch.dict(os.environ, MODEL='m'):
            reply = client.chat([], stream=True)
        self.assertEqual(reply.tool_calls, [{'id': 'a', 'name': 'g', 'arguments': '{}'},
                                            {'id': 'b', 'name': 'f', 'arguments': '{"x":1}'}])

    def test_non_integer_or_missing_counts_are_not_zero(self):
        reply = client.Reply()
        for value in (False, True, 1.0, '44', None):
            for field in ('cached_tokens', 'prompt_cache_hit_tokens', 'cache_read_input_tokens'):
                reply.usage = {'prompt_tokens': value, field: value, 'prompt_tokens_details': {'cached_tokens': value}}
                self.assertIsNone(reply.prompt_tokens)
                self.assertIsNone(reply.cached_tokens)
        reply.usage = {'prompt_tokens_details': {'cached_tokens': False}, 'cached_tokens': 7}
        self.assertEqual(reply.cached_tokens, 7)

    def test_four_repeats_including_a_cut_final_piece(self):
        for text in ('!!!!', '!!!!!!!', '好的好的好的好', ' very' * 4 + ' ver', 'abababa', '12 34 ' * 4):
            self.assertTrue(client.degenerate(text), text)
        for text in ('', ' ', '!!!', 'OK.', 'ha ha ha', 'No no no no.', '2 + 2 = 4. 4 is even.', 'x' * 10000 + ' y'):
            self.assertFalse(client.degenerate(text), text)
