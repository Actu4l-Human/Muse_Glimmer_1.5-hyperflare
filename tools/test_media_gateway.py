"""Exercise the media bridge against disposable loopback HTTP servers, without media decoders."""
from contextlib import ExitStack, contextmanager, redirect_stderr
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import socket
import threading
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import media_gateway as gateway
else:
    import media_gateway as gateway


MODELS = '/v1/models'
CHAT = '/v1/chat/completions'
MEDIA = {'model': 'local', 'messages': [{'role': 'user', 'content': [
    {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}},
]}]}
DELTA = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{"}}]}}]}\n\n'
USAGE = b'data: {"choices":[],"usage":{"total_tokens":13}}\n\ndata: [DONE]\n\n'


@contextmanager
def serving(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': 0.01})
        thread.start()
        try:
            yield server.server_address[1]
        finally:
            server.shutdown()
            thread.join()


class UpstreamHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *_):
        pass

    def do_GET(self):
        self.do_POST()

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get('Content-Length', 0)))
        self.server.respond(self, body)

    def reply(self, body, status=200, **headers):
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def start_events(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

    def chunk(self, data):
        self.wfile.write(f'{len(data):x}\r\n'.encode() + data + b'\r\n')


@contextmanager
def bridge(respond, *, return_server=False, **options):
    upstream = ThreadingHTTPServer(('127.0.0.1', 0), UpstreamHandler)
    upstream.respond = respond
    with serving(upstream) as port:
        server = gateway.GatewayServer(0, port, **options)
        with serving(server) as gateway_port:
            yield server if return_server else gateway_port


def exchange(port, method='GET', path=MODELS, body=None, headers=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
    try:
        headers = dict(headers or {})
        if body is not None:
            headers.setdefault('Content-Type', 'application/json')
        conn.request(method, path, body, headers)
        with conn.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        conn.close()


def raw_exchange(port, target, headers, body=b'', method='POST'):
    with socket.create_connection(('127.0.0.1', port), timeout=2) as conn:
        conn.sendall(f'{method} {target} HTTP/1.1\r\n'.encode() + headers + b'\r\n' + body)
        with http.client.HTTPResponse(conn) as response:
            response.begin()
            return response.status, response.headers, response.read()


class GatewayTests(unittest.TestCase):
    def test_invalid_cli_port_does_not_echo_an_accidental_credential(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as stopped:
            gateway.main(['--port', 'fixture-token'])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn('--port', stderr.getvalue())
        self.assertNotIn('fixture-token', stderr.getvalue())

    def test_text_and_tool_round_trip_does_not_contact_models_or_forward_cookies(self):
        reply = b'{"choices":[{"message":{"tool_calls":[{"id":"call_1"}]}}],"usage":{"total_tokens":5}}'
        seen = []

        def respond(handler, body):
            seen.append((handler.command, handler.path, handler.headers.get('Authorization'),
                         handler.headers.get('Cookie'), body))
            handler.reply(reply)

        body = (b'{"model":"m","messages":[{"role":"assistant","content":null,"tool_calls":[]},'
                rb'{"role":"tool","tool_call_id":"call_0","content":"\"quoted\""},'
                b'{"role":"user","content":[{"type":"text","text":"again"}]}],'
                b'"tools":[{"type":"function","function":{"name":"x"}}]}')
        with patch.dict('os.environ', {'API_KEY': 'ambient', 'http_proxy': 'http://127.0.0.1:0', 'no_proxy': ''}):
            with bridge(respond) as port:
                status, _, actual = exchange(port, 'POST', CHAT, body, {'Cookie': 'not-for-upstream'})
        self.assertEqual((status, actual), (200, reply))
        self.assertEqual(seen, [('POST', CHAT, None, None, body)])

    def test_media_auth_is_checked_every_time_before_adaptation(self):
        permitted = True
        actions = []

        def respond(handler, body):
            auth = handler.headers.get('Authorization')
            actions.append((handler.path, auth))
            if handler.path == MODELS and not permitted:
                handler.reply(b'{"error":"fixture-token"}', 401)
            elif handler.path == CHAT:
                actions.append(json.loads(body)['messages'][0]['content'])
                handler.reply(b'{"choices":[]}')
            else:
                handler.reply(b'{"data":[{"id":"local"}]}')

        def adapt(body):
            actions.append('decoded')
            body['messages'][0]['content'] = 'normalized image'
            return body

        with bridge(respond, adapter=adapt) as port:
            headers = {'Authorization': 'Bearer fixture-token'}
            status, _, _ = exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode(), headers)
            self.assertEqual(status, 200)
            permitted = False
            status, _, refused = exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode(), headers)
        self.assertEqual(status, 401)
        self.assertNotIn(b'fixture-token', refused)
        self.assertEqual(actions, [(MODELS, 'Bearer fixture-token'), 'decoded', (CHAT, 'Bearer fixture-token'),
                                   'normalized image', (MODELS, 'Bearer fixture-token')])

    def test_followup_with_cached_media_still_requires_upstream_authorization(self):
        allowed = True
        seen = []

        def respond(handler, _):
            seen.append(handler.path)
            handler.reply(b'{}', status=200 if allowed else 401)

        def convert(raw, **kwargs):
            return {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AA=='}}

        module = gateway.adapt_chat.__module__
        with patch(module + '.image_part', side_effect=convert) as prepare:
            with bridge(respond, cache_bytes=1 << 20) as port:
                headers = {'Authorization': 'Bearer fixture-token'}
                body = json.dumps(MEDIA)
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 200)
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 200)
                allowed = False
                self.assertEqual(exchange(port, 'POST', CHAT, body, headers)[0], 401)
            self.assertEqual(prepare.call_count, 1)
        self.assertEqual(seen, [MODELS, CHAT, MODELS, CHAT, MODELS])

    def test_missing_media_runtime_is_not_attributed_to_user_input(self):
        def unavailable(body):
            raise gateway.MediaUnavailable('private host configuration')

        with bridge(lambda handler, _: handler.reply(b'{}'), adapter=unavailable) as port:
            status, _, reply = exchange(port, 'POST', CHAT, json.dumps(MEDIA))
        self.assertEqual(status, 503)
        self.assertNotIn(b'private host configuration', reply)

    def test_health_and_models_are_proxied_but_redirects_are_inert(self):
        seen = []

        def respond(handler, _):
            seen.append((handler.path, handler.headers.get('Authorization')))
            if handler.path == '/health':
                handler.reply(b'{"status":"ok"}')
            else:
                handler.reply(b'{"reflected":"fixture-token"}', 307, Location='/health')

        with bridge(respond) as port:
            self.assertEqual(exchange(port, path='/health')[2], b'{"status":"ok"}')
            status, headers, body = exchange(port, headers={'Authorization': 'Bearer fixture-token'})
            self.assertEqual(exchange(port, path='/stats')[0], 404)
        self.assertEqual(status, 502)
        self.assertNotIn('Location', headers)
        self.assertNotIn(b'fixture-token', body)
        self.assertEqual(seen, [('/health', None), (MODELS, 'Bearer fixture-token')])

    def test_rejects_ambiguous_framing_and_browser_or_nonlocal_requests(self):
        seen = []
        with bridge(lambda *_: seen.append('contacted')) as port:
            host = f'Host: 127.0.0.1:{port}\r\n'.encode()
            post = b'Content-Type: application/json\r\n'
            cases = [
                (CHAT, host + b'Content-Length: 2\r\nContent-Length: 2\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nTransfer-Encoding: chunked\r\n', 400),
                (CHAT, host + b'Content-Length: 2, 2\r\n', 400),
                (CHAT, host + b'Content-Length : 2\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\n folded\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nExpect: 100-continue\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nContent-Encoding: gzip\r\n', 400),
                (CHAT, host + b'Content-Length: 2\r\nAuthorization: Basic abc\r\n', 400),
                (CHAT, b'Host: example.test\r\nContent-Length: 2\r\n', 400),
                (CHAT, host + b'Origin: http://example.test\r\nContent-Length: 2\r\n', 403),
                (CHAT, host + b'Sec-Fetch-Mode: cors\r\nContent-Length: 2\r\n', 403),
                (f'http://127.0.0.1:{port}{CHAT}', host + b'Content-Length: 2\r\n', 400),
            ]
            for target, headers, expected in cases:
                with self.subTest(target=target, headers=headers):
                    status, reply_headers, _ = raw_exchange(port, target, headers + post, b'{}')
                    self.assertEqual(status, expected)
                    self.assertNotIn('Access-Control-Allow-Origin', reply_headers)
        self.assertEqual(seen, [])

    def test_invalid_json_never_reaches_models_or_chat(self):
        seen = []
        with bridge(lambda *_: seen.append('contacted')) as port:
            for body in (b'{"model":"m","messages":[{"role":"user","role":"assistant"}]}',
                         b'{"temperature":NaN}', b'{"messages":[]}{"messages":[]}',
                         b'{"model":"\xff"}', b'[]'):
                with self.subTest(body=body):
                    self.assertEqual(exchange(port, 'POST', CHAT, body)[0], 400)
        self.assertEqual(seen, [])

    def test_limits_wire_before_body_and_expansion_before_upstream_chat(self):
        seen = []

        def respond(handler, _):
            seen.append(handler.path)
            handler.reply(b'{"data":[{"id":"local"}]}')

        with bridge(respond, adapter=lambda _: {'messages': [{'content': 'x' * 512}]}) as port:
            headers = (f'Host: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
                       'Content-Length: 100663297\r\n').encode()
            self.assertEqual(raw_exchange(port, CHAT, headers)[0], 413)
            self.assertEqual(seen, [])
            with patch.object(gateway, 'MAX_EXPANDED_REQUEST', 256):
                self.assertEqual(exchange(port, 'POST', CHAT, json.dumps(MEDIA).encode())[0], 413)
        self.assertEqual(seen, [MODELS])

    def test_stream_forwards_tool_delta_before_usage_exists(self):
        release_usage = threading.Event()

        def respond(handler, _):
            handler.start_events()
            handler.chunk(DELTA)
            if release_usage.wait(3):
                handler.chunk(USAGE)
                handler.chunk(b'')

        with bridge(respond) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, b'{"messages":[],"stream":true,"stream_options":{"include_usage":true}}',
                             {'Content-Type': 'application/json'})
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(response.read(len(DELTA)), DELTA)
                    release_usage.set()
                    self.assertEqual(response.read(), USAGE)
            finally:
                release_usage.set()
                conn.close()

    def test_broken_upstream_stream_is_not_rewritten_as_a_successful_end(self):
        def respond(handler, _):
            handler.start_events()
            handler.chunk(DELTA)
            handler.close_connection = True  # premature EOF, no final chunk

        with bridge(respond) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, b'{"messages":[],"stream":true}', {'Content-Type': 'application/json'})
                with conn.getresponse() as response:
                    self.assertEqual(response.read(len(DELTA)), DELTA)
                    with self.assertRaises(http.client.IncompleteRead):
                        response.read()
            finally:
                conn.close()

    def test_busy_media_request_leaves_no_unbounded_waiting_handlers(self):
        adapting = threading.Event()
        release = threading.Event()
        accepted = []

        def respond(handler, _):
            accepted.append(handler.path)
            handler.reply(b'{}')

        def adapt(body):
            adapting.set()
            release.wait(3)
            return body

        with patch.object(gateway, 'MAX_CONNECTIONS', 1), bridge(respond, adapter=adapt) as port:
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=2)
            try:
                conn.request('POST', CHAT, json.dumps(MEDIA), {'Content-Type': 'application/json'})
                self.assertTrue(adapting.wait(2))
                self.assertEqual(exchange(port)[0], 503)
                release.set()
                with conn.getresponse() as response:
                    self.assertEqual(response.status, 200)
                    response.read()
            finally:
                release.set()
                conn.close()
        self.assertEqual(accepted, [MODELS, CHAT])

    def test_incomplete_request_times_out_without_reaching_upstream(self):
        seen = []
        with patch.object(gateway, 'REQUEST_TIMEOUT', 0.15):
            with bridge(lambda *_: seen.append('contacted')) as port:
                headers = (f'Host: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
                           'Content-Length: 2\r\n').encode()
                self.assertEqual(raw_exchange(port, CHAT, headers, b'{')[0], 408)
        self.assertEqual(seen, [])


class PrefixStageTests(unittest.TestCase):
    SYSTEM = 'é' * 64
    ROLE = b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\r\n\r\n'
    REASONING = b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"scratch"}}]}\r\n\r\n'
    WHITESPACE = 'data: {"choices":[{"index":0,"delta":{"content":"\u2003"}}]}\r\n\r\n'.encode()
    CONTENT = 'data: {"choices":[{"index":0,\r\ndata: "delta":{"content":"☃"}}]}\r\n\r\n'.encode()
    DONE = b'data: [DONE]\r\n\r\n'

    def payload(self, prompt, **options):
        return self.wire(dict(model='local', stream=True, cache_salt='fixture-scope', n=1,
                              chat_template_kwargs={'enable_thinking': False},
                              messages=[{'role': 'system', 'content': self.SYSTEM},
                                        {'role': 'user', 'content': prompt}]) | options)

    @staticmethod
    def wire(body):
        return json.dumps(body, ensure_ascii=False, indent=1).encode()

    def post(self, stack, server, wire, auth=None):
        conn = http.client.HTTPConnection('127.0.0.1', server.server_address[1], timeout=2)
        stack.callback(conn.close)
        headers = {'Content-Type': 'application/json', 'Cookie': 'never=forward', 'X-Secret': 'private'}
        if auth is not None:
            headers['Authorization'] = auth
        conn.request('POST', CHAT, wire, headers)
        return conn

    def wait_counts(self, server, *, leaders, followers, wait_timeouts=0):
        expected = dict(leaders=leaders, followers=followers, wait_timeouts=wait_timeouts)
        deadline = time.monotonic() + 1
        actual = server.prefix_stage_counts()
        while actual != expected and time.monotonic() < deadline:
            time.sleep(0.005)
            actual = server.prefix_stage_counts()
        self.assertEqual(actual, expected)

    def test_first_visible_content_releases_own_requests_and_same_key_can_stage_again(self):
        arrivals = []
        waves = [[threading.Event() for _ in range(3)] for _ in range(2)]
        early = self.ROLE + self.REASONING + self.WHITESPACE
        split = self.CONTENT.index(b'\xe2') + 1

        def respond(handler, wire):
            body = json.loads(wire)
            arrivals.append((wire, handler.headers.get('Authorization'), handler.headers.get('Cookie'),
                             handler.headers.get('X-Secret')))
            if body['messages'][-1]['content'] != 'lead':
                handler.reply(b'{"reply":"follower"}')
                return
            partial, visible, finish = waves[body['seed']]
            handler.start_events()
            handler.chunk(early)
            if partial.wait(2):
                handler.chunk(self.CONTENT[:split])
            if visible.wait(2):
                handler.chunk(self.CONTENT[split:-1])
                handler.chunk(self.CONTENT[-1:])
            if finish.wait(2):
                handler.chunk(self.DONE)
                handler.chunk(b'')

        with bridge(respond, return_server=True, stage_prefix_chars=64) as server:
            for turn, (partial, visible, finish) in enumerate(waves):
                with self.subTest(turn=turn), ExitStack() as stack:
                    for barrier in (partial, visible, finish):
                        stack.callback(barrier.set)
                    lead_wire = self.payload('lead', seed=turn, temperature=0.7, max_tokens=32)
                    follower_wire = self.payload('follow', seed=turn + 1, top_p=0.95, top_k=20,
                                                 stream_options={'include_usage': True})
                    auth = 'Bearer fixture-key'
                    lead = self.post(stack, server, lead_wire, auth)
                    reply = stack.enter_context(lead.getresponse())
                    self.assertEqual(reply.read(len(early)), early)
                    follow = self.post(stack, server, follower_wire, auth)
                    self.wait_counts(server, leaders=turn + 1, followers=turn + 1)
                    self.assertEqual(arrivals[turn * 2:], [(lead_wire, auth, None, None)])
                    partial.set()
                    self.assertEqual(reply.read(split), self.CONTENT[:split])
                    self.assertEqual(arrivals[turn * 2:], [(lead_wire, auth, None, None)])
                    visible.set()
                    self.assertEqual(reply.read(len(self.CONTENT) - split), self.CONTENT[split:])
                    with follow.getresponse() as follower_reply:
                        self.assertEqual(follower_reply.read(), b'{"reply":"follower"}')
                    self.assertEqual(arrivals[turn * 2:], [(lead_wire, auth, None, None),
                                                          (follower_wire, auth, None, None)])
                    finish.set()
                    self.assertEqual(reply.read(), self.DONE)

    def test_different_scopes_and_unsupported_requests_bypass_waiting(self):
        done = threading.Event()
        seen = []
        auth = 'Bearer fixture-key'
        other = 'Bearer fixture-KEY'

        def respond(handler, wire):
            seen.append((handler.path, wire, handler.headers.get('Authorization')))
            if wire == lead_wire:
                handler.start_events()
                handler.chunk(self.ROLE)
                if done.wait(2):
                    handler.chunk(b'')
            else:
                handler.reply(b'{}')

        lead_wire = self.payload('lead')
        short = [{'role': 'system', 'content': 'é' * 63}, {'role': 'user', 'content': 'x'}]
        different = [{'role': 'system', 'content': 'é' * 63 + 'ë'}, {'role': 'user', 'content': 'x'}]
        ambiguous = [{'role': 'system', 'content': self.SYSTEM}, {'role': 'system', 'content': 'twice'},
                     {'role': 'user', 'content': 'x'}]
        structured = [{'role': 'system', 'content': [{'type': 'text', 'text': self.SYSTEM}]},
                      {'role': 'user', 'content': 'x'}]
        with bridge(respond, return_server=True, stage_prefix_chars=64, adapter=lambda body: body) as server:
            with ExitStack() as stack:
                stack.callback(done.set)
                lead = self.post(stack, server, lead_wire, auth)
                reply = stack.enter_context(lead.getresponse())
                self.assertEqual(reply.read(len(self.ROLE)), self.ROLE)
                port = server.server_address[1]
                for expected_auth, options in (
                    (other, {}), (None, {}), (auth, {'cache_salt': 'different'}), (auth, {'cache_salt': ' '}),
                    (auth, {'cache_salt': None}), (auth, {'model': 'other'}),
                    (auth, {'chat_template_kwargs': {'enable_thinking': True}}),
                    (auth, {'chat_template_kwargs': {'unsupported': False}}), (auth, {'messages': short}),
                    (auth, {'messages': different}),
                    (auth, {'messages': ambiguous}), (auth, {'messages': structured}),
                    (auth, {'stream': False}), (auth, {'n': 2}), (auth, {'n': True}),
                    (auth, {'response_format': {'type': 'json_object'}}), (auth, {'tools': []}),
                ):
                    with self.subTest(auth=expected_auth, options=options):
                        wire = self.payload('bypass', **options)
                        headers = {'Authorization': expected_auth} if expected_auth is not None else None
                        self.assertEqual(exchange(port, 'POST', CHAT, wire, headers)[0], 200)
                        self.assertEqual(seen[-1], (CHAT, wire, expected_auth))
                no_salt = json.loads(self.payload('bypass'))
                del no_salt['cache_salt']
                self.assertEqual(exchange(port, 'POST', CHAT, self.wire(no_salt))[0], 200)
                media = self.payload('unused', messages=[{'role': 'system', 'content': self.SYSTEM},
                                                         MEDIA['messages'][0]])
                self.assertEqual(exchange(port, 'POST', CHAT, media, {'Authorization': auth})[0], 200)
                self.assertEqual([(path, credential) for path, _, credential in seen[-2:]],
                                 [(MODELS, auth), (CHAT, auth)])
                self.wait_counts(server, leaders=6, followers=0)
                done.set()
                self.assertEqual(reply.read(), b'')

    def test_explicit_or_implicit_thinking_does_not_create_a_waiting_wave(self):
        def respond(handler, _):
            handler.reply(b'{}')

        with bridge(respond, return_server=True, stage_prefix_chars=64) as server:
            for template in (None, {}, {'enable_thinking': True}, {'enable_thinking': 0}):
                body = json.loads(self.payload('think'))
                if template is None:
                    del body['chat_template_kwargs']
                else:
                    body['chat_template_kwargs'] = template
                self.assertEqual(exchange(server.server_address[1], 'POST', CHAT, self.wire(body))[0], 200)
            self.assertEqual(server.prefix_stage_counts(), dict(leaders=0, followers=0, wait_timeouts=0))

    def test_failure_and_no_content_release_already_waiting_anonymous_followers(self):
        for outcome in ('denied', 'done', 'eof', 'broken', 'error', 'malformed', 'upstream-timeout'):
            with self.subTest(outcome=outcome):
                entered, fail, finish = (threading.Event() for _ in range(3))
                calls = []

                def respond(handler, wire):
                    calls.append(wire)
                    if wire == follower_wire:
                        handler.reply(b'{"reply":"independent"}')
                        return
                    if outcome == 'denied':
                        entered.set()
                        if fail.wait(2):
                            handler.reply(b'{"error":"private"}', status=401)
                        return
                    handler.start_events()
                    handler.chunk(self.ROLE)
                    entered.set()
                    if not fail.wait(2):
                        return
                    if outcome == 'upstream-timeout':
                        finish.wait(2)
                        return
                    event = {'done': self.DONE, 'error': b'event: error\r\ndata: {}\r\n\r\n',
                             'malformed': b'data: {"choices":[{"index":0,"delta":{"content":"\xff"}}]}\r\n\r\n'}.get(outcome)
                    if event is not None:
                        handler.chunk(event)
                        finish.wait(2)
                    if outcome == 'broken':
                        handler.close_connection = True
                    else:
                        handler.chunk(b'')

                lead_wire, follower_wire = self.payload('lead'), self.payload('follow')
                idle = 0.25 if outcome == 'upstream-timeout' else gateway.CHAT_IDLE_TIMEOUT
                with patch.object(gateway, 'CHAT_IDLE_TIMEOUT', idle), \
                        bridge(respond, return_server=True, stage_prefix_chars=64) as server, ExitStack() as stack:
                    stack.callback(finish.set)
                    stack.callback(fail.set)
                    lead = self.post(stack, server, lead_wire)
                    self.assertTrue(entered.wait(1))
                    follow = self.post(stack, server, follower_wire)
                    self.wait_counts(server, leaders=1, followers=1)
                    self.assertEqual(calls, [lead_wire])
                    fail.set()
                    with follow.getresponse() as response:
                        self.assertEqual(response.read(), b'{"reply":"independent"}')
                    finish.set()
                    with lead.getresponse() as response:
                        if outcome == 'denied':
                            self.assertEqual(response.status, 401)
                            self.assertNotIn(b'private', response.read())
                        elif outcome in ('broken', 'upstream-timeout'):
                            with self.assertRaises(http.client.IncompleteRead):
                                response.read()
                        else:
                            self.assertTrue(response.read().startswith(self.ROLE))
                    self.assertEqual(calls, [lead_wire, follower_wire])

    def test_leader_disconnect_during_upstream_headers_releases_waiters(self):
        entered, finish = threading.Event(), threading.Event()
        lead_wire, follower_wire = self.payload('lead'), self.payload('follow')

        def respond(handler, wire):
            if wire == lead_wire:
                entered.set()
                finish.wait(2)
                try:
                    handler.reply(b'{}')
                except OSError:
                    pass
            else:
                handler.reply(b'{"reply":"after disconnect"}')

        with bridge(respond, return_server=True, stage_prefix_chars=64) as server, ExitStack() as stack:
            stack.callback(finish.set)
            lead = self.post(stack, server, lead_wire)
            self.assertTrue(entered.wait(1))
            follow = self.post(stack, server, follower_wire)
            self.wait_counts(server, leaders=1, followers=1)
            lead.sock.shutdown(socket.SHUT_RDWR)
            lead.close()
            with follow.getresponse() as response:
                self.assertEqual(response.read(), b'{"reply":"after disconnect"}')
            self.wait_counts(server, leaders=1, followers=1)

    def test_follower_bounded_wait_expires_and_future_requests_do_not_join_stalled_leader(self):
        entered, finish = threading.Event(), threading.Event()
        lead_wire, follower_wire = self.payload('lead'), self.payload('follow')

        def respond(handler, wire):
            if wire == lead_wire:
                entered.set()
                finish.wait(2)
            handler.reply(b'{"reply":"own request"}')

        with patch.object(gateway, '_PREFIX_WAIT_S', 0.2), \
                bridge(respond, return_server=True, stage_prefix_chars=64) as server, ExitStack() as stack:
            stack.callback(finish.set)
            lead = self.post(stack, server, lead_wire)
            self.assertTrue(entered.wait(1))
            follow = self.post(stack, server, follower_wire)
            self.wait_counts(server, leaders=1, followers=1)
            with follow.getresponse() as response:
                self.assertEqual(response.read(), b'{"reply":"own request"}')
            self.wait_counts(server, leaders=1, followers=1, wait_timeouts=1)
            third = self.post(stack, server, self.payload('third'))
            with third.getresponse() as response:
                self.assertEqual(response.read(), b'{"reply":"own request"}')
            self.wait_counts(server, leaders=2, followers=1, wait_timeouts=1)
            finish.set()
            with lead.getresponse() as response:
                self.assertEqual(response.read(), b'{"reply":"own request"}')

    def test_text_only_has_eight_slots_without_media_or_large_ingress(self):
        seen = []
        with bridge(lambda handler, wire: (seen.append((handler.path, wire)), handler.reply(b'{}')),
                    return_server=True, text_only=True) as server:
            port = server.server_address[1]
            headers = (f'Host: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n'
                       'Content-Length: 1048577\r\n').encode()
            self.assertEqual(raw_exchange(port, CHAT, headers)[0], 413)
            self.assertEqual(exchange(port, 'POST', CHAT, self.wire(MEDIA))[0], 400)
            self.assertEqual(exchange(port, 'POST', CHAT, self.payload('audio', modalities=['audio']))[0], 400)
            self.assertEqual(seen, [])
        for text_only, slots in ((False, 4), (True, 8)):
            with self.subTest(text_only=text_only):
                arrived = threading.Barrier(slots + 1, timeout=2)
                release = threading.Event()

                def respond(handler, _):
                    arrived.wait()
                    if release.wait(2):
                        handler.reply(b'{}')

                with bridge(respond, return_server=True, text_only=text_only) as server, ExitStack() as stack:
                    stack.callback(release.set)
                    clients = [self.post(stack, server, self.payload(str(i))) for i in range(slots)]
                    arrived.wait()
                    self.assertEqual(exchange(server.server_address[1])[0], 503)
                    self.wait_counts(server, leaders=0, followers=0)
                    release.set()
                    for conn in clients:
                        with conn.getresponse() as response:
                            self.assertEqual((response.status, response.read()), (200, b'{}'))

    def test_eight_text_slots_stage_only_the_matching_salt(self):
        lead_wire = self.payload('lead')
        content = b'\xef\xbb\xbfdata: {"choices":[{"delta":{"content":"answer"}}]}\r\n\r\n'
        release, finish = threading.Event(), threading.Event()
        isolated_arrived = threading.Event()
        calls = []

        def respond(handler, wire):
            prompt = json.loads(wire)['messages'][-1]['content']
            calls.append(prompt)
            if prompt == 'isolated':
                isolated_arrived.set()
                handler.reply(b'{}')
            elif prompt == 'lead':
                handler.start_events()
                if release.wait(2):
                    handler.chunk(content[:2])
                    handler.chunk(content[2:])
                if finish.wait(2):
                    handler.chunk(self.DONE)
                    handler.chunk(b'')
            else:
                handler.reply(b'{}')

        with bridge(respond, return_server=True, stage_prefix_chars=64, text_only=True) as server, ExitStack() as stack:
            stack.callback(finish.set)
            stack.callback(release.set)
            lead = self.post(stack, server, lead_wire)
            reply = stack.enter_context(lead.getresponse())
            self.assertEqual(reply.status, 200)
            clients = [self.post(stack, server, self.payload(str(i))) for i in range(6)]
            isolated = self.post(stack, server, self.payload('isolated', cache_salt='another-scope'))
            self.assertTrue(isolated_arrived.wait(1))
            self.wait_counts(server, leaders=2, followers=6)
            self.assertEqual(calls, ['lead', 'isolated'])
            release.set()
            self.assertEqual(reply.read(len(content)), content)
            for conn in [*clients, isolated]:
                with conn.getresponse() as response:
                    self.assertEqual((response.status, response.read()), (200, b'{}'))
            finish.set()
            self.assertEqual(reply.read(), self.DONE)
            self.assertCountEqual(calls, ['lead', 'isolated', *(str(i) for i in range(6))])


if __name__ == '__main__':
    unittest.main()
