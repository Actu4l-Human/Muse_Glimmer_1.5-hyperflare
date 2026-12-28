"""Offline coverage of redirects, error disclosure and terminal output."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch
import client
import http.server
import io
import json
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SECRET = "tools-redirect-secret"
MARKER = "text-only-the-server-sent"
CHAT = {"choices": [{"message": {"role": "assistant", "content": "from the other origin"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


class ParallelAuth(unittest.TestCase):
    def test_server_sees_per_thread_keys_and_error_does_not_serialize_them(self):
        endpoint = serve(refuse='late')
        self.addCleanup(endpoint.server_close)
        self.addCleanup(endpoint.shutdown)
        barrier = threading.Barrier(2)

        def fetch(key):
            with client.using_key(key):
                barrier.wait(5)
                try:
                    client.get_json('/' + key[-1])
                except client.ApiError as exc:
                    self.assertNotIn(key, str(exc))
                    self.assertNotIn(key[:6], str(exc))
                else:
                    self.fail('server should refuse the call')
            self.assertEqual(client.current_key(), 'outer')

        with patch.dict(os.environ, API_KEY='outer'), patch.object(client, 'API_URL', f'http://127.0.0.1:{endpoint.server_port}'):
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(fetch, ('tenant-A', 'second-B')))
            self.assertCountEqual(endpoint.requests, [('/A', 'Bearer tenant-A'), ('/B', 'Bearer second-B')])


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self):
        if self.command == "POST":
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
        auth = self.headers.get("Authorization")
        self.server.requests.append((self.path, auth))
        if self.server.garble:  # not HTTP at all, and repeating the request's token: a proxy's or another protocol's line
            self.close_connection = True
            return self.wfile.write(f"NOT-HTTP {MARKER} {auth}\r\n\r\n".encode())
        if self.server.refuse:  # an error page that repeats the request's headers, as a proxy's debug page can
            said = f"{MARKER}: denied, Authorization was "
            if self.server.refuse == "late":  # the token starts 10 characters before the tools cut the text they show
                said += "x" * (290 - len('{"error": {"message": "') - len(said) - len("Bearer "))
            body = self.server.refuse
            if not isinstance(body, bytes):
                body = json.dumps({"error": {"message": said + str(auth)}}).encode()
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        if self.server.location:
            self.send_response(self.server.status)
            # as a hostile or careless server might: the caller's own token, and a marker, inside the URL it names
            echo = f"?token={(auth or '').removeprefix('Bearer ')}&note={MARKER}" if self.server.echo else ""
            self.send_header("Location", self.server.location + self.path + echo)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        body = json.dumps({"data": [{"id": "elsewhere"}]} if self.path == "/v1/models" else CHAT).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = answer


def serve(location=None, status=302, echo=False, refuse=False, garble=False):
    """A server that records each request; with `location` it redirects there (with `echo`, repeating the caller's
    token in the URL), with `refuse` it answers 403 repeating the token, with `garble` a line that is not HTTP and
    repeats the token, otherwise it answers like a chat API."""
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.location, server.status, server.echo, server.refuse = [], location, status, echo, refuse
    server.garble = garble
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class RedirectTest(unittest.TestCase):
    def run_tool(self, status, *command, **env):
        # The redirect names another origin: a different port, and a different host name for this machine.
        other = serve()
        first = serve(f"http://localhost:{other.server_address[1]}", status)
        for server in (first, other):
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        base = {k: v for k, v in os.environ.items() if k not in ("API_URL", "PORT", "MODEL", "API_KEY")}
        result = subprocess.run([sys.executable, "-B", *command], cwd=TOOLS, capture_output=True, text=True, timeout=30,
                                env={**base, "API_URL": f"http://127.0.0.1:{first.server_address[1]}", "API_KEY": SECRET, **env})
        return result, first, other

    def test_client_refuses_a_redirect_and_names_it(self):
        for status in (301, 302, 303, 307, 308):
            for model in ("named", None):  # with MODEL unset the first request is the GET of /v1/models
                with self.subTest(status=status, model=model):
                    result, first, other = self.run_tool(status, "client.py", "hello", **({"MODEL": model} if model else {}))
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(f"redirected (HTTP {status})", result.stderr)
                    self.assertIn("API_URL", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertNotIn("from the other origin", result.stdout)
                    self.assertEqual([auth for _, auth in first.requests], ["Bearer " + SECRET])
                    self.assertEqual(other.requests, [])
                    self.assertNotIn(SECRET, result.stdout + result.stderr)

    def test_benchmarks_refuse_a_redirect(self):
        for status in (302, 307):
            for tool, args in (("bench.py", ()), ("bench_streams.py", ("URL", "--prefill-only", "--sizes", "50", "--reps", "1"))):
                with self.subTest(status=status, tool=tool):
                    other = serve()
                    first = serve(f"http://localhost:{other.server_address[1]}", status)
                    for server in (first, other):
                        self.addCleanup(server.server_close)
                        self.addCleanup(server.shutdown)
                    url = f"http://127.0.0.1:{first.server_address[1]}"
                    base = {k: v for k, v in os.environ.items() if k not in ("API_URL", "PORT", "MODEL", "API_KEY")}
                    result = subprocess.run([sys.executable, "-B", tool, *(url if a == "URL" else a for a in args)],
                                            cwd=TOOLS, capture_output=True, text=True, timeout=30,
                                            env={**base, "API_URL": url, "API_KEY": SECRET, "DECODE_ONLY": "1"})
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn(f"redirected (HTTP {status})", result.stderr)
                    self.assertNotIn("Traceback", result.stderr)
                    self.assertEqual([auth for _, auth in first.requests], ["Bearer " + SECRET])
                    self.assertEqual(other.requests, [])
                    self.assertNotIn(SECRET, result.stdout + result.stderr)

    def test_a_redirect_message_never_repeats_what_the_server_sent(self):
        # The Location header is the server's text. One that echoes the bearer token must not put it on stderr.
        for tool, args in (("client.py", ("hello",)), ("bench.py", ()),
                           ("bench_streams.py", ("URL", "--prefill-only", "--sizes", "50", "--reps", "1")),
                           ("toolcheck.py", ())):
            with self.subTest(tool=tool):
                other = serve()
                first = serve(f"http://localhost:{other.server_address[1]}", 302, echo=True)
                for server in (first, other):
                    self.addCleanup(server.server_close)
                    self.addCleanup(server.shutdown)
                url = f"http://127.0.0.1:{first.server_address[1]}"
                base = {k: v for k, v in os.environ.items() if k not in ("API_URL", "PORT", "MODEL", "API_KEY")}
                result = subprocess.run([sys.executable, "-B", tool, *(url if a == "URL" else a for a in args)],
                                        cwd=TOOLS, capture_output=True, text=True, timeout=30,
                                        env={**base, "API_URL": url, "API_KEY": SECRET, "DECODE_ONLY": "1", "MODEL": "named"})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn("redirected (HTTP 302)", result.stderr)
                self.assertIn("API_URL", result.stderr)
                self.assertNotIn(SECRET, result.stdout + result.stderr)
                self.assertNotIn(MARKER, result.stdout + result.stderr)
                self.assertNotIn("localhost", result.stdout + result.stderr)
                self.assertEqual(other.requests, [])

    def test_an_error_that_repeats_the_token_is_reported_without_it(self):
        # "late": the token crosses the length the tools cut an error's text at, so a cut made first would show its start
        for refuse in (True, "late"):
            for tool, args in (("client.py", ("hello",)), ("bench.py", ()), ("toolcheck.py", ())):
                with self.subTest(tool=tool, refuse=refuse):
                    server = serve(refuse=refuse)
                    self.addCleanup(server.server_close)
                    self.addCleanup(server.shutdown)
                    base = {k: v for k, v in os.environ.items() if k not in ("API_URL", "PORT", "MODEL", "API_KEY")}
                    result = subprocess.run([sys.executable, "-B", tool, *args], cwd=TOOLS, capture_output=True, text=True,
                                            timeout=30, env={**base, "API_URL": f"http://127.0.0.1:{server.server_address[1]}",
                                                             "API_KEY": SECRET, "DECODE_ONLY": "1", "MODEL": "named"})
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertIn("403", result.stderr)
                    self.assertIn(MARKER, result.stderr)  # the server's own explanation is still shown
                    self.assertNotIn(SECRET[:8], result.stdout + result.stderr)

    def test_a_status_line_that_is_not_http_is_reported_without_the_token(self):
        for tool, args in (("client.py", ("hello",)), ("bench.py", ()),
                           ("bench_streams.py", ("URL", "--prefill-only", "--sizes", "50", "--reps", "1")),
                           ("toolcheck.py", ())):
            with self.subTest(tool=tool):
                server = serve(garble=True)
                self.addCleanup(server.server_close)
                self.addCleanup(server.shutdown)
                url = f"http://127.0.0.1:{server.server_address[1]}"
                base = {k: v for k, v in os.environ.items() if k not in ("API_URL", "PORT", "MODEL", "API_KEY")}
                result = subprocess.run([sys.executable, "-B", tool, *(url if a == "URL" else a for a in args)],
                                        cwd=TOOLS, capture_output=True, text=True, timeout=30,
                                        env={**base, "API_URL": url, "API_KEY": SECRET, "DECODE_ONLY": "1", "MODEL": "named"})
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertNotIn("Traceback", result.stderr)
                self.assertIn(url, result.stderr)  # the operator is told which server did not speak HTTP
                self.assertNotIn(SECRET, result.stdout + result.stderr)


class ClientOutputTest(unittest.TestCase):
    def test_error_redacts_all_recognized_keys_in_literal_and_escaped_forms(self):
        variants = ['a"b', r'a\"b', 'a<b', 'a&lt;b', r'a\u003cb', 'a\'"b', 'a\\\'"b', 'a&#x27;&quot;b', 'a&#39;&#34;b']
        server = serve(refuse=(MARKER + ' ' + ' '.join(variants)).encode())
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with (patch.dict(os.environ, API_KEY='a<b', SECOND_API_KEY='a\'"b'), client.using_key('a"b'),
              patch.object(client, 'API_URL', f'http://127.0.0.1:{server.server_port}')):
            with self.assertRaises(client.ApiError) as caught:
                client.get_json('/v1/models')
        message = str(caught.exception)
        self.assertIn(MARKER, message)
        for variant in variants:
            with self.subTest(variant=variant):
                self.assertNotIn(variant, message)
        self.assertEqual(server.requests, [('/v1/models', 'Bearer a"b')])

    def test_redacts_a_json_escaped_key_crossing_the_http_display_limit(self):
        server = serve(refuse=(MARKER.ljust(279, '.') + r' visible-test-token\"fragment').encode())
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with (patch.dict(os.environ, API_KEY='', SECOND_API_KEY=''), client.using_key('visible-test-token"fragment'),
              patch.object(client, 'API_URL', f'http://127.0.0.1:{server.server_port}')):
            with self.assertRaises(client.ApiError) as caught:
                client.get_json('/v1/models')
        self.assertIn(MARKER, str(caught.exception))
        self.assertNotIn('visible-test-token', str(caught.exception))

    def test_tty_escapes_reply_reasoning_and_tool_calls_without_changing_redirected_stdout(self):
        reply = client.Reply()
        reply.content = 'line\t1\nline\x002\x7f'
        reply.reasoning = 'why\x1b[2J and\x85 more'
        reply.tool_calls = [{'name': 'name\x9b', 'arguments': 'arg\r!', 'id': 'tc'}]
        reply.finish_reason = 'tool_calls\x07'
        for tty, expected in (
            (True, '[reasoning] why\\x1b[2J and\\x85 more\nline\t1\nline\\x002\\x7f\n[tool call] name\\x9b(arg\\x0d!)\n'),
            (False, '[reasoning] why\x1b[2J and\x85 more\nline\t1\nline\x002\x7f\n[tool call] name\x9b(arg\r!)\n'),
        ):
            with (self.subTest(tty=tty), patch.dict(os.environ, API_KEY='', SECOND_API_KEY=''),
                  patch.object(client, 'chat', return_value=reply), patch.object(client, 'model_id', return_value='model\x1b'),
                  patch.object(sys, 'argv', ['client.py', 'hello']), redirect_stdout(io.StringIO()) as output,
                  patch.object(output, 'isatty', return_value=tty), redirect_stderr(io.StringIO()) as errors):
                self.assertEqual(client._cli(), client.PASS)
                self.assertEqual(output.getvalue(), expected)
                self.assertIn(r'[model\x1b]', errors.getvalue())
                self.assertIn(r'tool_calls\x07', errors.getvalue())
                self.assertNotIn('\x1b', errors.getvalue())
                self.assertNotIn('\x07', errors.getvalue())

    def test_http_error_escapes_controls_even_when_stderr_is_redirected(self):
        server = serve(refuse=(MARKER + ' \x1b[2J\x85\x7f\r one\n two').encode())
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with (patch.dict(os.environ, API_KEY='', SECOND_API_KEY=''),
              patch.object(client, 'API_URL', f'http://127.0.0.1:{server.server_port}'),
              redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped):
            client.run(lambda: client.get_json('/v1/models'))
        self.assertEqual(stopped.exception.code, client.CANNOT_RUN)
        self.assertIn(r'\x1b[2J\x85\x7f\x0d one two', errors.getvalue())
        self.assertEqual(len(errors.getvalue().splitlines()), 1)

    def test_other_cli_errors_redact_escaped_keys_and_escape_controls(self):
        def fail():
            raise client.ApiError('could not use a&lt;b or a\\"b or a\\\'b\x1b[2J')

        with (patch.dict(os.environ, API_KEY='a<b', SECOND_API_KEY="a'b"), client.using_key('a"b'),
              redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped):
            client.run(fail)
        self.assertEqual(stopped.exception.code, client.CANNOT_RUN)
        self.assertIn(r'\x1b[2J', errors.getvalue())
        for text in ('a&lt;b', r'a\"b', r"a\'b", '\x1b'):
            self.assertNotIn(text, errors.getvalue())

    def test_bad_cli_argument_does_not_echo_an_escaped_key(self):
        with (patch.dict(os.environ, API_KEY='a<b', SECOND_API_KEY=''),
              patch.object(sys, 'argv', ['client.py', '--max-tokens', 'a&lt;b\x1b', 'hello']),
              redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped):
            client._cli()
        self.assertEqual(stopped.exception.code, client.CANNOT_RUN)
        self.assertIn('--max-tokens', errors.getvalue())
        self.assertNotIn('a&lt;b', errors.getvalue())
        self.assertNotIn('\x1b', errors.getvalue())


if __name__ == "__main__":
    unittest.main()
