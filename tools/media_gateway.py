#!/usr/bin/env python3
"""Optional loopback-only OpenAI media bridge for a single user's local runtime."""
import argparse
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import http.client
import io
import json
import re
import selectors
import socketserver
import threading
import time

if __package__:
    from .client import ApiError, json_chunks
    from .media_input import MediaCache, MediaUnavailable, adapt_chat
    from .prefix_stage import PrefixEvents, PrefixStages
else:
    from client import ApiError, json_chunks
    from media_input import MediaCache, MediaUnavailable, adapt_chat
    from prefix_stage import PrefixEvents, PrefixStages


LOOPBACK = '127.0.0.1'
CHAT = '/v1/chat/completions'
MODELS = '/v1/models'
HEALTH = '/health'
MAX_WIRE_REQUEST = 96 << 20
MAX_EXPANDED_REQUEST = 128 << 20
MAX_CONNECTIONS = 4
_TEXT_WIRE_REQUEST = 1 << 20
_TEXT_CONNECTIONS = 8
_PREFIX_WAIT_S = 10
REQUEST_TIMEOUT = 30
CONTROL_TIMEOUT = 5
CHAT_TIMEOUT = 1800
CHAT_IDLE_TIMEOUT = 300
WRITE_TIMEOUT = 5
_READ_SIZE = 64 << 10
_HEADER_LIMIT = 32 << 10
_LINE_LIMIT = 8 << 10
_JSON_LIMIT = 32 << 20
_STREAM_LIMIT = 256 << 20

_REQUEST_LINE = re.compile(rb'([A-Z]+) (/[!-~]*) HTTP/1\.1\r\n')
_HEADER_LINE = re.compile(rb"([!#$%&'*+.^_`|~0-9A-Za-z-]+):([\t -~]*)\r\n")
_LENGTH = re.compile(r'0|[1-9][0-9]*')
_BEARER = re.compile(r'Bearer +[A-Za-z0-9._~+/\-]+=*', re.IGNORECASE | re.ASCII)
_JSON_CONTENT = re.compile(r'application/json(?:\s*;\s*charset\s*=\s*(?:utf-8|"utf-8"))?', re.IGNORECASE | re.ASCII)
_FRAMING_HEADERS = {'transfer-encoding', 'content-encoding', 'expect', 'upgrade', 'te', 'trailer',
                    'proxy-connection'}


class _Rejected(Exception):
    """An HTTP response whose message must be chosen by the gateway, not received over the wire."""


def _remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError
    return left


class _TimedReader(io.RawIOBase):
    """Apply the wall-clock budget below buffering, including header and chunk lines."""

    def __init__(self, raw, sock, deadline, idle, watch=None):
        self.raw, self.sock, self.deadline, self.idle = raw, sock, deadline, idle
        self.watch = watch

    def readable(self):
        return True

    def readinto(self, buffer):
        timeout = min(self.idle, _remaining(self.deadline))
        if self.watch is not None and not self.watch.wave.ready.is_set():
            deadline = min(self.deadline, time.monotonic() + timeout)
            self.watch.until_readable(deadline)
            timeout = _remaining(deadline)
        self.sock.settimeout(timeout)
        return self.raw.readinto(buffer)

    def close(self):
        try:
            self.raw.close()
        finally:
            super().close()


class _WatchClient:
    """Fail open on downstream EOF while the staged leader is blocked on an upstream read."""

    def __init__(self, wave, selector):
        self.wave, self.selector = wave, selector

    def until_readable(self, deadline):
        # The client may have half-closed its writes but still be reading our response. Only release
        # the wave; don't consume client input, cancel the upstream, or alter the leader's relay.
        wait = min(deadline, self.wave.deadline) - time.monotonic()
        if wait > 0:
            for key, _ in self.selector.select(wait):
                if key.data == 'client':
                    self.wave.release()
                    return
        if time.monotonic() >= self.wave.deadline:
            self.wave.release()


@contextmanager
def _upstream(port, method, path, auth, body=None, wave=None, downstream=None):
    timeout, idle = (CHAT_TIMEOUT, CHAT_IDLE_TIMEOUT) if path == CHAT else (CONTROL_TIMEOUT, CONTROL_TIMEOUT)
    deadline = time.monotonic() + timeout
    headers = {'Connection': 'close', 'Accept': 'application/json, text/event-stream'}
    if auth is not None:
        headers['Authorization'] = auth
    if body is not None:
        headers['Content-Type'] = 'application/json'
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=min(idle, _remaining(deadline)))

    def response(sock, *args, **kwargs):
        reply = http.client.HTTPResponse(sock, *args, **kwargs)
        reply.fp = io.BufferedReader(_TimedReader(reply.fp.detach(), sock, deadline, idle, watch))
        return reply

    conn.response_class = response
    selector = watch = None
    try:
        conn.connect()
        if wave is not None:
            selector = selectors.DefaultSelector()
            selector.register(downstream, selectors.EVENT_READ, 'client')
            selector.register(conn.sock, selectors.EVENT_READ, 'upstream')
            watch = _WatchClient(wave, selector)
        conn.sock.settimeout(min(idle, _remaining(deadline)))
        conn.request(method, path, body, headers)
        with conn.getresponse() as reply:
            yield reply
    finally:
        if selector is not None:
            selector.close()
        conn.close()


def _upstream_type(reply, path):
    if 400 <= reply.status <= 599:
        raise _Rejected(reply.status, 'Upstream rejected the request')
    if not 200 <= reply.status < 300:
        raise _Rejected(502, 'Unexpected upstream status')  # Never relay redirects or upgrades.
    lengths = reply.headers.get_all('Content-Length', [])
    transfers = reply.headers.get_all('Transfer-Encoding', [])
    encodings = reply.headers.get_all('Content-Encoding', [])
    if (reply.headers.defects or len(lengths) > 1 or (lengths and not _LENGTH.fullmatch(lengths[0]))
            or (transfers and (len(transfers) != 1 or not reply.chunked or lengths))
            or (encodings and (len(encodings) != 1 or encodings[0].lower() != 'identity'))):
        raise _Rejected(502, 'Invalid upstream framing')
    kinds = reply.headers.get_all('Content-Type', [])
    if len(kinds) == 1 and _JSON_CONTENT.fullmatch(kinds[0]):
        return 'application/json'
    if len(kinds) == 1 and path == CHAT and kinds[0].split(';', 1)[0].strip().lower() == 'text/event-stream':
        return 'text/event-stream'
    raise _Rejected(502, 'Unexpected upstream content type')


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError
        obj[key] = value
    return obj


def _invalid_constant(_):
    raise ValueError


def _decode_json(wire):
    return json.loads(wire.decode('utf-8'), object_pairs_hook=_unique_object,
                      parse_constant=_invalid_constant, parse_float=Decimal)


def _needs_adapter(body):
    # Only canonical text can skip the adapter; unknown content cannot bypass media authorization.
    messages = body.get('messages', [])
    if not isinstance(messages, list):
        return True
    for message in messages:
        if not isinstance(message, dict):
            return True
        content = message.get('content')
        if content is None or isinstance(content, str):
            continue
        if (not isinstance(content, list) or any(
                not isinstance(part, dict) or part.keys() != {'type', 'text'}
                or part['type'] != 'text' or not isinstance(part['text'], str) for part in content)):
            return True
    return False


def _encode_expanded(body):
    wire = io.BytesIO()
    remaining = MAX_EXPANDED_REQUEST
    for part in json_chunks(body):
        remaining -= len(part)  # json_chunks emits ASCII, including escapes for non-ASCII text.
        if remaining < 0:
            raise _Rejected(413, 'Expanded request is too large')
        wire.write(part.encode('ascii'))
    return wire.getvalue()


class _Handler(socketserver.StreamRequestHandler):
    _started = False

    def setup(self):
        super().setup()
        self.rfile = io.BufferedReader(_TimedReader(self.rfile.detach(), self.request,
                                                   time.monotonic() + REQUEST_TIMEOUT, REQUEST_TIMEOUT))

    def _read_request(self):
        line = self.rfile.readline(_LINE_LIMIT + 1)
        if not line:  # A connection can close without sending any request.
            return None
        match = _REQUEST_LINE.fullmatch(line) if len(line) <= _LINE_LIMIT else None
        if not match or match[2].startswith(b'//'):
            raise _Rejected(400, 'Invalid HTTP request line')
        method, path = (value.decode('ascii') for value in match.groups())
        headers, left = {}, _HEADER_LIMIT
        while True:
            line = self.rfile.readline(min(left, _LINE_LIMIT) + 1)
            left -= len(line)
            if len(line) > _LINE_LIMIT or left < 0:
                raise _Rejected(431, 'Request headers are too large')
            if line == b'\r\n':
                break
            match = _HEADER_LINE.fullmatch(line)
            if not match:
                raise _Rejected(400, 'Invalid HTTP headers')
            field = match[1].decode('ascii').lower()
            if field in headers:
                raise _Rejected(400, 'Duplicate HTTP header')
            headers[field] = match[2].decode('ascii').strip(' \t')
        if ('origin' in headers or 'referer' in headers
                or any(field.startswith('sec-fetch-') for field in headers)):
            raise _Rejected(403, 'Browser requests are not supported')
        if headers.get('host') not in self.server.authorities:
            raise _Rejected(400, 'A loopback Host matching the gateway listener is required')
        if (_FRAMING_HEADERS.intersection(headers)
                or headers.get('connection', 'close').lower() not in {'close', 'keep-alive'}):
            raise _Rejected(400, 'Unsupported request framing')
        auth = headers.get('authorization')
        if auth is not None and not _BEARER.fullmatch(auth):
            raise _Rejected(400, 'Invalid Bearer authorization')
        if method not in {'GET', 'POST'}:
            raise _Rejected(405, 'Method not allowed')
        if (method == 'POST' and path != CHAT) or (method == 'GET' and path not in (MODELS, HEALTH)):
            raise _Rejected(404, 'Route not found')
        length = headers.get('content-length')
        if method == 'GET':
            if length not in (None, '0'):
                raise _Rejected(400, 'GET requests cannot have a body')
            return method, path, auth, None, None
        if length is None:
            raise _Rejected(411, 'Content-Length is required')
        if not _LENGTH.fullmatch(length):
            raise _Rejected(400, 'Invalid Content-Length')
        limit = _TEXT_WIRE_REQUEST if self.server.text_only else MAX_WIRE_REQUEST
        if len(length) > len(str(limit)) or int(length) > limit:
            raise _Rejected(413, 'Request is too large')
        if not _JSON_CONTENT.fullmatch(headers.get('content-type', '')):
            raise _Rejected(415, 'Content-Type must be application/json with UTF-8 encoding')
        size = int(length)
        wire = self.rfile.read(size)
        if len(wire) != size:
            raise _Rejected(400, 'Incomplete request body')
        try:
            body = _decode_json(wire)
            if not isinstance(body, dict):
                raise ValueError
        except (ValueError, InvalidOperation, RecursionError):
            raise _Rejected(400, 'Request must be a JSON object without duplicate keys') from None
        return method, path, auth, wire, body

    def _start(self, status, kind, length):
        reason = http.client.responses.get(status, '')
        framing = 'Transfer-Encoding: chunked' if length is None else f'Content-Length: {length}'
        challenge = 'WWW-Authenticate: Bearer\r\n' if status == 401 else ''
        self._started = True
        self.request.settimeout(WRITE_TIMEOUT)
        self.wfile.write((f'HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\n{framing}\r\n'
                          f'{challenge}Connection: close\r\nCache-Control: no-store\r\n'
                          'X-Content-Type-Options: nosniff\r\n\r\n').encode('ascii'))

    def _error(self, status, message):
        if not self._started:
            payload = json.dumps({'error': {'message': message, 'type': 'media_gateway_error'}}).encode('ascii')
            self._start(status, 'application/json', len(payload))
            self.wfile.write(payload)

    def _adapt(self, body, auth):
        with _upstream(self.server.upstream_port, 'GET', MODELS, auth) as reply:
            _upstream_type(reply, MODELS)
            if reply.status != 200:
                raise _Rejected(502, 'Upstream authorization check was inconclusive')
        try:
            if self.server.cache is None:
                return _encode_expanded(self.server.adapter(body))
            return _encode_expanded(self.server.adapter(body, cache=self.server.cache, scope=auth or ''))
        except MediaUnavailable:
            raise _Rejected(503, 'Media adapter is unavailable') from None
        except (ApiError, TypeError, ValueError, RecursionError):
            raise _Rejected(400, 'Media request could not be processed') from None

    def _relay(self, method, path, auth, wire, wave):
        with _upstream(self.server.upstream_port, method, path, auth, wire, wave, self.request) as reply:
            kind = _upstream_type(reply, path)
            bodyless = reply.status in (204, 205)
            limit = _STREAM_LIMIT if kind == 'text/event-stream' else _JSON_LIMIT
            length = 0 if bodyless else reply.length
            if length is not None and length > limit:
                raise _Rejected(502, 'Upstream response is too large')
            observer = None
            if wave is not None and not wave.ready.is_set():
                if kind == 'text/event-stream' and not bodyless:
                    observer = PrefixEvents(_decode_json)
                else:
                    wave.release()
            self._start(reply.status, kind, length)
            if bodyless:
                return
            remaining = limit
            while part := reply.read1(min(_READ_SIZE, remaining + 1)):
                remaining -= len(part)
                if remaining < 0:
                    raise _Rejected(502, 'Upstream response is too large')
                if length is None:
                    self.wfile.write(f'{len(part):x}\r\n'.encode('ascii'))
                self.wfile.write(part)
                if length is None:
                    self.wfile.write(b'\r\n')
                if observer is not None and (wave.ready.is_set() or observer.feed(part)):
                    wave.release()
                    observer = None
            if reply.length:
                raise _Rejected(502, 'Upstream response ended early')
            if length is None:
                self.wfile.write(b'0\r\n\r\n')

    def handle(self):
        try:
            try:
                request = self._read_request()
            except TimeoutError:
                raise _Rejected(408, 'Request timed out') from None
            if request is None:
                return
            method, path, auth, wire, body = request
            del request  # Do not retain a second reference to a large input body through adaptation or streaming.
            wave = None
            try:
                stages = self.server._prefix_stages
                key = None
                if body is not None:
                    needs_adapter = _needs_adapter(body)
                    if self.server.text_only and (needs_adapter or body.get('modalities', ['text']) != ['text']
                                                  or 'audio' in body
                                                  or any('audio' in msg for msg in body.get('messages', []))):
                        raise _Rejected(400, 'Only text requests are supported by this gateway')
                    if needs_adapter:
                        del wire
                        wire = self._adapt(body, auth)
                    elif stages is not None:
                        key = stages.key(body, auth, self.server.upstream_port)
                del body
                if key is not None:
                    entered, leader = stages.arrive(key)
                    if leader:
                        wave = entered
                    else:
                        stages.wait(entered)
                self._relay(method, path, auth, wire, wave)
            except TimeoutError:
                raise _Rejected(504, 'Gateway exchange timed out') from None
            except (http.client.HTTPException, OSError, ValueError):
                raise _Rejected(502, 'Upstream exchange failed') from None
            finally:
                if wave is not None:
                    wave.release()
        except _Rejected as exc:
            self._error(*exc.args)


class GatewayServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    """Serve one request per connection, with a fixed cap covering ingress, decoding and relay."""

    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 8

    def __init__(self, port, upstream_port, *, adapter=adapt_chat, cache_bytes=0,
                 stage_prefix_chars=0, text_only=False):
        if not 0 <= port <= 65535 or not 1 <= upstream_port <= 65535 or port == upstream_port:
            raise ValueError('Gateway and upstream must use distinct valid ports')
        self.upstream_port = upstream_port
        self.adapter = adapter
        if not 0 <= cache_bytes <= 256 << 20:
            raise ValueError('Media cache must be between 0 and 256 MiB')
        if type(stage_prefix_chars) is not int or not 0 <= stage_prefix_chars <= MAX_WIRE_REQUEST:
            raise ValueError('Prefix staging threshold must be an integer from 0 to 100663296')
        self.text_only = text_only
        self.cache = MediaCache(cache_bytes) if cache_bytes and not text_only else None
        self._prefix_stages = PrefixStages(stage_prefix_chars, _PREFIX_WAIT_S) if stage_prefix_chars else None
        self._slots = threading.BoundedSemaphore(_TEXT_CONNECTIONS if text_only else MAX_CONNECTIONS)
        super().__init__((LOOPBACK, port), _Handler)
        bound = self.server_address[1]
        self.authorities = {f'{LOOPBACK}:{bound}'}
        if bound == 80:
            self.authorities.add(LOOPBACK)

    def prefix_stage_counts(self):
        """Return cumulative counts of leader elections, waits joined, and waits expired."""
        if self._prefix_stages is None:
            return dict(leaders=0, followers=0, wait_timeouts=0)
        return self._prefix_stages.counts()

    def process_request(self, request, client_address):
        if not self._slots.acquire(blocking=False):
            try:
                request.settimeout(0.1)
                request.sendall(b'HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n')
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def handle_error(self, request, client_address):
        # socketserver would print a traceback, potentially including data from a malformed request.
        pass


def _port(value):
    if not re.fullmatch(r'[1-9][0-9]{0,4}', value) or int(value) > 65535:
        raise argparse.ArgumentTypeError('port must be an integer in 1..65535')
    return int(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--port', type=_port, default=8889, help='gateway port (default: 8889)')
    parser.add_argument('--upstream-port', type=_port, default=8888, help='runtime port (default: 8888)')
    parser.add_argument('--cache-mib', default='0',
                        help='keep up to 256 MiB of converted attachments in memory (default: 0, disabled)')
    parser.add_argument('--stage-prefix-chars', default='0',
                        help='stage shared system prefixes at least this many characters long (0 disables)')
    parser.add_argument('--text-only', action='store_true',
                        help='reject attachments, allow up to 8 concurrent connections and 1 MiB per request')
    args, extra = parser.parse_known_args(argv)
    if extra:
        parser.error('unrecognized arguments')
    if args.port == args.upstream_port:
        parser.error('gateway and upstream must use distinct ports')
    if not re.fullmatch(r'[0-9]{1,3}', args.cache_mib) or int(args.cache_mib) > 256:
        parser.error('--cache-mib must be an integer from 0 to 256')
    if not re.fullmatch(r'[0-9]{1,9}', args.stage_prefix_chars) or int(args.stage_prefix_chars) > MAX_WIRE_REQUEST:
        parser.error('--stage-prefix-chars must be an integer from 0 to 100663296')
    try:
        with GatewayServer(args.port, args.upstream_port, cache_bytes=int(args.cache_mib) << 20,
                           stage_prefix_chars=int(args.stage_prefix_chars), text_only=args.text_only) as server:
            server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except OSError:
        parser.exit(1, 'Unable to listen on the requested loopback port\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
