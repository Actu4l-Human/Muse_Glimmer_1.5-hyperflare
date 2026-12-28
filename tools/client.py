#!/usr/bin/env python3
"""The OpenAI-compatible client the checks in tools/ share (Python standard library only).

Server: API_URL (default http://127.0.0.1:8888, or http://127.0.0.1:$PORT); a trailing /v1 is accepted. API_KEY, when
set, is sent as a bearer token. A redirect is never followed and no proxy is ever used: the key goes only to the
server API_URL names, directly, and over plain HTTP only when that is loopback.
MODEL overrides the model id, which is otherwise the first id of /v1/models.

As a command:   tools/client.py [--stream | --choices N] [--think | --effort off|low|high|xhigh] [--thinking-budget N]
                                [--image FILE | --video FILE | --pdf FILE] [--strict-sampling] "message"
prints the reply (and, on stderr, the prompt/cached/reply token counts and the server's timings). Explicit sampling
options warn about model-card-implied clamps; --strict-sampling also refuses clamps or unverifiable bounds before sending.

Thinking is off unless asked (chat_template_kwargs {"enable_thinking": false}). Errors are one line on stderr, never
a traceback. Exit codes used by every tool here: 0 checked and passed, 1 checked and failed, 2 could not run (server
unreachable, HTTP error, bad reply), 3 ran but a check could not be verified (reported as UNCHECKED, never as a pass).

client.py, needle.py, toolcheck.py and prompt_reuse.py are MiaAI-Lab's, adapted from MiaAI-Lab's tools of the same
names in https://github.com/MiaAI-Lab/GLM-5.3-Flash-EXL3-2x-DGX-Sparks-TensorFold (tools/); long_context.py and
exact.py are new for this recipe.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal
import argparse
import hashlib
import html
import http.client
import io
import ipaddress
import json
import math
import os
import random
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

from request_policy import EFFORTS, MAX_OUTPUT_TOKENS, MAX_WIRE_BUDGET, wire_reasoning

PASS, FAIL, CANNOT_RUN, UNCHECKED = 0, 1, 2, 3


class ApiError(Exception):
    """A request that did not give a usable reply; the message is one safe line."""

    def __init__(self, *args, limit=None):
        super().__init__(*(_one_line(arg, limit) if isinstance(arg, str) else arg for arg in args))


class _HttpError(ApiError):
    """A non-success HTTP response with a trusted status and sanitized diagnostic."""

    def __init__(self, status: int, message: str, *, limit=None):
        self.status = status
        super().__init__(message, limit=limit)


class ArgumentParser(argparse.ArgumentParser):
    """Account for keys accidentally passed in arguments that argparse echoes."""

    def error(self, message):
        self.print_usage(sys.stderr)
        error = _one_line(f'{self.prog}: error: {message}', None)
        self.exit(CANNOT_RUN, error + '\n')


# Wire bytes, before decoding. A long completion and the token IDs of a full prompt need more
# room than a model listing or other control response.
ERROR_LIMIT = 64 << 10
JSON_LIMIT = 4 << 20
CHAT_LIMIT = 32 << 20
TOKENIZE_LIMIT = 64 << 20
EVENT_LIMIT = 1 << 20
STREAM_LIMIT = 256 << 20
READ_SIZE = 64 << 10


def normalize_api_url(url: str) -> str:
    """The base URL API_URL names, checked and in one form: HTTP(S) only, a host, no userinfo, query or fragment
    (none of them may carry a credential into an error message), and one optional trailing /v1 removed. ApiError
    names API_URL and never repeats what was refused."""
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        raise ApiError("API_URL is not a valid http(s) server address") from None
    segments = parts.path.split("/")
    if (parts.scheme not in ("http", "https") or not parts.hostname or port == 0
            or any(not 33 <= ord(c) <= 126 for c in url) or "\\" in url or "@" in parts.netloc
            or "?" in url or "#" in url or ".." in segments or "." in segments
            or parts.netloc.endswith(":") or "%" in parts.netloc
            or ("]" in parts.netloc and parts.netloc.split("]", 1)[1] not in ("", f":{port}"))):
        raise ApiError("API_URL must be an http(s) server address without user info, query or fragment, "
                       "such as http://127.0.0.1:8888 or https://host/v1")
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


# Keep the supplied value until dispatch: CLI tools can override it after import.
API_URL = os.environ.get("API_URL") or "http://127.0.0.1:" + os.environ.get("PORT", "8888")


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback and not getattr(ip, "ipv4_mapped", None)
    except ValueError:
        return False


def endpoint() -> str:
    """Validate the actual destination, including overrides made after import."""
    return normalize_api_url(API_URL)


_key = ContextVar('request_key', default=None)


def current_key():
    key = _key.get()
    return os.environ.get('API_KEY', '') if key is None else key


@contextmanager
def using_key(key):
    """A test worker may select a different credential without changing another worker's environment."""
    token = _key.set(key)
    try:
        yield
    finally:
        _key.reset(token)


def _headers(url: str) -> dict:
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    key = current_key()
    if key:
        parts = urllib.parse.urlsplit(url)
        if parts.scheme == "http" and not _is_loopback(parts.hostname):
            raise ApiError("API_KEY cannot be sent in clear text outside loopback; use an HTTPS API_URL or a local tunnel")
        if any(not 33 <= ord(c) <= 126 for c in key):
            raise ApiError("API_KEY must be a single printable key without whitespace")
        h["Authorization"] = "Bearer " + key
    return h


def _redact(text: str) -> str:
    """An error page can repeat any configured key, as text or through a serializer."""
    variants = set()
    for key in {current_key(), os.environ.get('API_KEY', ''), os.environ.get('SECOND_API_KEY', '')} - {''}:
        encoded = json.dumps(key)[1:-1]
        represented = repr(key)
        escaped = html.escape(key)
        variants.update((key, encoded, json.dumps(key, ensure_ascii=False)[1:-1],
                         encoded.replace('<', r'\u003c').replace('>', r'\u003e').replace('&', r'\u0026'),
                         represented[1:-1], ascii(key)[1:-1], escaped, html.escape(key, quote=False),
                         escaped.replace('&quot;', '&#34;').replace('&#x27;', '&#39;')))
        # repr() of a larger string can pick single quotes even when repr(key) alone picks double quotes.
        if represented.startswith('"'):
            variants.add(represented[1:-1].replace("'", r"\'"))
    replacement = '' if any(key in '[API_KEY]' for key in variants) else '[API_KEY]'
    for key in sorted(variants, key=len, reverse=True):
        text = text.replace(key, replacement)
    return text


# Lone surrogates can arrive in JSON strings. With surrogateescape some would write raw C1 bytes.
_TERMINAL_CONTROLS = re.compile(r'[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff]')
_ALL_CONTROLS = re.compile(r'[\x00-\x1f\x7f-\x9f\ud800-\udfff]')


def _escape_controls(text: str, *, multiline=True) -> str:
    def escaped(match):
        code = ord(match[0])
        return f'\\x{code:02x}' if code <= 0x9f else f'\\u{code:04x}'

    controls = _TERMINAL_CONTROLS if multiline else _ALL_CONTROLS
    return controls.sub(escaped, text)


def model_output(text: str) -> str:
    """Render model output safely on a terminal without changing piped output."""
    return _escape_controls(text) if sys.stdout.isatty() else text


def _one_line(text: str, limit: int | None = 300) -> str:
    text = " ".join(_escape_controls(_redact(str(text))).split())
    return text if limit is None or len(text) <= limit else text[:limit] + "..."


def _error_text(raw: bytes) -> str:
    try:
        body = json.loads(raw)
        err = body.get("error", body) if isinstance(body, dict) else body
        if isinstance(err, dict):
            return str(err.get("message") or json.dumps(err))
        return str(err)
    except RecursionError:
        return ""
    except ValueError:
        return raw.decode(errors="replace")


def degenerate(text: str) -> bool:
    """One short piece of text, four times or more end to end: what non-finite logits decode to (one junk token until
    max_tokens). Surrounding whitespace is ignored, a piece may be one character (of any width), and the last
    repetition may be cut ("!!!!", "the the the the"). Three whole repetitions are an ordinary short reply. The
    launcher's readiness check applies this same rule."""
    text = text.strip()
    # A period shorter than a third repeats this prefix. Check the first such shift
    # against the whole string instead of copying the entire reply for every candidate.
    step = text.find(text[:2 * len(text) // 3 + 1], 1)
    return step > 0 and text[step:] == text[:-step]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: it would carry API_KEY to another server, and that server would answer the check."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _redirect_text(exc: urllib.error.HTTPError):
    """'redirected (HTTP 302)' for a refused redirect, else None. The Location is the server's text and is not
    repeated: a server can put anything in it, the caller's own token included."""
    return f"redirected (HTTP {exc.code})" if exc.code in (301, 302, 303, 307, 308) else None


class _Deadline:
    """A monotonic budget started before connecting and shared across all HTTP response reads."""

    def __init__(self, timeout: float):
        self.timeout, self.until = timeout, time.monotonic() + timeout

    def remaining(self) -> float:
        left = self.until - time.monotonic()
        if left <= 0:
            raise ApiError(f"timed out after {self.timeout:g} s")
        return left


class _DeadlineReader(io.RawIOBase):
    """Enforce the remaining budget below buffering, including HTTP header and chunk framing reads."""

    def __init__(self, raw, sock, deadline):
        self.raw, self.sock, self.deadline = raw, sock, deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        self.sock.settimeout(self.deadline.remaining())
        return self.raw.readinto(buffer)

    def close(self):
        try:
            self.raw.close()
        finally:
            super().close()


class _DeadlineHandler(urllib.request.HTTPSHandler, urllib.request.HTTPHandler):
    def do_open(self, http_class, req, **kwargs):
        # HTTPConnection calls response_class before reading the status line. Keep the standard
        # HTTP/TLS connection and parser, but apply the deadline to each underlying socket read.
        def response(sock, *args, **options):
            reply = http.client.HTTPResponse(sock, *args, **options)
            reply.fp = io.BufferedReader(_DeadlineReader(reply.fp.detach(), sock, req.deadline))
            return reply

        def connect(*args, **options):
            connection = http_class(*args, **options)
            connection.response_class = response
            return connection

        return super().do_open(connect, req, **kwargs)


# Never forward inference requests or their credentials through an ambient proxy or a redirect.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect, _DeadlineHandler)


def _chunks(path, resp, limit, deadline, *, stream=False):
    """Limit the wire bytes before decoding, including bytes already buffered by the HTTP parser."""
    remaining = limit
    while True:
        try:
            piece = resp.read1(min(READ_SIZE, remaining + 1))
            if deadline is not None:
                deadline.remaining()
        except TimeoutError:
            raise ApiError(f"{path}: timed out while reading the reply") from None
        except (OSError, http.client.HTTPException) as exc:
            raise ApiError(f"{path}: {type(exc).__name__} while reading the reply") from None
        if not piece:
            if getattr(resp, "length", None):
                raise ApiError(f"{path}: incomplete response body")
            return
        remaining -= len(piece)
        if remaining < 0:
            kind = "stream" if stream else "reply"
            raise ApiError(f"{path}: {kind} exceeded {limit} bytes")
        yield piece


def _lines(path, resp):
    pending = b""
    for piece in _chunks(path, resp, STREAM_LIMIT, getattr(resp, "deadline", None), stream=True):
        lines = (pending + piece).split(b"\n")
        pending = lines.pop()
        yield from lines
        if len(pending) > EVENT_LIMIT:
            raise ApiError(f"{path}: a stream line exceeded {EVENT_LIMIT} bytes")
    if pending:
        yield pending


def json_chunks(value, *, sort_keys=False):
    """Encode JSON constraints without quoting Decimal literals or rounding them through float."""
    if type(value) is Decimal:
        if not value.is_finite():
            raise ValueError("non-finite decimal")
        yield str(value)
    elif isinstance(value, dict):
        yield "{"
        for i, key in enumerate(sorted(value) if sort_keys else value):
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            if i:
                yield ", "
            yield json.dumps(key)
            yield ": "
            yield from json_chunks(value[key], sort_keys=sort_keys)
        yield "}"
    elif isinstance(value, list):
        yield "["
        for i, item in enumerate(value):
            if i:
                yield ", "
            yield from json_chunks(item, sort_keys=sort_keys)
        yield "]"
    elif value is None or type(value) in (str, bool, int, float):
        yield json.dumps(value, allow_nan=False)
    else:
        raise TypeError("expected a JSON value")


def _open(path: str, body=None, timeout: float | _Deadline = 3600, *, url=None, anonymous=False, status_only=False,
          method=None):
    """Open one direct request. A caller can supply a shared budget and omit auth or server error text."""
    url = endpoint() if url is None else normalize_api_url(url)
    if anonymous:
        with using_key(""):
            headers = _headers(url)
    else:
        headers = _headers(url)
    try:
        try:
            data = None if body is None else json.dumps(body, allow_nan=False).encode()
        except TypeError:
            # The standard encoder handles ordinary requests, but has no numeric Decimal encoding.
            data = "".join(json_chunks(body)).encode()
    except (TypeError, ValueError, RecursionError):
        raise ApiError(f"{path}: request body must be finite JSON") from None
    req = urllib.request.Request(url + path, data, headers, method=method or ("GET" if body is None else "POST"))
    req.deadline = deadline = timeout if isinstance(timeout, _Deadline) else _Deadline(timeout)
    destination = 'API_URL' if status_only else url
    try:
        resp = _OPENER.open(req, timeout=deadline.remaining())
    except urllib.error.HTTPError as exc:
        raise _http_error(path, exc, deadline, status_only=status_only) from None
    except urllib.error.URLError as exc:
        raise ApiError(f"cannot reach {destination} ({type(exc.reason).__name__}): is the server running?") from None
    except TimeoutError:
        raise ApiError(f"{path}: timed out waiting for the reply") from None
    except (OSError, http.client.HTTPException, ValueError, OverflowError) as exc:
        raise ApiError(f"{path}: invalid response from {destination} ({type(exc).__name__})") from None
    resp.deadline = deadline
    return resp


def _http_error(path: str, exc: urllib.error.HTTPError, deadline: _Deadline, *, status_only=False) -> _HttpError:
    """The one line said for a refused request. The status is ours; the body is the server's text and can repeat
    the key of the request, so it is bounded, the key removed, and only then is it cut."""
    try:
        moved = _redirect_text(exc)
        if moved:
            return _HttpError(exc.code, f"{path} {moved}; redirects are not followed, set API_URL to the server itself")
        hint = " (set API_KEY to one of the server's keys)" if exc.code == 401 else ""
        status = f"{path} answered HTTP {exc.code}{hint}"
        if status_only:
            return _HttpError(exc.code, status)
        try:
            # Never show a truncated prefix: it could end midway through a reflected token.
            deadline.until = min(deadline.until, time.monotonic() + 5)
            said = _error_text(b"".join(_chunks(path, exc.fp, ERROR_LIMIT, deadline)))
        except ApiError:
            said = ""  # an error page too large or too slow to read: the status alone names the refusal
        return (_HttpError(exc.code, f"{status}: {said}", limit=len(status) + 2 + 300)
                if said else _HttpError(exc.code, status))
    finally:
        exc.close()


def response_bytes(path, body=None, timeout=30):
    """One bounded, non-streaming response, including text metrics as well as JSON."""
    limit = {"/v1/chat/completions": CHAT_LIMIT, "/tokenize": TOKENIZE_LIMIT}.get(path, JSON_LIMIT)
    with _open(path, body, timeout) as resp:
        return b"".join(_chunks(path, resp, limit, getattr(resp, "deadline", None)))


def _decode_json(path, raw):
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):
        raise ApiError(f"{path} did not answer JSON") from None


def _json_request(path, body, timeout):
    return _decode_json(path, response_bytes(path, body, timeout))


def get_json(path: str, timeout: float = 30):
    return _json_request(path, None, timeout)


def post_json(path: str, body: dict, timeout: float = 3600):
    return _json_request(path, body, timeout)


def delete_response(response_id: str, timeout: float = 30) -> dict:
    """Delete this one stored response using the protected, non-redirecting transport."""
    if not isinstance(response_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", response_id):
        raise ApiError("invalid stored response ID")
    path = f"/v1/responses/{response_id}"
    with _open(path, timeout=timeout, method="DELETE", status_only=True) as resp:
        receipt = _decode_json(path, b"".join(_chunks(path, resp, JSON_LIMIT, resp.deadline)))
    if not isinstance(receipt, dict):
        raise ApiError(f"{path}: invalid deletion reply")
    return receipt


_MODEL = None       # the last model discovered
_MODEL_URL = None   # the server that listed it: a discovery is never reused for another endpoint
_MODEL_CARDS = None  # one (endpoint, credential fingerprint, first id, exact-id metadata) snapshot
_MODEL_SCOPE = os.urandom(32)
_SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty")
_FP32 = struct.Struct("!f")


def _credential_id():
    return hashlib.blake2b(current_key().encode(), key=_MODEL_SCOPE, digest_size=16).digest()


def _model_cards(url, key, *, lookup, refresh=False):
    global _MODEL_CARDS
    snapshot = _MODEL_CARDS
    if not refresh and snapshot is not None and snapshot[:2] == (url, key):
        return snapshot[2], snapshot[3]
    if not lookup:
        return None, {}
    listing = get_json("/v1/models")
    cards = listing.get("data") if isinstance(listing, dict) else None
    if not isinstance(cards, list) or not cards:
        raise ApiError("/v1/models lists no model")
    first, by_id = None, {}
    for i, card in enumerate(cards):
        name = card.get("id") if isinstance(card, dict) else None
        if not isinstance(name, str) or not name.strip() or not name.isprintable():
            continue
        if i == 0:
            first = name
        flare = card.get("flare")
        by_id[name] = ({field: flare[field] for field in ("sampling_defaults", "sampling_ranges") if field in flare}
                       if name not in by_id and isinstance(flare, dict) else {})
    _MODEL_CARDS = (url, key, first, by_id)
    return first, by_id


def model_id() -> str:
    """MODEL, else the first id the server API_URL names lists at /v1/models, discovered before timing."""
    global _MODEL, _MODEL_URL
    url = endpoint()
    override = os.environ.get("MODEL")
    if override:
        return override
    if _MODEL is not None and _MODEL_URL is None:
        return _MODEL
    name, _ = _model_cards(url, _credential_id(), lookup=True, refresh=_MODEL is None)
    if name is None:
        raise ApiError("/v1/models lists no usable model")
    _MODEL, _MODEL_URL = name, url
    return name


def model_sampling(model: str | None = None, *, lookup=False) -> dict:
    """Return this exact model's advertised sampling metadata; never resolve aliases or guess from the first card.

    By default only reuse the listing for this endpoint and credential. Pass lookup=True to request a missing listing
    when checking a named model (including MODEL overrides). Unavailable or ambiguous metadata is an empty dict.
    """
    url = endpoint()
    if model is None:
        model = os.environ.get("MODEL") or (_MODEL if _MODEL_URL == url else None)
    if not isinstance(model, str) or not model:
        return {}
    try:
        _, cards = _model_cards(url, _credential_id(), lookup=lookup)
    except ApiError:
        return {}
    return cards.get(model, {}).copy()


def _sampling_number(field, value):
    if field == "seed":
        return value if type(value) is int and 0 <= value < 2**64 else None
    if field == "top_k":
        return value if type(value) is int and -2**63 <= value < 2**64 else None
    if type(value) not in (int, float, Decimal):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if math.isfinite(number):
        return number if type(value) is Decimal else value
    return None


def _fp32(number):
    try:
        return _FP32.unpack(_FP32.pack(number))[0]
    except OverflowError:
        return math.copysign(math.inf, number)


def _sampling_bound(field, value):
    number = _sampling_number(field, value)
    if number is None or field == "seed":
        return number
    if field == "top_k":
        return number if -1 <= number < 2**31 else None
    return number if math.isfinite(_fp32(number)) else None


def sampling_summary(request: dict, *, metadata: dict | None = None) -> dict:
    """Describe request sampling vs. what the model card implies, not what a generation actually used.

    Pass the exact model's model_sampling() metadata (or None if unavailable). The result is JSON-safe and contains
    only known sampling fields. Each has requested, implied, status, default and bounds (inclusive [min, max] or
    None). None for requested represents omission, null or an invalid value (status='invalid').
    Only report a seed when supplied; workloads often vary it per request. No I/O.
    """
    metadata = metadata if isinstance(metadata, dict) else {}
    defaults, ranges = metadata.get("sampling_defaults"), metadata.get("sampling_ranges")
    defaults = defaults if isinstance(defaults, dict) else {}
    ranges = ranges if isinstance(ranges, dict) else {}
    rows = {}
    fields = (*_SAMPLING_FIELDS, "seed") if "seed" in request else _SAMPLING_FIELDS
    for field in fields:
        value = request.get(field)
        requested = _sampling_number(field, value)
        default = _sampling_bound(field, defaults.get(field))
        bounds, implied, status = None, None, "unknown"
        if field in ranges and field != "seed":
            bound = ranges[field]
            if bound is None and default is not None:  # Helios explicitly reports range-free fields as null.
                bounds = [default, default]
            elif isinstance(bound, dict):
                lo, hi = (_sampling_bound(field, bound.get(side)) for side in ("min", "max"))
                if lo is not None and hi is not None and lo <= hi and (default is None or lo <= default <= hi):
                    bounds = [lo, hi]
        if value is None:
            if default is not None:
                implied, status = default, "default"
        elif requested is None:
            status = "invalid"
        elif field == "seed":
            implied, status = requested, "request-controlled"
        elif bounds is not None:
            lo, hi = bounds
            # The server reports a clamp only when the requested and clamped values differ at core precision.
            compare = requested if field == "top_k" else _fp32(requested)
            lo_cmp, hi_cmp = (lo, hi) if field == "top_k" else (_fp32(lo), _fp32(hi))
            if compare < lo_cmp:
                implied, status = lo, "clamped"
            elif compare > hi_cmp:
                implied, status = hi, "clamped"
            else:
                implied, status = min(max(requested, lo), hi), "unchanged"
        rows[field] = {"requested": requested, "implied": implied, "status": status, "default": default, "bounds": bounds}
    return rows


def check_sampling(request: dict, *, strict=False, metadata: dict | None = None) -> None:
    """Warn about advertised clamps, or refuse clamps/unknowns if strict. Inspect only non-null wire values.

    Without supplied metadata, look up the exact model named in the body when any clampable value is set.
    """
    explicit = [field for field in _SAMPLING_FIELDS if request.get(field) is not None]
    if not explicit:
        return
    if metadata is None:
        model = request.get("model")
        metadata = model_sampling(model, lookup=True) if isinstance(model, str) else {}
    rows = sampling_summary(request, metadata=metadata)
    clamps, unknown, invalid = [], [], []
    for field in explicit:
        row = rows[field]
        if row["status"] == "clamped":
            clamps.append(f"{field}={row['requested']} would clamp to {row['implied']}")
        elif row["status"] == "unknown":
            unknown.append(field)
        elif row["status"] == "invalid":
            invalid.append(field)
    if strict:
        if unknown:
            clamps.append("cannot verify advertised sampling bounds for " + ", ".join(unknown))
        if invalid:
            clamps.append("invalid sampling value for " + ", ".join(invalid))
        if clamps:
            raise ApiError("strict sampling: " + "; ".join(clamps))
    elif clamps:
        print(_one_line("sampling warning (/v1/models): " + "; ".join(clamps), None), file=sys.stderr)


def add_sampling_arguments(parser) -> None:
    """Add optional sampler overrides and preflight refusal to a chat CLI."""
    for field in _SAMPLING_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), type=int if field == "top_k" else float)
    parser.add_argument("--strict-sampling", action="store_true",
                        help="refuse before generation if a sent sampler value would clamp or its bounds are unknown")


def sampling_arguments(args) -> dict:
    """Return only the sampler settings supplied by the caller, not CLI defaults."""
    return {field: value for field in _SAMPLING_FIELDS if (value := getattr(args, field)) is not None}


def count_tokens(text: str):
    """The server's token count of a plain text (vLLM-style /tokenize), or None when it has no such route."""
    try:
        reply = post_json("/tokenize", {"prompt": text, "add_special_tokens": False}, 600)
    except ApiError:
        return None
    if isinstance(reply, dict) and type(reply.get("count")) is int and reply["count"] >= 0:
        return reply["count"]
    if isinstance(reply, dict) and isinstance(reply.get("tokens"), list):
        return len(reply["tokens"])
    return None


def window():
    """The server's context window when it says (/tokenize's max_model_len), else None."""
    try:
        reply = post_json("/tokenize", {"prompt": "a", "add_special_tokens": False}, 60)
    except ApiError:
        return None
    n = reply.get("max_model_len") if isinstance(reply, dict) else None
    return n if type(n) is int and n > 0 else None


def load_status(timeout: float = 30) -> dict:
    """The server's load ledger (GET /v1/load): the admitted lane count under 'lanes', and the request counts
    'running' and 'waiting' when the engine is resident. It answers the same with and without API keys, where
    /health names neither once keys are set. Raises ApiError when the ledger or its lane count cannot be read."""
    ledger = get_json("/v1/load", timeout)
    lanes = ledger.get("lanes") if isinstance(ledger, dict) else None
    if type(lanes) is not int or lanes <= 0:
        raise ApiError(f"/v1/load reports no positive lane count (lanes is {type(lanes).__name__}): "
                       "the server's stream count is unknown")
    return ledger


def load_counts(status) -> tuple[int, int]:
    """(running, waiting) of a load ledger. `running` is what holds a lane and `waiting` what is queued for one,
    so a queued request is never active. Raises ApiError when either count is missing or not a whole number: an
    engine that is parked leaves them out, and that is unknown, never idle."""
    try:
        running, waiting = status["running"], status["waiting"]
    except (KeyError, TypeError):
        raise ApiError("/v1/load reports no request counts: the engine may be parked or still loading") from None
    if any(type(n) is not int or n < 0 for n in (running, waiting)):
        raise ApiError("/v1/load reports request counts that are not non-negative whole numbers (running is "
                       f"{type(running).__name__}, waiting is {type(waiting).__name__})")
    return running, waiting


def settled_load() -> dict:
    """Allow the launcher's final readiness request to leave its lane. Never wait out queued clients."""
    load = load_status()
    until = time.monotonic() + 2
    running, waiting = load_counts(load)
    while running and not waiting and time.monotonic() < until:
        time.sleep(0.1)
        load = load_status(timeout=2)
        running, waiting = load_counts(load)
    return load


def server_version(timeout: float = 30) -> str:
    """The engine release the server was built from (GET /api/version), or ApiError when it does not say."""
    reply = get_json("/api/version", timeout)
    version = reply.get("version") if isinstance(reply, dict) else None
    if not isinstance(version, str) or not version.strip() or not version.isprintable():
        raise ApiError("/api/version names no usable engine version")
    return _one_line(version)  # A version label goes into both terminal output and benchmark receipts.


class Reply:
    """One chat completion, streamed or not, in one shape."""

    def __init__(self):
        self.content = ""
        self.reasoning = ""
        self.tool_calls = []          # [{"id", "name", "arguments" (the raw string)}]
        self.finish_reason = None
        self.usage = {}
        self.timings = {}             # llama.cpp-compatible timings, also emitted by Hyperflare
        self.tensorfold = {}          # the TensorFold server's runtime extras (prefill_seconds, token_sha, drafts, ...)
        self.speculative = {}
        self.seconds = 0.0            # wall time of the request
        self.first_token_s = None     # streamed: wall time to the first content/reasoning/tool delta
        # Streamed only, seconds from the request start; None when the stream never produced the event (never zero).
        self.first_chunk_s = None     # the first event that carries a choice, usually the text-free role header
        self.first_reasoning_s = None # the first reasoning delta
        self.first_visible_s = None   # the first content delta with non-whitespace text: the answer, not the thinking
        self.last_token_s = None      # the last content/reasoning/tool delta; `seconds` also spans the usage event
        self.attempts = []            # smart_client's escalation ledger: one summary per request behind this reply
        self.raw = None

    def _count(self, group, name):
        source = self.usage.get(group) if group else self.usage
        n = source.get(name) if isinstance(source, dict) else None
        return n if type(n) is int and n >= 0 else None

    @property
    def completion_tokens(self):
        """usage.completion_tokens: every generated token, controls such as the reasoning close included."""
        return self._count(None, "completion_tokens")

    @property
    def reasoning_tokens(self):
        """usage.completion_tokens_details.reasoning_tokens as the server reports it; None when it does not."""
        return self._count("completion_tokens_details", "reasoning_tokens")

    @property
    def non_reasoning_tokens(self):
        """completion_tokens minus reasoning_tokens, only when both are reported and consistent. It is not the count
        of visible answer text: the server counts control tokens (such as the end of turn) in the completion."""
        total, thought = self.completion_tokens, self.reasoning_tokens
        return total - thought if total is not None and thought is not None and thought <= total else None

    @property
    def prompt_tokens(self):
        n = self.usage.get("prompt_tokens")
        return n if type(n) is int else None

    @property
    def cached_tokens(self):
        """usage.prompt_tokens_details.cached_tokens, or a server's other spelling; None when it reports none."""
        details = self.usage.get("prompt_tokens_details")
        if isinstance(details, dict) and type(details.get("cached_tokens")) is int:
            return details["cached_tokens"]
        for k in ("cached_tokens", "prompt_cache_hit_tokens", "cache_read_input_tokens"):
            if type(self.usage.get(k)) is int:
                return self.usage[k]
        return None  # omitted, null, false or otherwise not a whole number: unknown, never zero

    @property
    def prefill_seconds(self):
        v = self.tensorfold.get("prefill_seconds")
        if v is None:
            v = self.tensorfold.get("prefill_s")
        if isinstance(v, (int, float)):
            return v
        ms = self.timings.get("prompt_ms")
        return ms / 1000 if type(ms) in (int, float) and 0 <= ms <= sys.float_info.max else None

    @property
    def token_sha(self):
        v = self.tensorfold.get("token_sha")
        return v if isinstance(v, str) and v.strip() else None


def chat_body(messages, max_tokens=256, thinking=False, temperature=0.0, stream=False, **extra) -> dict:
    """The request body. Helios uses `thinking_token_budget` for an optional positive reasoning cap."""
    if "thinking_budget" in extra:
        raise ApiError("Helios uses thinking_token_budget, not thinking_budget")
    cap = extra.get("thinking_token_budget")
    if cap is not None and (type(cap) is not int or not 1 <= cap <= MAX_WIRE_BUDGET):
        raise ApiError("thinking_token_budget must be a whole number from 1 to 4294967295")
    model = extra["model"] if "model" in extra else model_id()
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": bool(thinking)}}
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}
    body.update(extra)
    return body


def chat(messages, max_tokens=256, thinking=False, temperature=0.0, stream=False, timeout=3600, *,
         warn_sampling=False, strict_sampling=False, **extra) -> Reply:
    """POST /v1/chat/completions. Optional sampling preflight checks the final body, before timing the generation."""
    body = chat_body(messages, max_tokens, thinking, temperature, stream, **extra)
    if warn_sampling or strict_sampling:
        # Default-model discovery already supplied the card, even if it
        # contained no ranges. A named override may still need a lookup.
        lookup = strict_sampling or "model" in extra or bool(os.environ.get("MODEL"))
        metadata = None if lookup else model_sampling(body["model"])
        check_sampling(body, strict=strict_sampling, metadata=metadata)
    t0 = time.monotonic()
    if not stream:
        r = _parse_whole(post_json("/v1/chat/completions", body, timeout))
        if r.finish_reason is None:
            raise ApiError("the reply has no finish reason")
    else:
        r = _stream("/v1/chat/completions", body, timeout, t0)
    r.seconds = time.monotonic() - t0
    return r


def _envelope(chunk, where):
    if not isinstance(chunk, dict):
        raise ApiError(f"{where}: expected a JSON object")
    for key in ("usage", "tensorfold", "speculative"):
        if chunk.get(key) is not None and not isinstance(chunk[key], dict):
            raise ApiError(f"{where}: invalid {key} object")
    details = (chunk.get("usage") or {}).get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise ApiError(f"{where}: invalid prompt token details")
    return chunk.get("choices", [])


def _choice(chunk, where, *, streaming=False):
    """Single-reply consumers must never silently discard siblings."""
    choices = _envelope(chunk, where)
    if streaming and choices == []:  # stats, progress or trailing usage
        return None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ApiError(f"{where}: expected exactly one choice")
    choice = choices[0]
    index = choice.get("index", 0)
    if type(index) is not int or index != 0:
        raise ApiError(f"{where}: expected choice index 0")
    _validate_choice(choice, where, streaming)
    return choice


def _validate_choice(choice, where, streaming):
    reason = choice.get("finish_reason")
    if reason is not None and (not isinstance(reason, str) or not reason.strip()):
        raise ApiError(f"{where}: invalid finish reason")
    msg = choice.get("delta" if streaming else "message")
    if streaming and msg is None and reason is not None:
        msg = {}
    if not isinstance(msg, dict) or any(msg.get(k) is not None and not isinstance(msg[k], str)
                                       for k in ("content", "reasoning", "reasoning_content")):
        raise ApiError(f"{where}: invalid message or delta")
    calls = msg.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        raise ApiError(f"{where}: malformed tool calls")
    for call in calls or ():
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or (call.get("id") is not None and not isinstance(call["id"], str)):
            raise ApiError(f"{where}: malformed tool call")
        if any((not streaming or fn.get(k) is not None) and not isinstance(fn.get(k), str)
               for k in ("name", "arguments")):
            raise ApiError(f"{where}: invalid tool name or arguments")
        if streaming:
            slot = call.get("index", 0 if len(calls) == 1 else None)
            if type(slot) is not int or slot < 0:
                raise ApiError(f"{where}: invalid tool index")


def completion_choices(raw, count):
    """Validate all buffered chat choices before printing any. Usage belongs to the request."""
    choices = _envelope(raw, "the reply")
    if type(count) is not int or count < 1 or not isinstance(choices, list) or len(choices) != count:
        raise ApiError("the reply has the wrong number of choices")
    ordered = [None] * count
    for choice in choices:
        index = choice.get("index") if isinstance(choice, dict) else None
        if type(index) is not int or not 0 <= index < count or ordered[index] is not None:
            raise ApiError("completion choice indices are missing, duplicate, or out of range")
        _validate_choice(choice, "the reply", False)
        if choice["message"].get("role") != "assistant" or not choice.get("finish_reason"):
            raise ApiError("expected a finished assistant message for each choice")
        ordered[index] = choice
    return ordered


def _message_reply(choice):
    msg = choice["message"]
    r = Reply()
    r.content = msg.get("content") or ""
    r.reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    for c in msg.get("tool_calls") or ():
        fn = c["function"]
        r.tool_calls.append({"id": c.get("id"), "name": fn["name"], "arguments": fn["arguments"]})
    # Cache measurements record missing evidence as UNCHECKED. chat() requires a complete reply.
    r.finish_reason = choice.get("finish_reason")
    return r


def _parse_whole(raw) -> Reply:
    r = _message_reply(_choice(raw, "the reply"))
    r.raw = raw
    r.usage = raw.get("usage") or {}
    if isinstance(raw.get("timings"), dict):
        r.timings = raw["timings"]
    r.tensorfold = raw.get("tensorfold") or {}
    r.speculative = raw.get("speculative") or {}
    return r


def stream_events(path, lines):
    """Yield a single completion's SSE objects, including usage after the finish and before [DONE]. `lines` is the
    server's reply (read in bounded pieces under its deadline) or an iterable of raw lines."""
    if hasattr(lines, "read1"):
        lines = _lines(path, lines)
    data, size, finished = [], 0, False
    for raw in lines:
        size += len(raw) + 1
        if size > EVENT_LIMIT:
            raise ApiError(f"{path}: a stream event exceeded {EVENT_LIMIT} bytes")
        try:
            line = raw.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError:
            raise ApiError(f"{path}: invalid UTF-8 in stream event") from None
        if line:
            field, _, value = line.partition(":")
            if field == "data":
                data.append(value.removeprefix(" "))
            elif field == "event" and value.strip() == "error":
                raise ApiError(f"{path}: the stream reported an error")
            continue  # keepalives and other event metadata do not carry reply text
        size = 0
        if not data:
            continue
        payload = "\n".join(data)
        data.clear()
        if payload.strip() == "[DONE]":
            if not finished:
                raise ApiError(f"{path}: the stream ended without a finish reason")
            return
        try:
            chunk = json.loads(payload)
        except (ValueError, RecursionError):
            raise ApiError(f"{path}: a stream event is not JSON") from None
        if not isinstance(chunk, dict):
            raise ApiError(f"{path}: a stream event is not an object")
        if "error" in chunk or chunk.get("type") == "error":
            # Never echo a server's free-text event. Preserve the specific refusal used by context_boundary.
            err = chunk.get("error", chunk)
            context = isinstance(err, dict) and err.get("code") == "context_length_exceeded"
            raise ApiError(f"{path}: the stream reported an error" + (" (context_length_exceeded)" if context else ""))
        choice = _choice(chunk, path, streaming=True)
        if choice is not None:
            if finished:
                raise ApiError(f"{path}: output after the finish reason")
            finished = choice.get("finish_reason") is not None
        yield chunk
    raise ApiError(f"{path}: the stream ended before [DONE]")


def _stream(path, body, timeout, t0) -> Reply:
    r = Reply()
    calls = {}                            # tool call index -> {"id", "name", "arguments"}
    try:
        with _open(path, body, timeout) as resp:
            for chunk in stream_events(path, resp):
                at = time.monotonic() - t0
                for key, attr in (("usage", "usage"), ("tensorfold", "tensorfold"), ("speculative", "speculative")):
                    if chunk.get(key):
                        setattr(r, attr, chunk[key])
                if isinstance(chunk.get("timings"), dict):
                    r.timings = chunk["timings"]
                for choice in chunk.get("choices", ()):
                    delta, got = choice.get("delta") or {}, False
                    if r.first_chunk_s is None:
                        r.first_chunk_s = at
                    if delta.get("content"):
                        r.content += delta["content"]
                        got = True
                        if r.first_visible_s is None and delta["content"].strip():
                            r.first_visible_s = at
                    for k in ("reasoning_content", "reasoning"):
                        if delta.get(k):
                            r.reasoning += delta[k]
                            got = True
                            if r.first_reasoning_s is None:
                                r.first_reasoning_s = at
                    for c in delta.get("tool_calls") or []:
                        slot = calls.setdefault(c.get("index", 0), {"id": None, "name": None, "arguments": ""})
                        if c.get("id"):
                            slot["id"] = c["id"]
                        fn = c.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = (slot["name"] or "") + fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                        got = True
                    if got:
                        r.last_token_s = at
                        if r.first_token_s is None:
                            r.first_token_s = at
                    if choice.get("finish_reason"):
                        r.finish_reason = choice["finish_reason"]
        r.tool_calls = [calls[i] for i in sorted(calls)]
    except (OSError, http.client.HTTPException) as exc:
        raise ApiError(f"{path}: the stream broke ({type(exc).__name__})") from None
    return r


# ---- deterministic filler text (generated; no outside text) ----

_NOUNS = ("river mountain lantern harbor meadow orchard village bridge window garden engine letter signal market "
          "teacher farmer sailor painter traveler merchant scholar shepherd weaver miller baker child neighbor "
          "forest valley island road kitchen library tower field winter summer morning evening storm cloud "
          "candle basket wagon ladder kettle quilt fence stream pebble feather shadow chapel tavern mill").split()
_ADJS = ("quiet old narrow bright gray patient distant gentle crooked steady golden cold warm early late "
         "small wide heavy simple careful humble faded green silver hollow").split()
_VERBS = ("watched carried followed remembered crossed repaired described opened gathered visited painted "
          "mended counted studied lifted wrapped measured noticed planted guarded").split()
_ENDS = ("before the rain came", "after the long harvest", "while the bells rang", "at the edge of the town",
         "under a pale sky", "beside the slow water", "as the lamps were lit", "for the rest of the season",
         "without a single word", "near the end of the road", "when the frost had gone", "in the usual way")


def sentence(rng: random.Random) -> str:
    """One sentence of plain generated prose: words only, no digits (so a needle's code never occurs by chance)."""
    a, b = rng.choice(_NOUNS), rng.choice(_NOUNS)
    pick = rng.random()
    if pick < 0.4:
        s = f"the {rng.choice(_ADJS)} {a} {rng.choice(_VERBS)} the {b} {rng.choice(_ENDS)}"
    elif pick < 0.7:
        s = f"a {a} and a {rng.choice(_ADJS)} {b} were {rng.choice(_ADJS)} {rng.choice(_ENDS)}"
    else:
        s = (f"in the {rng.choice(_ADJS)} {a} someone {rng.choice(_VERBS)} every {b}, "
             f"and the {rng.choice(_NOUNS)} {rng.choice(_VERBS)} it {rng.choice(_ENDS)}")
    return s[0].upper() + s[1:] + "."


def calibrate(make_unit, seed: int, sample_units: int = 3000, fallback: float = 4.0):
    """Characters per token of a unit generator, measured with the server's /tokenize on a seeded sample.
    Returns (chars_per_token, measured: bool). CHARS_PER_TOKEN pins it (for A/B runs against servers without
    /tokenize)."""
    pinned = os.environ.get("CHARS_PER_TOKEN")
    if pinned:
        return float(pinned), False
    rng = random.Random(seed)
    sample = " ".join(make_unit(rng) for _ in range(sample_units))
    n = count_tokens(sample)
    if not n:
        return fallback, False
    return round(len(sample) / n, 3), True


def filler_units(make_unit, tokens: int, seed: int, chars_per_token: float, joiner: str = " ") -> list:
    """Seeded units (sentences or lines) until they hold ~tokens tokens at chars_per_token."""
    rng = random.Random(seed)
    want = int(tokens * chars_per_token)
    out, have = [], 0
    while have < want:
        u = make_unit(rng)
        out.append(u)
        have += len(u) + len(joiner)
    return out


def parse_size(text: str) -> int:
    """'200000', '128k' (128,000) or '1M' (1,000,000)."""
    t = text.strip().lower().replace("_", "").replace(",", "")
    mult = 1
    if t.endswith("k"):
        mult, t = 1000, t[:-1]
    elif t.endswith("m"):
        mult, t = 1_000_000, t[:-1]
    try:
        n = int(float(t) * mult)
    except ValueError:
        raise ApiError(f"not a size: {text!r} (use e.g. 200000, 128k or 1M)") from None
    if n <= 0:
        raise ApiError(f"not a size: {text!r}")
    return n


def run(main) -> None:
    """Run a tool's main with one-line errors: ApiError exits 2, Ctrl-C exits 130; main's return is the exit code."""
    try:
        code = main()
    except ApiError as exc:
        print(f"{_one_line(os.path.basename(sys.argv[0]), None)}: {exc}", file=sys.stderr, flush=True)
        sys.exit(CANNOT_RUN)
    except KeyboardInterrupt:
        print(f"{os.path.basename(sys.argv[0])}: interrupted", file=sys.stderr, flush=True)
        sys.exit(130)
    sys.exit(code or 0)


def _print_message(r):
    if r.reasoning:
        print("[reasoning] " + model_output(r.reasoning).strip())
    print(model_output(r.content))
    for c in r.tool_calls:
        print(model_output(f"[tool call] {c['name']}({c['arguments']})"))


def _usage_split(reply):
    reasoning, other = reply.reasoning_tokens, reply.non_reasoning_tokens
    return ((f", reasoning {reasoning} tok" if reasoning is not None else "")
            + (f", non-reasoning {other} tok" if other is not None else ""))


def _cli() -> int:
    import media_input

    p = ArgumentParser(description="One chat request to the served model (thinking off by default).")
    p.add_argument("message")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--stream", action="store_true", help="measure streamed events; print the buffered reply")
    output.add_argument("--choices", type=int, choices=range(1, 9), default=1,
                        help="request multiple buffered answers sharing one prompt")
    p.add_argument("--think", action="store_true", help="enable thinking (the template's default effort)")
    p.add_argument("--effort", choices=EFFORTS, help="reasoning effort; off disables thinking, others enable it")
    p.add_argument("--thinking-budget", type=int, metavar="TOKENS",
                   help="cap reasoning; leave at least two slots in --max-tokens for the close and answer")
    p.add_argument("--max-tokens", type=int, default=512, help="total generation limit, including all reasoning and controls")
    add_sampling_arguments(p)
    p.add_argument("--cache-session", metavar="FILE", help="reuse a private prefix namespace, not a transcript")
    media_input.add_arguments(p)
    a = p.parse_args()
    media_input.validate_arguments(p, a)
    if not 1 <= a.max_tokens <= MAX_OUTPUT_TOKENS:
        p.error("--max-tokens must be between 1 and 2147483647")
    if a.think and a.effort == "off":
        p.error("--think conflicts with --effort off")
    thinking = a.think or a.effort not in (None, "off")
    if a.thinking_budget is not None and not thinking:
        p.error("--thinking-budget needs --think or --effort low, high or xhigh")
    try:
        reasoning = wire_reasoning(a.effort or ("high" if thinking else "off"), a.thinking_budget)
    except ValueError as exc:
        p.error(str(exc))
    if not a.effort:
        reasoning.pop("reasoning_effort", None)   # --think alone leaves the effort to the template
    if a.thinking_budget is not None and a.thinking_budget + 1 >= a.max_tokens:
        p.error("--max-tokens must leave room after --thinking-budget for both the reasoning close and an answer")
    reasoning.pop("thinking")
    content = media_input.local_content(a, a.message)
    messages = [{"role": "user", "content": content}]
    sampling = sampling_arguments(a)
    warn = bool(sampling) or not os.environ.get("MODEL")
    if a.cache_session is not None:
        from cache_scope import namespace
        reasoning["cache_salt"] = namespace(a.cache_session)
    if a.choices > 1:
        body = chat_body(messages, a.max_tokens, thinking, n=a.choices, **sampling, **reasoning)
        if warn or a.strict_sampling:
            check_sampling(body, strict=a.strict_sampling)
        start = time.monotonic()
        raw = post_json("/v1/chat/completions", body)
        elapsed = time.monotonic() - start
        for i, choice in enumerate(completion_choices(raw, a.choices), 1):
            print(f"[choice {i}]")
            _print_message(_message_reply(choice))
        aggregate = Reply()
        aggregate.usage = raw.get("usage") or {}
        print(_one_line(f"[{body['model']}] prompt {aggregate.prompt_tokens} tok, "
                        f"{aggregate.completion_tokens} total reply tokens, {elapsed:.2f} s"
                        + _usage_split(aggregate)), file=sys.stderr)
        return PASS
    r = chat(messages, a.max_tokens, thinking, stream=a.stream, warn_sampling=warn,
             strict_sampling=a.strict_sampling, **sampling, **reasoning)
    _print_message(r)
    rate = r.timings.get('predicted_per_second', r.tensorfold.get('tokens_per_second'))
    stats = (f"[{model_id()}] prompt {r.prompt_tokens} tok, cached {r.cached_tokens}, reply "
             f"{r.completion_tokens} tok, finish {r.finish_reason}, {r.seconds:.2f} s"
             + _usage_split(r)
             + (f", prefill {r.prefill_seconds:.3f} s" if r.prefill_seconds is not None else "")
             + (f", {rate:.1f} tok/s" if type(rate) in (int, float) else "")
             + (f", first token {r.first_token_s:.2f} s" if r.first_token_s is not None else "")
             + (f", first reasoning {r.first_reasoning_s:.2f} s" if r.first_reasoning_s is not None else "")
             + (f", first answer {r.first_visible_s:.2f} s" if r.first_visible_s is not None else "")
             + (f", last token {r.last_token_s:.2f} s" if r.last_token_s is not None else ""))
    print(_escape_controls(_redact(stats), multiline=False), file=sys.stderr)
    return PASS


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    # Media helpers import client; share this process's endpoint, credentials and ApiError.
    sys.modules['client'] = sys.modules[__name__]
    run(_cli)
