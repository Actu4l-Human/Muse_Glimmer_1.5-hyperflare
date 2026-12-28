"""Loopback-only streaming client for the local benchmark and qualification tools."""
from contextlib import contextmanager
import http.client
import json
import math
import os
import struct
from threading import Lock
import time

from glimmer_checkpoint import TARGET
from study_service import service


class ClientError(RuntimeError):
    """A sanitized transport, protocol, or advertised policy failure."""


CHAT = '/v1/chat/completions'
SAMPLING = ('temperature', 'top_p', 'top_k', 'min_p', 'repetition_penalty',
            'presence_penalty', 'frequency_penalty')
FINISH = {'stop', 'length', 'tool_calls', 'function_call', 'content_filter', 'abort'}
EFFORTS = ('low', 'medium', 'high', 'xhigh')
SAFE_NUMBERS = ('n', 'reasoning', 'prompt', 'cached', 'first_s', 'visible_s', 'wall_s',
                'reasoning_s', 'tool_s', 'last_s', 'token_first_s', 'token_last_s', 'draft', 'accepted', 'verify_rounds',
                'server_prefill_s', 'server_decode_s')


def number(value):
    return type(value) is int or type(value) is float and math.isfinite(value)


def count_value(value):
    return value if type(value) is int and value >= 0 else None


def as_object(value):
    return value if isinstance(value, dict) else {}


def f32(value):
    try:
        return struct.unpack('f', struct.pack('f', value))[0]
    except (OverflowError, struct.error):
        raise ClientError('sampling value is outside the native numeric range') from None


def safe_row(reply):
    """Copy explicitly approved telemetry only; never copy text or arbitrary keys."""
    row = {key: reply[key] for key in SAFE_NUMBERS if key in reply
           and (reply[key] is None or number(reply[key]))}
    finish = reply.get('finish')
    row['finish'] = finish if isinstance(finish, str) and finish in FINISH else 'other'
    return row


def events(response):
    """Yield the data of each complete SSE event (comments/metadata are not tokens)."""
    lines = []
    for raw in response:
        line = raw.rstrip(b'\r\n')
        if not line:
            if lines:
                yield b'\n'.join(lines)
                lines.clear()
        elif line == b'data' or line.startswith(b'data:'):
            data = line[5:]
            lines.append(data.removeprefix(b' '))
    if lines:
        raise ClientError('chat stream ended inside an SSE event')


class ChatStream:
    def __init__(self):
        self.content = []
        self.tools = {}
        self.usage = {}
        self.timings = {}
        self.spec = {}
        self.finish = None
        self.first = self.visible = self.reasoning = self.tool = self.last = None
        self.token_first = self.token_last = None

    def on_tool(self, item):
        index = count_value(item.get('index'))
        if index is None:
            raise ClientError('chat stream sent a tool call without a valid index')
        call = self.tools.setdefault(index, {'id': '', 'type': 'function',
                                             'function': {'name': '', 'arguments': ''}})
        if item.get('type') not in (None, 'function'):
            raise ClientError('chat stream sent an unsupported tool call type')
        if isinstance(item.get('id'), str):
            call['id'] += item['id']
        for name, value in as_object(item.get('function')).items():
            if name in ('name', 'arguments') and isinstance(value, str):
                call['function'][name] += value

    def update(self, event, elapsed):
        if not isinstance(event, dict) or 'error' in event and event['error'] is not None:
            raise ClientError('chat stream reported an error')
        self.usage.update(as_object(event.get('usage')))
        self.timings.update(as_object(event.get('timings')))
        self.spec.update(as_object(as_object(event.get('sglext')).get('spec_tokens_details')))
        for choice in event.get('choices') or ():
            if not isinstance(choice, dict) or choice.get('index', 0) != 0:
                raise ClientError('chat stream did not contain a single choice')
            finish = choice.get('finish_reason')
            if isinstance(finish, str):
                self.finish = finish
            delta = as_object(choice.get('delta'))
            text = delta.get('content')
            visible = isinstance(text, str) and bool(text)
            reasoning = any(isinstance(delta.get(key), str) and delta[key]
                            for key in ('reasoning_content', 'reasoning', 'thinking'))
            calls = delta.get('tool_calls') or []
            for call in calls:
                if not isinstance(call, dict):
                    raise ClientError('chat stream sent an invalid tool call')
                self.on_tool(call)
            if visible:
                self.content.append(text)
                if self.visible is None and text.strip():
                    self.visible = elapsed
            if reasoning and self.reasoning is None:
                self.reasoning = elapsed
            if calls and self.tool is None:
                self.tool = elapsed
            if choice.get('token_ids'):
                if self.token_first is None:
                    self.token_first = elapsed
                self.token_last = elapsed
            if visible or reasoning or calls:
                if self.first is None:
                    self.first = elapsed
                self.last = elapsed

    def result(self, wall):
        prompt = count_value(self.usage.get('prompt_tokens'))
        n = count_value(self.usage.get('completion_tokens'))
        if prompt is None or n is None or self.finish is None:
            raise ClientError('chat stream omitted finish or final token usage')
        if self.finish == 'abort':
            raise ClientError('chat stream aborted generation')
        completion = as_object(self.usage.get('completion_tokens_details'))
        prompt_details = as_object(self.usage.get('prompt_tokens_details'))
        reasoning = count_value(completion.get('reasoning_tokens', self.usage.get('reasoning_tokens')))
        cached = count_value(prompt_details.get('cached_tokens', self.timings.get('cache_n')))
        # Hyperflare omits both draft keys precisely when its observed timing
        # record includes no offered drafts. Missing SGLang telemetry is unknown.
        no_native_drafts = 'predicted_n' in self.timings and 'draft_n' not in self.timings
        draft = count_value(self.timings.get('draft_n', self.spec.get('spec_num_proposed_drafts',
                                                                     0 if no_native_drafts else None)))
        accepted = count_value(self.timings.get('draft_n_accepted', self.spec.get('spec_num_correct_drafts',
                                                                               0 if no_native_drafts else None)))
        if (cached is not None and cached > prompt or reasoning is not None and reasoning > n
                or accepted is not None and draft is not None and accepted > draft):
            raise ClientError('chat stream reported inconsistent token counts')

        def seconds(field):
            value = self.timings.get(field)
            return value / 1000 if number(value) and value >= 0 else None

        return {'content': ''.join(self.content), 'tool_calls': [self.tools[i] for i in sorted(self.tools)],
                'finish': self.finish, 'n': n, 'reasoning': reasoning, 'prompt': prompt, 'cached': cached,
                'first_s': self.first, 'visible_s': self.visible, 'wall_s': wall, 'last_s': self.last,
                'token_first_s': self.token_first, 'token_last_s': self.token_last,
                'reasoning_s': self.reasoning, 'tool_s': self.tool, 'draft': draft, 'accepted': accepted,
                'verify_rounds': count_value(self.spec.get('spec_verify_ct')),
                'server_prefill_s': seconds('prompt_ms'), 'server_decode_s': seconds('predicted_ms')}


class Client:
    def __init__(self, port=None, backend='hyperflare'):
        if backend not in ('hyperflare', 'sglang'):
            raise ValueError('backend must be hyperflare or sglang')
        self.backend = backend
        self.port = int(os.environ.get('PORT', '8888') if port is None else port)
        if not 1 <= self.port <= 65535:
            raise ValueError('port must be between 1 and 65535')
        self.model = os.environ.get('SERVED_NAME') or TARGET.repo.rsplit('/', 1)[-1]
        try:
            self._key = service.read_key(os.getenv('FLARE_API_KEY_FILE')) if backend == 'hyperflare' else ''
        except service.LaunchError as exc:
            raise ClientError(str(exc)) from None
        except OSError:
            raise ClientError('could not read FLARE_API_KEY_FILE') from None
        self._lock = Lock()
        self._policy = None

    @contextmanager
    def _request(self, path, body=None, *, stream=False):
        headers = {}
        if self._key:
            headers['Authorization'] = f'Bearer {self._key}'
        if stream:
            headers['Accept'] = 'text/event-stream'
        payload = None
        if body is not None:
            headers['Content-Type'] = 'application/json'
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode('utf-8')
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=900 if stream else 30)
        try:
            connection.request('POST' if body is not None else 'GET', path, payload, headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ClientError(f'{path}: HTTP {response.status}')
                yield response
        except (OSError, http.client.HTTPException) as exc:
            raise ClientError(f'{path}: {type(exc).__name__}') from None
        finally:
            connection.close()

    def _read(self, path, body=None, *, limit=8 << 20):
        with self._request(path, body) as response:
            data = response.read(limit + 1)
        if len(data) > limit:
            raise ClientError(f'{path}: response exceeded size limit')
        return data

    def _json(self, path, body=None):
        try:
            data = json.loads(self._read(path, body))
        except (ValueError, UnicodeError):
            raise ClientError(f'{path}: invalid JSON') from None
        if not isinstance(data, dict):
            raise ClientError(f'{path}: expected a JSON object')
        return data

    def metrics(self):
        """Return raw Prometheus input to the benchmark parser, not to receipts."""
        try:
            return self._read('/metrics').decode('utf-8')
        except UnicodeError:
            raise ClientError('/metrics: invalid UTF-8') from None

    def _sampling_policy(self):
        cards = self._json('/v1/models').get('data')
        card = next((item for item in cards if as_object(item).get('id') == self.model), None) \
            if isinstance(cards, list) else None
        if card is None:
            raise ClientError('/v1/models did not advertise the requested model')
        flare = as_object(card.get('flare'))
        ranges = flare.get('sampling_ranges')
        if not isinstance(ranges, dict):
            raise ClientError('/v1/models did not advertise Hyperflare sampling_ranges')
        defaults = as_object(flare.get('sampling_defaults'))
        return {key: (defaults.get(key),) * 2 if ranges.get(key) is None else
                (as_object(ranges[key]).get('min'), as_object(ranges[key]).get('max'))
                for key in SAMPLING}

    def check_sampling(self, parameters):
        """Fail before generation if native Hyperflare would clamp explicit sampling."""
        if self.backend != 'hyperflare':
            return
        if self._policy is None:
            with self._lock:
                if self._policy is None:
                    self._policy = self._sampling_policy()
        for key in SAMPLING:
            value = parameters.get(key)
            if value is None:
                continue
            lower, upper = self._policy[key]
            valid = (lambda x: type(x) is int) if key == 'top_k' else number
            if not valid(lower) or not valid(upper) or lower > upper:
                raise ClientError(f'/v1/models did not advertise a valid {key} policy')
            if not valid(value):
                raise ValueError(f'{key} must be a finite number of the required type')
            checked = (lower, value, upper) if key == 'top_k' else tuple(map(f32, (lower, value, upper)))
            if not checked[0] <= checked[1] <= checked[2]:
                raise ClientError(f'Hyperflare would clamp {key}: requested {value}, allowed [{lower}, {upper}]')

    def _effort(self, effort, extra=None):
        if effort not in EFFORTS:
            raise ValueError('invalid reasoning effort')
        if self.backend == 'sglang':
            return {'chat_template_kwargs': as_object(extra) | {'reasoning_effort': effort}}
        return {'reasoning_effort': effort}

    def count(self, messages, *, effort='low'):
        """Count actual template-prepared chat tokens, including the generation prompt."""
        path = '/tokenize' if self.backend == 'hyperflare' else '/v1/tokenize'
        value = count_value(self._json(path, {'model': self.model, 'messages': messages}
                                       | self._effort(effort)).get('count'))
        if value is None:
            raise ClientError(f'{path}: missing token count')
        return value

    def visible_tokens(self, content):
        """Retokenize visible text alone, without template, reasoning or control tokens."""
        if not content:
            return 0
        if self.backend != 'hyperflare':
            return None
        value = count_value(self._json('/tokenize', {'model': self.model, 'prompt': content,
                                                     'add_special_tokens': False}).get('count'))
        if value is None:
            raise ClientError('/tokenize: missing visible text token count')
        return value

    def chat(self, messages, *, effort='low', max_tokens=512, seed=42, cache_salt=None,
             temperature=1.0, top_p=0.95, top_k=64, **extra):
        overrides = {'model', 'stream', 'stream_options', 'max_completion_tokens', 'reasoning_effort'}
        if overrides.intersection(extra) or type(extra.get('n', 1)) is not int or extra.get('n', 1) != 1:
            raise ValueError('chat requires one streamed choice and explicit client parameters')
        sampling = {'temperature': temperature, 'top_p': top_p, 'top_k': top_k}
        self.check_sampling(sampling | extra)
        effort_options = self._effort(effort, extra.get('chat_template_kwargs'))
        body = extra | sampling | effort_options | {
            'model': self.model, 'messages': messages, 'max_tokens': max_tokens, 'seed': seed,
            'stream': True, 'stream_options': {'include_usage': True},
        }
        if cache_salt is not None:
            body['cache_salt'] = cache_salt
        if self.backend == 'sglang':
            unsupported = {'core_parameters', 'return_token_ids', 'return_token_timestamps', 'thinking_token_budget'}
            if unsupported.intersection(extra):
                raise ValueError('request specified Hyperflare-only options for SGLang')
            body.setdefault('return_spec_tokens_details', True)
        stream = ChatStream()
        start = time.perf_counter()
        with self._request(CHAT, body, stream=True) as response:
            for data in events(response):
                elapsed = time.perf_counter() - start
                if data == b'[DONE]':
                    return stream.result(elapsed)
                try:
                    stream.update(json.loads(data), elapsed)
                except (ValueError, TypeError, UnicodeError):
                    raise ClientError('chat stream contained malformed JSON or event fields') from None
        raise ClientError('chat stream ended without [DONE]')
