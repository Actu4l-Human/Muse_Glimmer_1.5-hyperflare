"""In-flight prefix gates; no completed-request cache or shared responses."""
from decimal import Decimal
import hashlib
import re
import secrets
import threading
import time


_FIELDS = {'model', 'messages', 'stream', 'n', 'cache_salt', 'chat_template_kwargs', 'stream_options',
           'max_tokens', 'max_completion_tokens', 'temperature', 'top_p', 'top_k', 'min_p', 'seed'}
_NEWLINE = re.compile(rb'\r\n?|\n')
_HASH_CHARS = 64 << 10
_EVENT_LIMIT = 1 << 20
_COUNT_LIMIT = (1 << 63) - 1


def _flag_option(body, key, flag):
    return key not in body or (isinstance(options := body[key], dict)
                               and options.keys() <= {flag}
                               and (flag not in options or type(options[flag]) is bool))


class _Wave:
    def __init__(self, owner, key):
        self.owner = owner
        self.key = key
        self.deadline = time.monotonic() + owner.wait_s
        self.ready = threading.Event()
        self.timed_out = False

    def release(self):
        self.owner.release(self)


class PrefixStages:
    def __init__(self, min_chars, wait_s):
        self.min_chars = min_chars
        self.wait_s = wait_s
        self._secret = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._active = {}
        self._counts = dict(leaders=0, followers=0, wait_timeouts=0)

    def key(self, body, auth, upstream):
        if (body.keys() - _FIELDS or body.get('stream') is not True or type(body.get('n', 1)) is not int
                or body.get('n', 1) != 1):
            return None
        model, salt, messages = (body.get(key) for key in ('model', 'cache_salt', 'messages'))
        if not (isinstance(model, str) and model and not model.isspace()
                and isinstance(salt, str) and salt and not salt.isspace()
                and isinstance(messages, list) and len(messages) >= 2 and len(messages) % 2 == 0):
            return None
        # Thinking can consume the entire wait budget without any visible content.
        # Do not guess the server's default when the template flag is absent.
        template = body.get('chat_template_kwargs')
        if (not isinstance(template, dict) or template.keys() != {'enable_thinking'}
                or template['enable_thinking'] is not False
                or not _flag_option(body, 'stream_options', 'include_usage')):
            return None
        if (any(type(body[key]) is not int or body[key] < 1 for key in ('max_tokens', 'max_completion_tokens')
                if key in body) or {'max_tokens', 'max_completion_tokens'} <= body.keys()
                or any(type(body[k]) is not int for k in ('seed', 'top_k') if k in body)
                or any(type(body[k]) not in (int, Decimal) for k in ('temperature', 'top_p', 'min_p') if k in body)):
            return None
        # Only literal text in an unambiguous chat layout. The suffix is not part of the prefix key.
        for index, message in enumerate(messages):
            expected = 'system' if index == 0 else ('assistant' if index % 2 == 0 else 'user')
            if (not isinstance(message, dict) or message.keys() != {'role', 'content'}
                    or message['role'] != expected or not isinstance(message['content'], str)):
                return None
        prefix = messages[0]['content']
        if len(prefix) < self.min_chars or prefix.isspace():
            return None
        # Use a per-server keyed, unambiguous fingerprint so the live wave map holds no request data.
        # Compare the exact forwarded Authorization value; anonymous requests still require an explicit salt.
        digest = hashlib.blake2b(key=self._secret, digest_size=32)
        try:
            for field in (str(upstream), auth or '', model, salt, prefix):
                # UTF-8 is self-delimiting; framing by code point count avoids encoding the entire
                # prefix up front solely to determine byte length.
                digest.update(len(field).to_bytes(8, 'big'))
                for start in range(0, len(field), _HASH_CHARS):
                    digest.update(field[start:start + _HASH_CHARS].encode('utf-8'))
        except UnicodeError:  # An escaped, unpaired surrogate must not change the relay path.
            return None
        return digest.digest()

    def _increment(self, key):
        self._counts[key] = min(self._counts[key] + 1, _COUNT_LIMIT)

    def counts(self):
        with self._lock:
            return self._counts.copy()

    def arrive(self, key):
        with self._lock:
            old = self._active.get(key)
            if old is not None:
                if time.monotonic() < old.deadline:
                    self._increment('followers')
                    return old, False
                self._release_locked(old)
            wave = self._active[key] = _Wave(self, key)
            self._increment('leaders')
            return wave, True

    def _release_locked(self, wave):
        del self._active[wave.key]
        wave.timed_out = time.monotonic() >= wave.deadline
        wave.ready.set()

    def release(self, wave):
        with self._lock:
            if self._active.get(wave.key) is wave:
                self._release_locked(wave)

    def wait(self, wave):
        if not wave.ready.wait(max(0, wave.deadline - time.monotonic())):
            wave.release()
        if wave.timed_out:
            with self._lock:
                self._increment('wait_timeouts')


class PrefixEvents:
    """Observe one bounded SSE record at a time without delaying or altering the relayed bytes."""

    def __init__(self, decode):
        self._decode = decode
        self._line = bytearray()
        self._data = bytearray()
        self._has_data = False
        self._size = 0
        self._skip_lf = False
        self._first_line = True

    def feed(self, part):
        """Return true for visible content or an end/error that makes staging pointless."""
        start = int(self._skip_lf and part.startswith(b'\n'))
        self._skip_lf = part.endswith(b'\r')
        for newline in _NEWLINE.finditer(part, start):
            end = newline.start()
            self._size += newline.end() - start
            if self._size > _EVENT_LIMIT:
                return True
            self._line.extend(part[start:end])
            start = newline.end()
            if self._first_line:
                self._first_line = False
                if self._line.startswith(b'\xef\xbb\xbf'):
                    del self._line[:3]
            if self._line:
                field, _, value = self._line.partition(b':')
                if field == b'data':
                    if self._has_data:
                        self._data.append(10)
                    self._data.extend(value.removeprefix(b' '))
                    self._has_data = True
                elif field == b'event' and value.strip() == b'error':
                    return True
                self._line.clear()
            else:
                if self._has_data and self._complete():
                    return True
                self._data.clear()
                self._has_data = False
                self._size = 0
        self._size += len(part) - start
        if self._size > _EVENT_LIMIT:
            return True
        self._line.extend(part[start:])
        return False

    def _complete(self):
        if self._data.strip() == b'[DONE]':
            return True
        try:
            obj = self._decode(self._data)
        except (ValueError, ArithmeticError, RecursionError):
            return True
        if not isinstance(obj, dict) or 'error' in obj or obj.get('type') == 'error':
            return True
        choices = obj.get('choices', [])
        if not isinstance(choices, list) or len(choices) > 1:
            return True
        if not choices:
            return False
        choice = choices[0]
        if not isinstance(choice, dict) or choice.get('finish_reason') is not None:
            return True
        index = choice.get('index', 0)
        delta = choice.get('delta')
        if type(index) is not int or index != 0 or not isinstance(delta, dict):
            return True
        content = delta.get('content')
        return content is not None and (not isinstance(content, str) or bool(content.strip()))
