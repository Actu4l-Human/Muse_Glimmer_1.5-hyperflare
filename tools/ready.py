"""Readiness checks for Hyperflare's local Muse Glimmer chat endpoint."""
import http.client
import json
import time


class ApiError(Exception):
    pass


def probe(port, model, key, timeout):
    """Only contact our IPv4 loopback listener, without proxies or redirects."""
    deadline = time.monotonic() + timeout

    def request(path, body=None, *, anonymous=False):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ApiError('readiness deadline expired')
        headers = {'Content-Type': 'application/json'}
        if key and not anonymous:
            headers['Authorization'] = f'Bearer {key}'
        connection = http.client.HTTPConnection('127.0.0.1', port, timeout=remaining)
        try:
            payload = json.dumps(body) if body else None
            connection.request('POST' if body else 'GET', path, payload, headers)
            with connection.getresponse() as response:
                if anonymous and path != '/health':
                    if response.status != 401:
                        raise ApiError(f'{path} did not require authentication')
                    return
                if response.status != 200:
                    raise ApiError(f'{path}: HTTP {response.status}')
                data = json.loads(response.read(1 << 20))
                if not isinstance(data, dict):
                    raise ApiError(f'{path}: expected a JSON object')
                return data
        except (OSError, http.client.HTTPException, ValueError) as exc:
            raise ApiError(f'{path}: {type(exc).__name__}') from None
        finally:
            connection.close()

    if request('/health', anonymous=True).get('status') != 'ok':
        raise ApiError('/health did not report an awake, healthy runtime')
    if key:
        request('/v1/models', anonymous=True)
    cards = request('/v1/models').get('data')
    if (not isinstance(cards, list) or len(cards) != 1 or not isinstance(cards[0], dict)
            or cards[0].get('id') != model):
        raise ApiError('/v1/models did not advertise exactly the expected model')
    chat = '/v1/chat/completions'
    body = {'model': model, 'messages': [{'role': 'user', 'content': 'Reply with exactly OK.'}],
            'temperature': 0, 'reasoning_effort': 'low', 'max_tokens': 512}
    if key:
        request(chat, body | {'max_tokens': 1}, anonymous=True)
    choices = request(chat, body).get('choices')
    try:
        choice = choices[0]
        answer = choice['message']['content']
        if choice['finish_reason'] == 'stop' and isinstance(answer, str) and answer.strip():
            return
    except (IndexError, KeyError, TypeError):
        pass
    raise ApiError(f'{chat} did not return a completed, nonempty final answer')
