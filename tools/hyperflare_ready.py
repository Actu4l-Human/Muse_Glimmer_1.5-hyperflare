"""Readiness checks for Hyperflare's native Helios server."""
import math

if __package__:
    from . import client
else:
    import client


_MODELS = '/v1/models'
_CHAT = '/v1/chat/completions'


def probe(url: str, model: str, key: str, timeout: float, chat: dict | None = None) -> None:
    """Verify an awake server, the advertised model, and a real chat under one time budget.

    An empty key means no authentication; otherwise require an anonymous 401 from each
    protected route before checking it with the supplied key. chat adds or replaces request
    fields of the final chat, for example a reasoning model's effort and token budget.
    Raise client.ApiError if not ready.
    """
    with client.using_key(key):
        if not math.isfinite(timeout) or timeout <= 0:
            raise client.ApiError('readiness timeout must be positive and finite')
        deadline = client._Deadline(timeout)

        def request(path, body=None, *, anonymous=False):
            return client._open(path, body, deadline, url=url, anonymous=anonymous, status_only=True)

        def request_json(path, body=None, *, anonymous=False):
            with request(path, body, anonymous=anonymous) as response:
                raw = b''.join(client._chunks(path, response, client.JSON_LIMIT, deadline))
            return client._decode_json(path, raw)

        def require_auth(path, body=None):
            try:
                with request(path, body, anonymous=True):
                    raise client.ApiError(f'{path} allowed anonymous access with a configured key')
            except client._HttpError as exc:
                if exc.status != 401:
                    raise

        # Helios answers 200 while asleep too. Health is always public; don't send a key.
        health = request_json('/health', anonymous=True)
        if not isinstance(health, dict) or health.get('status') != 'ok':
            raise client.ApiError('/health did not report an awake, healthy runtime')

        if key:
            require_auth(_MODELS)

        listing = request_json(_MODELS)
        cards = listing.get('data') if isinstance(listing, dict) else None
        if (not isinstance(cards, list) or len(cards) != 1 or not isinstance(cards[0], dict)
                or cards[0].get('id') != model or not model.strip()):
            raise client.ApiError('/v1/models did not advertise exactly the expected model')

        if key:
            # Check authentication with a well-formed request, but cap accidental
            # generation at one token and never read the anonymous response body.
            require_auth(_CHAT, {
                'model': model, 'messages': [{'role': 'user', 'content': 'Hi'}], 'max_tokens': 1,
                'chat_template_kwargs': {'enable_thinking': False},
            })

        reply = client._parse_whole(request_json(_CHAT, {
            'model': model, 'messages': [{'role': 'user', 'content': 'Reply with exactly OK.'}],
            'max_tokens': 16, 'temperature': 0, 'chat_template_kwargs': {'enable_thinking': False},
        } | (chat or {})))
        if reply.finish_reason not in ('stop', 'length') or not reply.content.strip() or client.degenerate(reply.content):
            raise client.ApiError(f'{_CHAT} did not return a completed, nonempty answer')
        deadline.remaining()
