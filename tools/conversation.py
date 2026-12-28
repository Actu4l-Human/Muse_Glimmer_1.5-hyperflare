"""An opt-in, single-caller chat history. Neither tools nor conversation storage are delegated to the server."""
from copy import deepcopy
import hashlib
import secrets
import threading

import client


class Conversation:
    """One in-memory conversation owned by a smart_client.Session caller.

    Each turn uses one cache namespace. Only the final, complete answer or
    tool proposal enters history, never hidden reasoning or a failed attempt.
    Start a new conversation to change model, user, system prompt or tools.
    """

    def __init__(self, session, *, system=None, tools=None, cache_session=None):
        if system is not None and (not isinstance(system, str) or not system.strip()):
            raise client.ApiError('system must be nonempty text')
        if tools is not None and (not isinstance(tools, list) or not tools):
            raise client.ApiError('supply a nonempty list of function tools')
        self._names = set()
        for tool in tools or ():
            fn = tool.get('function') if isinstance(tool, dict) and tool.get('type') == 'function' else None
            name = fn.get('name') if isinstance(fn, dict) else None
            if not isinstance(name, str) or not name.strip() or name in self._names:
                raise client.ApiError('expected uniquely named function tools')
            self._names.add(name)
        self._session = session
        self._tools = deepcopy(tools)
        self._messages = [] if system is None else [{'role': 'system', 'content': system}]
        self._lock = threading.Lock()
        self._nonce = secrets.token_bytes(32)
        self._scope = self._identity()
        self._model = None
        if cache_session is None:
            self._salt = secrets.token_hex(16)
        else:
            from cache_scope import namespace
            self._model = client.model_id()
            self._salt = namespace(cache_session)

    def _identity(self):
        # Bind the conversation to its caller without keeping a raw credential.
        return client.endpoint(), hashlib.blake2b(client.current_key().encode(), key=self._nonce).digest()

    def _guard(self):
        if self._identity() != self._scope:
            raise client.ApiError('conversation endpoint or credential changed')
        model = client.model_id()
        if self._model is not None and self._model != model:
            raise client.ApiError('conversation model changed')
        self._model = model

    @property
    def messages(self):
        """A detached snapshot; edits to this list never affect future requests."""
        return deepcopy(self._messages)

    def ask(self, content, *, metadata=None, **options):
        """Append a new user turn. Put volatile text on this turn, not in the system prompt."""
        if isinstance(content, str) and content.strip():
            if metadata is not None:
                if not isinstance(metadata, str) or not metadata.strip():
                    raise client.ApiError('metadata must be nonempty text')
                content += '\n' + metadata
        elif isinstance(content, list) and content and metadata is None:
            content = deepcopy(content)
        else:
            raise client.ApiError('supply nonempty text or content parts; metadata requires text')
        return self._turn(content, None, options)

    def ask_sources(self, sources, question, *, focus='auto', excerpt_only=False, budget=12000, embed=None, **options):
        """Return (reply, selection); excerpt_only repeats only a current, cited edit target."""
        messages, selection = self._session.append_sources([], sources, question, focus=focus,
                                                          excerpt_only=excerpt_only, budget=budget, embed=embed)
        return self.ask(messages[0]['content'], **options), selection

    def submit_tools(self, results, *, follow_up=None, **options):
        """Send all outstanding results and an optional user question in a single request."""
        if not isinstance(results, dict):
            raise client.ApiError('tool results must map call IDs to text')
        if follow_up is not None and (not isinstance(follow_up, str) or not follow_up.strip()):
            raise client.ApiError('follow_up must be nonempty text')
        return self._turn(follow_up, results, options)

    def _assistant(self, reply):
        if not reply.tool_calls:
            if reply.finish_reason == 'tool_calls':
                raise client.ApiError('missing tool calls in completion')
            if not reply.content.strip():
                return None
            return {'role': 'assistant', 'content': reply.content}
        calls, ids = [], set()
        for call in reply.tool_calls:
            ident, name, args = call['id'], call['name'], call['arguments']
            if (not ident or ident in ids or name not in self._names or not isinstance(args, str)):
                raise client.ApiError('invalid, duplicate or undeclared tool call')
            ids.add(ident)
            calls.append({'type': 'function', 'id': ident, 'function': {'name': name, 'arguments': args}})
        return {'role': 'assistant', 'content': reply.content, 'tool_calls': calls}

    def _turn(self, content, results, options):
        if {'model', 'cache_salt', 'tools', 'functions', 'n', '_guard', 'user'} & options.keys():
            raise client.ApiError('cannot override conversation identity, tools or choice count')
        if not self._lock.acquire(blocking=False):
            raise client.ApiError('a turn is already in progress on this conversation')
        try:
            pending = self._messages[-1].get('tool_calls') if self._messages else None
            if pending:
                if (results is None or results.keys() != {c['id'] for c in pending}
                        or any(not isinstance(v, str) for v in results.values())):
                    raise client.ApiError('supply one text result for every pending tool call')
                turns = [{'role': 'tool', 'tool_call_id': c['id'], 'name': c['function']['name'],
                          'content': results[c['id']]} for c in pending]
            elif results is not None:
                raise client.ApiError('no tool calls pending')
            else:
                turns = []
            if content is not None:
                turns.append({'role': 'user', 'content': content})
            if self._tools is not None:
                options['tools'] = self._tools
            history = [*self._messages, *turns]
            reply = self._session.ask(history, cache_salt=self._salt, _guard=self._guard, **options)
            if reply.finish_reason in ('stop', 'tool_calls') and not reply.attempts[-1]['reason']:
                assistant = self._assistant(reply)
                if assistant is not None:
                    history.append(assistant)
                    self._messages = history
            return reply
        finally:
            self._lock.release()
