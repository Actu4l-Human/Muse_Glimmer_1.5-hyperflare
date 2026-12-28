#!/usr/bin/env python3
"""Request-level drafting: DraftPolicy decides a request's "draft" field; the command compares three ways.

  draft_policy.py --receipt FILE --cache-gib N [--reps 2] [--lanes N] [--exercise-off]

DraftPolicy.choose(messages, max_tokens=..., running=..., lanes=..., cached_session=False, tools=None,
response_format=None) -> bool is the value to send as "draft"; observe(reply) records what the server measured. The
policy reads the reply length asked for, the session's own recent accepted, offered and round counts, and the
concurrent pressure the caller reports. Drafting stays on unless the session shows it has stopped paying. On this
experimental policy the thresholds are conservative heuristics, not fitted to the comparison below. A reply of at most 32 tokens is always
drafted, and a longer one goes undrafted only when the session saved under BREAK_EVEN tokens a round over enough
replies; under load (at least PRESSURE of the lanes running) that takes twice the replies and a lower rate. A session
that has, or will have, a kept prompt state (cached_session=True) is pinned to drafting for its life: a state is never
restored across drafting modes. opt_out=True decides such a turn from evidence instead. Evidence is kept per session
key (the opening message, the tool set and whether output is constrained, or the caller's `key`), never pooled.

The command sends fixed requests three ways on a dedicated loopback DFlash2 256K server, keyed or not, with one or
more lanes: "draft": true, "draft": false, and the policy's choice. Requests cover 8, 16, 32 and 64-token replies,
JSON schema output, a named tool call, 512 tokens of reasoning, code, and a three-turn conversation. It verifies the
mode of every reply from the server's own flag, accepted drafts on drafted replies, and token, text, finish and
completion parity across the ways. With more than one lane it also sends the single prompts together and checks that
parity and that requests actually overlapped. On a funded cache (--cache-gib above 0) each way has its own cache_salt
and primes its own states: an opening turn must be fresh under its salt and each follow-up must resume 90% of its
prompt. Without a cache no salt is sent (the server refuses it), the ways rotate through the send order, and every
reply must report no cached tokens. --exercise-off lowers the policy's evidence bar so its draft-off requests are
also sent. --break-even sets the rate the policy must see to keep drafting.

Wall time and time to first token are recorded per reply and printed. They are observations of this run, not a
speed comparison. A missing count or hash is UNCHECKED, never a pass. Receipts hold hashes and counts, never a
prompt, a reply or a key. Exit codes as client.py.
"""
import argparse
from collections import Counter, OrderedDict, namedtuple
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import cache_long  # noqa: E402
import cache_parity  # noqa: E402
import client  # noqa: E402
import quality_cases as qc  # noqa: E402
from receipts import write_receipt  # noqa: E402

KIND = 'draft-policy-v1'
SETTINGS = {'thinking': False, 'temperature': 0.0, 'seed': 4321}
GIB = 1 << 30
WINDOW = 262144
MAX_TOKENS = 128                        # every fixture's allowance but the reasoning one
REASONING_TOKENS = 512
MIN_RESUMED = 0.9                       # of its prompt, on a turn that extends a kept history
ARMS = ('true', 'false', 'adaptive')
EVIDENCE = ('token_sha', 'text_sha256', 'finish', 'completion')
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')
FINISHES = ('stop', 'length', 'tool_calls', 'content_filter')
POLL = 0.05                             # seconds between load readings while a burst is waited for
OPENING_TOKENS = 32                     # a reply this short stays in the opening rounds, where drafting pays most
BREAK_EVEN, MARGIN = 0.25, 0.25         # saved tokens a verify round; switching back on needs 1 + MARGIN times it
MIN_SAMPLES, MIN_ROUNDS = 4, 64         # drafted replies, and their rounds, before evidence may turn drafting off
PRESSURE, PRESSURE_FACTOR = 0.5, 0.75   # running share of the lanes that counts as load; and how much lower the rate
HISTORY = 16                            # drafted replies the evidence window holds

Choice = namedtuple('Choice', 'draft reason key')


def _whole(value):
    return value if type(value) is int and value >= 0 else None


def _timing(x):
    return cache_long._timing(x)


# ---- the policy ----

class DraftPolicy:
    """Per-session drafting decisions. One instance serves any number of callers; nothing crosses session keys."""

    def __init__(self, *, opening_tokens=OPENING_TOKENS, break_even=BREAK_EVEN, margin=MARGIN, min_samples=MIN_SAMPLES,
                 min_rounds=MIN_ROUNDS, pressure=PRESSURE, pressure_factor=PRESSURE_FACTOR, history=HISTORY):
        self.opening_tokens, self.break_even, self.margin = opening_tokens, break_even, margin
        self.min_samples, self.min_rounds = min_samples, min_rounds
        self.pressure, self.pressure_factor, self.history = pressure, pressure_factor, max(1, history)
        self.sessions, self._pending = OrderedDict(), threading.local()
        self._nonce = os.urandom(32)
        self._lock = threading.Lock()

    def _slot(self, key):
        # Salt even caller-supplied conversation IDs by the current server and credential.
        digest = hashlib.blake2b(key=self._nonce, digest_size=24)
        for value in (client.API_URL, client.current_key(), key):
            digest.update(value.encode())
            digest.update(b'\\0')
        return digest.digest()

    def session(self, key):
        """The session's state: its pin, whether evidence turned drafting off, and its recent drafted replies."""
        slot = self._slot(key)
        with self._lock:
            if slot in self.sessions:
                self.sessions.move_to_end(slot)
            else:
                if len(self.sessions) >= 128:
                    self.sessions.popitem(last=False)
                self.sessions[slot] = {'pinned': None, 'off': False, 'samples': [], 'skips': 0}
            return self.sessions[slot]

    def evidence(self, key, structured=False):
        """(saved tokens a round, replies, rounds) of the session's recent drafted replies of one request class."""
        seen = [x for x in self.sessions.get(self._slot(key), {}).get('samples', ()) if x[0] is structured]
        rounds = sum(x[3] for x in seen)
        return (sum(x[1] for x in seen) / rounds if rounds else None), len(seen), rounds

    def decide(self, messages, *, max_tokens, running, lanes, cached_session=False, tools=None,
               response_format=None, key=None, opt_out=False):
        """Choice(draft, reason, key) for one request. `running` and `lanes` are /v1/load as the caller last read it."""
        name = key if key is not None else self.session_key(messages, tools, response_format)
        s, structured = self.session(name), bool(tools or response_format)
        if cached_session and not opt_out and s['pinned'] is None:
            s['pinned'] = True
        if s['pinned'] is not None and not opt_out:
            draft, reason = s['pinned'], 'pinned-session'
        elif type(max_tokens) is int and max_tokens <= self.opening_tokens:
            draft, reason = True, 'opening-window'
        else:
            busy = running is not None and bool(lanes) and running >= self.pressure * lanes
            saved, replies, rounds = self.evidence(name, structured)
            low, high = self.break_even * (1 - self.margin), self.break_even * (1 + self.margin)
            if busy:
                replies_needed, rounds_needed, low = 2 * self.min_samples, 2 * self.min_rounds, low * self.pressure_factor
            else:
                replies_needed, rounds_needed = self.min_samples, self.min_rounds
            if saved is None or replies < replies_needed or rounds < rounds_needed:
                draft, reason = not s['off'], 'no-evidence' if saved is None else 'insufficient-evidence'
            elif s['off']:
                draft, s['off'] = saved >= high, saved < high
                reason = 'evidence-pays' if draft else 'evidence-low-payoff'
            elif saved < low:
                s['off'], draft, reason = True, False, 'evidence-low-payoff'
            else:
                draft, reason = True, 'evidence-pays'
            if not draft:
                s['skips'] += 1
                if s['skips'] >= self.history:
                    draft, reason = True, 'reprobe'
            if draft:
                s['skips'] = 0
            if busy:
                reason += '-under-load'
        self._pending.key, self._pending.structured = name, structured
        return Choice(bool(draft), reason, name)

    def choose(self, messages, **request):
        """The request's "draft" value. `request` holds the keyword arguments of decide()."""
        return self.decide(messages, **request).draft

    def observe(self, reply, *, key=None, drafted=None, structured=None):
        """Record one reply's (accepted, offered, rounds), or None when it taught nothing.

        The reply belongs to the session named by `key`, else to the one this thread's last decide() chose for. Only
        a reply the server says it drafted, with whole accepted, offered and round counts, is evidence.
        """
        mine = key is None
        key = key if not mine else getattr(self._pending, 'key', None)
        if key is None:
            return None
        if structured is None:
            structured = getattr(self._pending, 'structured', False) if mine else False
        self._pending.key = None
        tf = reply.tensorfold if isinstance(getattr(reply, 'tensorfold', None), dict) else {}
        spec = reply.speculative if isinstance(getattr(reply, 'speculative', None), dict) else {}
        # a caller that knows it asked for no drafts is believed over the reply's flag: the flag then describes
        # a server that drafted anyway, which is the caller's check to make, not evidence for this policy
        mode = drafted is not False and tf.get('drafts') is True
        accepted, offered, rounds = (_whole(spec.get(k)) for k in ('accepted', 'drafted', 'rounds'))
        if not mode or not rounds or not offered or accepted is None or accepted > offered:
            return None
        samples = self.session(key)['samples']
        samples.append((bool(structured), accepted, offered, rounds))
        del samples[:-self.history]
        return accepted, offered, rounds

    @staticmethod
    def session_key(messages, tools=None, response_format=None):
        """A key from the conversation's opening, its tool set and whether output is constrained: stable across a
        session's follow-ups, other for another opening. Message text is hashed, never kept."""
        opening = next((m for m in messages if m.get('role') == 'user'), None)
        system = messages[0] if messages and messages[0] is not opening else None
        digest = hashlib.sha256()
        for chunk in client.json_chunks([system, opening, tools, response_format], sort_keys=True):
            digest.update(chunk.encode())
        return digest.hexdigest()

    def forget(self, key=None):
        """Drop one session's pin and evidence, or every session's."""
        with self._lock:
            if key is None:
                self.sessions.clear()
            else:
                self.sessions.pop(self._slot(key), None)


# ---- requests ----

def fixtures():
    """The single prompts: {name, messages, max_tokens, tools, tool_choice, response_format}. Fixed text."""
    text = {'type': 'string'}
    return [
        *({'name': f'short-{n}', 'max_tokens': n, 'messages': [{'role': 'user', 'content':
           f'Explain in detail how {topic} works. Give examples and explain the tradeoffs.'}]}
          for n, topic in ((8, 'a hash table'), (16, 'a solar panel'), (32, 'a clock'), (64, 'a compiler'))),
        {'name': 'json', 'max_tokens': MAX_TOKENS, 'response_format': {'type': 'json_schema', 'json_schema': {
            'name': 'book', 'strict': True, 'schema': {'type': 'object', 'required': ['title', 'year', 'tags'], 'properties': {
                'title': text, 'year': {'type': 'integer'}, 'tags': {'type': 'array', 'items': text}}}}},
            'messages': [{'role': 'user', 'content': 'Describe a library book as a JSON object with title, year and tags.'}]},
        {'name': 'tool-named', 'max_tokens': MAX_TOKENS, 'tools': [qc.tool_def(
            'add_tags', 'Attach tags to a document.', {'doc_id': {'type': 'integer'}, 'tags': {'type': 'array', 'items': text}},
            ['doc_id', 'tags'])], 'tool_choice': {'type': 'function', 'function': {'name': 'add_tags'}},
            'messages': [{'role': 'user', 'content': "Tag document 42 with 'urgent' and 'q3' using the tool."}]},
        {'name': 'reasoning', 'max_tokens': REASONING_TOKENS + 512, 'messages': [{'role': 'user', 'content': (
            'How many integers between 100 and 9876 inclusive are divisible by exactly two of 6, 10, 15 and 21? '
            'Use inclusion-exclusion and explain your proof.')}]},
        {'name': 'code', 'max_tokens': MAX_TOKENS, 'messages': [{'role': 'user', 'content': (
            'Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring and three tests.')}]},
    ]


def conversation(cpt):
    """One conversation: an opening turn and two follow-ups. Follow-ups are built on written replies, never on a
    model's, so every way sends the same bytes."""
    opening = [{'role': 'user', 'content': 'Here is a field log. Read it.\n\n'
                + ' '.join(client.filler_units(client.sentence, 3000, 12, cpt)) + '\n\nName one recurring subject in the notes. One sentence.'}]
    turns, history = [{'name': 'follow-up/0', 'max_tokens': 64, 'messages': opening}], list(opening)
    for i, (answer, question) in enumerate(zip(('Farmers and lanterns appear throughout the notes.', 'A quiet village near a river.'),
                                               ('Name one concrete example from the notes.', 'Give the notes a short title.')), 1):
        history = history + [{'role': 'assistant', 'content': answer}, {'role': 'user', 'content': question}]
        turns.append({'name': f'follow-up/{i}', 'max_tokens': 64, 'messages': history})
    return turns


def plan(turns, funded, reps):
    """What the serial phase sends, in order: (arm order, request, repetition, expected reuse). Where nothing
    isolates the ways (no cache: no salt) they rotate through the send order, so none always goes first."""
    for rep in range(reps):
        for index, spec in enumerate(turns):
            follow = spec['name'].startswith('follow-up/')
            expect = 'cold' if not funded else 'reuse' if follow and (rep or spec['name'] != 'follow-up/0') \
                else 'repeat' if rep or not follow else 'fresh'
            turn = 0 if funded else (index + rep) % len(ARMS)
            yield ARMS[turn:] + ARMS[:turn], spec, rep, expect


# ---- evidence ----

def send(spec, arm, policy=None, salt=None, cached=False):
    """One request of one way, as sent and as answered. The body is built once; `work` fingerprints it without the
    two fields that tell the ways apart, so that equal work is checked, not assumed."""
    if arm == 'adaptive' and policy is None:
        raise ValueError('the adaptive way needs the policy that decides it')
    key, reason, load = None, None, None
    if policy is None:                                   # a fixed way: what it asks for is its name
        on = {'true': True, 'false': False}[arm]
    else:
        key = DraftPolicy.session_key(spec['messages'], spec.get('tools'), spec.get('response_format'))
        try:                                             # the load as this request finds it, for the policy's bar
            ledger = client.load_status()
            load = (client.load_counts(ledger)[0], ledger['lanes'])   # (running, lanes), not the waiting count
        except client.ApiError:
            load = None                                  # unknown: the policy decides with no load reading
        choice = policy.decide(spec['messages'], max_tokens=spec['max_tokens'], running=load[0] if load else None,
                               lanes=load[1] if load else None, cached_session=cached, tools=spec.get('tools'),
                               response_format=spec.get('response_format'), key=key)
        on, reason = choice.draft, choice.reason
    settings = SETTINGS
    if spec['name'] == 'reasoning':
        settings = SETTINGS | dict(thinking=True, thinking_token_budget=REASONING_TOKENS, reasoning_effort='high')
    if spec['name'].startswith('short-'):
        settings = SETTINGS | dict(ignore_eos=True)
    body = client.chat_body(spec['messages'], spec['max_tokens'], **settings, draft=on,
                            **{k: spec[k] for k in ('tools', 'tool_choice', 'response_format') if spec.get(k)},
                            **({'cache_salt': salt} if salt else {}))
    work = cache_long.body_hash({k: v for k, v in body.items() if k not in ('draft', 'cache_salt')})
    t0 = time.perf_counter()
    r = client._parse_whole(client.post_json('/v1/chat/completions', body, 1800))
    elapsed = time.perf_counter() - t0
    tf = r.tensorfold if isinstance(r.tensorfold, dict) else {}
    spec_ = r.speculative if isinstance(r.speculative, dict) else {}
    calls = [(c['name'], c['arguments']) for c in r.tool_calls]
    valid = False
    if spec['name'] == 'json':
        try:
            obj = qc.parse_json(r.content)
            valid = (isinstance(obj, dict) and obj.keys() == {'title', 'year', 'tags'} and isinstance(obj['title'], str)
                     and type(obj['year']) is int and isinstance(obj['tags'], list) and all(isinstance(t, str) for t in obj['tags']))
        except ValueError:
            valid = False
    tagged = (spec['name'] == 'tool-named' and
              qc.tool_grader('add_tags', {'doc_id': 42, 'tags': ['urgent', 'q3']})(r.content, r.tool_calls) is None)
    row = {'name': spec['name'], 'arm': arm, 'asked': on, 'chose': reason, 'salted': bool(salt),
           'load': list(load) if load else None, 'work': work,
           'prompt': _whole(r.prompt_tokens), 'cached': _whole(r.cached_tokens),
           'completion': _whole(r.usage.get('completion_tokens')),
           'finish': r.finish_reason if r.finish_reason in FINISHES else None,
           'token_sha': r.token_sha if re.fullmatch('[0-9a-fA-F]{1,64}', r.token_sha or '') else None,
           'text_sha256': hashlib.sha256(json.dumps([r.content, r.reasoning, calls], ensure_ascii=False).encode()).hexdigest(),
           'drafts': tf.get('drafts') if type(tf.get('drafts')) is bool else None,
           **{k: _whole(spec_.get(f)) for k, f in (('accepted', 'accepted'), ('offered', 'drafted'), ('rounds', 'rounds'))},
           'sampling': tf.get('sampling') if tf.get('sampling') in ('exact', 'greedy') else None,
           'blank': not calls and not r.content.strip() or client.degenerate(r.content),
           'tool': 'add_tags' if tagged else None, 'json': valid,
           'reasoning': _whole((r.usage.get('completion_tokens_details') or {}).get('reasoning_tokens')),
           'wall_s': round(elapsed, 6), 'ttft_s': _timing(tf.get('time_to_first_token')),
           'prefill_s': _timing(r.prefill_seconds), 'decode_tps': _timing(tf.get('tokens_per_second'))}
    if policy is not None:
        policy.observe(r, key=key, structured=bool(spec.get('tools') or spec.get('response_format')))
    return row


def burst(specs, arm, policy, salt, peak):
    """All `specs` at once. /v1/load is read while their replies are waited for: peak running and waiting requests."""
    gate = threading.Barrier(len(specs))

    def one(spec):
        gate.wait(30)
        return send(spec, arm, policy, salt)

    with ThreadPoolExecutor(len(specs)) as pool:
        futures, pending = [pool.submit(one, s) for s in specs], None
        while pending is None or pending:
            try:
                running, waiting = client.load_counts(client.load_status(timeout=2))
                peak[0], peak[1] = max(peak[0], running), max(peak[1], waiting)
            except client.ApiError:
                pass
            pending = wait(futures, timeout=POLL).not_done
    return [f.result() for f in futures]


def judge(v, rows, funded, lanes, peak):
    """FAIL for a contradiction, UNCHECKED for a gap. A reply's speed is never read."""
    groups = {}
    for r in rows:
        label = f"{r['name']}/{r['arm']}#{r['rep']}" + (' burst' if r['phase'] == 'burst' else '')
        groups.setdefault(r['name'], []).append(r)
        if r['blank']:
            v.failures.append(f'{label}: empty or degenerate reply')
        if r['sampling'] is None or r['ttft_s'] is None:
            v.unchecked.append(f'{label}: missing sampling or first-token evidence')
        elif r['sampling'] != 'greedy':
            v.failures.append(f'{label}: expected greedy decoding')
        if r['name'].startswith('short-') and (r['finish'] != 'length' or r['completion'] != int(r['name'][6:])):
            v.failures.append(f'{label}: incomplete fixed-length reply')
        if r['name'] == 'reasoning' and not (0 < (r['reasoning'] or 0) <= REASONING_TOKENS + 1):
            v.unchecked.append(f'{label}: no verified bounded reasoning')
        for field in EVIDENCE:
            if r[field] is None:
                v.unchecked.append(f'{label}: missing {field}')
        if r['drafts'] is None:
            v.unchecked.append(f'{label}: the server does not report the draft mode')
        elif r['drafts'] is not r['asked']:
            (v.failures if r['asked'] is False else v.unchecked).append(
                f'{label}: asked draft {r["asked"]}, the server reports drafts {r["drafts"]}')
        if None in (r['accepted'], r['offered'], r['rounds']):
            v.unchecked.append(f'{label}: missing accepted, offered or round counts')
        elif None not in (r['accepted'], r['offered'], r['rounds']) and (
                r['accepted'] > r['offered'] or r['offered'] and not r['rounds']):
            v.failures.append(f'{label}: inconsistent draft counts')
        elif (r['accepted'] or r['offered']) and r['drafts'] is False:
            # counts on a reply the server says it served without drafts: a contradiction, not a missing flag
            v.failures.append(f'{label}: drafts-off reply reports {r["accepted"]} accepted drafts')
        elif r['accepted'] and r['drafts'] is None:
            v.unchecked.append(f'{label}: accepted drafts counted, but the draft mode is not reported')
        if r['cached'] is None or not r['prompt']:
            v.unchecked.append(f'{label}: no prompt or cached-token count')
        elif r['cached'] > r['prompt']:
            v.failures.append(f'{label}: more cached than prompt tokens')
        elif not funded and r['cached']:
            v.failures.append(f'{label}: {r["cached"]} cached tokens on a server without a prompt cache')
        elif funded and r['cached'] >= MIN_RESUMED * r['prompt'] and r['expect'] == 'fresh':
            v.failures.append(f'{label}: resumed {r["cached"]} of {r["prompt"]} prompt tokens under a salt first used '
                              'here: the ways share prompt states')
        elif funded and r['cached'] < MIN_RESUMED * r['prompt'] and r['expect'] == 'reuse':
            # reuse is required of a way that drafted the turn before this one: a state is never restored across
            # drafting modes, and whether an undrafted conversation keeps and resumes states is the server's to say
            (v.failures if r['drafts'] is not False else v.notes).append(
                f'{label}: resumed {r["cached"]} of {r["prompt"]} prompt tokens (need 90%)')
    if funded:
        quiet = sorted({f"{r['name']}/{r['arm']}" for r in rows if r['expect'] == 'reuse' and r['drafts'] is False
                        and (r['cached'] or 0) < MIN_RESUMED * (r['prompt'] or 1)})
        if quiet:
            v.notes.append('not resumed, served without drafts (recorded, not required): ' + ', '.join(quiet))
    for name, group in groups.items():
        if len({r['work'] for r in group}) != 1:
            v.failures.append(f'{name}: the ways did not send the same work')
        for field in EVIDENCE:
            if len({r[field] for r in group if r[field] is not None}) > 1:
                v.failures.append(f'{name}: {field} differs between ways, repetitions or the burst')
        if name == 'tool-named' and any(r['tool'] != 'add_tags' or r['finish'] != 'tool_calls' for r in group):
            v.unchecked.append('tool-named: a reply made no named add_tags call, so a named call was not compared')
        if name == 'json' and not all(r['json'] for r in group):
            v.unchecked.append('json: a reply is not the required JSON object, so schema-constrained output was not compared')
        for arm in ARMS:
            served = [r for r in group if r['arm'] == arm and r['drafts'] is True]
            if served and not any(r['accepted'] for r in served):
                v.unchecked.append(f'{name}/{arm}: no drafted reply accepted a draft, so the drafted path barely ran')
    if lanes > 1 and peak[0] < 2:
        v.unchecked.append('never two requests running at once in the bursts: concurrent pressure was not exercised')


def summarize(rows):
    """Per request and way: what was asked and served, drafts, reuse and timings. Observations, not a verdict."""
    out = {}
    for r in rows:
        s = out.setdefault(f"{r['name']}/{r['arm']}", dict.fromkeys(('replies', 'drafted', 'draft_asked', 'accepted', 'offered',
                                                                     'completion', 'cached', 'prompt'), 0)
                           | {'wall_s': [], 'ttft_s': [], 'reasons': []})
        s['replies'] += 1
        s['drafted'] += r['drafts'] is True
        s['draft_asked'] += r['asked'] is True
        for k in ('accepted', 'offered', 'completion', 'cached', 'prompt'):
            s[k] += r[k] or 0
        s['wall_s'].append(r['wall_s'])
        s['ttft_s'] += [r['ttft_s']] if r['ttft_s'] is not None else []
        s['reasons'].append(r['chose'])
    for s in out.values():
        s['wall_s'] = [round(x, 4) for x in s['wall_s']]
        s['reasons'] = dict(Counter(x for x in s['reasons'] if x))
    return out


def report(rows):
    mean = lambda xs: f'{sum(xs) / len(xs):.3f} s' if xs else 'n/a'  # noqa: E731
    for key, s in summarize(rows).items():
        resumed = f"{s['cached'] / s['prompt']:.1%}" if s['prompt'] else 'n/a'
        print(f"{key:<22} draft asked {s['draft_asked']}/{s['replies']}, served {s['drafted']}; "
              f"accepted {s['accepted']}/{s['offered']}; output {s['completion']} tokens; resumed {resumed}; "
              f"wall {mean(s['wall_s'])}, ttft {mean(s['ttft_s'])}" + (f"; chose {s['reasons']}" if s['reasons'] else ''))


def preflight(args):
    """The server's identity, or ApiError unless it is an idle, drafting 256K loopback server with the lanes asked for."""
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('draft policy needs a dedicated loopback server; set API_URL to it')
    load = client.settled_load()
    running, waiting = client.load_counts(load)
    if running or waiting:
        raise client.ApiError(f'draft policy needs a dedicated idle server (running {running}, waiting {waiting})')
    identity = {'model': client._one_line(client.model_id()), 'engine_version': client.server_version(),
                'window': client.window(), 'lanes': load['lanes']}
    if identity['window'] != WINDOW or args.lanes is not None and identity['lanes'] != args.lanes:
        raise client.ApiError(f'draft policy needs a {WINDOW}-token server'
                              + (f' with {args.lanes} lanes' if args.lanes is not None else '')
                              + f' (window {identity["window"]}, lanes {identity["lanes"]})')
    return identity


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--cache-gib', type=int, required=True, help='the PROMPT_CACHE_GIB the server was started with (0: none)')
    p.add_argument('--reps', type=int, default=2, help='repetitions of every request in each way (default 2)')
    p.add_argument('--lanes', type=int, help='the lane count the server must report (default: whatever it reports)')
    p.add_argument('--break-even', type=float, default=BREAK_EVEN,
                   help=f'saved tokens a verify round the policy must see to keep drafting (default {BREAK_EVEN})')
    p.add_argument('--exercise-off', action='store_true',
                   help='diagnostic only: require just one reply and eight rounds before using measured acceptance')
    a = p.parse_args(argv)
    if not 0 <= a.cache_gib <= 64 or a.reps < 1 or a.lanes is not None and a.lanes < 1 or not 0 < a.break_even < math.inf:
        p.error('--cache-gib must be 0 to 64, --reps, --lanes and --break-even above 0')
    v = cache_long.Verdict()
    identity = preflight(a)
    budget = cache_parity.funded()
    if budget is None:
        v.unchecked.append('server did not confirm its funded cache budget')
    funded = bool(budget)
    trial = os.urandom(16).hex()
    # --exercise-off lowers only the evidence bar (one drafted reply of eight rounds is evidence): the rate the
    # policy must see stays the operator's --break-even
    rows, peak, policy = [], [0, 0], DraftPolicy(break_even=a.break_even, **(
        {'min_samples': 1, 'min_rounds': 8} if a.exercise_off else {}))
    turns = None
    try:
        if budget is not None and budget != a.cache_gib * GIB:
            v.failures.append(f'the server funded {budget} bytes, not the {a.cache_gib * GIB} of {a.cache_gib} GiB asked '
                              f'for; relaunch with PROMPT_CACHE_GIB={a.cache_gib}; no request sent')
        else:
            listed = client.get_json('/v1/models', timeout=30)['data']
            if funded and not any(m.get('id') == identity['model'] and (m.get('capabilities') or {}).get('cache_salt')
                                  is True for m in listed):
                raise client.ApiError('this server refuses cache_salt although its cache is funded; its ways cannot be '
                                      'kept apart: no request sent')
            if send({'name': 'probe', 'max_tokens': 8, 'messages': [
                    {'role': 'user', 'content': 'Reply with the single word READY.'}]}, 'true')['drafts'] is not True:
                raise client.ApiError('the server does not draft when asked (DRAFTS=0, or no draft flag in its replies): '
                                      'this comparison needs a DFlash2 server')
            salt_of = (lambda arm: f'draft-policy/{trial}/{arm}') if funded else (lambda arm: None)
            cpt, measured = client.calibrate(client.sentence, 23)
            if not measured or not 0 < cpt <= 16:
                v.failures.append('the server\'s tokenizer gave no usable characters-per-token count')
            else:
                turns = fixtures() + conversation(cpt)
                for order, spec, rep, expect in plan(turns, funded, a.reps):
                    for arm in order:
                        row = send(spec, arm, policy if arm == 'adaptive' else None, salt_of(arm),
                                   funded and spec['name'].startswith('follow-up/'))
                        rows.append(dict(row, phase='serial', rep=rep, expect=expect))
                if identity['lanes'] > 1:
                    for arm in ARMS:
                        for row in burst(fixtures(), arm, policy if arm == 'adaptive' else None, salt_of(arm), peak):
                            rows.append(dict(row, phase='burst', rep=a.reps, expect='repeat' if funded else 'cold'))
                judge(v, rows, funded, identity['lanes'], peak)
                v.notes.append('adaptive way chose: ' + str(dict(Counter(r['chose'] for r in rows if r['arm'] == 'adaptive'))))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # the exception's text can quote a reply: name its kind, never what it says
        raise client.ApiError(f'draft policy: {type(exc).__name__} while reading a reply') from None
    doc = {'kind': KIND, 'verdict': OUTCOME[v.status], 'trial_id': trial, **identity, 'cache_gib': a.cache_gib,
           'budget_bytes': budget, 'reps': a.reps, 'settings': SETTINGS, 'salted': funded, 'break_even': a.break_even,
           'exercise_off': a.exercise_off, 'peak_running': peak[0], 'summary': summarize(rows), 'rows': rows,
           'failures': v.failures, 'unchecked': v.unchecked, 'notes': v.notes}
    write_receipt(a.receipt, doc)
    print(f'receipt written to {a.receipt}')
    report(rows)
    for line in v.notes:
        print('note:', line)
    for line in v.failures:
        print('FAIL:', line)
    for line in v.unchecked:
        print('UNCHECKED:', line)
    print(f'draft_policy: {OUTCOME[v.status]} (timings are observations of this run, not a speed comparison)')
    return v.status


if __name__ == '__main__':
    client.run(main)
