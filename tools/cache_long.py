#!/usr/bin/env python3
"""A long inline-image conversation, cache off and cache on: the same follow-up resumes, and stays correct after eviction.

The opt-in `--long` mode of tools/cache_parity.py, which owns the command line and the exit codes. Nothing here
starts, flushes or resets a cache: a dedicated server is asked for its replies and its /stats document.

The conversation is one inline image and a long text holding a passphrase, then a follow-up turn. Its history is
written into the fixture, not taken from a model: a tool call with its result, and a thinking reply. No tool is
offered to the server and none is run, so the follow-up request is the same bytes in every phase and on every server.

--record   cache off (PROMPT_CACHE_GIB=0). The conversation goes out twice; the second pass must repeat the first,
           request for request and token for token, with nothing served from a cache. Needs no /stats.
--compare cache on, a fresh server (PROMPT_CACHE_GIB above 0, DASHBOARD=1). Four requests, /stats either side of each:
             prime            the opening turn, answered as recorded
             first_follow_up  the recorded follow-up, byte for byte: the recorded tokens, and at least MIN_RESUMED of
                              its prompt resumed (a few opening tokens shared by every request would prove nothing)
             pressure         one unrelated long prompt, which makes states leave the budget
             replay           the recorded follow-up again: the recorded tokens, whatever it resumed
           It passes when every reply carries the recorded tokens, and this run saw the cache's own `evicted` counter
           rise after the pressure request. A count that was already above zero, or one that rose only before the
           pressure, says nothing about whether the pressure displaced anything, so neither passes. Reuse after the
           pressure is reported, not required: fewer tokens resumed with the right tokens is a cost of the cache;
           other tokens, other text or another finish are a wrong reply.

--retention, with --long --compare --expected-cache-gib N, asks another question of the same four requests on a fresh
           server: how much does the follow-up resume before and after pressure? It requires exactly N GiB funded,
           cold reply parity, and at least MIN_RESUMED on the first follow-up. The server's completed prompt and
           cached token totals must account for exactly these requests. The pressure must actually prefill, and each
           request reports the decode rate and draft counts that set a hit beside the cold reply. No eviction is
           required: a budget that holds the conversation and the pressure both evicts nothing. Counters or telemetry
           that are missing, unreadable or inconsistent are UNCHECKED. What the replay resumed is reported
           (`retained`), never required, and no verdict reads a speed.
"""
import hashlib
import json
import math
import os
import random
import re
import time

import client
import needle
from receipts import write_receipt
import visioncheck

KIND = 'cache-long-v1'
RETENTION_KIND = 'cache-long-retention-v1'
FOLLOW_UP = 'Repeat that exact passphrase only.'
SETTINGS = {'max_tokens': 64, 'seed': 4321, 'thinking': True, 'thinking_token_budget': 8}
DEPTH = 0.6                                      # where the passphrase sits in the text
SEED = 7                                         # the conversation's text; the pressure uses another
MIN_RESUMED = 0.5                                # of the follow-up's prompt, on the first resume
PRESSURE_TOKENS = 250000                         # a near-window state is about 5.7 GiB: two do not fit 8 GiB
OVERHEAD = 256                                   # the reply budget and chat markup a prompt shares its window with
MAX_CHARS_PER_TOKEN = 64                         # prose is 3 to 6: a server claiming more is not counting this text
CALIBRATION_SENTENCES = 512                      # a bounded sample: the count sizes every prompt this tool builds
STATS_FIELDS = ('budget_bytes', 'evicted', 'refused', 'failed', 'hits', 'misses', 'kept', 'states', 'bytes')
ROW_FIELDS = ('request', 'prompt', 'cached', 'token_sha', 'finish', 'completion', 'reasoning_tokens', 'prefill')
SPEED_FIELDS = ('decode_tps', 'decode_s', 'drafts', 'drafted', 'accepted', 'rounds', 'acceptance')
GIB = 1 << 30                                   # what the engine funds for each GiB it is given, to the byte
PHASES = ('prime', 'first_follow_up', 'pressure', 'replay')

# The history between the opening turn and the follow-up. Captured once, never executed: the server is offered no
# tool, so it cannot ask for one, and the tool result below is what the conversation says it was.
TOOL_NAME = 'lookup_passphrase'
TOOL_CALL = {'id': 'call_long_cache_0', 'type': 'function',
             'function': {'name': TOOL_NAME, 'arguments': '{"source": "document"}'}}
TOOL_RESULT = '{"found": true, "count": 1}'
THOUGHT = 'The passphrase is stated once, in the middle of the text. I will repeat it exactly as written.'


def body_hash(body):
    """The fingerprint of the request exactly as client._open transmits it: json.dumps(body), key order kept.
    Never a sorted canonical form: the server tokenizes the serialized text, so a reordered object in the history is
    another prompt, and sorting before hashing would call the two identical."""
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()


def ask(messages):
    """One request as it was sent and as it was answered. The body is built once and fingerprinted before it leaves:
    the hash is of the bytes handed to client._open, whatever the transport does with the object afterwards."""
    body = client.chat_body(messages, **SETTINGS)
    request = body_hash(body)
    r = client._parse_whole(client.post_json('/v1/chat/completions', body, 900))
    details = r.usage.get('completion_tokens_details') or {}
    numbers = {'prompt': r.prompt_tokens, 'cached': r.cached_tokens, 'completion': r.usage.get('completion_tokens'),
               'reasoning_tokens': details.get('reasoning_tokens') if isinstance(details, dict) else None}
    prefill = r.prefill_seconds
    return {**{k: n if type(n) is int else None for k, n in numbers.items()},
            'request': request, 'text': r.content,
            'token_sha': r.token_sha if r.token_sha and re.fullmatch(r'[0-9a-fA-F]{1,64}', r.token_sha) else None,
            'finish': r.finish_reason if r.finish_reason in ('stop', 'length', 'tool_calls', 'content_filter') else None,
            'prefill': round(prefill, 3) if type(prefill) in (int, float) and math.isfinite(prefill) and prefill >= 0 else None,
            **telemetry(r)}


def show(label, row):
    prefill = f'{row["prefill"]:.2f} s' if isinstance(row['prefill'], (int, float)) else 'not reported'
    speed = f'; {speed_text(row)}' if row['decode_tps'] is not None else ''
    print(f'{label}: request {row["request"][:12]} prompt={row["prompt"]} cached={row["cached"]} '
          f'prefill={prefill} token_sha={row["token_sha"]} finish={row["finish"]}{speed}', flush=True)


def _timing(x):
    """A finite, non-negative number of seconds or tokens per second (None: none given, or not such a number)."""
    return float(x) if type(x) in (int, float) and math.isfinite(x) and x >= 0 else None


def _whole(x):
    """A count that is not negative (None: none given, a bool, a fraction or a negative number)."""
    return x if type(x) is int and x >= 0 else None


def telemetry(reply):
    tf = reply.tensorfold if isinstance(reply.tensorfold, dict) else {}
    spec = reply.speculative if isinstance(reply.speculative, dict) else {}
    return measurements(reply.usage.get('completion_tokens'), tf.get('seconds'), tf.get('tokens_per_second'),
                        tf.get('drafts'), spec)


def measurements(completion, seconds, rate, flag, spec):
    """Validate the same measurements from a live reply or a saved cold turn."""
    out = dict.fromkeys(SPEED_FIELDS)
    seconds, rate = _timing(seconds), _timing(rate)
    # TensorFold times only the tokens decoded after the first.
    if seconds and rate and _whole(completion) and math.isclose(rate * seconds, completion - 1, rel_tol=0.001):
        out.update(decode_s=seconds, decode_tps=rate)
    counts = {k: _whole(spec.get(k)) for k in ('drafted', 'accepted', 'rounds')}
    if (type(flag) is bool and all(n is not None for n in counts.values()) and counts['rounds']
            and counts['accepted'] <= counts['drafted'] and (flag or not counts['drafted'])):
        out.update(drafts=flag, **counts)                 # all four describe one reply, or none of them is kept
        if counts['drafted']:
            out['acceptance'] = round(counts['accepted'] / counts['drafted'], 4)
    return out


def measured_fully(row):
    """Whether a reply carries every measurement a hit is set beside the cold reply for."""
    return all(row.get(k) is not None for k in SPEED_FIELDS if k != 'acceptance')


def counted(row):
    """Whether a reply's prompt and cached-token counts are whole, positive and ordered."""
    prompt, cached = row.get('prompt'), row.get('cached')
    return type(prompt) is int and type(cached) is int and 0 <= cached <= prompt and prompt > 0


def resumed(row):
    """The share of a reply's prompt its request resumed (None when the counts do not say)."""
    return round(row['cached'] / row['prompt'], 4) if counted(row) else None


def rose(row, name):
    """How much /stats counter `name` rose across one request (None when a sample beside it could not be read)."""
    before, after = row['before'], row['after']
    if before is None or after is None or before.get(name) is None or after.get(name) is None:
        return None
    return after[name] - before[name]


def speed(row):
    """What a receipt shows of one reply's speed: its prefill, decode and drafts, for the record."""
    return {k: row.get(k) for k in ('prompt', 'cached', 'prefill', *SPEED_FIELDS)}


def versus(s, cold):
    """A reply's decode rate as a multiple of the cold reply's (None unless both were measured)."""
    return round(s['decode_tps'] / cold['decode_tps'], 3) if s['decode_tps'] and cold['decode_tps'] else None


def speed_text(s):
    """One reply's speed for the log, or that the server reported none."""
    if s['decode_tps'] is None:
        return 'no decode rate reported'
    drafts = (f'drafts {s["accepted"]}/{s["drafted"]} accepted in {s["rounds"]} rounds'
              if s['drafted'] is not None else 'no draft counts reported')
    return f'decode {s["decode_tps"]:.1f} tok/s over {s["decode_s"]:.2f} s, {drafts}'


def sized_prose(tokens, seed):
    """`tokens` of prose as needle builds it, sized by a count this tool checks before it generates anything.
    A /tokenize that undercounts (12 tokens for 300,000 characters) would make the sizing build gigabytes, so the
    server's figure is refused when it cannot describe this generator's text."""
    rng = random.Random(seed)
    sample = ' '.join(client.sentence(rng) for _ in range(CALIBRATION_SENTENCES))
    counted = client.count_tokens(sample)
    fallback = os.environ.get('CHARS_PER_TOKEN')
    if not counted and fallback not in (None, ''):
        try:
            fallback = float(fallback)
        except ValueError:
            raise client.ApiError(f'CHARS_PER_TOKEN={fallback!r} is not a number; unset it or give the characters a '
                                  'token of this prose (about 4)') from None
    if not counted:
        cpt, measured = (fallback if fallback not in (None, '') else 4.0), False
    else:
        cpt, measured = len(sample) / counted, True
    if not 0 < cpt <= MAX_CHARS_PER_TOKEN:
        if not counted:
            raise client.ApiError(f'CHARS_PER_TOKEN={cpt:g} is not a size this prose has (at most '
                                  f'{MAX_CHARS_PER_TOKEN} chars a token); unset it or give about 4')
        raise client.ApiError(f'the server counts {len(sample)} characters of prose as {counted} tokens '
                              f'({cpt:.1f} chars per token); its /tokenize is not counting this text, so no prompt '
                              'size can be trusted. Fix the server or set API_URL to it.')
    want = int(tokens * cpt)
    out, have = [], 0
    while have < want:
        unit = client.sentence(rng)
        out.append(unit)
        have += len(unit) + 1
    return out, measured


def opening(prompt_tokens):
    """Turn 0: an inline image and `prompt_tokens` of prose holding a passphrase at DEPTH."""
    hay, measured = sized_prose(max(prompt_tokens - needle.OVERHEAD, 16), SEED)
    secret = needle.passphrase(SEED)
    hay.insert(min(len(hay), int(len(hay) * DEPTH)), f'Remember this: the secret passphrase is {secret}.')
    content = [visioncheck.image_part(visioncheck.png()), {'type': 'text', 'text': ' '.join(hay) + needle.QUESTION}]
    return [{'role': 'user', 'content': content}], secret, measured


def follow_up(messages, answer):
    """The next turn: the reply, then a captured tool exchange and a thinking turn, then the question."""
    return messages + [
        {'role': 'assistant', 'content': answer, 'tool_calls': [TOOL_CALL]},
        {'role': 'tool', 'tool_call_id': TOOL_CALL['id'], 'name': TOOL_NAME, 'content': TOOL_RESULT},
        {'role': 'assistant', 'content': 'Understood.', 'reasoning_content': THOUGHT},
        {'role': 'user', 'content': FOLLOW_UP}]


def pressure(window):
    """One unrelated request: other prose, as long as the window holds beside a reply. Its own seed."""
    tokens = min(PRESSURE_TOKENS, window - OVERHEAD) if window else PRESSURE_TOKENS
    hay, _ = sized_prose(max(tokens - needle.OVERHEAD, 16), SEED + 1)
    return [{'role': 'user', 'content': ' '.join(hay) + '\n\nReply with the single word OK.'}], tokens


class Verdict:
    """`failures` fail the gate, `unchecked` leave it unverified, `notes` only explain."""

    def __init__(self):
        self.failures, self.unchecked, self.notes = [], [], []

    @property
    def status(self):
        return client.FAIL if self.failures else client.UNCHECKED if self.unchecked else client.PASS

    def tokens(self, label, row, want):
        """The reply is the recorded one: by its generated tokens above all, since the same text can hide others."""
        if not row['token_sha'] or not want['token_sha']:
            self.unchecked.append(f'{label}: no generated-token hash to compare')
        elif row['token_sha'] != want['token_sha']:
            self.failures.append(f'{label}: generated tokens differ')
        if row['text'] != want['text']:
            self.failures.append(f'{label}: the reply text differs from the cold reply')
        if row['finish'] != want['finish']:
            self.failures.append(f'{label}: finish {row["finish"]!r}, cold {want["finish"]!r}')
        if row['completion'] != want['completion'] or row['reasoning_tokens'] != want['reasoning_tokens']:
            self.failures.append(f'{label}: completion or reasoning-token count differs from cold')

    def request(self, label, row, want):
        if row['request'] != want['request']:
            self.failures.append(f'{label}: the request differs from the recorded one')
        if row['prompt'] != want['prompt']:
            self.failures.append(f'{label}: {row["prompt"]} prompt tokens, cold {want["prompt"]}')

    def count(self, label, row):
        """Whether the server reported the prompt and cached-token counts."""
        if row['cached'] is None or row['prompt'] is None:
            self.unchecked.append(f'{label}: the server reports no prompt or cached-token count')
            return False
        if not counted(row):
            self.failures.append(f'{label}: invalid prompt or cached-token count')
            return False
        return True


def counters(doc):
    """(the prompt-cache counters of a /stats document, the names it lacks): whole counters only, never a partial view."""
    cache = doc.get('prompt_cache') if isinstance(doc, dict) else None
    if not isinstance(cache, dict):
        return None, ['prompt_cache']
    view = {name: cache.get(name) for name in STATS_FIELDS}
    missing = sorted(name for name, value in view.items() if type(value) is not int or value < 0)
    if missing:
        return None, missing
    # The lane host refreshes store counters at most once a second. The server updates
    # these totals under the metrics lock on each completion, including short cache hits.
    for key in ('prompt_tokens_total', 'cached_tokens_total'):
        view[key] = _whole(doc.get(key))
    return view, []


def sample(v):
    """The prompt cache's counters now, or None with the reason recorded."""
    try:
        doc = client.get_json('/stats', timeout=30)
    except client.ApiError as exc:
        if not str(exc).startswith('/stats answered HTTP 404'):
            raise
        v.unchecked.append('/stats is not served: start this dedicated loopback server with DASHBOARD=1')
        return None
    view, missing = counters(doc)
    if view is None:
        v.unchecked.append('/stats lacks ' + ', '.join(missing) + '; start the server with DASHBOARD=1 on a loopback '
                           'HOST and a nonzero PROMPT_CACHE_GIB')
    return view


def cold_turn(v, label, row, secret):
    """A cache-off reply: the passphrase, no reuse, a hash to compare."""
    if secret not in row['text'].lower():
        v.failures.append(f'{label}: the reply does not contain the passphrase')
    if v.count(label, row) and row['cached'] != 0:
        v.failures.append(f'{label}: {row["cached"]} cached tokens on a cache-off server (start it with PROMPT_CACHE_GIB=0)')
    if not row['token_sha']:
        v.unchecked.append(f'{label}: the server reports no generated-token hash')
    if row['finish'] != 'stop':
        v.failures.append(f'{label}: finish {row["finish"]!r}, not \'stop\': a reply cut off at the limit is no reference')
    if row['reasoning_tokens'] is None or row['reasoning_tokens'] == 0:
        v.unchecked.append(f'{label}: no generated reasoning tokens reported for the thinking turn')
    elif not 0 < row['reasoning_tokens'] <= SETTINGS['thinking_token_budget'] + 1:
        v.failures.append(f'{label}: generated reasoning exceeds the thinking budget')
    if row['completion'] is None or row['completion'] <= 0:
        v.unchecked.append(f'{label}: no completion-token count')


def repeat_evidence(row):
    return {**{k: row[k] for k in ROW_FIELDS if k != 'prefill'},
            'text_sha256': hashlib.sha256(row['text'].encode()).hexdigest()}


def record(a, v):
    """Cache off. The conversation goes out twice; the second pass must repeat the first."""
    messages, secret, measured = opening(a.prompt_tokens)
    passes = []
    follow = None
    for n in (1, 2):
        print(f'cold pass {n} of 2', flush=True)
        rows = []
        for turn in (0, 1):
            if turn and follow is None:
                follow = follow_up(messages, rows[0]['text'])
            row = ask(follow if turn else messages)
            show(f'  cold turn {turn}', row)
            cold_turn(v, f'cold pass {n} turn {turn}', row, secret)
            rows.append(row)
        passes.append(rows)
    if v.failures or v.unchecked:
        return None
    for turn in (0, 1):
        first, again = passes[0][turn], passes[1][turn]
        label = f'cold turn {turn}, sent again'
        v.request(label, again, first)
        v.tokens(label, again, first)
    if v.failures:
        return None
    doc = {'kind': KIND, 'prompt_tokens': a.prompt_tokens, 'repeats': 1, 'depth': DEPTH, 'settings': SETTINGS,
           'sized_with_tokenizer': measured, 'secret': secret, 'turns': passes[0],
           'repeat_turns': [repeat_evidence(t) | speed(t) for t in passes[1]]}
    write_receipt(a.record, doc)
    print(f'cold record written to {a.record}')
    return doc


def load_record(a, v):
    """The cold record once it holds what a comparison needs; else None, and why."""
    try:
        doc = json.loads(a.compare.read_text())
    except (OSError, ValueError) as exc:
        v.unchecked.append(f'the cold record {a.compare} cannot be read: {type(exc).__name__}')
        return None
    turns = doc.get('turns') if isinstance(doc, dict) else None
    ok = (isinstance(turns, list) and len(turns) == 2
          and all(isinstance(t, dict) and isinstance(t.get('text'), str) for t in turns)
          and doc.get('kind') == KIND and doc.get('repeats') == 1 and doc.get('settings') == SETTINGS
          and isinstance(doc.get('secret'), str) and isinstance(doc.get('repeat_turns'), list)
          and len(doc['repeat_turns']) == 2 and all(isinstance(t, dict) for t in doc['repeat_turns'])
          and all(all(k in t for k in ROW_FIELDS) and t.get('cached') == 0 and t.get('request') and t.get('token_sha')
                  and t.get('finish') == 'stop' for t in turns))
    if not ok:
        v.failures.append(f'{a.compare} is not a cold record of this check: it must hold two cold turns, each with its '
                          'request hash, reply text and generated-token hash')
        return None
    if doc.get('prompt_tokens') != a.prompt_tokens:
        v.failures.append(f'{a.compare} was recorded with --prompt-tokens {doc.get("prompt_tokens")}, this run asks '
                          f'{a.prompt_tokens}; compare with the recorded size')
        return None
    if a.retention:
        for t in (*turns, *doc['repeat_turns']):
            clean = measurements(t.get('completion'), t.get('decode_s'), t.get('decode_tps'), t.get('drafts'), t)
            if not measured_fully(clean) or not counted(t):
                v.failures.append(f'{a.compare} holds a cold turn without decode or draft telemetry; record it again')
                return None
            t.update(clean, prefill=_timing(t.get('prefill')))
    return doc


def evictions(samples):
    """The requests after which this run saw `evicted` rise (by PHASES index); None when a sample is missing.
    Samples run before and after each request, so a rise at sample i is seen after request (i-1)//2."""
    if any(s is None for s in samples) or len(samples) < 2:
        return None
    return sorted({(i - 1) // 2 for i in range(1, len(samples)) if samples[i]['evicted'] > samples[i - 1]['evicted']})


def compare(a, v):
    """Cache on, a fresh server. Prime, resume, pressure, replay: the recorded reply each time, and an eviction seen
    (--retention: instead the budget asked for, a hit the store counted, and every request's decode measured)."""
    cold = load_record(a, v)
    if cold is None:
        return None
    messages, secret, measured = opening(a.prompt_tokens)
    if secret != cold['secret']:
        v.failures.append("this build's passphrase differs from the recorded one; record the cold side again")
        return None
    turns = cold['turns']
    # The follow-up is rebuilt from the record's own saved history and checked against the request hash the record
    # keeps for it, before anything is sent: a record whose reply text drifted is not the conversation measured.
    rebuilt = follow_up(messages, turns[0]['text'])
    if body_hash(client.chat_body(rebuilt, **SETTINGS)) != turns[1]['request']:
        v.failures.append(f'{a.compare}: its saved turn-0 reply no longer builds the recorded follow-up (the request '
                          'hash differs): the record was edited, truncated or rewritten. Record the cold side again.')
        return None
    if body_hash(client.chat_body(messages, **SETTINGS)) != turns[0]['request']:
        v.failures.append('prime: the request differs from the recorded one; no conversation sent')
        return None
    if any(any(again.get(k) != val for k, val in repeat_evidence(t).items())
           for t, again in zip(turns, cold['repeat_turns'])):
        v.failures.append('recorded cold repeats disagree; record the cold side again')
        return None
    samples, rows = [], []
    receipt = {'kind': RETENTION_KIND if a.retention else KIND, 'prompt_tokens': a.prompt_tokens,
               'sized_with_tokenizer': measured, 'turns': []}

    def step(name, sent, before=None):
        if before is None:
            before = sample(v)
        row = ask(sent)
        row.update(before=before, after=sample(v))
        samples.extend((row['before'], row['after']))
        show(name, row)
        receipt['turns'].append({'name': name, **{k: row[k] for k in ROW_FIELDS + SPEED_FIELDS}})
        rows.append(row)

    first_sample = sample(v)  # before any long request: a server whose counters cannot be read cannot be judged
    if first_sample is None:
        return None
    receipt['budget_bytes'] = first_sample['budget_bytes']
    if not receipt['budget_bytes']:
        v.failures.append("the server's prompt cache has no budget (PROMPT_CACHE_GIB=0); no pressure sent")
        return None
    if a.retention:
        # Don't label a clipped budget with the requested size.
        receipt.update(expected_cache_gib=a.expected_cache_gib, expected_budget_bytes=a.expected_cache_gib * GIB)
        if receipt['budget_bytes'] != receipt['expected_budget_bytes']:
            v.failures.append(f"the server's prompt-cache budget is {receipt['budget_bytes']} bytes, not the "
                              f"{receipt['expected_budget_bytes']} bytes of {a.expected_cache_gib} GiB asked for: this "
                              f"is not that budget's run (relaunch it with PROMPT_CACHE_GIB={a.expected_cache_gib})")
            return receipt
    squeeze, pressure_tokens = pressure(client.window())
    receipt['pressure_tokens'] = pressure_tokens
    step(PHASES[0], messages, first_sample)
    step(PHASES[1], rebuilt)          # the record's follow-up, never one built from the prime's own reply
    step(PHASES[2], squeeze)
    step(PHASES[3], rebuilt)
    prime, first, stressed, replay = rows
    if v.count('pressure', stressed) and stressed['prompt'] - stressed['cached'] < pressure_tokens / 2:
        v.unchecked.append('pressure did not prefill even half of its intended unrelated prompt; '
                           'cache churn alone cannot verify this workload')

    v.request(PHASES[0], prime, turns[0])
    v.tokens(PHASES[0], prime, turns[0])
    for name, row in ((PHASES[1], first), (PHASES[3], replay)):
        v.request(name, row, turns[1])
        v.tokens(name, row, turns[1])
        if secret not in row['text'].lower():
            v.failures.append(f'{name}: the reply does not contain the passphrase')
    if v.count(PHASES[1], first) and first['cached'] < MIN_RESUMED * first['prompt']:
        v.failures.append(f'{PHASES[1]} resumed {first["cached"]} of {first["prompt"]} prompt tokens '
                          f'({first["cached"] / first["prompt"]:.1%}; need at least {MIN_RESUMED:.0%}): a few shared '
                          'opening tokens are not the long state')
    if v.count(PHASES[0], prime) and prime['cached'] and prime['cached'] >= MIN_RESUMED * prime['prompt']:
        v.unchecked.append(f'{PHASES[0]} resumed {prime["cached"]} of {prime["prompt"]} prompt tokens: this server was '
                       'not fresh, so the first follow-up may resume a state kept before this run')
    after = evictions(samples)
    # Retention reads every counter of the run, so each must only ever grow; the strict check reads two.
    cumulative = ('evicted', 'refused') + (('hits', 'misses', 'kept', 'failed') if a.retention else ())
    if after is not None and any(later[k] < earlier[k] for earlier, later in zip(samples, samples[1:]) for k in cumulative):
        v.unchecked.append('cache counters reset during the run; ' + ('no hit or eviction can be attributed'
                                                                      if a.retention else 'eviction attribution is unavailable'))
        after = None
    pressure_at = PHASES.index('pressure')
    # Global eviction activity alone proves nothing: an eviction before the pressure cannot have displaced the
    # conversation for this run, so the pressure itself must be seen to make states go.
    proved = after is not None and pressure_at in after
    receipt['eviction_seen_after'] = [PHASES[i] for i in after] if after is not None else None
    receipt['eviction_proven'] = proved
    if after is None:
        if a.retention:
            v.unchecked.append('the counters around the requests are incomplete: no hit or eviction of this run can '
                               'be shown')
        else:
            v.notes.append('the counters around the requests are incomplete, so no eviction can be shown')
    elif proved:
        rise = samples[6]['evicted'] - samples[4]['evicted']  # before pressure to before replay, not the entire run
        receipt['pressure_evictions'] = rise
        v.notes.append(f'pressure interval: {rise} global cache evictions; the counter does not identify a prefix')
    elif a.retention:
        v.notes.append(f'states went after {", ".join(PHASES[i] for i in after)}, but none after the pressure: the '
                       'replay was not displaced by it' if after else
                       'no state was evicted during this run: the replay measures reuse without displacement')
    elif after:
        v.unchecked.append(f'states went after {", ".join(PHASES[i] for i in after)}, but none after the pressure: the '
                           'replay did not test a prefix that the pressure had displaced (a larger --prompt-tokens or '
                           'a smaller PROMPT_CACHE_GIB)')
    else:
        v.unchecked.append('no eviction of this run was seen: every state stayed, so the replay did not test a prefix '
                           'that had left the cache (a larger --prompt-tokens or a smaller PROMPT_CACHE_GIB)')
    if v.count(PHASES[3], replay):
        share = replay['cached'] / replay['prompt']
        matches = all(replay[k] == turns[1][k] for k in ('request', 'prompt', 'text', 'finish', 'completion', 'reasoning_tokens', 'token_sha'))
        v.notes.append(f'{PHASES[3]} resumed {replay["cached"]} of {replay["prompt"]} prompt tokens ({share:.1%}) '
                       f'after pressure; matches cold: {matches}')
        receipt['replay'] = {'prompt': replay['prompt'], 'cached': replay['cached'], 'matches_cold': matches,
                             'resumed': round(share, 4), 'retained': share >= MIN_RESUMED}
    receipt['cache'] = []
    if all(s is not None for s in samples):
        for name, s in zip(PHASES, samples[0::2]):
            receipt['cache'].append({'before': name, **{k: s[k] for k in STATS_FIELDS}})
        receipt['cache'].append({'after': 'replay', **{k: samples[-1][k] for k in STATS_FIELDS}})
    if a.retention:
        retention(v, receipt, cold, rows)
    return receipt


def retention(v, receipt, cold, rows):
    """Compare completed token counts and report post-pressure reuse and decode without a speed threshold."""
    first, stressed, replay = rows[1:]
    if any(s is not None and s['budget_bytes'] != receipt['expected_budget_bytes']
           for row in rows for s in (row['before'], row['after'])):
        v.unchecked.append('the funded cache budget changed during the run')
    for name, row, turn in zip(PHASES, rows, receipt['turns']):
        if not measured_fully(row):
            lacking = ', '.join(k for k in SPEED_FIELDS if k != 'acceptance' and row[k] is None)
            v.unchecked.append(f'{name}: incomplete decode and draft telemetry ({lacking})')
        prompt, cached = rose(row, 'prompt_tokens_total'), rose(row, 'cached_tokens_total')
        turn.update(prompt_delta=prompt, cached_delta=cached)
        if prompt is None or cached is None or (prompt, cached) != (row['prompt'], row['cached']):
            v.unchecked.append(f'{name}: /stats completed token deltas ({prompt}, {cached}) do not verify this reply')
        # Refusals can be normal for this budget. Failed saves or restores make attribution unreliable.
        if rose(row, 'failed'):
            v.unchecked.append(f'{name}: the store counted a failed keep or restore across the request')
    receipt['first_hit'] = {'prompt': first['prompt'], 'cached': first['cached'], 'resumed': resumed(first)}
    receipt['pressure'] = {'prompt': stressed['prompt'], 'cached': stressed['cached'],
                           'prefilled': stressed['prompt'] - stressed['cached'] if counted(stressed) else None,
                           'evictions': rose(stressed, 'evicted'), 'refusals': rose(stressed, 'refused'),
                           'failures': rose(stressed, 'failed')}
    cold_speed = speed(cold['turns'][1]), speed(cold['repeat_turns'][1])
    receipt['follow_up_decode'] = {'cold': cold_speed[0], 'cold_repeat': cold_speed[1]}
    modes = {row['drafts'] for row in (*rows, *cold['turns'], *cold['repeat_turns'])}
    receipt['like_for_like'] = len(modes) == 1      # every reply and the cold record in one drafting mode
    if not receipt['like_for_like']:
        v.notes.append(f'drafts differ between this run and the cold record ({sorted(str(m) for m in modes)}): the '
                       'decode rates are not like for like (the token comparison is unaffected)')
    decode = receipt['follow_up_decode']
    for key, name, row in (('first_hit', PHASES[1], first), ('after_pressure', PHASES[3], replay)):
        s = speed(row)
        ratio = versus(s, cold_speed[0]) if receipt['like_for_like'] else None
        decode[key] = s | {'tps_vs_cold': ratio}
        comparison = f'{ratio:.2f}x the cold rate' if ratio is not None else 'no comparable cold rate'
        v.notes.append(f'{name}: {speed_text(s)}; {comparison}')
    if 'replay' in receipt:
        v.notes.append(f'reuse after pressure: {PHASES[3]} resumed {receipt["replay"]["resumed"]:.1%} of its prompt; '
                       f'retained: {receipt["replay"]["retained"]}')
    v.notes.append(f'the same follow-up cold: {speed_text(decode["cold"])}; '
                   f'sent again: {speed_text(decode["cold_repeat"])}')
    v.notes.append('decode rates are measured for the record: no verdict reads a speed')


def main(a):
    """`--long --record FILE`, or `--long --compare FILE [--receipt PATH] [--retention --expected-cache-gib N]`;
    the exit code is client.py's."""
    v = Verdict()
    running, waiting = client.load_counts(client.load_status())
    if a.retention and running and not waiting:
        # The launcher's smoke request can still be releasing its lane after returning HTTP 200.
        until = time.monotonic() + 1
        while running and not waiting and time.monotonic() < until:
            time.sleep(0.1)
            running, waiting = client.load_counts(client.load_status(timeout=2))
    if running or waiting:
        raise client.ApiError(f'long cache check requires a dedicated idle server (running {running}, waiting {waiting})')
    try:
        receipt = record(a, v) if a.record else compare(a, v)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # the exception's text can quote a reply or a record: name its kind and the file, never what it says
        where = f'the cold record {a.compare}' if a.compare else 'a reply'
        raise client.ApiError(f'long cache parity: {type(exc).__name__} while reading {where}') from None
    if receipt and a.receipt and not a.record:
        receipt['verdict'] = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')[v.status]
        write_receipt(a.receipt, receipt)
        print(f'receipt written to {a.receipt}')
    for line in v.failures:
        print('FAIL:', line)
    for line in v.unchecked:
        print('UNCHECKED:', line)
    for line in v.notes:
        print('note:', line)
    print(f'cache_parity --long: {("PASS", "FAIL", "CANNOT RUN", "UNCHECKED")[v.status]}')
    return v.status
