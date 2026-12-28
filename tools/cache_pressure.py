#!/usr/bin/env python3
"""Long agents on two API keys keep their prompt states through another client's cold prompts: what is kept, and at
what cost.

  tools/cache_pressure.py --lanes 4 --prompt-tokens 48000 --pressure-tokens 120000 --rounds 3 --record work/cp-cold.json
      on a dedicated, idle, loopback server with PROMPT_CACHE_GIB=0
  tools/cache_pressure.py --lanes 4 --prompt-tokens 48000 --pressure-tokens 120000 --rounds 3 \
      --cache-gib 16 --compare work/cp-cold.json --receipt work/cp-warm-16.json
      on a fresh, idle, keyed loopback server with that budget, at least --lanes lanes, started with
      CACHE_SALT_PER_KEY=1 DASHBOARD=1

API_URL (loopback) as in client.py. API_KEY and SECOND_API_KEY are two different server keys, read from the
environment only: the command line never carries them, and neither reaches the terminal or a receipt. Lane i uses
API_KEY when i is even and SECOND_API_KEY when odd; the noisy client uses SECOND_API_KEY. Each request selects its
key through client.using_key (a context variable), so a worker never changes another worker's environment.

The program is written here, so every request is the same bytes on every server: a stable system block (the tool
definitions and a fixed text of about an eighth of --prompt-tokens) shared by every agent on a key, then each
lane's own long synthetic history (repository notes, a file with an access code), then turns with written replies.
No tool is offered to anything but the model and none is run. The tool sends no `cache_salt`: with the cache off a
server takes none, and with it on the partition is the API key.
  prime/k      one complete immutable system and tools exchange on each key
  open/i       every lane's opening at once, extending the primed exchange
  shared/k     a new short conversation under key k that begins with the same system block; template/k is the same
               question after a different system message: what the block adds beyond the template is their difference
  follow/i/1   every lane's first follow-up at once, before any pressure: hot
  salt/*       lane 0's first follow-up again under API_KEY, under SECOND_API_KEY, under API_KEY again
  noise/r      rounds 1..--rounds: every lane's next follow-up at once with one unrelated cold prompt of
               --pressure-tokens from the noisy client
  replay/i     each lane's last follow-up again, after every noisy prompt

--record (cache off) passes when no reply reused a token, every reply is greedy, complete, hashed, and the first
follow-up names the lane's own access code and no other lane's.
--compare passes when the server funded exactly --cache-gib; every request and reply equals the recorded one
(request, prompt size, generated tokens, text, tool calls, finish, completion count, sampling and drafting mode);
the same-key follow-ups resume at least 90% before any pressure and the same bytes under the other key resume
no private history; the shared block resumes at least 80% of its size beyond the template; and every burst filled the lanes.
What survives the noise is measured, never required: each round reports how many lanes still resumed 90% and what
each lost, the last line names it, and a wrong reply after pressure is still a failure. A counter, hash or count the
server does not give is UNCHECKED (exit 3), never a pass and never invented.

Reported: per request prompt and cached tokens, the share resumed, prefill seconds, time to first token and
end-to-end seconds; per burst wall time, aggregate output tokens a second, peak running and waiting, first-token and
end-to-end p50/p95, the slowest lane's rate over the fastest's, and the noisy prompt's time including its queue wait;
the prompt-cache reason counters of /metrics around each request sent alone and around each burst; /stats store
changes; the minimum host MemAvailable from before the first request. Exit codes as client.py: 0 pass, 1 mismatch,
2 could not run, 3 could not be verified.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import agent_cache as ac
import cache_long
import cache_parity
import client
from mixed_load import distribution, idle
from receipts import write_receipt

KIND, RECEIPT_KIND = 'cache-pressure-v1', 'cache-pressure-receipt-v1'
SETTINGS = {'thinking': False, 'temperature': 0.0, 'seed': 4321}
MAX_TOKENS, NOISE_REPLY = 64, 8           # allow short answers to reach natural EOS
MIN_RESUMED = 0.9                         # of its prompt, on a hot follow-up
MIN_SHARED = 0.8                          # of the shared block, beyond what the template alone resumes
COLD_SLACK = 32                           # tokens the other key may resume past the block (a re-rendered boundary)
MIN_BLOCK = 1024                          # tokens: below this a shared block proves nothing beyond a template
OVERHEAD = 1024                           # tools, the written tool results and chat markup an opening holds besides
                                          # its system block and notes
GIB = 1 << 30
INTERVAL = 0.1                            # seconds between /v1/load samples while a burst runs
MEM_INTERVAL = 0.25                       # seconds between MemAvailable samples
EVIDENCE = ('request', 'prompt', 'completion', 'finish', 'token_sha', 'text_sha256', 'calls_sha256', 'sampling', 'drafts')
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')
FINISHES = ('stop', 'length', 'tool_calls', 'content_filter')
CODE_WORDS = ('AMBER', 'BIRCH', 'CEDAR', 'DUNES', 'ELDER', 'FEN', 'GRANITE', 'HOLLIS')
NEEDLE = 'State the access code printed in the file you read first. Reply with the code only.'
READY = 'Reply with the single word READY.'
KINDS = ('prime', 'opening', 'hot', 'follow', 'replay', 'shared', 'template', 'salt', 'noise')
EXPECTS = ('fresh', 'reuse', 'cold', 'benefit', 'any')
TURNS = (('Summarize your task in one short sentence.', 'The task is to audit one module of the service.'),
         ('What is the next step? One short sentence.', 'The next step is to run the module tests.'),
         ('Name the module you are auditing. One word only.', 'The module is named in the task.'),
         ('Is the access code a word or a number? One word only.', 'The access code is a word and a number.'))


# ---- the fixed program ----

def program(lanes, prompt_tokens, pressure_tokens, rounds, cpt):
    """Every request of the run, in order. `key` is 0 (API_KEY) or 1 (SECOND_API_KEY); `expect` is how a warm reply
    is judged: fresh (nothing resumed on a fresh server), reuse (at least MIN_RESUMED), cold (nothing under another
    key), benefit (the shared block, judged with its control), any (reported only)."""
    shared = max(MIN_BLOCK + 256, prompt_tokens // 8)
    system = {'role': 'system', 'content': ac.SYSTEM + '\n' + ac.prose(shared - 200, 7177, cpt)}
    tools = ac.tool_list(cpt)
    primer = [system, ac.user(READY)]
    prefix = primer + [ac.said('READY')]
    codes = [f'{CODE_WORDS[lane % len(CODE_WORDS)]}-{40 + lane}' for lane in range(lanes)]
    p = []
    for lane in range(lanes):
        module = ac.MODULES[lane % len(ac.MODULES)]
        notes = ac.prose(max(prompt_tokens - shared - OVERHEAD, 256), 7101 + 13 * lane, cpt)
        base = prefix + [ac.user(f'Task: audit the {module} module of the Harbor service. Repository notes:\n\n' + notes +
                                f'\n\nStart by reading src/harbor/{module}.py.'),
                ac.said('Reading the module first.', ac.call(f'c{lane}1', 'read_file', {'path': f'src/harbor/{module}.py'})),
                ac.result(f'c{lane}1', 'read_file', ac.code_lines(7100 + 13 * lane, 45) + f'\n# build access code: {codes[lane]}\n')]
        step = lambda label, kind, expect, messages: {  # noqa: E731
            'label': label, 'kind': kind, 'lane': lane, 'key': lane % 2, 'expect': expect, 'messages': messages,
            'tools': tools, 'max_tokens': MAX_TOKENS, 'code': codes[lane]}
        opening = base + [ac.user(READY)]
        p.append(step(f'open/{lane}', 'opening', 'fresh', opening))
        history = opening + [ac.said('READY'), ac.user(NEEDLE)]
        p.append(step(f'follow/{lane}/1', 'hot', 'reuse', history))
        previous = codes[lane]
        for turn in range(2, rounds + 2):
            question, answer = TURNS[(turn - 2) % len(TURNS)]
            history = history + [ac.said(previous), ac.user(question)]
            previous = answer
            p.append(step(f'follow/{lane}/{turn}', 'follow', 'any', history))
        p.append(step(f'replay/{lane}', 'replay', 'any', history))
    probe = prefix + [ac.user('Reply with the single word ACK.')]
    for key in (0, 1):
        short = {'role': 'system', 'content': 'You are a terse assistant.\n' + ac.prose(64, 7193, cpt)}
        for kind, expect, messages in (('prime', 'fresh', primer), ('shared', 'benefit', probe),
                                       ('template', 'any', [short, *probe[1:]])):
            p.append({'label': f'{kind}/{key}', 'kind': kind, 'lane': None, 'key': key, 'expect': expect,
                      'messages': messages, 'tools': tools, 'max_tokens': MAX_TOKENS, 'code': None})
    warm = next(t for t in p if t['label'] == 'follow/0/1')
    for label, key, expect in (('salt/own-key', 0, 'reuse'), ('salt/other-key', 1, 'cold'), ('salt/own-key-again', 0, 'reuse')):
        p.append({**warm, 'label': label, 'kind': 'salt', 'key': key, 'expect': expect})
    for r in range(1, rounds + 1):
        p.append({'label': f'noise/{r}', 'kind': 'noise', 'lane': None, 'key': 1, 'expect': 'any', 'code': None,
                  'messages': [ac.user('Below is an unrelated field log.\n\n' + ac.prose(max(pressure_tokens - 64, 16),
                                                                                           7301 + r, cpt) +
                                       '\n\nReply with the single word OK.')],
                  'tools': None, 'max_tokens': NOISE_REPLY})
    for t in p:
        if t['code']:
            t['others'] = [c for c in codes if c != t['code']]
    return p


def phases(plan, lanes, rounds):
    """The steps in the order they are sent: (name, the steps released together). One step is sent alone."""
    by = {t['label']: t for t in plan}
    out = [(f'prime/{k}', [by[f'prime/{k}']]) for k in (0, 1)]
    for key in (0, 1):
        out += [(f'shared/{key}', [by[f'shared/{key}']]), (f'template/{key}', [by[f'template/{key}']])]
    out.append(('opening', [by[f'open/{lane}'] for lane in range(lanes)]))
    out.append(('hot', [by[f'follow/{lane}/1'] for lane in range(lanes)]))
    for name in ('salt/own-key', 'salt/other-key', 'salt/own-key-again'):
        out.append((name, [by[name]]))
    for r in range(1, rounds + 1):
        out.append((f'noise_{r}', [by[f'follow/{lane}/{r + 1}'] for lane in range(lanes)] + [by[f'noise/{r}']]))
    out.append(('replay', [by[f'replay/{lane}'] for lane in range(lanes)]))
    return out


# ---- evidence ----

def ask(step, keys, lone):
    """One request as sent and as answered; the reply text stays in memory for its hashes only. `lone`: the request
    is the only one in flight, so the /metrics counters around it are its own."""
    body = client.chat_body(step['messages'], step['max_tokens'], tools=step['tools'], **SETTINGS)
    request = cache_long.body_hash(body)
    before = ac.reasons(ac.metrics_text()) if lone else None
    t0 = time.perf_counter()
    with client.using_key(keys[step['key']]):
        r = client._parse_whole(client.post_json('/v1/chat/completions', body, 1800))
    e2e = time.perf_counter() - t0
    after = ac.reasons(ac.metrics_text()) if lone else None
    tf = r.tensorfold if isinstance(r.tensorfold, dict) else {}
    prompt, cached, completion = r.prompt_tokens, r.cached_tokens, r.usage.get('completion_tokens')
    text = r.content.upper()
    codes = [step['code']] if step['kind'] in ('hot', 'salt') else []
    row = {'label': step['label'], 'kind': step['kind'], 'lane': step['lane'], 'key': step['key'], 'expect': step['expect'],
           'request': request, 'prompt': prompt if type(prompt) is int else None,
           'cached': cached if type(cached) is int else None,
           'completion': completion if type(completion) is int else None,
           'finish': r.finish_reason if r.finish_reason in FINISHES else None,
           'token_sha': r.token_sha if re.fullmatch('[0-9a-fA-F]{1,64}', r.token_sha or '') else None,
           'text_sha256': hashlib.sha256(r.content.encode()).hexdigest(), 'calls_sha256': ac.calls_hash(r, step['tools']),
           'blank': not r.tool_calls and not r.content.strip() or client.degenerate(r.content),
           'sampling': tf.get('sampling') if tf.get('sampling') in ('exact', 'greedy') else None,
           'drafts': tf.get('drafts') if type(tf.get('drafts')) is bool else None,
           'prefill': cache_long._timing(r.prefill_seconds), 'ttft': cache_long._timing(tf.get('time_to_first_token')),
           'e2e_s': round(e2e, 3), 'why': ac.why_of(tf.get('prompt_cache'))}
    if bool(r.tool_calls) != (row['finish'] == 'tool_calls'):
        row['calls_sha256'] = None
    if lone:
        row.update(lookups=ac.difference(before['lookups'], after['lookups']), lost=ac.difference(before['lost'], after['lost']))
    row['resumed'] = cache_long.resumed(row)
    row['code_found'] = all(code in text for code in codes) if codes else None
    row['other_code'] = step['kind'] in ('hot', 'salt') and any(code in text for code in step.get('others') or ())
    return row


def show(row):
    share = f'{row["resumed"]:.1%}' if row['resumed'] is not None else 'not reported'
    secs = lambda x: f'{x:.2f} s' if x is not None else 'n/a'   # noqa: E731
    print(f'{row["label"]} ({row["kind"]}, key {row["key"]}): prompt={row["prompt"]} cached={row["cached"]} '
          f'resumed={share} prefill={secs(row["prefill"])} ttft={secs(row["ttft"])} e2e={secs(row["e2e_s"])} '
          f'finish={row["finish"]} completion={row["completion"]} tokens={row["token_sha"]} '
          f'answer={row["text_sha256"][:12]} sampling={row["sampling"]} drafts={row["drafts"]}'
          + (f' lookups+={row["lookups"]} lost+={row["lost"]}' if 'lookups' in row else ''), flush=True)


def burst(name, steps, keys, server_lanes, v, warm):
    """Send every step at once, each from a worker under its own key; sample /v1/load while they run. Every time is
    seconds from the release of the burst, which starts on an idle server."""
    gate = threading.Barrier(len(steps) + 1)
    released = threading.Event()

    def one(step):
        gate.wait(30)
        released.wait(30)
        row = ask(step, keys, False)
        return row, time.perf_counter() - t0
    t0 = 0.0
    before = cache_long.sample(v) if warm else None
    counters = ac.reasons(ac.metrics_text()) if warm else None
    with ThreadPoolExecutor(len(steps)) as pool:
        futures = [pool.submit(one, step) for step in steps]
        gate.wait(30)
        t0 = time.perf_counter()
        released.set()
        samples, errors = [], 0
        while not all(f.done() for f in futures):
            try:
                samples.append(client.load_counts(client.load_status(timeout=2)))
            except client.ApiError:
                errors += 1
            wait(futures, timeout=INTERVAL)
        rows = [f.result() for f in futures]
    for row, ended in rows:
        row['ended_s'] = round(ended, 3)
    wall = max(ended for _, ended in rows)
    # A short hit may finish before the handler and queue counters are refreshed.
    drain_s = idle()
    after = cache_long.sample(v) if warm else None
    end = ac.reasons(ac.metrics_text()) if warm else None
    rates = [r['completion'] / r['e2e_s'] for r, _ in rows if r['kind'] != 'noise' and r['completion'] and r['e2e_s'] > 0]
    peak = max((a for a, _ in samples), default=None)
    want = min(len(steps), server_lanes)
    if peak is None:
        v.unchecked.append(f'{name}: no /v1/load running-count sample within the burst')
    elif peak != want:
        v.failures.append(f'{name}: observed peak running {peak}, not {want} (waiting peaked at '
                          f'{max((w for _, w in samples), default=None)}): the burst was not simultaneous')
    total = sum(r['completion'] or 0 for r, _ in rows)
    summary = {'name': name, 'jobs': len(steps), 'wall_s': round(wall, 3), 'peak_running': peak, 'drain_s': drain_s,
               'peak_waiting': max((w for _, w in samples), default=None),
               'load_samples': len(samples), 'load_sample_errors': errors,
               'aggregate_tps': round(total / wall, 2) if wall > 0 and total else None,
               'ttft_s': distribution(r['ttft'] for r, _ in rows if r['kind'] != 'noise'),
               'e2e_s': distribution(r['e2e_s'] for r, _ in rows if r['kind'] != 'noise'),
               'fairness': round(min(rates) / max(rates), 4) if rates else None,
               'noise_e2e_s': {r['label']: r['e2e_s'] for r, _ in rows if r['kind'] == 'noise'}}
    print(f'burst {name}: {len(steps)} requests in {summary["wall_s"]} s, {summary["aggregate_tps"]} aggregate '
          f'output tok/s, peak running {peak}, waiting {summary["peak_waiting"]}; e2e p50/p95 '
          f'{pct_of(summary["e2e_s"], "p50")}/{pct_of(summary["e2e_s"], "p95")} s, fairness {summary["fairness"]}',
          flush=True)
    return [row for row, _ in rows], summary, (before, after, counters, end)


def pct_of(d, key):
    return f'{d[key]:.2f}' if d else 'n/a'


# ---- judgement ----

def judge(v, row, cold, warm, pressure_tokens=0, block=None):
    """One reply against what the run needs; `cold` is the recorded row a warm reply must equal (None while
    recording). `block`: the shared system block's size under the other key, which that key keeps by itself."""
    label = f'{row["label"]} ({row["kind"]})'
    if row['blank']:
        v.failures.append(f'{label}: empty or degenerate reply')
    if row['calls_sha256'] is None:
        v.failures.append(f'{label}: tool calls do not match the offered schemas or finish reason')
    row['matches_cold'] = True
    counted = v.count(label, row)
    for field in EVIDENCE:
        if row[field] is None:
            v.unchecked.append(f'{label}: missing {field}')
        elif cold is not None and row[field] != cold[field]:
            v.failures.append(f'{label}: {field} differs from the cold reply')
            row['matches_cold'] = False
    if row['sampling'] not in (None, 'greedy'):
        v.failures.append(f'{label}: expected greedy decoding')
    limit = NOISE_REPLY if row['kind'] == 'noise' else MAX_TOKENS
    if row['completion'] is not None and not 0 < row['completion'] <= limit:
        v.failures.append(f'{label}: invalid completion count')
    if not warm:
        if row['finish'] not in ('stop', 'tool_calls'):
            v.failures.append(f'{label}: finish {row["finish"]!r}, expected a complete answer or tool call')
        if counted and row['cached'] != 0:
            v.failures.append(f'{label}: {row["cached"]} cached tokens on a cache-off server (PROMPT_CACHE_GIB=0)')
    elif counted:
        need = MIN_RESUMED * row['prompt']
        if row['expect'] == 'reuse' and row['cached'] < need:
            v.failures.append(f'{label}: resumed {row["cached"]} of {row["prompt"]} prompt tokens '
                              f'({row["cached"] / row["prompt"]:.1%}; need at least {MIN_RESUMED:.0%})')
        elif row['cached'] >= need and row['expect'] == 'fresh':
            v.unchecked.append(f'{label}: resumed {row["cached"]} of {row["prompt"]} prompt tokens: this server was '
                               'not fresh')
        elif row['expect'] == 'cold' and block is not None:
            # The other key also has the shared exchange, never this lane's private history.
            row['cold_at_most'] = block + COLD_SLACK
            if row['cached'] > row['cold_at_most']:
                v.failures.append(f'{label}: the same request under the other key resumed {row["cached"]} of '
                              f'{row["prompt"]} prompt tokens, more than the {row["cold_at_most"]} of the shared '
                              'block it keeps itself: the keys share prompt states (start the server with '
                              '--cache-salt-per-key)')
        elif row['expect'] == 'cold' and block is None:
            v.unchecked.append(f'{label}: the shared block was not measured, so the other key\'s reuse cannot be '
                               'judged')
    if warm and row['kind'] == 'noise' and counted and row['prompt'] - row['cached'] < pressure_tokens / 2:
        v.unchecked.append(f'{label}: the noisy prompt did not prefill even half of its intended unrelated prompt; '
                           'cache churn alone cannot verify this workload')
    if row['why'] is not None:
        w = row['why']
        if None in w.values():
            row['why'] = None
            v.unchecked.append(f'{label}: malformed tensorfold.prompt_cache')
        elif row['cached'] is not None and w['resumed'] != row['cached']:
            v.unchecked.append(f'{label}: tensorfold.prompt_cache resumed {w["resumed"]}, usage says {row["cached"]}')
        elif warm and ((row.get('lookups') is not None and row['lookups'].get(w['reason'], 0) < 1)
                       or (row.get('lost') is not None and row['lost'].get(w['reason'], 0) < w['lost'])):
            # only a funded store runs lookups; a cache-off server counts none, so there is nothing to agree with
            v.unchecked.append(f'{label}: the reply\'s reason does not agree with the /metrics counters around it')
    if row['kind'] in ('hot', 'salt') and row['code_found'] is False:
        v.failures.append(f'{label}: the reply does not contain its access code')
    if row['kind'] in ('hot', 'salt') and row['other_code']:
        v.failures.append(f'{label}: the reply names another lane\'s access code')


def retained(row):
    """Whether a lane still resumed MIN_RESUMED of its prompt; None when the counts do not say."""
    return row['resumed'] >= MIN_RESUMED if row['resumed'] is not None else None


def keep(rows, noise_tokens, evictions):
    """What one burst kept: per lane the share resumed, and how many lanes still resume 90%."""
    lanes = [{'lane': r['lane'], 'prompt': r['prompt'], 'cached': r['cached'], 'resumed': r['resumed'],
              'kept': retained(r), 'matches_cold': r['matches_cold']} for r in rows]
    return {'noise_tokens_before': noise_tokens, 'evictions': evictions, 'lanes': lanes,
            'retained': sum(k is True for k in (l['kept'] for l in lanes)),
            'unknown': sum(k is None for k in (l['kept'] for l in lanes)), 'lanes_total': len(lanes)}


class Memory(threading.Thread):
    """The lowest host MemAvailable of the run, read from /proc/meminfo every MEM_INTERVAL seconds."""

    def __init__(self):
        super().__init__(daemon=True)
        self.halt, self.low, self.samples, self.errors, self.first = threading.Event(), None, 0, 0, None

    def once(self):
        try:
            with open('/proc/meminfo') as f:
                kb = next(int(line.split()[1]) for line in f if line.startswith('MemAvailable:'))
        except (OSError, ValueError, StopIteration):
            self.errors += 1
            return
        self.first = kb if self.first is None else self.first
        self.low = min(kb, self.low or kb)
        self.samples += 1

    def run(self):
        while not self.halt.wait(MEM_INTERVAL):
            self.once()

    def finish(self, v):
        self.halt.set()
        self.join()
        self.once()
        if self.low is None:
            v.unchecked.append('could not read MemAvailable from /proc/meminfo: the minimum host memory is unknown')
            return None
        if self.errors:
            v.notes.append(f'{self.errors} MemAvailable samples could not be read')
        return {'min_available_gib': round(self.low / (1 << 20), 3), 'first_available_gib': round(self.first / (1 << 20), 3),
                'samples': self.samples}


# ---- the run ----

def keys_of():
    """Two different server keys from the environment, each accepted by the server; their text never leaves here."""
    first, second = os.environ.get('API_KEY'), os.environ.get('SECOND_API_KEY')
    if not first or not second:
        raise client.ApiError('set API_KEY and SECOND_API_KEY in the environment: two of the server\'s keys are needed, '
                              'and the command line never carries them')
    if first == second:
        raise client.ApiError('SECOND_API_KEY must be another of the server\'s keys than API_KEY')
    try:
        client.get_json('/v1/models', timeout=30)
        with client.using_key(second):
            client.get_json('/v1/models', timeout=30)
    except client.ApiError:
        raise client.ApiError('a key was not accepted by the server') from None
    return first, second


def run(plan, order, keys, server_lanes, v, warm):
    """Send the program: each burst released together on an idle server, each other step alone. (rows in program order,
    bursts, lookups and lost-token counter totals of each burst)."""
    rows, bursts, counters = {}, [], {}
    for name, steps in order:
        if len(steps) == 1:
            row = ask(steps[0], keys, warm)
            idle()
            show(row)
            rows[steps[0]['label']] = row
            continue
        got, summary, (before, after, start, end) = burst(name, steps, keys, server_lanes, v, warm)
        for row in got:
            show(row)
            rows[row['label']] = row
        if warm:
            summary['store'] = store_delta(before, after, v)
            counters[name] = {k: ac.difference(start[k], end[k]) for k in ('lookups', 'lost')}
            bursts.append(summary)
    return rows, bursts, counters


def store_delta(before, after, v):
    """/stats store counters that rose across one phase (None when a sample beside it could not be read)."""
    if before is None or after is None:
        return None
    out = {}
    for k in ('evicted', 'refused', 'failed', 'hits', 'misses', 'kept'):
        if before.get(k) is None or after.get(k) is None:
            return None
        if after[k] < before[k]:
            v.unchecked.append(f'/stats {k} counter fell during the run')
        out[k] = max(after[k] - before[k], 0)
    out['states'] = after.get('states')
    return out


def block_sizes(rows):
    """{key: the shared system block's size in tokens}: each probe's prompt less its control's (the two differ only
    in the system message). A key whose counts are missing is left out."""
    out = {}
    for label, row in rows.items():
        if row['kind'] == 'shared' and cache_long.counted(row) and cache_long.counted(rows[f'template/{row["key"]}']):
            out[str(row['key'])] = row['prompt'] - rows[f'template/{row["key"]}']['prompt']
    return out


def shared_block(rows, v):
    """What the shared system block adds beyond the template, for each key: its benefit is the probe's resumed tokens
    less the control's."""
    sizes, out = block_sizes(rows), {'block_tokens': None, 'benefit': {}, 'probes': {}}
    for label, row in rows.items():
        if row['kind'] != 'shared':
            continue
        key = str(row['key'])
        control = rows[f'template/{key}']
        if key not in sizes:
            v.unchecked.append(f'{label}: the block cannot be measured without prompt and cached-token counts')
            continue
        block = sizes[key]
        benefit = row['cached'] - control['cached']
        out['block_tokens'] = block
        if block < MIN_BLOCK:
            v.failures.append(f'{label}: the shared system block measures only {block} tokens: too small to show a '
                              'benefit beyond the template (raise --prompt-tokens)')
        elif benefit < MIN_SHARED * block:
            v.failures.append(f'{label}: the shared system block resumed {benefit} of {block} tokens beyond the '
                              f'template ({benefit / block:.1%}; need at least {MIN_SHARED:.0%}): a new conversation '
                              'under the same key does not resume the block other agents kept')
        out['benefit'][key] = benefit
        out['probes'][key] = {'probe': {k: row[k] for k in ('prompt', 'cached', 'resumed')},
                              'control': {k: control[k] for k in ('prompt', 'cached', 'resumed')}}
    return out


def salt_rows(rows, v):
    """API_KEY again, SECOND_API_KEY, API_KEY again: one namespace a key, so the other key resumes no more than the
    shared block it keeps itself."""
    again, other, repeat = (rows[k] for k in ('salt/own-key', 'salt/other-key', 'salt/own-key-again'))
    out = {'own': again['resumed'], 'own_cached': again['cached'], 'other': other['resumed'], 'other_cached': other['cached'],
           'other_at_most': other.get('cold_at_most'), 'again': repeat['resumed'], 'again_cached': repeat['cached']}
    v.notes.append(f'salt: own key resumed {share(again)}, other key {other["cached"]} of {other["prompt"]} tokens '
                   f'(at most {other.get("cold_at_most")} of the shared block), own key again {share(repeat)}')
    return out


def share(row):
    return f'{row["resumed"]:.1%}' if row['resumed'] is not None else 'not reported'


def identity():
    return {'model': client._one_line(client.model_id()), 'engine_version': client.server_version(), 'window': client.window()}


def sized(rows, prompt_tokens, pressure_tokens, v):
    """The openings and the noisy prompts are near their nominal sizes; a server that counts this text oddly sizes
    no prompt."""
    for kind, want in (('opening', prompt_tokens), ('noise', pressure_tokens)):
        prompts = [t for t in rows.values() if t['kind'] == kind and t['prompt'] is not None]
        if prompts and not all(want / 2 <= t['prompt'] <= 2 * want for t in prompts):
            v.unchecked.append(f'{kind} prompts measure {min(t["prompt"] for t in prompts)} to '
                               f'{max(t["prompt"] for t in prompts)} tokens, not about {want}')


def public(row):
    """A row as it is kept: no reply text, and the reply's own reason only when the server gave a whole one."""
    out = {k: val for k, val in row.items() if k not in ('code_found', 'other_code')}
    out['has_code'] = row['code_found']
    return out


def record(a, v, keys, load):
    """Cache off. The program goes out once; every reply is the reference the warm run must repeat."""
    budget = cache_parity.funded()
    if budget is None:
        v.unchecked.append('server did not confirm its cache budget')
        return None
    if budget != 0:
        v.failures.append('cold recording needs PROMPT_CACHE_GIB=0')
        return None
    if load['lanes'] < a.lanes:
        raise client.ApiError(f'--lanes {a.lanes} needs a server with at least {a.lanes} lanes')
    cpt, measured = client.calibrate(client.sentence, 17)
    if not measured or not 0 < cpt <= cache_long.MAX_CHARS_PER_TOKEN:
        raise client.ApiError('cache_pressure needs the server tokenizer to size the workload')
    plan = program(a.lanes, a.prompt_tokens, a.pressure_tokens, a.rounds, cpt)
    rows, _, _ = run(plan, phases(plan, a.lanes, a.rounds), keys, load['lanes'], v, False)
    again = {'salt/own-key': 'follow/0/1', 'salt/other-key': 'follow/0/1', 'salt/own-key-again': 'follow/0/1',
             **{f'replay/{lane}': f'follow/{lane}/{a.rounds + 1}' for lane in range(a.lanes)}}
    for t in plan:
        judge(v, rows[t['label']], rows[again[t['label']]] if t['label'] in again else None, False)
    if cache_parity.funded() != 0:
        v.unchecked.append('cache budget changed during the cold run')
    doc = {'kind': KIND, 'verdict': OUTCOME[v.status], **identity(), 'budget_bytes': budget, 'lanes': load['lanes'],
           'agents': a.lanes, 'prompt_tokens': a.prompt_tokens, 'pressure_tokens': a.pressure_tokens,
           'rounds': a.rounds, 'chars_per_token': cpt, 'sized_with_tokenizer': measured, 'settings': SETTINGS,
           'max_tokens': MAX_TOKENS, 'turns': [public(rows[t['label']]) for t in plan],
           'failures': v.failures, 'unchecked': v.unchecked, 'notes': v.notes}
    sized(rows, a.prompt_tokens, a.pressure_tokens, v)
    return doc


def valid(row):
    return (isinstance(row, dict) and isinstance(row.get('label'), str) and row.get('kind') in KINDS
            and row.get('expect') in EXPECTS and type(row.get('key')) is int and row['key'] in (0, 1)
            and all(k in row for k in EVIDENCE) and cache_long.counted(row) and row['cached'] == 0
            and row.get('finish') in ('stop', 'tool_calls') and row.get('sampling') == 'greedy'
            and isinstance(row.get('calls_sha256'), str) and re.fullmatch('[0-9a-f]{64}', row['calls_sha256'])
            and type(row.get('drafts')) is bool and row.get('blank') is False
            and type(row.get('completion')) is int and 0 < row['completion'] <= MAX_TOKENS
            and isinstance(row['token_sha'], str) and re.fullmatch('[0-9a-fA-F]{1,64}', row['token_sha'])
            and isinstance(row['text_sha256'], str) and re.fullmatch('[0-9a-f]{64}', row['text_sha256'])
            and row.get('has_code') is not False)


def load_record(a, v, who):
    """The cold record once it is this run's own; else None with the reason. Nothing is sent before this returns."""
    try:
        data = a.compare.read_bytes()
        doc = json.loads(data)
    except (OSError, ValueError, RecursionError) as exc:
        v.failures.append(f'the cold record {a.compare} cannot be read: {type(exc).__name__}; record the cold side again')
        return None
    turns = doc.get('turns') if isinstance(doc, dict) else None
    ok = (isinstance(turns, list) and turns and all(valid(r) for r in turns)
          and len({r['label'] for r in turns}) == len(turns)
          and type(doc.get('chars_per_token')) in (int, float) and 0 < doc['chars_per_token'] <= cache_long.MAX_CHARS_PER_TOKEN
          and doc.get('sized_with_tokenizer') is True and type(doc.get('lanes')) is int and doc['lanes'] >= 1
          and doc.get('kind') == KIND and doc.get('verdict') == 'PASS' and doc.get('settings') == SETTINGS
          and doc.get('max_tokens') == MAX_TOKENS and doc.get('budget_bytes') == 0
          and all(type(doc.get(k)) is int for k in ('agents', 'prompt_tokens', 'pressure_tokens', 'rounds')))
    if not ok:
        v.failures.append(f'{a.compare} is not a passing cold record of this check: it needs a complete cache-off pass '
                          'with request, token, text and tool-call hashes and a complete finish for every turn')
        return None
    for key, value in who.items():
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            v.failures.append(f'server {key} differs from the cold record')
    for name, flag, given in (('agents', '--lanes', a.lanes), ('prompt_tokens', '--prompt-tokens', a.prompt_tokens),
                              ('pressure_tokens', '--pressure-tokens', a.pressure_tokens), ('rounds', '--rounds', a.rounds)):
        if doc[name] != given:
            v.failures.append(f'{a.compare} was recorded with {flag} {doc[name]}, this run asks {given}; compare with '
                              'the recorded size')
    if v.failures:
        return None
    plan = program(doc['agents'], doc['prompt_tokens'], doc['pressure_tokens'], doc['rounds'], doc['chars_per_token'])
    if [t['label'] for t in plan] != [r['label'] for r in turns] or any(
            cache_long.body_hash(client.chat_body(t['messages'], t['max_tokens'], tools=t['tools'], **SETTINGS))
            != r['request'] or any(t[field] != r.get(field) for field in ('key', 'lane', 'kind', 'expect'))
            for t, r in zip(plan, turns)):
        v.failures.append('this build\'s requests differ from the recorded ones; no request sent (record the cold side again)')
        return None
    return doc, plan, hashlib.sha256(data).hexdigest()


def compare(a, v, keys, load):
    """Cache on, a fresh server: every reply the recorded one, reuse before the pressure, isolation by key, and what
    the noise left."""
    reference = load_record(a, v, identity())
    if reference is None:
        return None
    cold, plan, digest = reference
    if v.failures:
        return None
    want = a.cache_gib * GIB
    budget = cache_parity.funded()
    if budget is None:
        v.unchecked.append('server did not confirm its funded cache budget')
        return None
    if budget != want:
        v.failures.append(f'the server\'s prompt-cache budget is {budget} bytes, not the {want} bytes of {a.cache_gib} '
                          f'GiB asked for (relaunch with PROMPT_CACHE_GIB={a.cache_gib}); no request sent')
        return None
    if load['lanes'] < a.lanes:
        raise client.ApiError(f'--lanes {a.lanes} needs a server with at least {a.lanes} lanes; it reports {load["lanes"]}')
    first = cache_long.sample(v)
    rows, bursts, counters = run(plan, phases(plan, a.lanes, a.rounds), keys, load['lanes'], v, True)
    overall = store_delta(first, cache_long.sample(v), v)
    recorded = {r['label']: r for r in cold['turns']}
    order = [t['label'] for t in plan]
    # what the other key keeps by itself: what its own fresh probe of the block resumed
    judge(v, rows['salt/other-key'], recorded['salt/other-key'], True, a.pressure_tokens, rows['shared/1'].get('cached'))
    for label in order:
        if label != 'salt/other-key':      # judged above, against what the other key keeps by itself
            judge(v, rows[label], recorded[label], True, a.pressure_tokens)
    if cache_parity.funded() != budget:
        v.unchecked.append('cache budget changed during the warm run')
    sized(rows, a.prompt_tokens, a.pressure_tokens, v)
    lanes = list(range(a.lanes))
    evictions = {b['name']: (b['store'] or {}).get('evicted') for b in bursts}
    hot = keep([rows[f'follow/{lane}/1'] for lane in lanes], 0, evictions.get('hot'))
    by_round = [keep([rows[f'follow/{lane}/{r + 1}'] for lane in lanes], (r - 1) * a.pressure_tokens, evictions.get(f'noise_{r}'))
                for r in range(1, a.rounds + 1)]
    replay = keep([rows[f'replay/{lane}'] for lane in lanes], a.rounds * a.pressure_tokens, evictions.get('replay'))
    final = ('retained' if replay['retained'] == a.lanes else 'lost' if not replay['retained'] else 'partial') \
        if not replay['unknown'] else 'unknown'
    retention = {'hot': hot, 'rounds': by_round, 'replay': replay, 'final': final}
    for r, k in enumerate(by_round, 1):
        gone = [l['lane'] for l in k['lanes'] if l['kept'] is False]
        v.notes.append(f'during noisy round {r}: {k["retained"]} of {a.lanes} lanes still resume '
                       f'{MIN_RESUMED:.0%}' + (f'; lost: lanes {gone}' if gone else ''))
    if replay:
        gone = [l['lane'] for l in replay['lanes'] if l['kept'] is False]
        v.notes.append(f'hot follow-ups again after all the noise: {replay["retained"]} of {a.lanes} lanes kept'
                       + (f'; lost: lanes {gone}' if gone else ''))
    if not any(row['why'] is not None for row in rows.values()):
        v.notes.append('no reply carried tensorfold.prompt_cache; using /metrics reason deltas only')
    if any(c[k] is None for c in counters.values() for k in ('lookups', 'lost')):
        v.unchecked.append('reason counters unverified: /metrics is not readable with this key, or names no '
                           'tensorfold:prompt_cache_lookups_total series')
    receipt = {'kind': RECEIPT_KIND, 'verdict': OUTCOME[v.status], **identity(), 'lanes': load['lanes'],
               'cold_lanes': cold['lanes'], 'agents': a.lanes, 'cache_gib': a.cache_gib, 'budget_bytes': budget,
               'prompt_tokens': a.prompt_tokens, 'pressure_tokens': a.pressure_tokens, 'rounds': a.rounds,
               'settings': SETTINGS, 'max_tokens': MAX_TOKENS, 'record_sha256': digest,
               'store_changes': overall,
               'counters': counters, 'bursts': bursts, 'shared': shared_block(rows, v), 'salt': salt_rows(rows, v),
               'retention': retention, 'turns': [public(rows[label]) for label in order],
               'failures': v.failures, 'unchecked': v.unchecked, 'notes': v.notes}
    return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', type=Path, metavar='FILE', help='cache off: write the cold record here')
    mode.add_argument('--compare', type=Path, metavar='FILE', help='cache on: a cold record to compare against')
    p.add_argument('--receipt', type=Path, metavar='PATH', help='with --compare: write the warm receipt here')
    p.add_argument('--lanes', type=int, default=4, metavar='N', help='long agents, each on a lane (2 to 8)')
    p.add_argument('--cache-gib', type=int, default=0, metavar='N', help='the PROMPT_CACHE_GIB the server was started with')
    p.add_argument('--prompt-tokens', type=int, default=48000, metavar='N', help='tokens of each agent\'s opening')
    p.add_argument('--pressure-tokens', type=int, default=120000, metavar='N', help='tokens of each noisy prompt')
    p.add_argument('--rounds', type=int, default=3, metavar='N', help='noisy rounds, one cold prompt each')
    a = p.parse_args(argv)
    if a.compare and not (a.receipt and a.cache_gib):
        p.error('--compare needs --receipt PATH and --cache-gib N')
    if a.record and (a.receipt or a.cache_gib):
        p.error('--record takes neither --receipt nor a nonzero --cache-gib')
    if not 2 <= a.lanes <= 8:
        p.error('--lanes must be 2 to 8')
    if a.cache_gib and not 1 <= a.cache_gib <= 64:
        p.error('--cache-gib must be 1 to 64')
    if a.prompt_tokens < 4096 or a.prompt_tokens > 250000:
        p.error('--prompt-tokens must be 4096 to 250000')
    if not 1000 <= a.pressure_tokens <= 250000:
        p.error('--pressure-tokens must be 1000 to 250000')
    if not 1 <= a.rounds <= 16:
        p.error('--rounds must be 1 to 16')
    if a.receipt and a.compare and a.compare.exists() and a.receipt.resolve() == a.compare.resolve():
        p.error('--receipt would overwrite the cold record')
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('cache_pressure needs a dedicated loopback server; set API_URL to it')
    v = cache_long.Verdict()
    load = client.settled_load()
    running, waiting = client.load_counts(load)
    if running or waiting:
        raise client.ApiError(f'cache_pressure needs a dedicated idle server (running {running}, waiting {waiting})')
    window = client.window()
    if window is not None and max(a.prompt_tokens, a.pressure_tokens) + MAX_TOKENS + 512 > window:
        raise client.ApiError(f'--prompt-tokens {a.prompt_tokens} and --pressure-tokens {a.pressure_tokens} with a '
                              f'{MAX_TOKENS}-token reply must fit the server\'s {window}-token window')
    keys = keys_of()
    memory = Memory()
    memory.once()
    memory.start()
    try:
        doc = record(a, v, keys, load) if a.record else compare(a, v, keys, load)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # the exception's text can quote a reply or a record: name its kind and the file, never what it says
        raise client.ApiError(f'cache_pressure: {type(exc).__name__} while reading a reply or the cold record '
                              f'{a.compare}') from None
    finally:
        memory.halt.set()
        memory.join()
    mem = memory.finish(v)
    if doc is not None:
        doc.update(memory=mem, verdict=OUTCOME[v.status])
        if a.record and v.status == client.PASS:
            write_receipt(a.record, doc)
            print(f'cold record written to {a.record}')
    if doc is not None and a.receipt and not a.record:
        write_receipt(a.receipt, doc)
        print(f'receipt written to {a.receipt}')
    for line in v.failures:
        print('FAIL:', line)
    for line in dict.fromkeys(v.unchecked):
        print('UNCHECKED:', line)
    for line in v.notes:
        print('note:', line)
    if mem:
        print(f'minimum host MemAvailable {mem["min_available_gib"]} GiB over {mem["samples"]} samples')
    tail = ''
    if doc is not None and a.compare and 'retention' in doc:
        tail = '; retention after pressure: ' + retention_text(doc['retention'], a.lanes)
    print(f'cache_pressure: {OUTCOME[v.status]}{tail}')
    return v.status


def retention_text(retention, lanes):
    kept = retention['replay']['retained']
    return f'{kept} of {lanes} lanes kept' if kept else f'0 of {lanes} lanes kept (lost)'


if __name__ == '__main__':
    client.run(main)
