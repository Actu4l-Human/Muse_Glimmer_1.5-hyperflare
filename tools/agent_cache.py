#!/usr/bin/env python3
"""Agentic coding sessions, cache off and cache on: the same replies, and the cache reused where the history is intact.

  agent_cache.py --record FILE [--no-pdf] [--pressure-tokens N]
      on a dedicated, idle, one-lane loopback server with PROMPT_CACHE_GIB=0
  agent_cache.py --compare FILE --receipt PATH --cache-gib N [--no-pdf] [--pressure-tokens N]
      on a fresh, idle, keyed loopback server with that prompt-cache budget, 1, 2, 4 or 6 lanes, started with
      CACHE_SALT_PER_KEY=1 DASHBOARD=1

API_URL (loopback), MODEL and API_KEY as in client.py; SECOND_API_KEY is another of the server's keys. Both keys come
from the environment only: never from the command line, and neither reaches a receipt or the terminal.

The program is fixed and written here, so every request is the same bytes in every phase and on every server: a stable
system prompt, five tool definitions repeated in each conversation, and 25 turns across:
  main       a coding session with long synthetic tool results (a file, a search listing, test output), a history edit,
             then a context compaction (the history replaced by a summary and the last turn)
  image      an inline PNG conversation (tools/visioncheck.py), one turn swapping the picture
  subagents  two interleaved sub-agent conversations that share the system prompt and tools
  document   an inline PDF (tools/pdfcheck.py), one turn adding a second document (tools/quality_cases.py); with
             --no-pdf both are text transcripts, for a server started with PDF=0
  pressure   one unrelated request of --pressure-tokens (default 240000) tokens
  replay     three earlier turns again; salt: one warmed turn under API_KEY, the same under SECOND_API_KEY, under
             API_KEY again
No tool is offered to anything but the model and none is run: follow-ups carry written tool calls and results, never a
model reply, so an edited history or a compaction changes exactly the request it is written to change.

--record sends the program once, cache off. It passes when no reply reused a token, every reply is greedy, finished
with a nonempty answer or complete typed tool calls, carries a generated-token hash, and each replay repeats its first reply.
--compare sends the same requests and passes when every request and reply equals the recorded one (request hash,
prompt size, generated tokens, text, finish, completion count, sampling and drafting mode); each turn that extends an
intact history resumes at least 90% of its prompt; the first request was not already cached; the other key resumes
nothing while its own key resumes again. Reuse that an edit, a swapped or added document, a compaction or the pressure
request is written to remove is reported, never counted a mismatch: only the reply must equal the cold one.

Reported per turn: prompt and cached tokens, the share resumed, the server's prefill seconds and time to first token,
the end-to-end seconds, token and answer hashes, finish, completion tokens, sampling and drafting mode, and the
prompt-cache reason counters of /metrics before and after the request (tensorfold:prompt_cache_lookups_total{reason},
tensorfold:prompt_cache_lost_tokens_total{reason}); with TF_CACHE_WHY=1 also the reply's tensorfold.prompt_cache.
A counter, hash or count the server does not give is UNCHECKED (exit 3), never a pass and never invented. Lane count
may differ between the two servers; model, engine release, window and settings may not. --receipt holds hashes, counts
and timings, no reply text. Exit codes as client.py: 0 pass, 1 mismatch, 2 could not run, 3 could not be verified.

See README.md for the two-key cold and warm launch commands. Use PDF=1 unless passing --no-pdf to both runs.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import cache_long
import cache_parity
import client
import quality_cases as qc
from receipts import write_receipt
import visioncheck

KIND, RECEIPT_KIND = 'agent-cache-v1', 'agent-cache-receipt-v1'
SETTINGS = {'thinking': False, 'temperature': 0.0, 'seed': 4321}
MAX_TOKENS = 256                      # allow short answers to reach natural EOS
PRESSURE_REPLY, PRESSURE_TOKENS, PRESSURE_SEED = 8, 240000, 97
MIN_RESUMED = 0.9                     # of its prompt, on a turn that extends an intact history
GIB = 1 << 30
REASONS = ('none', 'cold', 'too_short', 'bypass', 'prompt_changed', 'reply_changed', 'image_changed', 'frame_changed',
           'rows_changed', 'ends_inside', 'off_grid', 'between_marks', 'evicted', 'shed', 'expired', 'cleared',
           'not_kept', 'restore_failed')
SERIES = re.compile(r'^tensorfold:prompt_cache_(?P<family>lookups|lost_tokens)_total\{reason="(?P<reason>[a-z_]+)"\} (?P<value>\d+)$', re.M)
EVIDENCE = ('request', 'prompt', 'completion', 'finish', 'token_sha', 'text_sha256', 'calls_sha256', 'sampling', 'drafts')
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')
FINISHES = ('stop', 'length', 'tool_calls', 'content_filter')
WARMED = 'main/7'                     # the turn the three salt requests send
_png = {}


# ---- fixed fixture text (generated; no outside text) ----

def prose(tokens, seed, cpt):
    return ' '.join(client.filler_units(client.sentence, tokens, seed, cpt))


SYSTEM = ('You are the coding agent for the Harbor service repository. Tool results in the conversation were gathered '
          'earlier and are complete; do not call any tools or ask for more. Answer the last question only, '
          'in at most three short sentences.\n' + 'Conventions: ' + prose(150, 31, 4.2))
MODULES = ('pool', 'lease', 'socket', 'timer', 'retry', 'health', 'config', 'queue')
NAMES = ('lease', 'socket', 'timer', 'queue', 'slot', 'guard', 'conn', 'ticket')


def tool_list(cpt):
    long = ('Search the repository with a literal query. ' + prose(110, 33, cpt) +
            ' Results are file paths with line numbers.')
    text_ = {'type': 'string'}
    return [qc.tool_def('read_file', 'Return a source file with line numbers.', {'path': text_}, ['path']),
            qc.tool_def('search', long, {'query': text_, 'max_results': {'type': 'integer'}}, ['query']),
            qc.tool_def('run_tests', 'Run one test module and return its output.', {'module': text_}, ['module']),
            qc.tool_def('spawn_subagent', 'Ask a sub-agent to investigate one question and report back.',
                        {'task': text_}, ['task']),
            qc.tool_def('list_dir', 'List a directory of the repository.', {'path': text_}, ['path'])]


def code_lines(seed, n):
    rng = random.Random(seed)
    out = ['class ConnectionPool:', '    """A fixed-size pool of leases with a reclaim timer."""']
    for _ in range(n):
        a, b = rng.choice(NAMES), rng.choice(NAMES)
        out.append(rng.choice((f'    def {a}_{b}(self, {a}):', f'        self.{a} = {rng.randint(1, 999)}',
                               f'        if self.{a} > {rng.randint(1, 99)}:', f'            return self.{b}()',
                               f'        with self._lock:', f'            self.{b}.append({a})',
                               f'        for {a} in self.{b}:', f'            {a}.release()')))
    return '\n'.join(out) + '\n'


def listing(seed, n):
    rng = random.Random(seed)
    words = ('lease', 'expired', 'timer', 'reset', 'reclaim', 'race', 'closed', 'pending')
    return json.dumps([{'path': f'src/harbor/{rng.choice(MODULES)}.py', 'line': rng.randint(1, 400),
                        'text': f'{rng.choice(words)} {rng.choice(words)}'} for _ in range(n)])


def test_output(seed, n):
    rng = random.Random(seed)
    return '\n'.join(f'tests/{rng.choice(MODULES)}_test.py::{rng.choice(NAMES)}_{rng.choice(NAMES)} '
                     f'{"PASS" if rng.random() < 0.8 else "FAIL"} in {rng.randint(2, 900)} ms' for _ in range(n))


def png(**which):
    key = tuple(sorted(which.items()))
    if key not in _png:
        _png[key] = visioncheck.png(**which)
    return visioncheck.image_part(_png[key])


def call(cid, name, args):
    return {'id': cid, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}


def result(cid, name, content):
    return {'role': 'tool', 'tool_call_id': cid, 'name': name, 'content': content}


def said(text, *calls):
    return {'role': 'assistant', 'content': text} | ({'tool_calls': list(calls)} if calls else {})


def user(content):
    return {'role': 'user', 'content': content}


def document(pages, pdf):
    """A PDF of `pages` labelled pages, or (PDF=0 server) its text transcript."""
    labels = [' '.join(line for line in page) for page in pages]
    part = qc.pdf_part(pages) if pdf else {'type': 'text', 'text': 'Document transcript:\n' + '\n'.join(labels)}
    return part, labels


def turn(label, kind, expect, messages, tools, max_tokens=MAX_TOKENS, again=None):
    return {'label': label, 'kind': kind, 'expect': expect, 'messages': messages, 'tools': tools,
            'max_tokens': max_tokens, 'again': again}


def program(cpt, pdf, pressure_tokens):
    """Every request of the run, in order. `expect`: fresh (nothing resumed on a fresh warm server), reuse (at least
    MIN_RESUMED), loss (the request itself removes or changes what was kept: reported only), any (judged apart)."""
    system = {'role': 'system', 'content': SYSTEM + '\n' + prose(220, 31, cpt)}
    tools, p = tool_list(cpt), []

    notes = prose(6400, 41, cpt)
    read = result('c1', 'read_file', code_lines(51, 45))
    base = [system, user('Task: fix the flaky connection pool in the Harbor service. Repository notes:\n\n' + notes +
                         '\n\nStart by reading src/harbor/pool.py.'),
            said('Reading the pool module first.', call('c1', 'read_file', {'path': 'src/harbor/pool.py'}))]
    bug = user('State the bug you see in the file, in one sentence.')
    search = [said('The lease timer keeps running after release.'), user('Search for related tests.'),
              said('Searching for lease tests.',
                   call('c2', 'search', {'query': 'lease timer', 'max_results': 12})),
              result('c2', 'search', listing(52, 12)), user('Which file most likely holds the test for this? Name it only.')]
    first = base + [read, bug]
    p.append(turn('main/0', 'opening', 'fresh', first, tools))
    second = first + search
    p.append(turn('main/1', 'follow_up', 'reuse', second, tools))
    fixed = second + [said('src/harbor/pool_test.py.'), user('Run the pool tests.'),
                      said('Running the pool tests next.', call('c3', 'run_tests', {'module': 'pool'})),
                      result('c3', 'run_tests', test_output(53, 24)), user('How many tests failed? Answer with the number only.')]
    p.append(turn('main/2', 'follow_up', 'reuse', fixed, tools))
    edited = [m if m is not read else result('c1', 'read_file', code_lines(51, 45) + '    self.timer = 0\n') for m in fixed]
    edited += [said('Three tests failed.'),
                       user('The file on disk changed. Read the tool result again: what is different now? One sentence.')]
    p.append(turn('main/3', 'history_edit', 'loss', edited, tools))
    asked = edited + [said('The timer is reset to zero on acquire.'), user('Check with a sub-agent.'),
                      said('I will ask a sub-agent to confirm.', call('c4', 'spawn_subagent', {'task': 'Confirm the timer change'})),
                      result('c4', 'spawn_subagent', json.dumps({'finding': 'timer reset to zero on acquire', 'tests': 'pool, lease'})),
                      user('What did the sub-agent confirm? One sentence.')]
    p.append(turn('main/4', 'follow_up', 'reuse', asked, tools))
    p.append(turn('main/5', 'follow_up', 'reuse', asked + [said('It confirmed the reset on acquire.'),
                     user('Name the two test modules the sub-agent named.')], tools))
    summary = ('Memory of the earlier conversation:\n## Goal\nFix the flaky connection pool.\n## Progress\nRead the pool '
               'module, searched for the lease timer, ran the pool tests, saw the file change.\n## Decisions\nThe timer is '
               'reset to zero on acquire.\n## Next steps\nAdjust the lease test.\n' + prose(120, 43, cpt))
    compact = [system, user(summary), said('Understood. The timer is reset on acquire.'), user('What is the next step? One sentence.')]
    p.append(turn('main/6', 'compaction', 'loss', compact, tools))
    p.append(turn('main/7', 'follow_up', 'reuse', compact + [said('Adjust the lease test next.'), user(
        'Which module holds that test? Name it only.')], tools))

    picture, other = png(), png(alternate=True)
    shot = [system, user([picture, {'type': 'text', 'text': 'A screenshot from the dashboard test run:\n\n' + prose(3700, 44, cpt) +
                                    '\n\nWhich shapes are in the screenshot, and what colour is each?'}])]
    p.append(turn('image/0', 'opening', 'fresh', shot, tools))
    seen = shot + [said('A red circle and a blue square.'), user('Which shape is on the left? One word.')]
    p.append(turn('image/1', 'follow_up', 'reuse', seen, tools))
    p.append(turn('image/2', 'follow_up', 'reuse', seen + [said('The circle.'), user(
        'And which shape is on the right? One word.')], tools))
    swapped = [m if m is not shot[1] else user([other, shot[1]['content'][1]]) for m in seen] + [said('The circle.'), user(
        'The screenshot was replaced. Which shapes are in it now, and what colour is each?')]
    p.append(turn('image/3', 'image_changed', 'loss', swapped, tools))
    p.append(turn('image/4', 'follow_up', 'reuse', swapped + [said('A green circle and an orange square.'), user(
        'Which shape is on the right now? One word.')], tools))

    agents = []
    for module, name, seed in (('pool', 'b', 61), ('socket', 'c', 67)):
        start = [system, user(f'Sub-agent task: audit the retry logic of the {module} module. Background:\n\n' +
                              prose(3900, seed, cpt) + '\n\nReport the first risk you see, in one sentence.')]
        found = start + [said(f'The retry loop in {module} has no cap.',
                              call(f'{name}1', 'search', {'query': f'{module} retry', 'max_results': 10})),
                         result(f'{name}1', 'search', listing(seed + 1, 10)), user('Which file is listed first? Name it only.')]
        follow = found + [said(f'src/harbor/{module}.py is first.'),
                          user('Name the risk you reported at the start, in one sentence.')]
        agents.append([turn(f'subagent/{name}0', 'opening', 'any', start, tools),
                       turn(f'subagent/{name}1', 'follow_up', 'reuse', found, tools),
                       turn(f'subagent/{name}2', 'follow_up', 'reuse', follow, tools)])
    for pair in zip(*agents):
        p.extend(pair)

    first, labels = document([['CODE AMBER-41'], ['CODE BIRCH-42']], pdf)
    doc = [system, user([first, {'type': 'text', 'text': 'A change record for the release:\n\n' + prose(3000, 71, cpt) +
                                 '\n\nList every CODE value in the attached document.'}])]
    p.append(turn('document/0', 'opening', 'any', doc, tools))
    read_doc = doc + [said(f'The document lists {", ".join(labels)}.'), user('Which CODE value is on the first page? Reply with the value only.')]
    p.append(turn('document/1', 'follow_up', 'reuse', read_doc, tools))
    second, _ = document([['LOT ORCA ZONE A', 'LOT LYNX ZONE B'], ['LOT HERON ZONE B', 'LOT MARTEN ZONE C'],
                          ['LOT IBEX ZONE A', 'LOT OSPREY ZONE B']], pdf)
    both = [doc[0], user([first, second, doc[1]['content'][1]]), *read_doc[2:],
            said('The first page holds AMBER-41.'),
            user('How many lots are in zone B across both documents? Answer with the number only.')]
    p.append(turn('document/2', 'document_added', 'loss', both, tools))
    for i, (answer, question) in enumerate((('Three lots.', 'Which zone holds LOT IBEX? One letter.'),
                                            ('Zone A.', 'And LOT MARTEN? One letter.'),
                                            ('Zone C.', 'State both answers again, in one short line.')), 3):
        both = both + [said(answer), user(question)]
        p.append(turn(f'document/{i}', 'follow_up', 'reuse', both, tools))

    p.append(turn('pressure', 'pressure', 'any', [user('Below is an unrelated field log.\n\n' + prose(max(pressure_tokens - 64, 16), PRESSURE_SEED, cpt) +
                                                   '\n\nReply with the single word OK.')], None, PRESSURE_REPLY))
    for label in ('main/7', 'image/4', 'document/5'):
        p.append(turn(f'replay/{label}', 'replay', 'any', next(t['messages'] for t in p if t['label'] == label), tools, again=label))
    warm = next(t for t in p if t['label'] == WARMED)
    for label in ('salt/own-key-again', 'salt/other-key', 'salt/own-key-repeat'):
        p.append(turn(label, 'salt', 'any', warm['messages'], tools, again=WARMED))
    return p


# ---- evidence ----

def reasons(text):
    """{lookups, lost}: each {reason: counter} of one /metrics scrape; a family is None when the text does not name it."""
    out = {'lookups': None, 'lost': None}
    if text is None:
        return out
    for m in SERIES.finditer(text):
        if m['reason'] not in REASONS:
            continue
        name = 'lookups' if m['family'] == 'lookups' else 'lost'
        out[name] = out[name] or {}
        out[name][m['reason']] = int(m['value'])
    return out


def metrics_text(timeout=30):
    """The /metrics text, or None when the route is not readable (absent, refused or not a text)."""
    try:
        return client.response_bytes('/metrics', timeout=timeout).decode('utf-8', 'replace')
    except (client.ApiError, OSError, ValueError):
        return None


def difference(a, b):
    """What rose between two scrapes of one family: {reason: n} without zeros; None when either is missing or a counter fell."""
    if a is None or b is None:
        return None
    out = {r: b.get(r, 0) - a.get(r, 0) for r in a.keys() | b.keys()}
    return None if any(d < 0 for d in out.values()) else {r: d for r, d in sorted(out.items()) if d}


def why_of(value):
    """The reply's tensorfold.prompt_cache, each field kept only when well formed."""
    if not isinstance(value, dict):
        return None
    out = {'reason': value.get('reason') if value.get('reason') in REASONS else None}
    for k in ('shared', 'resumed', 'lost'):
        out[k] = cache_long._whole(value.get(k))
    return out


def calls_hash(reply, tools):
    """Validate calls without executing them. IDs are server-generated, not model output."""
    calls = []
    for call in reply.tool_calls:
        fn = next((tool['function'] for tool in tools or [] if tool['function']['name'] == call['name']), None)
        if not fn:
            return None
        schema = fn['parameters']
        raw = call['arguments']
        try:
            args = qc.parse_json(raw) if isinstance(raw, str) else raw
        except ValueError:
            return None
        if not isinstance(args, dict) or not args.keys() >= set(schema['required']):
            return None
        for key, value in args.items():
            kind = schema['properties'].get(key, {}).get('type')
            if type(value) is not {'integer': int, 'string': str}.get(kind):
                return None
        calls.append((fn['name'], raw))
    return cache_long.body_hash(calls)


def ask(t):
    """One request as sent and as answered; the reply text stays in memory for its hash only."""
    body = client.chat_body(t['messages'], t['max_tokens'], tools=t['tools'], **SETTINGS)
    request = cache_long.body_hash(body)
    before = reasons(metrics_text())
    t0 = time.perf_counter()
    r = client._parse_whole(client.post_json('/v1/chat/completions', body, 1800))
    e2e = time.perf_counter() - t0
    after = reasons(metrics_text())
    tf = r.tensorfold if isinstance(r.tensorfold, dict) else {}
    completion = r.usage.get('completion_tokens')
    prompt, cached = r.prompt_tokens, r.cached_tokens
    row = {'label': t['label'], 'kind': t['kind'], 'expect': t['expect'], 'request': request,
           'prompt': prompt if type(prompt) is int else None, 'cached': cached if type(cached) is int else None,
           'completion': completion if type(completion) is int else None,
           'finish': r.finish_reason if r.finish_reason in FINISHES else None,
           'token_sha': r.token_sha if re.fullmatch('[0-9a-fA-F]{1,64}', r.token_sha or '') else None,
           'text_sha256': hashlib.sha256(r.content.encode()).hexdigest(),
           'calls_sha256': calls_hash(r, t['tools']),
           'blank': not r.tool_calls and not r.content.strip() or client.degenerate(r.content),
           'sampling': tf.get('sampling') if tf.get('sampling') in ('exact', 'greedy') else None,
           'drafts': tf.get('drafts') if type(tf.get('drafts')) is bool else None,
           'prefill': cache_long._timing(r.prefill_seconds),
           'ttft': cache_long._timing(tf.get('time_to_first_token')), 'e2e_s': round(e2e, 3),
           'why': why_of(tf.get('prompt_cache')),
           'lookups': difference(before['lookups'], after['lookups']), 'lost': difference(before['lost'], after['lost'])}
    if bool(r.tool_calls) != (row['finish'] == 'tool_calls'):
        row['calls_sha256'] = None
    row['resumed'] = cache_long.resumed(row)
    return row


def show(row):
    share = f'{row["resumed"]:.1%}' if row['resumed'] is not None else 'not reported'
    secs = lambda x: f'{x:.2f} s' if x is not None else 'n/a'   # noqa: E731
    print(f'{row["label"]} ({row["kind"]}): prompt={row["prompt"]} cached={row["cached"]} resumed={share} '
          f'prefill={secs(row["prefill"])} ttft={secs(row["ttft"])} e2e={secs(row["e2e_s"])} finish={row["finish"]} '
          f'completion={row["completion"]} tokens={row["token_sha"]} answer={row["text_sha256"][:12]} '
          f'sampling={row["sampling"]} drafts={row["drafts"]} lookups+={row["lookups"]} lost+={row["lost"]}', flush=True)


def judge(v, row, cold, warm):
    """One reply against what the run needs; `cold` is the recorded row a warm reply must equal (None while recording)."""
    label = f'{row["label"]} ({row["kind"]})'
    if row['blank']:
        v.failures.append(f'{label}: empty or degenerate reply')
    if row['calls_sha256'] is None:
        v.failures.append(f'{label}: tool calls do not match the offered schemas or finish reason')
    counted = v.count(label, row)
    for field in EVIDENCE:
        if row[field] is None:
            v.unchecked.append(f'{label}: missing {field}')
        elif cold is not None and row[field] != cold[field]:
            v.failures.append(f'{label}: {field} differs from the cold reply')
    if row['sampling'] not in (None, 'greedy'):
        v.failures.append(f'{label}: expected greedy decoding')
    limit = PRESSURE_REPLY if row['kind'] == 'pressure' else MAX_TOKENS
    if row['completion'] is not None and not 0 < row['completion'] <= limit:
        v.failures.append(f'{label}: invalid completion count')
    if not warm:
        if row['finish'] not in ('stop', 'tool_calls'):
            v.failures.append(f'{label}: finish {row["finish"]!r}, expected a complete answer or tool call')
        if counted and row['cached'] != 0:
            v.failures.append(f'{label}: {row["cached"]} cached tokens on a cache-off server (PROMPT_CACHE_GIB=0)')
    elif counted:
        need = MIN_RESUMED * row['prompt']
        if row['cached'] >= need and row['expect'] == 'fresh':
            v.unchecked.append(f'{label}: resumed {row["cached"]} of {row["prompt"]} prompt tokens: this server was not fresh')
        elif row['cached'] < need and row['expect'] == 'reuse':
            v.failures.append(f'{label}: resumed {row["cached"]} of {row["prompt"]} prompt tokens '
                              f'({row["cached"] / row["prompt"]:.1%}; need at least {MIN_RESUMED:.0%})')
    if row['why'] is not None:
        w = row['why']
        if w['reason'] is None or w['shared'] is None or w['resumed'] is None or w['lost'] is None:
            row['why'] = w = None
            v.unchecked.append(f'{label}: malformed tensorfold.prompt_cache')
        elif row['cached'] is not None and w['resumed'] != row['cached']:
            v.unchecked.append(f'{label}: tensorfold.prompt_cache resumed {w["resumed"]}, usage says {row["cached"]}')
        elif warm and ((row['lookups'] is not None and row['lookups'].get(w['reason'], 0) < 1) or
                       (row['lost'] is not None and row['lost'].get(w['reason'], 0) < w['lost'])):
            # only a funded store runs lookups; a cache-off server counts none, so there is nothing to agree with
            v.unchecked.append(f'{label}: the reply\'s reason does not agree with the /metrics counters around it')


def judge_salt(v, rows):
    """API_KEY again, SECOND_API_KEY, API_KEY again: one namespace a key, so the other key resumes nothing."""
    again, other, repeat = (rows[k] for k in ('salt/own-key-again', 'salt/other-key', 'salt/own-key-repeat'))
    for row in (again, repeat):
        if row['cached'] is not None and row['prompt'] and row['cached'] < MIN_RESUMED * row['prompt']:
            v.failures.append(f'{row["label"]}: a warmed request under API_KEY resumed {row["cached"]} of '
                              f'{row["prompt"]} prompt tokens (need at least {MIN_RESUMED:.0%})')
    if other['cached']:
        v.failures.append(f'salt/other-key: the same request under SECOND_API_KEY resumed {other["cached"]} of '
                          f'{other["prompt"]} prompt tokens: the keys share prompt states (start the server with '
                          '--cache-salt-per-key)')
    v.notes.append(f'salt: own key resumed {again["resumed"]}, other key {other["resumed"]}, own key again {repeat["resumed"]}')


def keys():
    first, second = os.environ.get('API_KEY'), os.environ.get('SECOND_API_KEY')
    if not first or not second:
        raise client.ApiError("set API_KEY and SECOND_API_KEY in the environment: two of the server's keys are needed, "
                              'and the command line never carries them')
    if first == second:
        raise client.ApiError('SECOND_API_KEY must be another of the server\'s keys than API_KEY')
    try:
        client.get_json('/v1/models', timeout=30)
        with client.using_key(second):
            client.get_json('/v1/models', timeout=30)
    except client.ApiError as exc:
        raise client.ApiError(f'a key was not accepted by the server: {exc}') from None


def run_program(plan):
    rows = []
    for t in plan:
        if t['label'] == 'salt/other-key':
            with client.using_key(os.environ['SECOND_API_KEY']):
                row = ask(t)
        else:
            row = ask(t)
        show(row)
        rows.append(row)
    return rows


def summary(rows):
    out = {}
    for r in rows:
        if r['kind'] in ('pressure', 'replay', 'salt') or r['expect'] == 'any' and r['kind'] == 'opening':
            continue
        s = out.setdefault(r['expect'], {'turns': 0, 'counted': 0, 'prompt': 0, 'cached': 0, 'min': None})
        s['turns'] += 1
        if r['resumed'] is not None:
            s['counted'] += 1
            s['prompt'] += r['prompt']
            s['cached'] += r['cached']
            s['min'] = r['resumed'] if s['min'] is None else min(s['min'], r['resumed'])
    for s in out.values():
        s['pooled'] = round(s['cached'] / s['prompt'], 4) if s['prompt'] else None
        del s['prompt'], s['cached']
    return out


def record(args, v, identity, budget, load):
    if load['lanes'] != 1:
        raise client.ApiError(f'--record needs a one-lane server (PROMPT_CACHE_GIB=0, one stream); it reports {load["lanes"]} lanes')
    if budget is None:
        v.unchecked.append('server did not confirm its funded cache budget')
        return None
    if budget != 0:
        v.failures.append('cold recording needs PROMPT_CACHE_GIB=0')
        return None
    keys()
    cpt, measured = client.calibrate(client.sentence, 17)
    if not measured or not 0 < cpt <= cache_long.MAX_CHARS_PER_TOKEN:
        raise client.ApiError('agent_cache needs the server tokenizer to size the workload')
    plan = program(cpt, not args.no_pdf, args.pressure_tokens)
    rows = run_program(plan)
    by_label = {r['label']: r for r in rows}
    for t, r in zip(plan, rows):
        # a replayed turn must repeat its first reply: request, tokens, text and finish
        judge(v, r, by_label.get(t['again']) if t['again'] else None, False)
        if t['again'] and r['request'] == by_label[t['again']]['request'] and r['cached'] is not None:
            v.notes.append(f'{r["label"]} repeats {t["again"]} cold: request {r["request"] == by_label[t["again"]]["request"]}, '
                           f'tokens {r["token_sha"] == by_label[t["again"]]["token_sha"]}')
    if cache_parity.funded() != 0:
        v.unchecked.append('cache budget changed during the cold run')
    doc = {'kind': KIND, 'verdict': OUTCOME[v.status], 'model': identity['model'], 'engine_version': identity['engine_version'],
           'window': identity['window'], 'lanes': load['lanes'], 'budget_bytes': budget, 'pdf': not args.no_pdf,
           'pressure_tokens': args.pressure_tokens, 'chars_per_token': cpt, 'sized_with_tokenizer': measured,
           'settings': SETTINGS, 'max_tokens': MAX_TOKENS, 'turns': rows,
           'failures': v.failures, 'unchecked': v.unchecked, 'notes': v.notes}
    if v.status == client.PASS:
        write_receipt(args.record, doc)
        print(f'cold record written to {args.record}')
    return doc


def load_record(args, v, identity):
    """The cold record once it is this run's own; else None with the reason. Nothing is sent before this returns."""
    try:
        data = args.compare.read_bytes()
        doc = json.loads(data)
    except (OSError, ValueError, RecursionError) as exc:
        v.failures.append(f'the cold record {args.compare} cannot be read: {type(exc).__name__}; record the cold side again')
        return None
    turns = doc.get('turns') if isinstance(doc, dict) else None
    ok = (isinstance(turns, list) and len(turns) >= 24 and all(isinstance(r, dict) for r in turns)
          and all(isinstance(r.get('label'), str) for r in turns)
          and len({r['label'] for r in turns}) == len(turns)
          and all(all(k in r for k in ('label', 'kind', 'expect', 'request', 'prompt', 'cached', 'completion', 'finish',
                                       'token_sha', 'text_sha256', 'sampling', 'drafts')) for r in turns)
          and type(doc.get('chars_per_token')) in (int, float) and 0 < doc['chars_per_token'] <= cache_long.MAX_CHARS_PER_TOKEN
          and doc.get('sized_with_tokenizer') is True and type(doc.get('lanes')) is int and doc['lanes'] == 1
          and doc.get('kind') == KIND and doc.get('verdict') == 'PASS' and doc.get('settings') == SETTINGS
          and doc.get('max_tokens') == MAX_TOKENS and doc.get('budget_bytes') == 0 and type(doc.get('pdf')) is bool
          and type(doc.get('pressure_tokens')) is int and type(doc.get('budget_bytes')) is int
          and all(cache_long.counted(r) and r['cached'] == 0 and r['finish'] in ('stop', 'tool_calls')
                  and r['sampling'] == 'greedy' and isinstance(r.get('calls_sha256'), str)
                  and re.fullmatch('[0-9a-f]{64}', r['calls_sha256'])
                  and type(r['drafts']) is bool and r.get('blank') is False
                  and type(r['completion']) is int and 0 < r['completion'] <= MAX_TOKENS
                  and isinstance(r['token_sha'], str) and re.fullmatch('[0-9a-fA-F]{1,64}', r['token_sha'])
                  and isinstance(r['text_sha256'], str) and re.fullmatch('[0-9a-f]{64}', r['text_sha256']) for r in turns))
    if not ok:
        v.failures.append(f'{args.compare} is not a passing cold record of this check: it needs a complete cache-off pass '
                          'with request, token, text and tool-call hashes and a complete finish for every turn')
        return None
    for key, value in identity.items():
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            v.failures.append(f'server {key} differs from the cold record')
    if doc['pdf'] == args.no_pdf:
        v.failures.append(f'{args.compare} was recorded {"with" if doc["pdf"] else "without"} PDF parts; use '
                          f'{"--no-pdf" if not doc["pdf"] else "no --no-pdf"} to compare with it')
    if doc['pressure_tokens'] != args.pressure_tokens:
        v.failures.append(f'{args.compare} was recorded with --pressure-tokens {doc["pressure_tokens"]}; compare with the '
                          'recorded size')
    if v.failures:
        return None
    plan = program(doc['chars_per_token'], doc['pdf'], doc['pressure_tokens'])
    if len(plan) != len(turns) or any(t['label'] != r['label'] or cache_long.body_hash(client.chat_body(
            t['messages'], t['max_tokens'], tools=t['tools'], **SETTINGS)) != r['request'] for t, r in zip(plan, turns)):
        v.failures.append('this build\'s requests differ from the recorded ones; no request sent (record the cold side again)')
        return None
    by_label = {r['label']: r for r in turns}
    for t, r in zip(plan, turns):
        if (r['completion'] > t['max_tokens'] or t['again'] and
                any(r[k] != by_label[t['again']][k] for k in EVIDENCE)):
            v.failures.append('invalid completion or inconsistent replay in the cold record')
            return None
    return doc, plan, hashlib.sha256(data).hexdigest()


def compare(args, v, identity, budget, load):
    reference = load_record(args, v, identity)
    if reference is None:
        return None
    cold, plan, digest = reference
    want = args.cache_gib * GIB
    if budget is None:
        v.unchecked.append('server did not confirm its funded cache budget')
        return None
    if budget != want:
        v.failures.append(f'the server\'s prompt-cache budget is {budget} bytes, not the {want} bytes of {args.cache_gib} GiB '
                          f'asked for (relaunch with PROMPT_CACHE_GIB={args.cache_gib}); no request sent')
        return None
    keys()
    before = cache_long.sample(v)
    start = reasons(metrics_text())
    rows = run_program(plan)
    end = reasons(metrics_text())
    after = cache_long.sample(v)
    changes = {}
    if before and after:
        for key in ('evicted', 'refused', 'failed'):
            if after[key] < before[key]:
                v.unchecked.append(f'/stats {key} counter fell during the run')
            else:
                changes[key] = after[key] - before[key]
    if cache_parity.funded() != budget:
        v.unchecked.append('cache budget changed during the warm run')
    recorded = {r['label']: r for r in cold['turns']}
    gaps = 0
    for r in rows:
        judge(v, r, recorded[r['label']], True)
        if r['lookups'] is None or r['lost'] is None or sum(r['lookups'].values()) != 1:
            gaps += 1
    if start['lookups'] is None or start['lost'] is None or end['lookups'] is None or end['lost'] is None:
        v.unchecked.append('reason counters unverified: /metrics is not readable with this key, or names no '
                           'tensorfold:prompt_cache_lookups_total series')
    elif gaps:
        v.unchecked.append(f'reason counters unverified for {gaps} turns: expected one lookup per turn and no resets')
    judge_salt(v, {r['label']: r for r in rows})
    totals = {k: difference(start[k], end[k]) for k in ('lookups', 'lost')}
    sums = summary(rows)
    for expect, s in sorted(sums.items()):
        v.notes.append(f'{expect}: {s["turns"]} turns, {s["counted"]} with counts; lowest resumed share '
                       f'{s["min"] if s["min"] is None else format(s["min"], ".1%")}, pooled {s["pooled"]}')
    if not any(row['why'] is not None for row in rows):
        v.notes.append('no reply carried tensorfold.prompt_cache; using /metrics reason deltas only')
    v.notes.append(f'run counters: lookups {totals["lookups"]}, lost tokens {totals["lost"]}')
    if not 1 <= load['lanes'] <= 8:
        v.unchecked.append(f'the server reports {load["lanes"]} lanes: outside 1 to 8')
    return {'kind': RECEIPT_KIND, 'verdict': OUTCOME[v.status], 'model': identity['model'],
            'engine_version': identity['engine_version'], 'window': identity['window'], 'lanes': load['lanes'],
            'cold_lanes': cold['lanes'], 'cache_gib': args.cache_gib, 'budget_bytes': budget, 'pdf': cold['pdf'],
            'pressure_tokens': cold['pressure_tokens'], 'settings': SETTINGS, 'max_tokens': MAX_TOKENS,
            'record_sha256': digest, 'store_changes': changes,
            'counters': totals, 'reuse': sums, 'turns': rows, 'failures': v.failures, 'unchecked': v.unchecked,
            'notes': v.notes}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', type=Path, metavar='FILE', help='cache off: write the cold record here')
    mode.add_argument('--compare', type=Path, metavar='FILE', help='cache on: a cold record to compare against')
    p.add_argument('--receipt', type=Path, metavar='PATH', help='with --compare: write the warm receipt here')
    p.add_argument('--cache-gib', type=int, metavar='N', help='with --compare: the PROMPT_CACHE_GIB the server was started with')
    p.add_argument('--no-pdf', action='store_true', help='the server runs with PDF=0: documents are text transcripts')
    p.add_argument('--pressure-tokens', type=int, default=PRESSURE_TOKENS, metavar='N',
                   help='the unrelated pressure request\'s size (default 240000; a comparison needs the recorded size)')
    a = p.parse_args(argv)
    if a.compare and not (a.receipt and a.cache_gib):
        p.error('--compare needs --receipt PATH and --cache-gib N')
    if a.record and (a.receipt or a.cache_gib is not None):
        p.error('--record takes neither --receipt nor --cache-gib')
    if a.cache_gib is not None and not 1 <= a.cache_gib <= 64:
        p.error('--cache-gib must be 1 to 64')
    if a.receipt and a.compare and a.compare.exists() and a.receipt.resolve() == a.compare.resolve():
        p.error('--receipt would overwrite the cold record')
    if a.pressure_tokens < 1000:
        p.error('--pressure-tokens must be at least 1000')
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('agent_cache needs a dedicated loopback server; set API_URL to it')
    v = cache_long.Verdict()
    load = client.settled_load()
    running, waiting = client.load_counts(load)
    if running or waiting:
        raise client.ApiError(f'agent_cache needs a dedicated idle server (running {running}, waiting {waiting})')
    identity = {'model': client._one_line(client.model_id()), 'engine_version': client.server_version(), 'window': client.window()}
    window = identity['window']
    if window is not None and a.pressure_tokens + 512 > window:
        raise client.ApiError(f'--pressure-tokens {a.pressure_tokens} does not fit the server\'s {window}-token window')
    budget = cache_parity.funded()
    try:
        doc = record(a, v, identity, budget, load) if a.record else compare(a, v, identity, budget, load)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        # the exception's text can quote a reply or a record: name its kind and the file, never what it says
        raise client.ApiError(f'agent_cache: {type(exc).__name__} while reading a reply or the cold record {a.compare}') from None
    if doc is not None and a.receipt and not a.record:
        write_receipt(a.receipt, doc)
        print(f'receipt written to {a.receipt}')
    for line in v.failures:
        print('FAIL:', line)
    for line in dict.fromkeys(v.unchecked):
        print('UNCHECKED:', line)
    for line in v.notes:
        print('note:', line)
    print(f'agent_cache: {OUTCOME[v.status]}')
    return v.status


if __name__ == '__main__':
    client.run(main)
