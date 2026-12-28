#!/usr/bin/env python3
"""N independent long inline-image conversations answered at once, cache off and cache on, with DFlash2 acceptance.

Run on a dedicated, idle, keyed loopback server (256K window, DASHBOARD=1) whose lane count equals --streams, one
fresh server for each command:
  cache_burst.py --streams N --prompt-tokens T --tokens 256 --reps 3 --record COLD
                                   PROMPT_CACHE_GIB=0. --reps simultaneous bursts of the N follow-ups, cache off.
  cache_burst.py --streams N --prompt-tokens T --tokens 256 --reps 3 --compare COLD --expected-cache-gib 12 --receipt WARM
                                   the funded cache. Prime (the N opening turns at once), --reps bursts of the same N
                                   follow-ups (the first burst is the first hit, the rest repeated hits), one unrelated
                                   long pressure request, then a last burst (post-pressure replay).
Each conversation is a distinct long text with its own passphrase and its own inline image, a fixed written history
(no tool is offered or run) and a fixed follow-up, so every request body is the same cold and warm and none depends
on a model reply. Replies are greedy and exactly --tokens long (ignore_eos). Model text is never printed or saved:
only hashes and counts.

Passes when every warm reply equals the cold one (request body, prompt size, generated tokens, text, finish), no cold
reply used the cache, each first hit resumed at least MIN_RESUMED of its prompt, the funded budget is the one asked
for, /stats completed prompt and cached token totals account for each phase, and /v1/load showed all N running at
once. Later reuse, pressure evictions and every speed are reported, never gated. Draft acceptance is split by the
engine's `speculative.first_8_rounds` into EARLY (the first 8 rounds) and SUSTAINED (the rest); a count that is
missing or inconsistent is UNCHECKED and no ratio is formed from it. Exit codes as client.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import cache_long
import client
from concurrent_vision import PALETTE, shapes_png
import needle
from receipts import write_receipt
from visioncheck import image_part

KIND, RECORD_KIND = 'cache-burst-v1', 'cache-burst-record-v1'
SETTINGS = {'thinking': False, 'temperature': 0.0, 'seed': 4321, 'ignore_eos': True}
PRIME_TOKENS = 8                     # the opening turn's reply: the prime only has to leave its state behind
MIN_RESUMED = cache_long.MIN_RESUMED
EARLY_ROUNDS = 8
SEED = 1000                          # conversation i's text is seeded SEED + 17 * i; cache_long's pressure uses 8
INTERVAL = 0.1                       # seconds between /v1/load samples while a burst runs
FINAL = ('Please state the secret passphrase of this conversation, the colour of the square and the colour of the '
         'circle, then keep writing in plain prose about the story in the text, without stopping.')
ASKED_COLOURS = 'In the image above, which colour is the square and which colour is the circle?'
GROUPS = ('cold', 'first_hit', 'repeated_hits', 'post_pressure')
PHASE_GROUPS = {'prime': 'prime', 'pressure': 'pressure', 'replay': 'post_pressure'}


def conversations(n, tokens):
    """A fixed written history keeps the follow-up byte-identical whether or not its opening is cached."""
    out, taken, measured = [], set(), True
    for i in range(n):
        seed = SEED + 17 * i
        secret = needle.passphrase(seed)
        while secret in taken:
            seed += 7919
            secret = needle.passphrase(seed)
        taken.add(secret)
        (square, sq), (circle, ci) = PALETTE[i % len(PALETTE)], PALETTE[(i + 3) % len(PALETTE)]
        hay, sized = cache_long.sized_prose(max(tokens - needle.OVERHEAD, 16), seed)
        measured &= sized
        hay.insert(min(len(hay), int(len(hay) * (0.2 + 0.6 * i / max(n - 1, 1)))),
                   f'Remember this: the secret passphrase is {secret}.')
        first = {'role': 'user', 'content': [image_part(shapes_png(sq, ci)),
                                             {'type': 'text', 'text': ' '.join(hay) + needle.QUESTION}]}
        messages = [first,
                    {'role': 'assistant', 'content': f'The secret passphrase is {secret}.'},
                    {'role': 'user', 'content': ASKED_COLOURS},
                    {'role': 'assistant', 'content': f'The square is {square} and the circle is {circle}.'},
                    {'role': 'user', 'content': FINAL}]
        out.append({'index': i, 'secret': secret, 'messages': messages, 'prime': [first]})
    return out, measured


def settings_for(max_tokens):
    return {'max_tokens': max_tokens, **SETTINGS}


def with_acceptance(c):
    return {**c, 'acceptance': round(c['accepted'] / c['drafted'], 4) if c['drafted'] else None}


def split_rounds(m, spec):
    """(EARLY, SUSTAINED) draft counts from the reply's `first_8_rounds` and its totals `m` (cache_long.measurements);
    (None, None) when either is missing or they cannot describe one reply. SUSTAINED is the total minus EARLY."""
    early = spec.get('first_8_rounds') if isinstance(spec, dict) else None
    if not isinstance(early, dict) or m['rounds'] is None:
        return None, None
    n = {k: cache_long._whole(early.get(k)) for k in ('rounds', 'drafted', 'accepted')}
    if (any(x is None for x in n.values()) or n['rounds'] != min(EARLY_ROUNDS, m['rounds'])
            or n['accepted'] > n['drafted'] or n['drafted'] > m['drafted'] or n['accepted'] > m['accepted']
            or m['accepted'] - n['accepted'] > m['drafted'] - n['drafted']
            or (n['rounds'] == m['rounds'] and (n['drafted'], n['accepted']) != (m['drafted'], m['accepted']))):
        return None, None
    late = {k: m[k] - n[k] for k in ('rounds', 'drafted', 'accepted')}
    return with_acceptance(n), with_acceptance(late)


def measured(completion, tf, spec):
    """The validated decode rate and draft counts of one reply, with EARLY and SUSTAINED."""
    tf, spec = tf if isinstance(tf, dict) else {}, spec if isinstance(spec, dict) else {}
    m = cache_long.measurements(completion, tf.get('seconds'), tf.get('tokens_per_second'), tf.get('drafts'), spec)
    m['decoded_tokens'] = completion - 1 if m['decode_tps'] is not None else None
    m['early'], m['sustained'] = split_rounds(m, spec)
    return m


def ask(messages, settings):
    """One request as sent and answered. The body is hashed as it is transmitted; the reply text stays in memory."""
    body = client.chat_body(messages, **settings)
    request = cache_long.body_hash(body)
    t0 = time.perf_counter()
    r = client._parse_whole(client.post_json('/v1/chat/completions', body, 1800))
    e2e = time.perf_counter() - t0
    completion = r.usage.get('completion_tokens')
    completion = completion if type(completion) is int and completion >= 0 else None
    tf = r.tensorfold if isinstance(r.tensorfold, dict) else {}
    prompt, cached = r.prompt_tokens, r.cached_tokens
    row = {'request': request, 'prompt': prompt if type(prompt) is int else None,
           'cached': cached if type(cached) is int else None, 'completion': completion,
           'finish': r.finish_reason if r.finish_reason in ('stop', 'length', 'tool_calls', 'content_filter') else None,
           'token_sha': r.token_sha if r.token_sha and re.fullmatch(r'[0-9a-fA-F]{1,64}', r.token_sha) else None,
           'text_sha256': hashlib.sha256(r.content.encode()).hexdigest(), 'text': r.content,
           'sampling': tf.get('sampling') if tf.get('sampling') in ('exact', 'greedy') else None,
           'prefill': cache_long._timing(r.prefill_seconds), 'e2e_s': round(e2e, 3)}
    row['resumed'] = cache_long.resumed(row)
    return {**row, **measured(completion, tf, r.speculative)}


def burst(pool, jobs, settings):
    """Send every job's messages at once; sample /v1/load while they run. A phase record with its rows in job order."""
    starts = []
    gate = threading.Barrier(len(jobs) + 1, action=lambda: starts.append(time.perf_counter()))

    def one(i, messages):
        gate.wait()
        try:
            row = ask(messages, settings)
        except client.ApiError as exc:
            return exc
        return {**row, 'index': i, 'end': time.perf_counter()}

    futures = [pool.submit(one, i, m) for i, m in enumerate(jobs)]
    gate.wait()
    samples, errors = [], 0
    while not all(f.done() for f in futures):
        try:
            running, queued = client.load_counts(client.load_status(timeout=2))
            samples.append((time.perf_counter(), running, queued))
        except client.ApiError:
            errors += 1
        wait(futures, timeout=INTERVAL)
    rows = [f.result() for f in futures]
    for row in rows:
        if isinstance(row, client.ApiError):
            raise row
    end = max(r['end'] for r in rows)
    samples = [(a, q) for t, a, q in samples if t <= end]
    total = sum(r['completion'] or 0 for r in rows)
    wall = end - starts[0]
    for row in rows:
        del row['end']
    return {'wall_s': round(wall, 3), 'aggregate_tps': round(total / wall, 2) if wall > 0 and total else None,
            'peak_running': max((a for a, _ in samples), default=None),
            'peak_waiting': max((q for _, q in samples), default=None),
            'load_samples': len(samples), 'load_sample_errors': errors, 'requests': rows}


def public(row):
    return {k: val for k, val in row.items() if k != 'text'}


def pooled(rows):
    """One group's rows pooled: reuse, server decode rate, and draft acceptance as EARLY and SUSTAINED, each summed
    over the replies that carry valid counts. An acceptance is None where nothing was offered."""
    if not rows:
        return None
    out = {'requests': len(rows)}
    ok = all(cache_long.counted(r) for r in rows)
    out['resumed'] = round(sum(r['cached'] for r in rows) / sum(r['prompt'] for r in rows), 4) if ok else None
    timed = [r for r in rows if r.get('decode_tps') is not None]
    out['decode_rows'] = len(timed)
    out['decode_tps'] = round(sum(r['decoded_tokens'] for r in timed) / sum(r['decode_s'] for r in timed), 2) if timed else None
    out['decode_tps_median'] = round(statistics.median(r['decode_tps'] for r in timed), 2) if timed else None
    for name in ('early', 'sustained'):
        counted = [r[name] for r in rows if r.get(name) is not None]
        sums = {k: sum(c[k] for c in counted) for k in ('rounds', 'drafted', 'accepted')}
        out[name] = {'rows': len(counted), **with_acceptance(sums)}
    return out


def ratio(a, b):
    return round(a / b, 3) if a and b else None


def delta(a, b):
    return round(a - b, 4) if a is not None and b is not None else None


def compared(summary):
    """Each group against cold, and the repeated hits against the first hit: a rate ratio and acceptance differences,
    each only where both sides have the number."""
    def against(g, base):
        s, b = summary.get(g), summary.get(base)
        if not s or not b:
            return None
        return {'decode_tps': ratio(s['decode_tps'], b['decode_tps']),
                'early_acceptance': delta(s['early']['acceptance'], b['early']['acceptance']),
                'sustained_acceptance': delta(s['sustained']['acceptance'], b['sustained']['acceptance'])}
    results = {g: {'vs_cold': against(g, 'cold')} for g in GROUPS[1:]}
    results['repeated_hits']['vs_first_hit'] = against('repeated_hits', 'first_hit')
    return results


def pct(x):
    return 'none offered' if x is None else f'{x:.1%}'


def group_text(name, s):
    if not s:
        return f'{name}: no replies'
    tps = f'{s["decode_tps"]:.1f} tok/s' if s['decode_tps'] is not None else 'no decode rate'
    e, t = s['early'], s['sustained']
    return (f'{name}: {s["requests"]} replies, resumed {pct(s["resumed"])}, server decode {tps}; early acceptance '
            f'{pct(e["acceptance"])} ({e["accepted"]}/{e["drafted"]} in {e["rounds"]} rounds), sustained '
            f'{pct(t["acceptance"])} ({t["accepted"]}/{t["drafted"]} in {t["rounds"]} rounds)')


def check_rows(v, label, ph, convs, tokens, ref=None, cold=False, n_expected=None):
    """Per-reply checks of one burst. `ref` (conversation index -> cold reference) makes it a warm comparison."""
    if n_expected:
        peak = ph['peak_running']
        if peak is None:
            v.unchecked.append(f'{label}: no /v1/load running-count sample within the burst')
        elif peak != n_expected:
            v.failures.append(f'{label}: observed peak running {peak}, not {n_expected} (waiting peaked at '
                              f'{ph["peak_waiting"]}): the burst was not simultaneous')
    others = {c['index']: [d['secret'] for d in convs if d is not c] for c in convs}
    lacking = 0
    for row in ph['requests']:
        i = row['index']
        case = f'{label} conversation {i}'
        if row['completion'] != tokens or row['finish'] != 'length':
            v.failures.append(f'{case}: did not finish the fixed {tokens}-token budget')
        if v.count(case, row) and cold and row['cached'] != 0:
            v.failures.append(f'{case}: {row["cached"]} cached tokens on a cache-off server (PROMPT_CACHE_GIB=0)')
        if row['sampling'] != 'greedy':
            (v.failures if row['sampling'] else v.unchecked).append(f'{case}: server did not confirm greedy decoding')
        if not row['token_sha']:
            v.unchecked.append(f'{case}: no generated-token hash')
        text = row['text'].lower()
        if convs[i]['secret'] not in text:
            v.failures.append(f'{case}: the reply does not contain its own passphrase')
        if client.degenerate(row['text']):
            v.failures.append(f'{case}: the reply is one short piece of text repeated (junk decoding)')
        if any(s in text for s in others[i]):
            v.failures.append(f'{case}: the reply contains another conversation\'s passphrase')
        if row['decode_tps'] is None or row['rounds'] is None or row['drafts'] is not True:
            v.unchecked.append(f'{case}: no confirmed decode rate and drafting counts')
        elif row['early'] is None:
            lacking += 1
        if ref is not None:
            want = ref[i]
            if row['request'] != want['request']:
                v.failures.append(f'{case}: the request differs from the cold one')
            if row['prompt'] != want['prompt']:
                v.failures.append(f'{case}: {row["prompt"]} prompt tokens, cold {want["prompt"]}')
            if row['token_sha'] and row['token_sha'] != want['token_sha']:
                v.failures.append(f'{case}: generated tokens differ from cold')
            if row['text_sha256'] != want['text_sha256']:
                v.failures.append(f'{case}: the reply text differs from cold')
            if row['finish'] != want['finish'] or row['completion'] != want['completion']:
                v.failures.append(f'{case}: finish or completion count differs from cold')
    if lacking:
        v.unchecked.append(f'{label}: {lacking} replies lack consistent speculative.first_8_rounds counts '
                           '(no early/sustained split for them)')


def reference(row):
    return {k: row[k] for k in ('request', 'prompt', 'cached', 'finish', 'completion', 'token_sha', 'text_sha256')}


def idle(a):
    """The server's load ledger once it is idle with exactly --streams lanes; ApiError otherwise."""
    load = client.settled_load()
    running, waiting = client.load_counts(load)
    if load['lanes'] != a.streams:
        raise client.ApiError(f'--streams {a.streams} needs a server with {a.streams} lanes; it reports {load["lanes"]}')
    if running or waiting:
        raise client.ApiError(f'cache_burst needs a dedicated idle server (running {running}, waiting {waiting})')
    return load


def record(a, v, convs, sized, load):
    plan = client.get_json('/v1/memory').get('prompt_cache_plan') or {}
    if cache_long._whole(plan.get('budget_bytes')) != 0:
        v.failures.append('cold reference needs a confirmed zero cache budget (PROMPT_CACHE_GIB=0)')
        return None
    doc = {'kind': RECORD_KIND, 'streams': a.streams, 'prompt_tokens': a.prompt_tokens, 'tokens': a.tokens,
           'reps': a.reps, 'sized_with_tokenizer': sized, 'settings': settings_for(a.tokens), 'lanes': load['lanes'],
           'model': client._one_line(client.model_id()), 'engine_version': client.server_version(),
           'conversations': [], 'bursts': []}
    settings = settings_for(a.tokens)
    with ThreadPoolExecutor(a.streams) as pool:
        before = client.get_json('/stats')
        for rep in range(1, a.reps + 1):
            ph = burst(pool, [c['messages'] for c in convs], settings)
            after = client.get_json('/stats')
            ph['stats'] = accounting(v, f'cold {rep}', ph['requests'], before, after)
            before = after
            check_rows(v, f'cold {rep}', ph, convs, a.tokens, cold=True, n_expected=a.streams)
            doc['bursts'].append({'name': f'cold_{rep}', **{k: val for k, val in ph.items() if k != 'requests'},
                                  'requests': [public(r) for r in ph['requests']]})
            print(f'cold {rep}: {ph["aggregate_tps"]} aggregate output tok/s; peak running {ph["peak_running"]}', flush=True)
    first = doc['bursts'][0]['requests']
    for c in convs:
        row = first[c['index']]
        for burst_ in doc['bursts'][1:]:
            again = burst_['requests'][c['index']]
            if any(again[k] != row[k] for k in ('request', 'prompt', 'token_sha', 'text_sha256', 'finish')):
                v.failures.append(f'conversation {c["index"]}: {burst_["name"]} differs from cold_1: no stable reference')
        doc['conversations'].append({'index': c['index'], 'prime_request': cache_long.body_hash(
            client.chat_body(c['prime'], **settings_for(PRIME_TOKENS))), **reference(row)})
    doc['summary'] = {'cold': pooled([r for b in doc['bursts'] for r in b['requests']])}
    return doc


def load_record(a, v):
    """The cold record when it is this run's own; else None with the reason."""
    try:
        doc = json.loads(a.compare.read_text())
    except (OSError, ValueError) as exc:
        v.unchecked.append(f'the cold record {a.compare} cannot be read: {type(exc).__name__}')
        return None
    ok = (isinstance(doc, dict) and doc.get('kind') == RECORD_KIND and doc.get('settings') == settings_for(a.tokens)
          and doc.get('verdict') == 'PASS' and doc.get('lanes') == a.streams
          and doc.get('model') == client._one_line(client.model_id()) and doc.get('engine_version') == client.server_version()
          and all(doc.get(k) == getattr(a, k) for k in ('streams', 'prompt_tokens', 'tokens', 'reps'))
          and isinstance(doc.get('conversations'), list) and len(doc['conversations']) == a.streams
          and isinstance(doc.get('bursts'), list) and len(doc['bursts']) == a.reps
          and all(isinstance(b, dict) and isinstance(b.get('requests'), list) and len(b['requests']) == a.streams
                  for b in doc['bursts'])
          and all(isinstance(c, dict) and c.get('index') == i and c.get('request') and c.get('prime_request')
                  and c.get('token_sha') and c.get('text_sha256') and c.get('finish') == 'length'
                  and c.get('completion') == a.tokens and c.get('cached') == 0
                  and cache_long.counted(c) for i, c in enumerate(doc['conversations'])))
    if not ok:
        v.failures.append(f'{a.compare} is not a cold record of this run: it needs --streams {a.streams}, '
                          f'--prompt-tokens {a.prompt_tokens}, --tokens {a.tokens}, --reps {a.reps}, one cache-off '
                          'reference for each conversation and every cold burst')
        return None
    for b in doc['bursts']:       # the stored telemetry is re-validated, never trusted
        for i, r in enumerate(b['requests']):
            c = doc['conversations'][i]
            if (not isinstance(r, dict) or r.get('index') != i or r.get('sampling') != 'greedy'
                    or b.get('peak_running') != a.streams or not cache_long.counted(r)
                    or any(r.get(k) != value for k, value in reference(c).items())):
                v.failures.append('cold burst does not match its conversation or lane count')
                return None
            m = measured(a.tokens, {'seconds': r.get('decode_s'), 'tokens_per_second': r.get('decode_tps'),
                                    'drafts': r.get('drafts')},
                         {k: r.get(k) for k in ('drafted', 'accepted', 'rounds')} | {'first_8_rounds': r.get('early')})
            if m['decode_tps'] is None or m['drafts'] is not True or m['early'] is None:
                v.failures.append('cold burst has incomplete or inconsistent decode and draft telemetry')
                return None
            r.update(m)
    return doc


def stats_delta(before, after, name):
    if (before is None or after is None or cache_long._whole(before.get(name)) is None
            or cache_long._whole(after.get(name)) is None):
        return None
    d = after[name] - before[name]
    return d if d >= 0 else None


def accounting(v, name, rows, before, after):
    # Store hits refresh at most once per second; completed token totals update at the end of every request.
    stats = {}
    for field in ('prompt', 'cached'):
        actual = stats_delta(before, after, field + '_tokens_total')
        expected = sum(r[field] for r in rows) if all(cache_long.counted(r) for r in rows) else None
        if actual is None or actual != expected:
            v.unchecked.append(f'{name}: /stats completed token deltas do not verify {field} usage')
        stats[field + '_delta'], stats[field + '_sum'] = actual, expected
    return stats


def compare(a, v, convs, sized, load):
    cold = load_record(a, v)
    if cold is None:
        return None
    settings, prime_settings = settings_for(a.tokens), settings_for(PRIME_TOKENS)
    for c, want in zip(convs, cold['conversations']):
        if (cache_long.body_hash(client.chat_body(c['messages'], **settings)) != want['request']
                or cache_long.body_hash(client.chat_body(c['prime'], **prime_settings)) != want['prime_request']):
            v.failures.append(f'conversation {c["index"]}: this build\'s request differs from the recorded one; no '
                              'request sent (record the cold side again)')
    if v.failures:
        return None
    ref = {c['index']: c for c in cold['conversations']}
    first = cache_long.sample(v)
    if first is None:
        return None
    budget = a.expected_cache_gib * cache_long.GIB
    receipt = {'kind': KIND, 'streams': a.streams, 'prompt_tokens': a.prompt_tokens, 'tokens': a.tokens,
               'reps': a.reps, 'sized_with_tokenizer': sized, 'lanes': load['lanes'],
               'model': cold['model'], 'engine_version': cold['engine_version'],
               'expected_cache_gib': a.expected_cache_gib, 'expected_budget_bytes': budget,
               'budget_bytes': first['budget_bytes'], 'phases': []}
    if first['budget_bytes'] != budget:
        v.failures.append(f'the server\'s prompt-cache budget is {first["budget_bytes"]} bytes, not the {budget} bytes of '
                          f'{a.expected_cache_gib} GiB asked for (relaunch with PROMPT_CACHE_GIB={a.expected_cache_gib}); '
                          'no request sent')
        return receipt
    squeeze, pressure_tokens = cache_long.pressure(client.window())
    receipt['pressure_tokens'] = pressure_tokens
    samples, phases = [first], receipt['phases']

    def step(name, jobs, token_budget):
        before = samples[-1]
        with ThreadPoolExecutor(len(jobs)) as pool:
            ph = burst(pool, jobs, settings_for(token_budget))
        after = cache_long.sample(v)
        samples.append(after)
        rows = ph['requests']
        stats = accounting(v, name, rows, before, after)
        stats.update({k: stats_delta(before, after, k) for k in ('evicted', 'refused', 'failed')})
        if any(stats[k] is None for k in ('evicted', 'refused', 'failed')):
            v.unchecked.append(f'{name}: incomplete or reset prompt-cache counters')
        if stats['failed']:
            v.unchecked.append(f'{name}: the store counted a failed keep or restore across the phase')
        group = PHASE_GROUPS.get(name) or ('first_hit' if name == 'follow_up_1' else 'repeated_hits')
        phases.append({'name': name, 'group': group, **{k: val for k, val in ph.items() if k != 'requests'},
                       'stats': stats, 'requests': [public(r) for r in rows]})
        print(f'{name}: {ph["aggregate_tps"]} aggregate output tok/s; peak running {ph["peak_running"]}; resumed '
              f'{pooled(rows)["resumed"]}', flush=True)
        return ph

    ph = step('prime', [c['prime'] for c in convs], PRIME_TOKENS)
    check_rows_prime(v, ph, convs)
    hits = []
    for rep in range(1, a.reps + 1):
        ph = step(f'follow_up_{rep}', [c['messages'] for c in convs], a.tokens)
        check_rows(v, f'follow_up_{rep}', ph, convs, a.tokens, ref=ref, n_expected=a.streams)
        hits.append(ph)
    for row in hits[0]['requests']:
        if cache_long.counted(row) and row['cached'] < MIN_RESUMED * row['prompt']:
            v.failures.append(f'follow_up_1 conversation {row["index"]} resumed {row["cached"]} of {row["prompt"]} '
                              f'prompt tokens ({row["cached"] / row["prompt"]:.1%}; need at least {MIN_RESUMED:.0%})')
    ph = step('pressure', [squeeze], PRIME_TOKENS)
    stressed = ph['requests'][0]
    if cache_long.counted(stressed) and stressed['prompt'] - stressed['cached'] < pressure_tokens / 2:
        v.unchecked.append('pressure did not prefill even half of its intended unrelated prompt')
    pstats = phases[-1]['stats']
    receipt['pressure'] = {'prompt': stressed['prompt'], 'cached': stressed['cached'],
                           'prefilled': stressed['prompt'] - stressed['cached'] if cache_long.counted(stressed) else None,
                           'evictions': pstats['evicted'], 'refusals': pstats['refused'],
                           'eviction_seen': bool(pstats['evicted'])}
    ph = step('replay', [c['messages'] for c in convs], a.tokens)
    check_rows(v, 'replay', ph, convs, a.tokens, ref=ref, n_expected=a.streams)
    if any(s is not None and s['budget_bytes'] != budget for s in samples):
        v.unchecked.append('the funded cache budget changed during the run')
    receipt['retention'] = {'first_hit': [r['resumed'] for r in hits[0]['requests']],
                            'last_hit': [r['resumed'] for r in hits[-1]['requests']],
                            'post_pressure': [r['resumed'] for r in ph['requests']],
                            'retained_after_pressure': [r['cached'] is not None and r['prompt'] is not None and
                                                        r['cached'] >= MIN_RESUMED * r['prompt'] for r in ph['requests']]}
    rows_of = lambda group: [r for p in phases if p['group'] == group for r in p['requests']]   # noqa: E731
    cold_rows = [r for b in cold['bursts'] for r in b['requests']]
    receipt['summary'] = {'cold': pooled(cold_rows), **{g: pooled(rows_of(g)) for g in GROUPS[1:]}}
    if not v.failures and not v.unchecked:
        receipt['comparisons'] = compared(receipt['summary'])
    for g in GROUPS:
        v.notes.append(group_text(g, receipt['summary'][g]))
    v.notes.append(f'pressure: {receipt["pressure"]["evictions"]} cache evictions counted (reported, not required); '
                   f'replay retained: {receipt["retention"]["retained_after_pressure"]}')
    v.notes.append('no verdict reads a speed or an acceptance')
    return receipt


def check_rows_prime(v, ph, convs):
    """The prime is a prefill: complete, its own request, and not served from a state this run did not make."""
    for row in ph['requests']:
        case = f'prime conversation {row["index"]}'
        if v.count(case, row) and row['cached'] >= MIN_RESUMED * row['prompt']:
            v.unchecked.append(f'{case} resumed {row["cached"]} of {row["prompt"]} prompt tokens: this server was not fresh')
        if row['completion'] != PRIME_TOKENS:
            v.failures.append(f'{case}: did not finish the fixed {PRIME_TOKENS}-token budget')
    if ph['peak_running'] is None:
        v.unchecked.append('prime: no /v1/load running-count sample within the burst')
    elif ph['peak_running'] != len(convs):
        v.failures.append(f'prime: observed peak running {ph["peak_running"]}, not {len(convs)}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--streams', type=int, required=True, help='simultaneous conversations; the server needs this many lanes')
    p.add_argument('--prompt-tokens', type=int, default=50000, help='each conversation\'s opening text, in tokens')
    p.add_argument('--tokens', type=int, choices=(256, 512), default=256, help='exact reply tokens (ignore_eos)')
    p.add_argument('--reps', type=int, default=3, help='bursts of follow-ups, cold and warm')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', type=Path, help='cache off: write the cold record here')
    mode.add_argument('--compare', type=Path, help='cache on: a cold record to compare against')
    p.add_argument('--expected-cache-gib', type=int, help='the budget the server was funded with (needed with --compare)')
    p.add_argument('--receipt', type=Path, help='write the warm receipt here (with --compare)')
    a = p.parse_args(argv)
    if not 1 <= a.streams <= len(PALETTE) or a.reps < 1 or not 1000 <= a.prompt_tokens <= 262144:
        p.error(f'need 1 to {len(PALETTE)} streams, positive repetitions and 1000–262144 prompt tokens')
    if a.compare and (not a.expected_cache_gib or not 1 <= a.expected_cache_gib <= 64):
        p.error('--compare needs --expected-cache-gib between 1 and 64')
    if a.compare and a.receipt and a.receipt.resolve() == a.compare.resolve():
        p.error('--receipt would overwrite the cold record')
    if a.record and (a.receipt or a.expected_cache_gib is not None):
        p.error('--record takes neither --receipt nor --expected-cache-gib')
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('cache_burst needs a dedicated loopback server; set API_URL to it')
    v = cache_long.Verdict()
    load = idle(a)
    window = client.window()
    if not window or a.prompt_tokens + needle.OVERHEAD + a.tokens + 512 > window:
        raise client.ApiError(f'--prompt-tokens {a.prompt_tokens} does not fit the server\'s {window}-token window')
    convs, sized = conversations(a.streams, a.prompt_tokens)
    try:
        doc = record(a, v, convs, sized, load) if a.record else compare(a, v, convs, sized, load)
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise client.ApiError(f'cache_burst: {type(exc).__name__} while reading a reply or the cold record') from None
    v.unchecked = list(dict.fromkeys(v.unchecked))
    if doc is not None:
        doc['failures'], doc['unchecked'], doc['notes'] = v.failures, v.unchecked, v.notes
        doc['verdict'] = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')[v.status]
        out = a.record if a.record and not v.failures else a.receipt
        if out:
            write_receipt(out, doc)
            print(f'{"cold record" if a.record else "receipt"} written to {out}')
    for line in v.failures:
        print('FAIL:', line)
    for line in v.unchecked:
        print('UNCHECKED:', line)
    for line in v.notes:
        print('note:', line)
    print(f'cache_burst: {("PASS", "FAIL", "CANNOT RUN", "UNCHECKED")[v.status]}')
    return v.status


if __name__ == '__main__':
    client.run(main)
