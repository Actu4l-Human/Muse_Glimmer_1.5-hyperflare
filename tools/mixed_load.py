#!/usr/bin/env python3
"""Measure a fixed mixed workload on a dedicated loopback server, with and without background priority.

  tools/mixed_load.py --lanes 4 --cache-gib 12 --receipt work/four.json

Each repetition starts with all lanes decoding short prompts. One shorter reply frees a lane first. Send the
long prompt while the lanes are occupied and an interactive request behind it. Only the long request changes
priority; with a funded cache unique salts prevent a repeat from reusing any prompt. Alternate which mode goes first. Check
hashes, not just output lengths. Aggregate throughput includes queueing, prefill and the last reply's tail.

--steady-only measures just full-lane short-prompt bursts. Otherwise also interrupt a live request by closing
its own stream, exercise a server-side deadline, and check that the server returns to idle and still answers
the reference prompt identically after each. The benchmark never calls an administrative cancellation route.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import http.client
import math
from pathlib import Path
import re
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid
import zlib

sys.dont_write_bytecode = True
import cache_long
import cache_parity
import client
from receipts import write_receipt
from stack import MAX_PARALLEL

now = time.perf_counter
CHAT = '/v1/chat/completions'
DEADLINE = .5
SETTINGS = {'thinking': False, 'temperature': 0.0, 'seed': 4321, 'ignore_eos': True, 'return_progress': True}
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')


def body(name, rep, prompt_tokens, tokens, cpt, salt, **extra):
    seed = zlib.crc32(f'{name}:{rep}'.encode())
    text = ' '.join(client.filler_units(client.sentence, prompt_tokens, seed, cpt))
    text += '\n\nWrite a detailed story about these events, including the setting and characters.'
    if salt:
        extra['cache_salt'] = salt
    return client.chat_body([{'role': 'user', 'content': text}], max_tokens=tokens, stream=True, **SETTINGS, **extra)


def request(name, payload, *, cancel=False):
    """Measure visible output events, not HTTP chunks, metadata, progress events or nominal model tokens."""
    work = {k: v for k, v in payload.items() if k not in ('priority', 'cache_salt')}
    row = {'name': name, 'request': cache_long.body_hash(work), 'max_tokens': payload['max_tokens']}
    text, gaps, first, last, progress = [], [], None, None, None
    usage, tf, spec, finish = {}, {}, {}, None
    sent = now()
    try:
        with client._open(CHAT, payload, timeout=900) as response:
            for event in client.stream_events(CHAT, response):
                at = now()
                for key, target in (('usage', usage), ('tensorfold', tf), ('speculative', spec)):
                    if isinstance(event.get(key), dict):
                        target.update(event[key])
                count = tf.get('progress')
                if isinstance(count, dict) and progress is None and count.get('done', 0) > 0:
                    progress = at
                for c in event.get('choices', []):
                    delta = c.get('delta') or {}
                    if delta.get('content'):
                        text.append(delta['content'])
                        if last is not None:
                            gaps.append(at - last)
                        else:
                            first = at
                        last = at
                    if c.get('finish_reason'):
                        finish = c['finish_reason']
                if cancel and finish is None and (progress is not None or first is not None):
                    # Leaving the context closes just this HTTP stream. Engines without prompt progress
                    # can still demonstrate cancellation during decode, never reported as interrupted prefill.
                    during = first is None and count['done'] < count['total']
                    return {**row, 'cancelled_at': 'prefill' if during else 'decode', 'elapsed_s': at - sent}
    except (OSError, http.client.HTTPException, TypeError, KeyError) as exc:
        raise client.ApiError(f'{name}: broken stream ({type(exc).__name__})') from None
    elapsed = now() - sent
    answer = ''.join(text)
    completion = cache_long._whole(usage.get('completion_tokens'))
    draft = cache_long.measurements(completion, tf.get('seconds'), tf.get('tokens_per_second'), tf.get('drafts'), spec)
    ttft = cache_long._timing(tf.get('time_to_first_token'))
    prefill = cache_long._timing(tf.get('prefill_seconds'))
    token_sha = tf.get('token_sha')
    widths = tf.get('prefill_widths')
    if not isinstance(widths, list) or not all(type(w) is int for w in widths):
        widths = None
    return {**row, 'sent': sent, 'elapsed_s': elapsed, 'ttft_s': first - sent if first is not None else None,
            'first_progress_s': progress - sent if progress is not None else None, 'gaps': gaps,
            'prefill_widths': widths,
            'last_output': last, 'prefill_s': prefill, 'decode_tps': draft['decode_tps'], 'drafts': draft['drafts'],
            'non_prefill_s': ttft - prefill if ttft is not None and prefill is not None else None,
            'sampling': tf.get('sampling') if tf.get('sampling') in ('greedy', 'exact') else None,
            'prompt': cache_long._whole(usage.get('prompt_tokens')), 'completion': completion,
            'cached': cache_long._whole((usage.get('prompt_tokens_details') or {}).get('cached_tokens')),
            'finish': finish if finish in ('length', 'stop', 'deadline', 'tool_calls', 'cancelled') else None,
            'token_sha': token_sha if isinstance(token_sha, str) and re.fullmatch('[a-fA-F0-9]{1,64}', token_sha) else None,
            'junk': not answer.strip() or client.degenerate(answer), 'text_sha256': hashlib.sha256(answer.encode()).hexdigest()}


def check(row, v, *, fresh=True):
    label = row['name']
    if row['finish'] != 'length' or row['completion'] != row['max_tokens'] or row['junk']:
        v.failures.append(f'{label}: incomplete, empty or degenerate fixed-length reply')
    if v.count(label, row):
        if fresh and row['cached']:
            v.failures.append(f'{label}: reused a supposedly fresh prompt')
        if not fresh and 10 * row['cached'] < 9 * row['prompt']:
            v.failures.append(f'{label}: repeated prompt resumed less than 90%')
    if row['sampling'] not in (None, 'greedy') or row['drafts'] is False:
        v.failures.append(f'{label}: not greedy drafted decoding')
    for key in ('token_sha', 'sampling', 'drafts', 'ttft_s', 'non_prefill_s', 'prefill_s', 'decode_tps'):
        if row[key] is None:
            v.unchecked.append(f'{label}: no valid {key}')


def parity(left, right, v):
    for a, b in zip(left, right, strict=True):
        for field in ('name', 'request', 'prompt', 'completion', 'finish', 'token_sha', 'text_sha256'):
            if a[field] is not None and b[field] is not None and a[field] != b[field]:
                v.failures.append(f'{a["name"]}: {field} differs on replay')


def check_replay(original, repeated, v):
    check(repeated, v, fresh=False)
    parity([original], [repeated], v)


def distribution(values):
    xs = sorted(x for x in values if x is not None)
    if not xs:
        return None

    def percentile(q):
        at = (len(xs) - 1) * q
        lo = math.floor(at)
        return round(xs[lo] + (xs[math.ceil(at)] - xs[lo]) * (at - lo), 5)
    return {'count': len(xs), 'p50': percentile(.5), 'p95': percentile(.95), 'max': round(xs[-1], 5)}


def summarize(rows, wall):
    """Pooled event gaps and per-request rates are distinct from whole-burst throughput."""
    rates = [r['completion'] / r['elapsed_s'] for r in rows if r['completion'] and r['elapsed_s'] > 0]
    steady = [r['completion'] / r['elapsed_s'] for r in rows if r['name'].startswith('steady') and r['completion']]
    return {'wall_s': round(wall, 5),
            'aggregate_tps': round(sum(r['completion'] for r in rows) / wall, 3) if len(rates) == len(rows) else None,
            'slowest_over_fastest': round(min(steady) / max(steady), 4) if steady else None,
            'gap_s': distribution(g for r in rows for g in r['gaps']),
            **{key: distribution(r[key] for r in rows) for key in ('ttft_s', 'non_prefill_s', 'decode_tps', 'elapsed_s')}}


def check_load(lanes, running, waiting, mixed, v):
    if running is None:
        v.unchecked.append('no active load measurement')
    elif running != lanes:
        v.failures.append(f'only {running} of {lanes} lanes seen running')
    if mixed and not waiting:
        v.unchecked.append('no queue observed during a mixed burst')


def check_adaptive(row, overlap, v):
    """Require actual shortened passes beside an emitting decoder, not just a launcher label."""
    widths = row['prefill_widths']
    if not widths or not cache_long.counted(row) or not overlap:
        v.unchecked.append('no measured adaptive widths or overlapping decoder')
    elif (not isinstance(widths, list) or any(type(w) is not int or not 0 < w <= 3072 for w in widths)
          or sum(widths) != row['prompt'] - row['cached']):
        v.failures.append('invalid adaptive pass widths or prompt coverage')
    elif not any(w in (1024, 1536, 2048) for w in widths[:-1]):
        v.unchecked.append('no shortened busy pass observed before the prompt tail')


def memory_gib():
    with open('/proc/meminfo') as f:
        return next(int(line.split()[1]) for line in f if line.startswith('MemAvailable:')) / (1 << 20)


def idle(timeout=15):
    start = now()
    while True:
        load = client.load_status(timeout=3)
        # A cancelled lane can be released before the HTTP handler accounts for the departure.
        if client.load_counts(load) == (0, 0) and load.get('http_active', {}).get('chat_completions') == 0:
            return now() - start
        if now() - start >= timeout:
            raise client.ApiError('could not confirm idle lanes and drained chat handlers')
        time.sleep(.05)


def salt(a):
    return uuid.uuid4().hex if a.cache_gib else None


def burst(pool, a, cpt, mode, rep, v):
    mixed = mode != 'steady'
    jobs = {}
    for i in range(a.lanes):
        # Free a lane for prefill while the other streams still decode.
        name = 'lead' if mixed and i == 0 else f'steady-{i}'
        jobs[name] = body(name, rep, 128, a.tokens // 2 if name == 'lead' else a.tokens, cpt, salt(a))
    if mixed:
        priority = {'priority': 'background'} if mode == 'background' else {}
        long = body('long', rep, a.prompt_tokens, 16, cpt, salt(a), **priority)
        short = body('interactive', rep, 64, 32, cpt, salt(a))
    gate = threading.Barrier(a.lanes + 1)

    def launch(name, payload):
        gate.wait(timeout=10)
        return request(name, payload)

    futures = {name: pool.submit(launch, name, payload) for name, payload in jobs.items()}
    loads, low = [], memory_gib()
    start = now()
    gate.wait(timeout=10)
    pending = set(futures.values())
    queued_long = False
    while pending or (mixed and 'interactive' not in futures):
        running, waiting = client.load_counts(client.load_status(timeout=5))
        loads.append((running, waiting))
        low = min(low, memory_gib())
        if mixed and 'long' not in futures and (running == a.lanes or len(pending) < a.lanes):
            if running != a.lanes:
                v.unchecked.append('long request did not observe all lanes busy at submission')
            futures['long'] = pool.submit(request, 'long', long)
            pending.add(futures['long'])
        elif mixed and 'long' in futures and 'interactive' not in futures:
            # Tokenizing 16K can take several samples. Wait for admission, not an arbitrary delay.
            queued_long = running == a.lanes and waiting == 1
            if queued_long or len(pending) < a.lanes + 1:
                if not queued_long:
                    v.unchecked.append('no queued long request observed before interactive submission')
                futures['interactive'] = pool.submit(request, 'interactive', short)
                pending.add(futures['interactive'])
        _, pending = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
    rows = [f.result() for f in futures.values()]
    wall = max(r['sent'] + r['elapsed_s'] for r in rows) - start
    peak, queue = max(r for r, _ in loads), max(w for _, w in loads)
    check_load(a.lanes, peak, queue, mixed, v)
    for row in rows:
        check(row, v)
    report = {'mode': mode, 'rep': rep, 'peak_running': peak, 'peak_waiting': queue,
              'min_available_gib': round(low, 3), 'load_samples': len(loads), 'idle_s': idle(),
              **summarize(rows, wall)}
    if mixed:
        steady, long_row, interactive = rows[:-2], rows[-2], rows[-1]
        report['long_queued_before_interactive'] = queued_long
        # Stronger evidence than two clients with outstanding requests: an output delta before the
        # first observed prompt progress and another after it in the same steady reply.
        first = long_row['first_progress_s']
        progress = long_row['sent'] + first if first is not None else None
        report['overlapping_decoders'] = sum(1 for r in steady if r['ttft_s'] is not None and
            r['sent'] + r['ttft_s'] < progress < r['last_output']) if progress is not None else None
        if a.require_adaptive:
            check_adaptive(long_row, report['overlapping_decoders'], v)
        report['steady_gap_s'] = distribution(g for r in steady for g in r['gaps'])
        report['interactive_ttft_s'] = interactive['ttft_s']
        report['long_ttft_s'] = long_row['ttft_s']
        if a.replay_prefill:
            repeated = request('long', long)
            idle()
            check_replay(long_row, repeated, v)
            report['replay'] = {k: repeated[k] for k in ('prompt', 'cached', 'prefill_s', 'token_sha', 'text_sha256')}
    for r in rows:
        r['at_s'] = round(r.pop('sent') - start, 5)
        r.pop('last_output')
        r['gap_s'] = distribution(r.pop('gaps'))
    report['requests'] = rows
    print(f'{mode} {rep}: {report["aggregate_tps"]} aggregate tok/s, peak {peak} running, {queue} waiting', flush=True)
    return report


def disconnects():
    match = re.search(rb'^tensorfold:client_disconnections_total (\d+)$', client.response_bytes('/metrics', timeout=5), re.M)
    return int(match[1]) if match else None


def check_disconnect(before, after, v):
    if before is None or after is None or after > before + 1:
        v.unchecked.append('cannot attribute one departure to this client')
    elif after <= before:
        v.failures.append('server did not count the disconnected client')


def check_deadline(row, v):
    if row['elapsed_s'] > DEADLINE + 5:
        v.failures.append('server did not end the request near its deadline')
    elif row['finish'] == 'length':
        v.unchecked.append('reply finished before the deadline could be exercised')
    elif row['finish'] != 'deadline' or row['completion'] is None or row['completion'] > row['max_tokens']:
        v.failures.append('deadline did not end with valid usage and a deadline finish')


def probes(a, cpt, v):
    def reference():
        row = request('reference', body('reference', 0, 128, 32, cpt, salt(a)))
        check(row, v)
        return row

    ref = reference()
    results = {'reference_sha': ref['token_sha']}
    if a.require_adaptive:
        solo = request('idle', body('idle', 0, a.prompt_tokens, 16, cpt, salt(a)))
        check(solo, v)
        idle()
        results['idle_widths'] = solo['prefill_widths']
        if 3072 not in (solo['prefill_widths'] or []):
            v.unchecked.append('no return to the idle 3072-row width observed')
    for probe in ('disconnect', 'deadline'):
        cancel = probe == 'disconnect'
        opts = {'priority': 'background'} if cancel else {'deadline_s': DEADLINE}
        payload = body(probe, 0, a.prompt_tokens, 512, cpt, salt(a), **opts)
        if cancel:
            before = disconnects()
        row = request(probe, payload, cancel=cancel)
        release = idle()
        repeat = reference()
        parity([ref], [repeat], v)
        if cancel:
            after = disconnects()
            if not row.get('cancelled_at'):
                v.unchecked.append('no live stream to interrupt')
            else:
                check_disconnect(before, after, v)
            results['departures'] = [before, after]
        else:
            check_deadline(row, v)
        results[probe] = {'idle_s': release, 'recovery_sha': repeat['token_sha'], 'elapsed_s': row['elapsed_s'],
                          'cancelled_at': row.get('cancelled_at'), 'finish': row.get('finish'),
                          'completion': row.get('completion')}
    return results


def preflight(lanes, cache_gib):
    if urlsplit(client.API_URL).hostname not in ('127.0.0.1', '::1', 'localhost'):
        raise client.ApiError('mixed_load requires a dedicated loopback server')
    load = client.settled_load()
    running, waiting = client.load_counts(load)
    if running or waiting or load['lanes'] != lanes:
        raise client.ApiError(f'need an idle server with {lanes} lanes; saw {load["lanes"]} lanes, '
                              f'{running} running and {waiting} waiting')
    if cache_parity.funded() != cache_gib << 30:
        raise client.ApiError(f'need a confirmed {cache_gib} GiB prompt cache budget')
    if client.window() != 262144:
        raise client.ApiError('need a 262144-token window')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--lanes', type=int, required=True, choices=range(1, MAX_PARALLEL + 1))
    p.add_argument('--cache-gib', type=int, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=96, help='steady reply length; one lead client uses half in mixed bursts')
    p.add_argument('--prompt-tokens', type=int, default=16000)
    p.add_argument('--reps', type=int, default=2)
    p.add_argument('--steady-only', action='store_true')
    p.add_argument('--require-adaptive', action='store_true', help='require observed cuts in contested long prefills')
    p.add_argument('--replay-prefill', action='store_true', help='verify idle replay of each contested long prompt')
    a = p.parse_args(argv)
    if not (0 <= a.cache_gib <= 64 and 32 <= a.tokens <= 4096 and 1024 <= a.prompt_tokens <= 250000 and a.reps > 0):
        p.error('need 0–64 GiB, 32–4096 output tokens, 1024–250000 prefill tokens and positive repetitions')
    if a.require_adaptive and (a.steady_only or a.lanes < 2 or a.prompt_tokens < 6144):
        p.error('adaptive qualification needs a mixed run on at least two lanes and at least 6144 prompt tokens')
    if a.replay_prefill and (a.steady_only or not a.cache_gib):
        p.error('prefill replay requires a mixed run with a funded cache')
    preflight(a.lanes, a.cache_gib)
    cpt, measured = client.calibrate(client.sentence, 777)
    if not measured or not 0 < cpt <= cache_long.MAX_CHARS_PER_TOKEN:
        raise client.ApiError('the server tokenizer is required for prompt sizing')
    doc = {'schema': 'mixed-load-v1', 'trial_id': uuid.uuid4().hex, 'model': client._one_line(client.model_id()),
           'engine_version': client.server_version(), 'lanes': a.lanes, 'cache_gib': a.cache_gib, 'settings': SETTINGS,
           'tokens': a.tokens, 'prompt_tokens': a.prompt_tokens, 'require_adaptive': a.require_adaptive,
           'replay_prefill': a.replay_prefill, 'bursts': []}
    v = cache_long.Verdict()
    with ThreadPoolExecutor(a.lanes + 2) as pool:
        for rep in range(1, a.reps + 1):
            doc['bursts'].append(burst(pool, a, cpt, 'steady', rep, v))
            if not a.steady_only:
                modes = ('default', 'background') if rep % 2 else ('background', 'default')
                pair = [burst(pool, a, cpt, mode, rep, v) for mode in modes]
                parity(pair[0]['requests'], pair[1]['requests'], v)
                doc['bursts'].extend(pair)
    if not a.steady_only:
        doc['probes'] = probes(a, cpt, v)
    doc.update(verdict=OUTCOME[v.status], failures=list(dict.fromkeys(v.failures)), unchecked=list(dict.fromkeys(v.unchecked)))
    write_receipt(a.receipt, doc)
    for message in doc['failures'] + doc['unchecked']:
        print(message, file=sys.stderr)
    print('mixed_load:', doc['verdict'])
    return v.status


if __name__ == '__main__':
    client.run(main)
