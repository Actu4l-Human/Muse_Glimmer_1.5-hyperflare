#!/usr/bin/env python3
"""Measure eight simultaneous streamed text or inline-image replies on a dedicated, cache-off server.

Run on the serving Spark: bench_eight.py --mode sampled --reps 3 --tokens 128 --receipt sampled.json
--drafts off measures a server started with drafts disabled (DRAFTS=0) with the same requests: drafting is set on the
server, never per request. --require-depth also needs each reply's draft counts by position (a newer engine).
Greedy is a separate workload, never a reference answer for a sampled request. API_URL and API_KEY as in client.py.
A fixture must return the same token and content hashes in every measured burst; one that does not is a FAIL, warmups
excepted.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import client
from bench_ratchet import SERVED
from receipts import local_trial, write_receipt
from concurrent_vision import PALETTE, shapes_png
from visioncheck import image_part

STREAMS, SEED = 8, 4321
INTERVAL, CLOCK_INTERVAL = 0.1, 1.0
DEPTH_BINS = 64                      # positions a reply's by-depth arrays may name; deeper rows fold into the last


def messages(workload, i):
    """The same distinct short fixtures used in the greedy eight-stream qualification."""
    image = workload == 'image'
    rng = random.Random((9200 if image else 9100) + i)
    words, chars = [], 0
    while chars < (6000 if image else 6400):
        sentence = client.sentence(rng)
        words.append(sentence)
        chars += len(sentence) + 1
    text = f'Story {i + 1}.\n' + ' '.join(words)
    if image:
        text += '\n\nThe image above shows a square and a circle. Describe the image in detail, then retell the text.'
        png = shapes_png(PALETTE[i][1], PALETTE[(i + 3) % len(PALETTE)][1], circle_x=345, radius=75)
        content = [image_part(png), {'type': 'text', 'text': text}]
    else:
        content = text + '\n\nContinue this story in the same style, at length.'
    return [{'role': 'user', 'content': content}]


def clock_mhz(executable):
    """Read, never set, the single local GPU's graphics clock. Multiple GPUs cannot be attributed to this server."""
    try:
        p = subprocess.run([executable, '--query-gpu=clocks.current.graphics', '--format=csv,noheader,nounits'],
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=2, check=True)
        value = int(p.stdout.strip())
        return value if value > 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def count(n):
    return type(n) is int and n >= 0


def positive(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def ttft(times):
    if not times or not all(positive(v) for v in times):
        return None
    return {'p50': statistics.median(times), 'p95': sorted(times)[math.ceil(.95 * len(times)) - 1], 'max': max(times)}


def depth_pair(speculative, drafted, accepted):
    """A reply's offered_by_depth and accepted_by_depth, or why they are not evidence.

    (None, None, None): the server sends no arrays, as an engine without them does not; not an error.
    (None, None, message): it sent something that cannot be its counts; message names what is wrong. Only the shape
    is judged here: the message carries counts, never the server's own text.
    (offered, accepted, None): the pair is shaped as the engine counts them; the numbers are the server's."""
    names = ('offered_by_depth', 'accepted_by_depth')
    present = [name in speculative for name in names]
    if not any(present):
        return None, None, None
    for there, name in zip(present, names):
        if not there:
            return None, None, f'no {name} array'
    arrays = [speculative[name] for name in names]
    # a count the reply did not give (None) cannot be checked against, so it is not equal to any array's sum
    for name, array, total, label in zip(names, arrays, (drafted, accepted), ('drafted', 'accepted')):
        if not isinstance(array, list) or len(array) > DEPTH_BINS or not all(count(n) for n in array):
            return None, None, f'{name} is not an array of at most {DEPTH_BINS} counts'
        if total is None or sum(array) != total:
            return None, None, f'{name} sums to {sum(array)}, not {label} {total}'
    offered, kept = arrays
    if len(offered) != len(kept):
        return None, None, 'offered_by_depth and accepted_by_depth differ in length'
    # accepted_by_depth counts one kept path, so it only falls. The one exception is the last bin, which also holds
    # any rows deeper than the 64 bins: only there may the count top the one before it.
    for i, (o, a) in enumerate(zip(offered, kept)):
        if a > o:
            return None, None, f'accepted_by_depth exceeds offered_by_depth at position {i + 1}'
        if i and a > kept[i - 1] and i < DEPTH_BINS - 1:
            return None, None, f'accepted_by_depth rises at position {i + 1}'
    return offered, kept, None


def totals(rows, budget):
    """(output tokens, tokens a verify round) of some replies, or (None, None) unless every one of them did exactly
    the fixed work. A whole-number count under the budget is a real measurement of that reply, but the sum is not
    eight replies' worth of work and a rate over it would read beside a full burst's as if it were comparable."""
    done = all(r.get('completion_tokens') == budget and r.get('finish_reason') == 'length' for r in rows)
    tokens = [r.get('completion_tokens') for r in rows]
    rounds = [r.get('rounds') for r in rows]
    total = sum(tokens) if done and all(count(n) for n in tokens) else None
    per_round = total / sum(rounds) if total is not None and all(count(n) and n for n in rounds) else None
    return total, per_round


def burst(pool, fixtures, settings, workload, kind, rep, clock, failures, unchecked, drafts='on', require_depth=False):
    label = f'{workload} {kind} {rep}'
    starts = []
    gate = threading.Barrier(STREAMS + 1, action=lambda: starts.append(time.perf_counter()))

    def request(i, msgs, request_sha):
        row = {'index': i, 'request_sha256': request_sha}
        wrong = None
        gate.wait()
        t0 = time.perf_counter()
        try:
            r = client.chat(msgs, timeout=180, **settings)
        except client.ApiError as exc:
            # Do not put a server's error body, an endpoint URL or a partial completion in the receipt.
            status = re.search(r'answered HTTP ([1-5][0-9]{2})\b', str(exc))
            return time.perf_counter(), row | {'error': f'HTTP {status[1]}' if status else 'unusable chat stream'}, None
        end = time.perf_counter()
        token_sha = r.token_sha
        said = r.tensorfold.get('drafts')
        row.update(prompt_tokens=r.prompt_tokens, completion_tokens=r.usage.get('completion_tokens'),
                   finish_reason=r.finish_reason if r.finish_reason in ('length', 'stop', 'tool_calls') else None,
                   cached_tokens=r.cached_tokens, ttft_s=r.first_token_s, e2e_s=end - t0,
                   token_sha=token_sha if token_sha and re.fullmatch(r'[0-9a-fA-F]{1,64}', token_sha) else None,
                   # an empty reply has no text to compare: absent evidence, never a hash that every empty reply shares
                   content_sha256=hashlib.sha256(r.content.encode()).hexdigest() if r.content else None,
                   sampling=r.tensorfold.get('sampling') if r.tensorfold.get('sampling') in ('exact', 'greedy') else None,
                   # True or False when the server said which, None when it did not: a draft-disabled run needs the
                   # explicit False, and a missing flag stays missing evidence
                   drafts=said if said is True or said is False else None,
                   **{k: r.speculative.get(k) for k in ('drafted', 'accepted', 'rounds')})
        # Only allow numeric telemetry into receipts, even for an invalid response.
        for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens', 'drafted', 'accepted', 'rounds'):
            if not count(row[k]):
                row[k] = None
        if not positive(row['ttft_s']):
            row['ttft_s'] = None
        # Counted positions are kept only as two capped lists of counts; anything else the server put there is
        # reduced to a reason of this tool's own, never kept.
        row['offered_by_depth'], row['accepted_by_depth'], wrong = depth_pair(r.speculative, row['drafted'], row['accepted'])
        return end, row, wrong

    futures = [pool.submit(request, i, msgs, h) for i, (msgs, h) in enumerate(fixtures)]
    gate.wait()
    samples, clocks, errors, next_clock = [], [], 0, 0.0
    while not all(f.done() for f in futures):
        try:
            running, queued = client.load_counts(client.load_status(timeout=2))
            at = time.perf_counter()
            samples.append((at, running, queued))
            if clock and running > 0 and at >= next_clock:
                mhz = clock_mhz(clock)
                end_read = time.perf_counter()
                if mhz is not None:
                    clocks.append((end_read, mhz))
                next_clock = end_read + CLOCK_INTERVAL
        except client.ApiError:
            errors += 1
        wait(futures, timeout=INTERVAL)
    replies = [f.result() for f in futures]
    end = max(t for t, _, _ in replies); wall = end - starts[0]
    rows = [row for _, row, _ in replies]
    samples = [(active, queued) for t, active, queued in samples if t <= end]
    clocks = [mhz for t, mhz in clocks if t <= end]
    peak = max((v for v, _ in samples), default=None)
    if kind == 'measured':
        if peak is None:
            unchecked.append(f'{label}: no running-count sample within the burst')
        elif peak != STREAMS:
            failures.append(f'{label}: observed peak running {peak}, not {STREAMS}')
        if not clocks:
            unchecked.append(f'{label}: no on-host GPU clock sampled under load')
    expected = 'greedy' if settings['temperature'] == 0 else 'exact'
    for _, row, wrong in replies:
        case = f'{label} request {row["index"]}'
        if 'error' in row:
            failures.append(f'{case}: chat request failed ({row["error"]})')
            continue
        if row['completion_tokens'] != settings['max_tokens'] or row['finish_reason'] != 'length':
            failures.append(f'{case}: did not finish the fixed token budget')
        if row['cached_tokens'] is None:
            unchecked.append(f'{case}: no cached-token count')
        elif row['cached_tokens'] != 0:
            failures.append(f'{case}: reused {row["cached_tokens"]} prompt tokens (require cache off)')
        if row['sampling'] != expected:
            failures.append(f'{case}: server did not confirm {expected} decoding')
        if not row['token_sha'] or not row['prompt_tokens'] or row['ttft_s'] is None:
            unchecked.append(f'{case}: missing token hash, prompt count or first-token time')
        if kind == 'measured' and not row['content_sha256']:
            unchecked.append(f'{case}: no reply text to hash')
        if wrong:
            failures.append(f'{case}: {wrong}')
        elif require_depth and row['offered_by_depth'] is None:
            unchecked.append(f'{case}: no offered_by_depth and accepted_by_depth arrays')
        if drafts == 'off':
            # The same request on a server without a drafter: one round a token, so rounds stays positive. What makes
            # it undrafted is the server saying drafts is false and counting nothing drafted or accepted.
            if row['drafts'] is True:
                failures.append(f'{case}: server drafted this request (require a draft-disabled server)')
            else:
                if row['drafts'] is not False:
                    unchecked.append(f'{case}: no drafts-off confirmation')
                if row['drafted'] is None or row['accepted'] is None:
                    unchecked.append(f'{case}: no draft counts')
                elif row['drafted'] or row['accepted']:
                    failures.append(f'{case}: drafted {row["drafted"]} and accepted {row["accepted"]} tokens '
                                    'on a draft-disabled run')
            if not row['rounds']:
                unchecked.append(f'{case}: no round count')
        elif not row['drafts'] or not row['drafted'] or not row['rounds'] or row['accepted'] is None:
            unchecked.append(f'{case}: no confirmed drafting/round counts')
        elif row['accepted'] > row['drafted']:
            failures.append(f'{case}: more drafts accepted than offered')
    total, tokens_per_round = totals(rows, settings['max_tokens'])
    return {'workload': workload, 'kind': kind, 'round': rep, 'wall_s': wall, 'output_tokens': total,
            'aggregate_tps': total / wall if total is not None else None, 'tokens_per_round': tokens_per_round,
            'ttft_s': ttft([r.get('ttft_s') for r in rows]), 'peak_running': peak,
            'peak_waiting': max((v for _, v in samples), default=None), 'load_samples': len(samples),
            'load_sample_errors': errors,
            'clock': {'samples': len(clocks), 'min_mhz': min(clocks), 'max_mhz': max(clocks)} if clocks else None,
            'requests': rows}


def by_depth(rows):
    """Draft counts by position, summed over the measured replies of one workload: how often each position was
    verified (offered) and what share of those was kept (accepted). None unless every reply carried a valid pair, so
    a partial pair is never summed as if it were the reply's counts."""
    if not rows or any(r.get('offered_by_depth') is None for r in rows):
        return None
    width = max(len(r['offered_by_depth']) for r in rows)
    offered = [sum(r['offered_by_depth'][i] for r in rows if len(r['offered_by_depth']) > i) for i in range(width)]
    accepted = [sum(r['accepted_by_depth'][i] for r in rows if len(r['accepted_by_depth']) > i) for i in range(width)]
    total = sum(offered)
    # frequency: a position's share of the verified rows; acceptance: the share of those that was kept. Neither is
    # a number where nothing was offered, and frequency is undefined when the workload offered nothing at all.
    return {'requests': len(rows), 'offered': offered, 'accepted': accepted,
            'frequency': [v / total if total else None for v in offered],
            'acceptance': [a / o if o else None for a, o in zip(accepted, offered)]}


HASHES = (('token_sha', 'token'), ('content_sha256', 'content'))


def repeats(measured):
    """The fixtures (request indexes) whose measured replies disagree, mapped to the hash kinds that took more than one
    value. Only measured bursts are compared, never warmups, and only within one decoding mode. A reply that is a failed
    request or lacks a hash is not compared (it is a failure or unchecked on its own); the others still are."""
    disagree = {}
    for i in range(STREAMS):
        rows = [r['requests'][i] for r in measured if 'error' not in r['requests'][i]]
        kinds = [kind for field, kind in HASHES if len({row.get(field) for row in rows if row.get(field)}) > 1]
        if kinds:
            disagree[i] = kinds
    return disagree


def summary(rounds, failures, tokens):
    """One workload's measured bursts: the median rate over them, absent unless every one is the fixed work."""
    measured = [r for r in rounds if r['kind'] == 'measured']
    rows = [v for r in measured for v in r['requests']]
    rates = [r['aggregate_tps'] for r in measured]
    disagree = repeats(measured)
    for i, kinds in disagree.items():
        failures.append(f'{measured[0]["workload"]} request {i}: repeated measured replies disagree in their '
                        f'{" and ".join(kinds)} hash')
    # None unless more than one measured burst, and every reply carries both hashes: nothing is then taken as stable
    comparable = len(measured) > 1 and all(r.get(field) for r in rows for field, _ in HASHES)
    return {'aggregate_tps': statistics.median(rates) if all(positive(n) for n in rates) else None,
            'ttft_s': ttft([r.get('ttft_s') for r in rows]), 'tokens_per_round': totals(rows, tokens)[1],
            'by_depth': by_depth(rows),
            # fixtures whose measured replies all share one token hash and one content hash
            'stable_fixtures': STREAMS - len(disagree) if comparable else None,
            'unstable_fixtures': sorted(disagree)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--mode', choices=('sampled', 'greedy'), default='sampled')
    p.add_argument('--reps', type=int, default=3, help='measured bursts per workload')
    p.add_argument('--warmup', type=int, default=1, help='unmeasured bursts per workload')
    p.add_argument('--tokens', type=int, default=128, help='fixed output tokens per request')
    p.add_argument('--receipt', type=Path, help='write a private JSON receipt')
    p.add_argument('--build', help='operator label for the image build ID')
    p.add_argument('--local-trial', action='store_true', help='verify --build and record a control/unbound launch')
    p.add_argument('--profile', help='operator label for the serving profile')
    p.add_argument('--drafts', choices=('on', 'off'), default='on',
                   help='off: the server was started with drafts disabled (DRAFTS=0); every reply must say so and '
                        'report nothing drafted. The requests are the same either way')
    p.add_argument('--require-depth', action='store_true',
                   help='every reply must carry offered_by_depth and accepted_by_depth arrays that sum to its counts')
    a = p.parse_args(argv)
    if a.reps < 1 or a.warmup < 0 or a.tokens < 2:
        p.error('need at least one repetition, nonnegative warmup and at least two output tokens')
    model, version = client.model_id(), client.server_version()
    load = client.load_status()
    if load['lanes'] != STREAMS:
        raise client.ApiError(f'benchmark needs exactly eight lanes; server reports {load["lanes"]}')
    running, waiting = client.load_counts(load)
    if running or waiting:
        raise client.ApiError(f'server is not idle (running {running}, waiting {waiting})')
    sampling = dict(SERVED) if a.mode == 'sampled' else {'temperature': 0.0}
    settings = dict(max_tokens=a.tokens, thinking=False, stream=True, seed=SEED, ignore_eos=True, **sampling)
    data = {'tool': 'bench_eight', 'mode': a.mode, 'sampling': sampling, 'seed': SEED, 'ignore_eos': True,
            'model': client._one_line(model), 'engine_version': version, 'lanes': load['lanes'],
            'build': client._one_line(a.build) if a.build else None, 'profile': client._one_line(a.profile) if a.profile else None,
            'tokens': a.tokens, 'reps': a.reps, 'warmup': a.warmup, 'drafts': a.drafts, 'require_depth': a.require_depth,
            'fixtures': {}, 'rounds': [], 'summary': {}, 'failures': [], 'unchecked': []}
    if a.local_trial:
        data.update(local_trial(model, a.build))
        if (data['draft_mode'] == '0') != (a.drafts == 'off'):
            raise client.ApiError('requested draft mode differs from the qualification launch')
    local = urlsplit(client.API_URL).hostname in ('localhost', '127.0.0.1', '::1')
    clock = shutil.which('nvidia-smi') if local else None
    tag = a.mode if a.drafts == 'on' else f'{a.mode} drafts-off'   # every line names the mode the server ran in
    with ThreadPoolExecutor(STREAMS) as pool:
        for workload in ('text', 'image'):
            fixtures = []
            for i in range(STREAMS):
                msgs = messages(workload, i)
                encoded = json.dumps(client.chat_body(msgs, **settings), sort_keys=True).encode()
                fixtures.append((msgs, hashlib.sha256(encoded).hexdigest()))
            data['fixtures'][workload] = [h for _, h in fixtures]
            rounds = []
            for kind, n in (('warmup', a.warmup), ('measured', a.reps)):
                for rep in range(1, n + 1):
                    r = burst(pool, fixtures, settings, workload, kind, rep, clock, data['failures'], data['unchecked'],
                              a.drafts, a.require_depth)
                    rounds.append(r)
                    tps = f'{r["aggregate_tps"]:.2f}' if r['aggregate_tps'] is not None else 'unknown'
                    print(f'{tag} {workload} {kind} {rep}: {tps} aggregate output tok/s; peak running {r["peak_running"]}', flush=True)
            data['rounds'].extend(rounds)
            data['summary'][workload] = summary(rounds, data['failures'], a.tokens)
    code = client.FAIL if data['failures'] else client.UNCHECKED if data['unchecked'] else client.PASS
    data['verdict'] = {client.PASS: 'PASS', client.FAIL: 'FAIL', client.UNCHECKED: 'UNCHECKED'}[code]
    for s in data['failures'] + data['unchecked']:
        print(s, file=sys.stderr)
    for name, metrics in data['summary'].items():
        print(f'{tag} {name} (measured): {json.dumps(metrics, allow_nan=False)}')
    if a.local_trial and local_trial(model, a.build)['container_id'] != data['container_id']:
        raise client.ApiError('qualification container changed during benchmark')
    if a.receipt:
        write_receipt(a.receipt, data)
    print('bench_eight:', data['verdict'])
    return code


if __name__ == '__main__':
    client.run(main)
