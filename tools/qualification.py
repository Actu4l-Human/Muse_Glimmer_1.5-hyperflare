#!/usr/bin/env python3
"""Run a paired evaluation on an idle loopback server. Cache off, PDF on, THINKING_RESERVE=2050.

Only an explicit prepare fetches a pinned blank public PDF. Programs execute in fresh isolated containers;
public feedback and consensus never see hidden test cases. All calls, rejected candidates and grading cost time.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit
import uuid

import academic_cases
import cache_parity
import client
import code_sandbox
import prefill_quality as pq
import qualification_cases as cases
import quality_lab as lab
from receipts import local_trial, write_receipt
from request_policy import PROFILES, ROUTERS, resolve
from stack import MAX_PARALLEL
import verified

WIDTHS = {'best-1':1, 'best-2':2, 'best-4':4}
CHOICES = (*PROFILES, *ROUTERS, 'assisted', *WIDTHS)


def stats(rows):
    passed = sum(r['correct'] for r in rows)
    elapsed = sum(r['elapsed_s'] for r in rows)
    times = sorted(r['elapsed_s'] for r in rows)
    calls = [c for r in rows for c in r['requests']]
    tokens = sum(c['output'] for c in calls)
    return dict(tasks=len(rows), correct=passed, calls=len(calls), elapsed_s=round(elapsed, 4),
                correct_per_minute=round(60*passed/elapsed, 4) if elapsed else None,
                tokens_per_correct=round(tokens/passed, 2) if passed else None,
                output_tokens=tokens, output_per_s=round(tokens/elapsed, 4) if elapsed else None,
                p95_s=round(times[math.ceil(.95*len(times))-1], 4),
                truncated=sum(r['reason']=='truncated' for r in rows),
                cache_hits=sum(c['cached'] for c in calls), prompt=sum(c['prompt'] for c in calls))


def measure(case, probe, method, seed, image, reserve):
    began = time.monotonic()
    trials, rounds = [], []
    profile = 'adaptive' if method == 'assisted' or method in WIDTHS else method
    reason = None
    try:
        if isinstance(case, str):
            import repo_workflow
            trial = lab.Trial(profile, seed, reserve=reserve)
            trials.append((0, 0, trial))
            reason = repo_workflow.run(trial.ask, image, case, trace=[])
        elif method in WIDTHS or method == 'assisted' and probe:
            resolved = resolve(profile, case.messages)
            pending = {}

            def send(history, effort, sample):
                trial = lab.Trial(effort, sample, reserve=reserve)
                pending[sample] = trial
                try:
                    return trial.ask(history, max_tokens=case.max_tokens)
                except lab.Truncated:
                    partial = client.Reply()
                    partial.finish_reason = 'length'
                    return partial

            def record(result):
                # Seeds are unique within a round. All workers have finished before the observer runs.
                for proposal in result['proposals']:
                    trials.append((proposal['attempt'], proposal['ordinal'], pending.pop(proposal['seed'])))
                rounds.append(result)

            check = verified.python_check(image, probe.name, probe.inputs, probe.expected) if probe else None
            pick = verified.solve(send, case.messages, profile=resolved, verify=check,
                                  vote=None if probe else verified.integer_vote, corrections=2 if method=='assisted' else 0,
                                  candidates=WIDTHS.get(method, 1), seed=seed, observe=record)
            reason = case.grade(pick.reply.content, pick.reply.tool_calls)
        else:
            trial = lab.Trial(profile, seed, reserve=reserve)
            trials.append((0, 0, trial))
            reason = lab.single(case, trial.ask)
    except lab.Truncated:
        reason = 'truncated'
    except verified.Rejected:
        reason = 'truncated' if all(x == 'truncated' for x in rounds[-1]['reasons']) else 'unverified'
    calls = [dict(r, attempt=attempt, ordinal=ordinal) for attempt, ordinal, trial in trials for r in trial.requests]
    if not calls or reason is not None and not re.fullmatch(r'[a-z0-9_-]{1,64}', reason):
        raise client.ApiError('unusable task evidence')
    row = dict(method=method, seed=seed, requests=calls, rounds=rounds, correct=reason is None,
               reason=reason, elapsed_s=round(time.monotonic()-began, 6))
    row['strategy'] = lab.strategy(row)            # from the requests sent, not from the seed the row started with
    return row


def prepare(directory):
    directory = directory.resolve()
    if not directory.is_relative_to(academic_cases.ROOT/'work'):
        raise client.ApiError('only prepare evaluation data under work/')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory/cases.FORM
    if not path.exists():
        raw = academic_cases._fetch(cases.FORM, cases.FORM_SOURCE)
        academic_cases._write(path, academic_cases._verified(cases.FORM, cases.FORM_SOURCE, raw))
    academic_cases._pinned(path, cases.FORM_SOURCE)


def fixtures(a):
    group = a.group
    tasks = []
    if group in ('all', 'academic', 'math'):
        tasks.extend((c,None) for c in cases.academic(a.data) if group != 'math' or c.category == 'math-500')
    if group in ('all', 'media'):
        tasks.extend((c,None) for c in cases.media(a.data))
    if group in ('all', 'reading'):
        tasks.extend((c,None) for c in cases.sources())
    if group in ('all', 'code'):
        tasks.extend(cases.programs(a.data, functools.partial(code_sandbox.evaluate, a.sandbox_image)))
    if any(c.grade(*c.reference) is not None for c, _ in tasks):
        raise client.ApiError('reference failed before submissions')
    if group in ('all', 'repo'):
        import repo_workflow
        repo_workflow.check_references(a.sandbox_image)
        tasks.extend([('en',None),('ru',None)])
    return tasks


def memory():
    with open('/proc/meminfo') as f:
        return next(int(x.split()[1]) for x in f if x.startswith('MemAvailable:')) / (1 << 20)


def neighbor():
    r = client.chat([{'role':'user','content':'Describe the process of making paper in full detail.'}],
                    max_tokens=32, temperature=0, seed=4321, ignore_eos=True, stream=True)
    if (r.finish_reason != 'length' or r.usage.get('completion_tokens') != 32 or not r.first_token_s
            or not r.token_sha or r.cached_tokens != 0):
        raise client.ApiError('incomplete neighbor measurement')
    return dict(ttft_s=r.first_token_s, wall_s=r.seconds, token_sha=r.token_sha)


STATUS_CODES = {'pass': client.PASS, 'fail': client.FAIL, 'unchecked': client.UNCHECKED}
LANE_SAMPLE_S = 0.08                    # how often /v1/load is read while a multi-lane batch is open


class LaneSamples:
    """A ledger reading is evidence only if its entire request falls inside one open batch."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = None

    def begin(self):
        with self.lock:
            self.active = dict(samples=0, read_errors=0, peak_running=0, peak_waiting=0)

    def sample(self):
        with self.lock:
            batch = self.active
        if batch is None:
            return
        try:
            counts = client.load_counts(client.load_status(timeout=3))
        except client.ApiError:
            counts = None  # missing evidence, not zero active requests; never retain the response text
        with self.lock:
            if batch is not self.active:
                return
            if counts is None:
                batch['read_errors'] += 1
                return
            running, waiting = counts
            batch['samples'] += 1
            batch['peak_running'] = max(batch['peak_running'], running)
            batch['peak_waiting'] = max(batch['peak_waiting'], waiting)

    def close(self):
        with self.lock:
            batch, self.active = self.active, None
            return batch


def lane_evidence(rows, methods, lanes, neighbor):
    """A busy batch cannot supply missing evidence for a different batch."""
    evidence = {}
    for method in methods:
        mine = [r for r in rows if r['method'] == method]
        requested = min(lanes, WIDTHS.get(method, 1) + int(neighbor))
        peaks = [r['peak_running'] for r in mine]
        unread = sum(r['samples'] == 0 for r in mine)
        proved = sum(requested <= peak <= lanes for peak in peaks)
        if any(peak > lanes for peak in peaks):
            verdict = 'fail'
            reason = f'{method}: {max(peaks)} requests ran at once on a {lanes}-lane server, contradicting its lane ledger'
        elif unread:
            verdict = 'unchecked'
            reason = f'{method}: {unread} of {len(mine)} batches closed with no valid load reading'
        elif proved < len(mine):
            verdict = 'unchecked'
            reason = f'{method}: observed {requested} concurrent requests in only {proved} of {len(mine)} batches'
        else:
            verdict, reason = 'pass', None
        evidence[method] = dict(requested=requested, rows=len(mine), sampled_rows=len(mine) - unread, proved_rows=proved,
                                read_errors=sum(r['read_errors'] for r in mine),
                                peak_running=max(peaks, default=0),
                                peak_waiting=max((r['peak_waiting'] for r in mine), default=0),
                                verdict=verdict, reason=reason)
    worst = next((name for name in ('fail', 'unchecked') if any(x['verdict'] == name for x in evidence.values())), 'pass')
    return evidence, worst, '; '.join(x['reason'] for x in evidence.values() if x['reason']) or None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', choices=('prepare','all','academic','math','reading','media','code','repo'))
    p.add_argument('--data', type=Path, default=Path('work/evaluation'))
    p.add_argument('--sandbox-image')
    p.add_argument('--methods', nargs='+', choices=CHOICES, default=['auto','balanced','auto-v2','adaptive'])
    p.add_argument('--lanes', type=int, default=1, choices=range(1, MAX_PARALLEL + 1))
    p.add_argument('--neighbor', action='store_true', help='include a separate foreground stream during candidate trials')
    p.add_argument('--greedy-only', action='store_true')
    p.add_argument('--build')
    p.add_argument('--local-trial', action='store_true', help='bind the receipt to a local control/unbound launch')
    p.add_argument('--receipt', type=Path)
    a = p.parse_args(argv)
    if a.group == 'prepare':
        prepare(a.data)
        return 0
    if not a.receipt or not re.fullmatch('[0-9a-f]{12}', a.build or '') or len(set(a.methods)) != len(a.methods):
        p.error('supply distinct methods, --build and --receipt')
    if a.group in ('all','code','repo') and not re.fullmatch('sha256:[0-9a-f]{64}', a.sandbox_image or ''):
        p.error('use a trusted immutable local sandbox image')
    if ('assisted' in a.methods and a.group != 'code' or set(a.methods) & WIDTHS.keys() and a.group not in ('code','math')
            or a.neighbor and (a.lanes < 2 or not set(a.methods) <= WIDTHS.keys())):
        p.error('assisted requires code; best-N requires code or math; neighbor requires multi-lane best-N')
    if any(WIDTHS.get(m,1)>a.lanes or m in ('deep','maximum') for m in a.methods):
        p.error('width exceeds lanes or effort exceeds the 2050-token reserve')
    if a.greedy_only and any(WIDTHS.get(m, 1) > 1 for m in a.methods):
        p.error('--greedy-only cannot include best-N: a fan-out from a greedy seed also sends sampled proposals')
    if urlsplit(client.API_URL).hostname not in ('localhost','127.0.0.1','::1'):
        p.error('use a dedicated loopback service')
    load = client.settled_load()
    if (load['lanes'] != a.lanes or client.load_counts(load) != (0,0) or cache_parity.funded()!=0
            or client.window()!=262144):
        raise client.ApiError('need idle matching 256K server, prompt cache off')
    lab.check_reserve()
    tasks = fixtures(a)
    identity = [('[repo]'+c if isinstance(c,str) else c.id, None if isinstance(c,str) else pq.sha(c.messages)) for c,_ in tasks]
    if len(set(k for k,_ in identity)) != len(tasks) or not tasks:
        raise client.ApiError('empty or duplicate cases')
    hashes = {name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
              for name in ['qualification_cases.py','request_policy.py','verified.py'] + (['repo_workflow.py'] if a.group in ('repo','all') else [])}
    rows = []
    doc = dict(schema=cases.VERSION, trial_id=uuid.uuid4().hex, group=a.group, membership=pq.sha(identity),
               source=hashes, model=client.model_id(), engine=client.server_version(), build=a.build, lanes=a.lanes,
               reserve=2050, neighbor=a.neighbor, sandbox=a.sandbox_image, results=rows)
    if a.local_trial:
        doc.update(local_trial(doc['model'], a.build))
        if doc['draft_mode'] != 'dflash2':
            raise client.ApiError('local quality trials require DFlash2')
    low, stop = memory(), threading.Event()
    samples = LaneSamples() if a.lanes > 1 else None

    def monitor():
        nonlocal low
        while not stop.wait(LANE_SAMPLE_S if samples else .5):
            low = min(low, memory())
            if samples:
                samples.sample()

    with ThreadPoolExecutor(2) as pool:
        sampler = pool.submit(monitor)
        try:
            for i,seed in enumerate([None] if a.greedy_only else [None,4321,9377]):
                for j,(c,probe) in enumerate(tasks):
                    shift = (i+j)%len(a.methods)
                    for method in a.methods[shift:]+a.methods[:shift]:
                        if samples:
                            samples.begin()
                        neighbor_result = pool.submit(neighbor) if a.neighbor else None
                        title, category = ('repo-'+c,'repo') if isinstance(c,str) else (c.id,c.category)
                        try:
                            row = measure(c,probe,method,seed,a.sandbox_image,2050)
                        except client.ApiError as exc:
                            status = re.search(r'HTTP \d{3}',str(exc))
                            raise client.ApiError(f'{title} {method}: {status[0] if status else "invalid measurement or service error"}') from None
                        row.update(id=title,category=category)
                        if neighbor_result:
                            row['neighbor'] = neighbor_result.result()
                        if samples:
                            row.update(samples.close())
                        rows.append(row)
                        print(title, method, seed, row['reason'] or 'correct', row['elapsed_s'], flush=True)
        finally:
            stop.set()
            sampler.result()
    doc['min_available_gib'] = low
    doc['peak_running'] = max(r['peak_running'] for r in rows) if samples else None
    doc['summary'] = {m:stats([row for row in rows if row['method']==m]) for m in a.methods}
    doc['sampling'] = lab.summarize(rows)
    if a.neighbor and len({r['neighbor']['token_sha'] for r in rows}) != 1:
        raise client.ApiError('neighbor workload drifted')
    # The lane verdict is settled first, so the receipt and the exit code cannot disagree.
    if a.lanes > 1:
        doc['lanes_evidence'], doc['status'], doc['status_reason'] = lane_evidence(rows, a.methods, a.lanes, a.neighbor)
    else:
        doc.update(lanes_evidence={}, status='pass', status_reason=None)
    if doc['status'] != 'pass':
        print(f'lane evidence {doc["status"]}: {doc["status_reason"]}', flush=True)
    if a.local_trial and local_trial(doc['model'], a.build)['container_id'] != doc['container_id']:
        raise client.ApiError('qualification container changed during grading')
    write_receipt(a.receipt, doc)
    print(json.dumps(doc['summary']))
    return STATUS_CODES[doc['status']]


if __name__ == '__main__':
    client.run(main)
