#!/usr/bin/env python3
"""Measure correct answers, generated tokens and time on one dedicated 256K exact DFlash2 server, cache off.

  quality_lab.py thinking --build BUILD --receipt thinking.json
  quality_lab.py behavior --profiles instant --local-trial --build BUILD --receipt behavior.json
  quality_lab.py calculations --build BUILD --receipt ledgers.json
  quality_lab.py fetch --data work/evaluation
  quality_lab.py skills --build BUILD --data work/evaluation --sandbox-image sha256:... --receipt tasks.json

Only fetch downloads public fixtures. Skills uses the local, immutable Python image for isolated grading, never
executes answers on the host, and needs PDF=1 for the applied cases. Errors in infrastructure or telemetry stop
measurement. A wrong answer (including an answer cut short) counts against accuracy, not as a broken experiment.
"""
import argparse
import collections
import functools
import json
from pathlib import Path
import re
import statistics
import time
from urllib.parse import urlsplit
import uuid

import client
import prefill_quality as pq
import quality_cases as qc
import thinkcheck
from receipts import local_trial, write_receipt
from request_policy import PROFILES, ROUTERS, reasoning as reasoning_settings, resolve

METHODS = ('direct', 'bounded', 'extraction', 'calculator')
REPORTS = {'type': 'object', 'required': ['reports'], 'additionalProperties': False, 'properties': {
    'reports': {'type': 'array', 'items': {'type': 'object', 'required': ['depot', 'pallets'],
                'additionalProperties': False, 'properties': {'depot': {'type': 'string'}, 'pallets': {'type': 'integer'}}}}}}
CALCULATOR = {'type': 'function', 'function': {'name': 'sum_depots', 'parameters': REPORTS,
              'description': 'Compute the highest depot and total from every source report, exactly once.'}}


class Truncated(Exception):
    """A measured outcome, never a correct answer."""


def options(profile, seed, answer_tokens, *, reserve=0):
    opts = dict(temperature=0.0, seed=qc.SEED, **reasoning_settings(profile, answer_tokens, reserve=reserve))
    if seed is not None:
        opts.update(temperature=1.0, top_p=.95, top_k=20, seed=seed)
    return opts


class Trial:
    """Bind all turns of a task to one decoding policy. Keep evidence, not conversations or answers."""
    def __init__(self, profile, seed, *, reserve=0, answer_tokens=None):
        self.profile, self.seed, self.requests = profile, seed, []
        self.reserve, self.answer_tokens = reserve, answer_tokens
        self.mode = 'greedy' if seed is None else 'sampled'

    def ask(self, messages, *, max_tokens, **extra):
        profile = resolve(self.profile, messages, tools=extra.get('tools'), response_format=extra.get('response_format'))
        allowance = self.answer_tokens or max_tokens
        opts = options(profile, self.seed, allowance, reserve=self.reserve)
        request = client.chat_body(messages, **opts, **extra)
        start = time.monotonic()
        r = client.chat(messages, timeout=1200, **opts, **extra)
        seconds = time.monotonic() - start
        n, reasoning = thinkcheck.counts(r)
        prompt = r.prompt_tokens
        limit = PROFILES[profile][1]
        if (type(prompt) is not int or prompt < 1 or type(n) is not int or not 0 < n <= opts['max_tokens'] + self.reserve
                or type(r.cached_tokens) is not int or r.cached_tokens != 0 or type(reasoning) is not int
                or thinkcheck.count_problem(r) or reasoning > limit + int(bool(limit))
                or (self.reserve and n - reasoning > allowance)
                or r.tensorfold.get('sampling') != ('greedy' if self.seed is None else 'exact')
                or r.tensorfold.get('drafts') is not True or not re.fullmatch('[0-9a-fA-F]{1,64}', r.token_sha or '')
                or r.finish_reason not in ('stop', 'tool_calls', 'length')):
            raise client.ApiError('missing or contradictory sampling, draft, cache, token or budget evidence')
        self.requests.append({'request_sha256': pq.sha(request), 'token_sha': r.token_sha,
                              'workload_sha256': pq.sha({k: v for k, v in request.items() if k != 'model'}),
                              'answer_sha256': pq.sha([r.content, r.reasoning,
                                                      [(c['name'], c['arguments']) for c in r.tool_calls]]),
                              'profile': profile, 'answer_allowance': allowance, 'thinking_budget': limit,
                              'prompt': prompt, 'output': n, 'reasoning': reasoning, 'answer': n - reasoning,
                              'finish': r.finish_reason, 'seed': opts['seed'], 'mode': self.mode,
                              'wall_s': round(seconds, 6), 'cached': r.cached_tokens,
                              'ttft_s': r.tensorfold.get('time_to_first_token') if type(
                                  r.tensorfold.get('time_to_first_token')) in (int, float) else None})
        if r.finish_reason == 'length':
            raise Truncated
        return r


def calculate(source, data):
    """Closed calculator, not a general expression evaluator. The input must cover every source record."""
    if not isinstance(data, dict) or data.keys() != {'reports'} or not isinstance(data['reports'], list):
        return None
    items = []
    for r in data['reports']:
        if (not isinstance(r, dict) or r.keys() != {'depot', 'pallets'} or not isinstance(r['depot'], str)
                or type(r['pallets']) is not int):
            return None
        items.append((r['depot'], r['pallets']))
    records = [(k, int(n)) for k, n in re.findall(r'\bDepot ([A-Z]+) received ([0-9]+) pallets\.', source)]
    if not items or collections.Counter(items) != collections.Counter(records):
        return None
    return {'top': max(items, key=lambda pair: pair[1])[0], 'total': sum(v for _, v in items)}


def constrained(name, schema):
    return {'type': 'json_schema', 'json_schema': {'name': name, 'strict': True, 'schema': schema}}


def ledger_task(case, method, ask):
    source = case.messages[0]['content']
    schema = constrained(case.id, case.response_schema)
    if method in ('direct', 'bounded'):
        answer = ask(case.messages, max_tokens=4096, response_format=schema)
    else:
        prefix = source.split('\n\nUsing only the depot reports', 1)[0]
        question = prefix + '\n\nExtract every depot report once as depot (name) and pallets (integer).'
        history = [{'role': 'user', 'content': question}]
        if method == 'extraction':
            r = ask(history, max_tokens=4096, response_format=constrained('reports', REPORTS))
            if r.finish_reason != 'stop' or r.tool_calls:
                return 'unexpected-call'
            raw = r.content
        else:
            history[0]['content'] += ' Use sum_depots, then return its top and total as JSON only.'
            r = ask(history, max_tokens=4096, tools=[CALCULATOR], parallel_tool_calls=False,
                    tool_choice={'type': 'function', 'function': {'name': 'sum_depots'}})
            if r.finish_reason != 'tool_calls' or len(r.tool_calls) != 1:
                return 'wrong-call-count'
            call = r.tool_calls[0]
            if call['name'] != 'sum_depots' or not call['id']:
                return 'wrong-call'
            raw = call['arguments']
        try:
            verified = calculate(source, qc.parse_json(raw) if isinstance(raw, str) else raw)
        except ValueError:
            return 'bad-json'
        if verified is None:
            return 'unverified-records'
        result = json.dumps(verified)
        if method == 'extraction':
            return case.grade(result, [])
        history += [{'role': 'assistant', 'content': r.content, 'tool_calls': [
                        {'type': 'function', 'id': call['id'], 'function': {'name': call['name'], 'arguments': raw}}]},
                    {'role': 'tool', 'tool_call_id': call['id'], 'name': 'sum_depots', 'content': result}]
        answer = ask(history, max_tokens=4096, tools=[CALCULATOR], tool_choice='none', response_format=schema)
    if answer.finish_reason != 'stop' or answer.tool_calls:
        return 'unexpected-call'
    return case.grade(answer.content, [])


def single(case, ask):
    extra = {}
    if case.tools:
        extra['tools'] = case.tools
    if case.response_schema:
        extra['response_format'] = constrained(case.id, case.response_schema)
    r = ask(case.messages, max_tokens=case.max_tokens, **extra)
    if not r.content.strip() and not r.tool_calls:
        return 'empty'
    if not case.tools and (r.tool_calls or r.finish_reason != 'stop'):
        return 'unexpected-call'
    return case.grade(r.content, r.tool_calls)


def measure(task, profile, seed, *, reserve=0, answer_tokens=None):
    trial = Trial(profile, seed, reserve=reserve, answer_tokens=answer_tokens)
    began = time.monotonic()
    try:
        reason = task(trial.ask)
    except Truncated:
        reason = 'truncated'
    if not trial.requests or (reason is not None and not re.fullmatch('[a-z0-9_-]{1,64}', reason)):
        raise client.ApiError('no measurement or invalid outcome code')
    return {'profile': profile, 'seed': seed, 'correct': reason is None, 'reason': reason,
            'requests': trial.requests, 'elapsed_s': round(time.monotonic() - began, 6)}


def strategy(row):
    """How a row's requests were decoded, read from the requests themselves: 'greedy' or 'sampled' when every request
    says so, 'mixed' when a fan-out used both, and 'unknown' when a request carries no mode. The seed a row was
    started with is never the answer: a best-N method started from a greedy seed sends sampled proposals too."""
    modes = {q.get('mode') for q in row['requests']}
    if not modes or modes - {'greedy', 'sampled'}:
        return 'unknown'
    return 'mixed' if len(modes) > 1 else next(iter(modes))


def summarize(rows):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r['method'] + '/' + strategy(r)].append(r)
    summary = {}
    for key, cases in groups.items():
        calls = [q for r in cases for q in r['requests']]
        elapsed = sum(r['elapsed_s'] for r in cases)
        passed = sum(r['correct'] for r in cases)
        summary[key] = {'cases': len(cases), 'correct': passed, 'task_s': round(elapsed, 4),
                        'correct_per_minute': round(60 * passed / elapsed, 4) if elapsed else None,
                        'truncated': sum(r['reason'] == 'truncated' for r in cases),
                        'median_elapsed_s': round(statistics.median(r['elapsed_s'] for r in cases), 4),
                        'model_s': round(sum(q['wall_s'] for q in calls), 3),
                        'output_tokens': sum(q['output'] for q in calls),
                        'reasoning_tokens': sum(q['reasoning'] for q in calls)}
    return summary


def workloads(args):
    if args.suite == 'calculations':
        guided = (c for c in qc.json_pairs(qc.ledger_design()) if c.category == 'schema')
        for i, case in enumerate(guided):
            for method in (METHODS[i % 4:] + METHODS[:i % 4]):
                yield case.id, 'ledger', method, 'balanced' if method == 'bounded' else 'instant', None, \
                    functools.partial(ledger_task, case, method)
        return
    agents = []
    if args.suite == 'thinking':
        cases = [qc.word_problem(), qc.count_problem(), qc.seating_puzzle()]
        small = {f'budget-n{n}': {'nominal_tokens': 2048, 'seed': 9500 + n, 'reports': n, 'depth_pct': 50}
                 for n in (6, 8)}
        cases.extend(c for c in qc.json_pairs(small) if c.category == 'schema')
    else:
        cases = []
        if args.suite == 'behavior':
            import behavior_cases
            agents = list(behavior_cases.cases())
        elif args.suite == 'heldout' and args.group != 'code':
            import heldout_cases
            cases.extend(heldout_cases.cases(args.data))
            agents = [('heldout-agent-' + language, 'agent', functools.partial(heldout_cases.agent_case, language=language))
                      for language in ('en', 'ru')]
        elif args.suite == 'skills':
            if args.group in ('academic', 'instructions', 'all'):
                import academic_cases
                cases.extend(c for c in academic_cases.cases(args.data)
                             if args.group != 'instructions' or c.category == 'ifeval')
            if args.group in ('applied', 'all'):
                import applied_cases
                cases.extend(applied_cases.cases())
                agents = [('agent-' + language, 'agent', functools.partial(applied_cases.agent_case, language=language))
                          for language in ('en', 'ru')]
        if args.suite in ('skills', 'heldout') and args.group in ('code', 'all'):
            import code_sandbox
            if args.suite == 'heldout':
                import heldout_code as coding_suite
            else:
                import code_cases as coding_suite
            grade = functools.partial(code_sandbox.evaluate, args.sandbox_image)
            coding = coding_suite.cases(args.data, grade)
            if not coding or any(c.grade(*c.reference) is not None for c in coding):
                raise client.ApiError('a trusted reference failed in the sandbox; no submissions sent')
            cases.extend(coding)
    tasks = [(c.id, c.category, functools.partial(single, c)) for c in cases] + agents
    if not tasks or len({t[0] for t in tasks}) != len(tasks):
        raise client.ApiError('empty or duplicate quality fixtures')
    profiles = args.profiles or {'thinking': ['instant', 'balanced', 'reasoning', 'deep', 'maximum'],
                                 'heldout': ['instant', 'balanced', 'auto']}.get(
        args.suite, ['instant', 'balanced'])
    for i, seed in enumerate([None, *args.seeds]):
        # Rotate the first policy on each paired task. Freeze routing on the request alone, never the grade.
        for j, (name, category, task) in enumerate(tasks):
            offset = (i + j) % len(profiles) if args.suite == 'heldout' else 0
            for profile in profiles[offset:] + profiles[:offset]:
                yield name, category, profile, profile, seed, task


def check_reserve():
    """A label alone cannot establish the server's independent answer cap."""
    r = client.chat(thinkcheck.ASK, max_tokens=8, thinking=True, thinking_token_budget=16, reasoning_effort='low',
                    ignore_eos=True, timeout=120)
    n, thoughts = thinkcheck.counts(r)
    if (r.finish_reason != 'length' or thinkcheck.count_problem(r) or not thoughts or not n or n - thoughts != 8):
        raise client.ApiError('no evidence of a separate answer budget; use a server with THINKING_RESERVE set')


def behavior_grader_sha256():
    """Bind behavior comparisons to the case, grading, routing, and measurement code."""
    root = Path(__file__).parent
    return pq.sha([pq.sha((root / name).read_bytes())
                   for name in ('behavior_cases.py', 'quality_lab.py', 'request_policy.py',
                                'quality_cases.py', 'thinkcheck.py', 'prefill_quality.py')])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('suite', choices=('thinking', 'calculations', 'skills', 'heldout', 'behavior', 'fetch'))
    p.add_argument('--local-trial', action='store_true', help='bind the receipt to a local control/unbound launch')
    p.add_argument('--data', type=Path, default=Path('work/evaluation'))
    p.add_argument('--group', choices=('academic', 'applied', 'instructions', 'code', 'noncode', 'all'), default='all')
    p.add_argument('--sandbox-image', help='trusted local Python image ID (sha256:...) for code grading')
    p.add_argument('--profiles', nargs='+', choices=[*PROFILES, *ROUTERS])
    p.add_argument('--answer-tokens', type=int, help='override every answer allowance in skills or heldout')
    p.add_argument('--reserve', type=int, default=0, help='server THINKING_RESERVE value (answer-only max_tokens)')
    p.add_argument('--seeds', type=int, nargs='+', help='sampled seeds in addition to greedy (default: 4321 9377)')
    p.add_argument('--receipt', type=Path)
    p.add_argument('--build', help='operator label printed by the launcher')
    a = p.parse_args(argv)
    if a.suite == 'fetch':
        if a.group not in ('academic', 'code', 'all'):
            p.error('fetch takes --group academic, code or all')
        if a.group in ('academic', 'all'):
            import academic_cases
            academic_cases.download(a.data)
        if a.group in ('code', 'all'):
            import code_cases
            code_cases.download(a.data)
        return client.PASS
    if not a.receipt or not a.build or not re.fullmatch('[0-9a-f]{12}', a.build):
        p.error('provide --receipt and the 12-hex --build ID')
    if a.suite in ('skills', 'heldout') and a.group in ('code', 'all') and not a.sandbox_image:
        p.error('code evaluation requires --sandbox-image')
    if a.suite == 'calculations' and (a.profiles or a.seeds):
        p.error('calculations uses four fixed greedy methods')
    if a.suite == 'heldout' and a.group not in ('all', 'code', 'noncode'):
        p.error('heldout takes --group all, code or noncode')
    if a.suite == 'skills' and a.group == 'noncode':
        p.error('noncode is for heldout only')
    if a.suite not in ('skills', 'heldout') and (a.group != 'all' or a.answer_tokens is not None):
        p.error('group selection and answer overrides require skills or heldout')
    if a.answer_tokens is not None and not 1 <= a.answer_tokens <= 65535:
        p.error('use an answer allowance of 1–65535')
    if a.reserve and not 1 <= a.reserve <= 65535:
        p.error('reserve must be 0–65535')
    if a.reserve:
        profiles = a.profiles or (list(PROFILES) if a.suite == 'thinking' else ['balanced'])
        if any(PROFILES['extended' if k == 'adaptive' else 'balanced' if k in ROUTERS else k][1] >= a.reserve for k in profiles):
            p.error('reserve needs room for the thinking budget plus closing token')
    a.seeds = a.seeds or [4321, 9377]
    if (len(set(a.seeds)) != len(a.seeds) or any(not 0 <= s < 2**31 for s in a.seeds)
            or a.profiles and len(set(a.profiles)) != len(a.profiles)):
        p.error('use unique profiles and distinct non-negative 31-bit seeds')
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('use a dedicated loopback server')
    identity = pq.preflight()
    if a.local_trial:
        identity.update(local_trial(identity['model'], a.build))
        if identity['draft_mode'] != 'dflash2':
            raise client.ApiError('local quality trials require DFlash2')
    if a.reserve:
        check_reserve()
    doc = {'schema': 'quality-lab-v1', 'trial_id': uuid.uuid4().hex, **identity, 'build': a.build,
           'suite': a.suite, 'group': a.group, 'profiles': PROFILES, 'reserve': a.reserve,
           'answer_tokens': a.answer_tokens, 'results': []}
    if a.suite == 'calculations':
        doc['design'] = qc.ledger_design()
    if a.suite == 'behavior':
        doc['grader_sha256'] = behavior_grader_sha256()
    if a.suite in ('skills', 'heldout') and a.group in ('code', 'all'):
        doc['sandbox'] = a.sandbox_image
    for name, category, method, profile, seed, task in workloads(a):
        try:
            row = measure(task, profile, seed, reserve=a.reserve, answer_tokens=a.answer_tokens)
        except client.ApiError as exc:
            # HTTP errors may quote the input. Expose only the task and HTTP status in that case.
            status = re.search(r'answered HTTP \d{3}', str(exc))
            detail = status[0] if status else client._one_line(exc)
            raise client.ApiError(f'{name} {method}: {detail}') from None
        doc['results'].append({'id': name, 'category': category, 'method': method, **row})
        print(name, method, seed, row['reason'] or 'correct', row['elapsed_s'], flush=True)
    if a.local_trial and local_trial(identity['model'], a.build)['container_id'] != identity['container_id']:
        raise client.ApiError('qualification container changed during grading')
    doc['summary'] = summarize(doc['results'])
    write_receipt(a.receipt, doc)
    print(json.dumps(doc['summary'], sort_keys=True))
    return client.PASS


if __name__ == '__main__':
    client.run(main)
