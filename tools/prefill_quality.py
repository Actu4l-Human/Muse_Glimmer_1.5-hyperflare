#!/usr/bin/env python3
"""Compare held-out quality for two prefill builds labeled exact and fast.

  tools/prefill_quality.py --profile exact --build BUILD --receipt EXACT.json
  tools/prefill_quality.py --profile fast  --build BUILD --receipt FAST.json --compare EXACT.json

Add --json-pairs to both commands for a separate prompt-only vs JSON-schema experiment on the same eight JSON
tasks, with the original strict graders. It records end-to-end seconds, completion tokens and draft counts by mode.
Use --ledger-sweep instead for the same paired comparison across fixture seeds, report counts, sizes and depths.

Run each on a fresh, dedicated server: one stream, 262,144-token window, vision on, PDF=1 and PROMPT_CACHE_GIB=0.
To reproduce the published comparison, set DRAFTS=dflash2 explicitly on both launches; one lane now defaults to MTP.
Requests are greedy. Keep the same drafter on both runs: the tool checks whether drafts were used, not which
one ran. --profile labels the two builds; --build must name the same image for both runs.
The suite (tools/quality_cases.py) has fixed seeds and objective graders: SELECT statements run in a read-only
SQLite sandbox, JSON and tool calls are checked by type, long-context cases bury facts in seeded prose, and
image and PDF cases ask for values that no other check uses. No receipt holds generated text.

A receipt lists every case with its status (pass, fail, incomplete, error), a fixed reason code, the request hash,
token counts and the hashes of the reply and of its generated tokens. --compare joins two receipts by case id and
reports, per category, improvements (not pass -> pass), regressions (pass -> not pass), the net, and raw token drift
(the generated tokens differ) apart from the outcome. It refuses receipts that are not the same work: another suite
version or grader, another case list, request or prompt size, model, engine release, build or measurement setting,
the same run twice, or labels other than exact and fast.

Exit 0: every case finished and, with --compare, nothing regressed. 1: a case errored or did not finish (truncated,
empty, degenerate), or a case regressed. 2: could not run (server, receipts that are not comparable). 3: nothing
failed but telemetry the comparison needs (cached tokens, draft flag, token hash) was missing.
A baseline reply that is simply wrong is a recorded fail, not a failed run.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import uuid
from dataclasses import replace
from pathlib import Path

sys.dont_write_bytecode = True
import client
import quality_cases as qc
from receipts import write_receipt

SCHEMA = 'prefill-quality-v1'
PAIR_SCHEMA = 'prefill-json-pairs-v1'
PAIR_STATS = ('wall_s', 'drafted', 'accepted')
PROFILES = ('exact', 'fast')
STATUSES = ('pass', 'fail', 'incomplete', 'error')
ERROR_REASONS = frozenset({'request-failed', 'invalid-telemetry', 'cache-reused', 'no-drafts', 'not-greedy'})
REASONS = {'pass': (None,), 'fail': qc.FAIL_REASONS, 'incomplete': qc.INCOMPLETE_REASONS, 'error': ERROR_REASONS}
WINDOW = 262144
TIMEOUT = 1800
CASE_KEYS = ('id', 'category', 'status', 'reason', 'request_sha256', 'prompt_tokens', 'completion_tokens',
             'finish_reason', 'cached_tokens', 'drafts', 'token_sha', 'answer_sha256')


def sha(value) -> str:
    if isinstance(value, bytes):
        return hashlib.sha256(value).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def grader_sha256() -> str:
    """The bytes of the cases and graders and of the status rules of this file: a receipt is only comparable with
    one made by the same code."""
    return sha([sha(Path(qc.__file__).read_bytes()), sha(Path(__file__).read_bytes())])


def check_suite(cases, categories=qc.CATEGORIES):
    ids = [c.id for c in cases]
    if len(set(ids)) != len(ids) or any(c.id != c.id.strip() or not c.id for c in cases):
        raise ValueError('case ids must be unique')
    for category in categories:
        if sum(c.category == category for c in cases) < 2:
            raise ValueError(f'category {category} needs at least two independent cases')
    if {c.category for c in cases} != set(categories):
        raise ValueError('a case has an unknown category')


def request_body(case):
    """Exactly the arguments passed to client.chat; model identity is checked separately."""
    body = {'messages': case.messages, 'max_tokens': case.max_tokens, 'temperature': 0.0,
            'thinking': False, 'seed': qc.SEED}
    if case.tools:
        body['tools'] = case.tools
    if case.response_schema is not None:
        body['response_format'] = {'type': 'json_schema', 'json_schema': {
            'name': case.id, 'strict': True, 'schema': case.response_schema}}
    return body


def membership(rows) -> str:
    """One hash of the case list: ids, categories and request hashes, in run order."""
    return sha([[r['id'], r['category'], r['request_sha256']] for r in rows])


def classify(case, reply):
    """(status, reason) of a reply. Incomplete: it did not finish, or is not a reply. Then the grader decides."""
    calls = [{'name': c['name'], 'arguments': c['arguments']} for c in reply.tool_calls]
    if reply.finish_reason == 'length':
        return 'incomplete', 'truncated'
    if reply.finish_reason not in ('stop', 'tool_calls'):
        return 'incomplete', 'unexpected-finish'
    if not reply.content.strip() and not calls:
        return 'incomplete', 'empty'
    if client.degenerate(reply.content):
        return 'incomplete', 'degenerate'
    reason = case.grade(reply.content, calls)
    if reason is None:
        return 'pass', None
    if reason not in qc.FAIL_REASONS:
        raise ValueError(f'grader of {case.id} returned an unknown reason')
    return 'fail', reason


def valid_pair_stats(row):
    wall, drafted, accepted = (row[k] for k in PAIR_STATS)
    return ((wall is None or type(wall) in (float, int) and math.isfinite(wall) and wall > 0)
            and _int_or_none(drafted) and _int_or_none(accepted)
            and (drafted is None or accepted is None or accepted <= drafted))


def row_of(case, request_sha, reply=None, error=None):
    paired = case.category in qc.FORMATS
    row = dict.fromkeys(CASE_KEYS + PAIR_STATS if paired else CASE_KEYS)
    row.update(id=case.id, category=case.category, request_sha256=request_sha)
    if reply is None:
        row.update(status='error', reason=error)
        return row
    if paired:
        stats = {'wall_s': reply.seconds, 'drafted': reply.speculative.get('drafted'),
                 'accepted': reply.speculative.get('accepted')}
        if not valid_pair_stats(stats):
            row.update(status='error', reason='invalid-telemetry')
            return row
        row.update(stats)
    calls = [(c['name'], c['arguments']) for c in reply.tool_calls]
    prompt, completion, cached = reply.prompt_tokens, reply.usage.get('completion_tokens'), reply.cached_tokens
    drafts, sampling = reply.tensorfold.get('drafts'), reply.tensorfold.get('sampling')
    if (type(prompt) is not int or prompt <= 0 or type(completion) is not int or not 0 < completion <= case.max_tokens
            or not _int_or_none(cached)):
        row.update(status='error', reason='invalid-telemetry')
        return row
    status, reason = classify(case, reply)
    if paired and (reply.tool_calls or reply.finish_reason == 'tool_calls'):
        status, reason = 'incomplete', 'unexpected-finish'
    if cached:
        status, reason = 'error', 'cache-reused'
    elif drafts is False:
        status, reason = 'error', 'no-drafts'
    elif sampling not in (None, 'greedy'):
        status, reason = 'error', 'not-greedy'
    finish = reply.finish_reason if reply.finish_reason in ('stop', 'tool_calls', 'length') else None
    token_sha = reply.token_sha if re.fullmatch('[0-9a-fA-F]{1,64}', reply.token_sha or '') else None
    row.update(status=status, reason=reason, prompt_tokens=prompt,
               completion_tokens=completion, finish_reason=finish,
               cached_tokens=cached, drafts=drafts if type(drafts) is bool else None, token_sha=token_sha,
               answer_sha256=sha([reply.content, calls]))
    return row


def summarize(rows):
    count = {s: sum(r['status'] == s for r in rows) for s in STATUSES}
    missing = sum(r['status'] != 'error' and (r['cached_tokens'] is None or r['drafts'] is None
                                              or not r['token_sha'] or any(k in r and r[k] is None for k in PAIR_STATS))
                  for r in rows)
    summary = {'cases': len(rows), **count, 'telemetry_missing': missing}
    if rows and rows[0]['category'] in qc.FORMATS:
        summary['formats'] = {}
        for mode in qc.FORMATS:
            group = [r for r in rows if r['category'] == mode]
            # wrong-value means the strict parser succeeded, not that the answer was correct.
            valid = sum(r['status'] == 'pass' or r['reason'] in qc.JSON_VALUE_ERRORS for r in group)
            totals = {k: sum(r[k] for r in group) if all(r[k] is not None for r in group) else None
                      for k in (*PAIR_STATS, 'completion_tokens')}
            summary['formats'][mode] = {'cases': len(group), 'valid_json': valid,
                                        'correct': sum(r['status'] == 'pass' for r in group), **totals}
    return summary


def exit_status(summary):
    if summary['error'] or summary['incomplete']:
        return client.FAIL
    return client.UNCHECKED if summary['telemetry_missing'] else client.PASS


# ---- receipts ----

def _int_or_none(value):
    return value is None or (type(value) is int and value >= 0)


def validate(doc, label):
    """The receipt's structure; ValueError names the first thing wrong. The summary is recomputed, never trusted."""
    def need(ok, what):
        if not ok:
            raise ValueError(f'{label}: {what}')
    need(isinstance(doc, dict) and doc.get('schema') in (SCHEMA, PAIR_SCHEMA), 'not a prefill quality receipt')
    paired = doc['schema'] == PAIR_SCHEMA
    keys = set(CASE_KEYS + PAIR_STATS if paired else CASE_KEYS)
    categories = qc.FORMATS if paired else qc.CATEGORIES
    for key in ('suite_version', 'grader_sha256', 'membership_sha256', 'run_id', 'profile', 'build', 'model',
                'engine_version', 'measurement', 'cases', 'summary'):
        need(key in doc, f'no {key}')
    need(doc['profile'] in PROFILES, 'profile is not exact or fast')
    need(isinstance(doc['build'], str) and doc['build'], 'no build label')
    need(isinstance(doc['measurement'], dict), 'measurement is not an object')
    need(isinstance(doc['run_id'], str) and re.fullmatch('[0-9a-f]{32}', doc['run_id']), 'bad run id')
    rows = doc['cases']
    need(isinstance(rows, list) and rows, 'no cases')
    for row in rows:
        need(isinstance(row, dict) and set(row) == keys, 'a case does not have the receipt keys')
        need(isinstance(row['id'], str) and row['category'] in categories, 'bad case id or category')
        if paired:
            need(valid_pair_stats(row), 'invalid duration or draft counts')
        need(row['status'] in STATUSES and (row['reason'] is None or isinstance(row['reason'], str))
             and row['reason'] in REASONS[row['status']], 'case reason and status disagree')
        need(isinstance(row['request_sha256'], str) and re.fullmatch('[0-9a-f]{64}', row['request_sha256']), 'bad request hash')
        need(all(_int_or_none(row[k]) for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens')), 'bad token counts')
        need(row['token_sha'] is None or isinstance(row['token_sha'], str)
             and re.fullmatch('[0-9a-fA-F]{1,64}', row['token_sha']), 'bad token hash')
        if row['status'] != 'error':
            need(row['prompt_tokens'] and row['completion_tokens'] and isinstance(row['answer_sha256'], str)
                 and re.fullmatch('[0-9a-f]{64}', row['answer_sha256']), 'missing reply evidence')
            need(row['cached_tokens'] in (0, None) and (row['drafts'] is True or row['drafts'] is None),
                 'not a cache-off drafted reply')
            if row['status'] != 'incomplete':
                need(row['finish_reason'] in ('stop', 'tool_calls'), 'unexpected finish reason')
    need(len({r['id'] for r in rows}) == len(rows), 'case ids repeat')
    need(doc['membership_sha256'] == membership(rows), 'membership hash does not match the case list')
    need(doc['summary'] == summarize(rows), 'summary does not match the cases')
    return rows


COMPARED = ('schema', 'suite_version', 'grader_sha256', 'membership_sha256', 'build', 'model', 'engine_version', 'measurement')


def compare(ref, cand, ref_label='reference', cand_label='candidate'):
    """(status, report) for the exact receipt `ref` against the fast receipt `cand`; ValueError when the two are not
    the same work (nothing is scored then)."""
    ref_rows, cand_rows = validate(ref, ref_label), validate(cand, cand_label)
    if (ref['profile'], cand['profile']) != ('exact', 'fast'):
        raise ValueError(f'a comparison needs an exact reference and a fast candidate, not {ref["profile"]} and '
                         f'{cand["profile"]}')
    if ref['run_id'] == cand['run_id']:
        raise ValueError('both receipts are the same run')
    for key in COMPARED:
        if ref[key] != cand[key]:
            raise ValueError(f'receipts differ in {key}: not the same work')
    for a, b in zip(ref_rows, cand_rows):
        if (a['id'], a['request_sha256'], a['prompt_tokens']) != (b['id'], b['request_sha256'], b['prompt_tokens']):
            if a['status'] != 'error' and b['status'] != 'error':
                raise ValueError(f'case {a["id"]} was not given the same request or tokenized to another size')
    categories = {}
    regressions, improvements, drift_ids, unknown_ids = [], [], [], []
    for a, b in zip(ref_rows, cand_rows):
        cat = categories.setdefault(a['category'], {'cases': 0, 'exact_pass': 0, 'fast_pass': 0, 'improvements': 0,
                                                    'regressions': 0, 'net': 0, 'drift': 0})
        cat['cases'] += 1
        cat['exact_pass'] += a['status'] == 'pass'
        cat['fast_pass'] += b['status'] == 'pass'
        if a['status'] != 'pass' and b['status'] == 'pass':
            cat['improvements'] += 1
            improvements.append(a['id'])
        elif a['status'] == 'pass' and b['status'] != 'pass':
            cat['regressions'] += 1
            regressions.append(a['id'])
        cat['net'] = cat['improvements'] - cat['regressions']
        if not a['token_sha'] or not b['token_sha']:
            unknown_ids.append(a['id'])
        elif a['token_sha'] != b['token_sha']:
            cat['drift'] += 1
            drift_ids.append(a['id'])
    drift = {'different_tokens': len(drift_ids), 'ids': drift_ids, 'unknown': unknown_ids,
             'same_outcome_different_tokens': sum(
                 1 for a, b in zip(ref_rows, cand_rows) if a['id'] in drift_ids and a['status'] == b['status'])}
    report = {'categories': categories, 'improvements': improvements, 'regressions': regressions,
              'net': len(improvements) - len(regressions), 'token_drift': drift,
              'exact_summary': ref['summary'], 'fast_summary': cand['summary']}
    if regressions or any(s['error'] or s['incomplete'] for s in (ref['summary'], cand['summary'])):
        return client.FAIL, report
    if ref['summary']['telemetry_missing'] or cand['summary']['telemetry_missing'] or unknown_ids:
        return client.UNCHECKED, report
    return client.PASS, report


# ---- live run ----

def preflight():
    """Identity of the server this run measures; ApiError unless it is an idle single-stream 256K server."""
    version = client.server_version()
    status = client.load_status()
    window = client.window()
    if status['lanes'] != 1 or window != WINDOW:
        raise client.ApiError(f'prefill quality needs a single-stream {WINDOW}-token server '
                              f'(lanes {status["lanes"]}, window {window})')
    running, waiting = client.load_counts(status)
    if running or waiting:
        raise client.ApiError(f'server is not idle (running {running}, waiting {waiting}): use a dedicated server')
    plan = client.get_json('/v1/memory').get('prompt_cache_plan') or {}
    if type(plan.get('budget_bytes')) is not int or plan['budget_bytes'] != 0:
        raise client.ApiError('prefill quality needs a confirmed zero cache budget (PROMPT_CACHE_GIB=0)')
    return {'model': client._one_line(client.model_id()), 'engine_version': version, 'lanes': 1, 'window': WINDOW}


def run_cases(cases):
    rows = []
    for case in cases:
        body = request_body(case)
        request_sha = sha(body)
        try:
            reply = client.chat(**body, timeout=TIMEOUT)
            row = row_of(case, request_sha, reply)
        except client.ApiError:
            row = row_of(case, request_sha, error='request-failed')
        rows.append(row)
        print(f'{case.id}: {row["status"]}{" (" + row["reason"] + ")" if row["reason"] else ""} '
              f'prompt={row["prompt_tokens"]} completion={row["completion_tokens"]}', flush=True)
    return rows


def run_identity(args, identity, cases):
    measurement = {'temperature': 0.0, 'seed': qc.SEED, 'thinking': False, 'stream': False, 'lanes': identity['lanes'],
                   'window': identity['window'], 'prompt_cache': 'off', 'drafting': 'default',
                   'reply_limits': {case.id: case.max_tokens for case in cases}}
    if getattr(args, 'ledger_sweep', False):
        measurement['ledger_sweep'] = qc.ledger_design()
    return {'suite_version': qc.VERSION, 'grader_sha256': grader_sha256(), 'build': client._one_line(args.build),
            'model': identity['model'], 'engine_version': identity['engine_version'], 'measurement': measurement}


def build_receipt(args, identity, cases, rows):
    schema = PAIR_SCHEMA if cases[0].category in qc.FORMATS else SCHEMA
    return {'schema': schema, **run_identity(args, identity, cases), 'membership_sha256': membership(rows),
            'run_id': uuid.uuid4().hex, 'profile': args.profile, 'cases': rows, 'summary': summarize(rows)}


def print_report(status, report):
    for name, c in report['categories'].items():
        print(f'{name}: exact {c["exact_pass"]}/{c["cases"]}, fast {c["fast_pass"]}/{c["cases"]}, '
              f'improvements {c["improvements"]}, regressions {c["regressions"]}, net {c["net"]:+d}, '
              f'token drift {c["drift"]}')
    d = report['token_drift']
    print(f'net {report["net"]:+d} ({len(report["improvements"])} improved, {len(report["regressions"])} regressed); '
          f'raw token drift in {d["different_tokens"]} case(s), {d["same_outcome_different_tokens"]} of them with '
          f'the same outcome; token hash unknown for {len(d["unknown"])}')
    for label, ids in (('REGRESSED', report['regressions']), ('improved', report['improvements'])):
        if ids:
            print(f'{label}: {", ".join(ids)}')


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--profile', choices=PROFILES, required=True, help='label this run as the reference or candidate')
    p.add_argument('--build', required=True, help='the image build ID; the exact and fast runs must name the same one')
    p.add_argument('--max-tokens', type=int, help='replace all per-case reply budgets, identically on both servers')
    suite = p.add_mutually_exclusive_group()
    suite.add_argument('--json-pairs', action='store_true', help='compare prompt-only and schema-constrained JSON requests')
    suite.add_argument('--ledger-sweep', action='store_true', help='paired ledgers across seeds, report counts, sizes and depths')
    p.add_argument('--receipt', type=Path, required=True, help='where to write this run\'s receipt')
    p.add_argument('--compare', type=Path, metavar='FILE', help='the exact receipt to compare against (--profile fast)')
    a = p.parse_args()
    if not a.build.strip() or not a.build.isprintable():
        p.error('--build must be a printable build ID')
    if a.compare and a.profile != 'fast':
        p.error('--compare goes with --profile fast: the reference is the exact run')
    if a.profile == 'fast' and not a.compare:
        p.error('--profile fast needs --compare EXACT.json')
    if a.compare and a.receipt.resolve() == a.compare.resolve():
        p.error('--receipt would overwrite the receipt it compares with')
    paired = a.json_pairs or a.ledger_sweep
    if not paired and not qc.sandbox_supported():
        raise client.ApiError('this Python has no sqlite3 limits; the SELECT sandbox cannot run')

    if a.max_tokens is not None and not 1 <= a.max_tokens <= 16384:
        p.error('--max-tokens must be between 1 and 16384')
    cases = qc.json_pairs(qc.ledger_design() if a.ledger_sweep else None) if paired else qc.build_cases()
    if a.max_tokens is not None:
        cases = [replace(c, max_tokens=a.max_tokens) for c in cases]
    check_suite(cases, qc.FORMATS if paired else qc.CATEGORIES)
    ref = None
    if a.compare:
        try:
            raw = a.compare.read_bytes()
            ref = json.loads(raw)
            ref_rows = validate(ref, str(a.compare))
        except (OSError, ValueError) as exc:
            raise client.ApiError(f'cannot use the reference receipt: {exc}') from None
        mine = [[c.id, c.category, sha(request_body(c))] for c in cases]
        if [[r['id'], r['category'], r['request_sha256']] for r in ref_rows] != mine:
            raise client.ApiError('the reference receipt was recorded for other cases or requests than this tool builds')
    identity = preflight()
    if ref is not None:
        expected = run_identity(a, identity, cases)
        if ref['profile'] != 'exact' or any(ref[k] != value for k, value in expected.items()):
            raise client.ApiError('the reference has a different profile, grader, build, model or measurement settings')
    rows = run_cases(cases)
    doc = build_receipt(a, identity, cases, rows)
    status = exit_status(doc['summary'])
    print(f'prefill_quality [{a.profile}]: {doc["summary"]}')
    if ref is not None:
        try:
            status, report = compare(ref, doc)
        except ValueError as exc:
            raise client.ApiError(f'receipts are not comparable: {exc}') from None
        doc['comparison'] = {'reference_receipt_sha256': sha(raw), 'reference_run_id': ref['run_id'],
                             'reference_profile': ref['profile'], 'status': status, **report}
        print_report(status, report)
    write_receipt(a.receipt, doc)
    print(f'prefill_quality: {("PASS", "FAIL", "CANNOT RUN", "UNCHECKED")[status]}; receipt {a.receipt}')
    return status


if __name__ == '__main__':
    client.run(main)
