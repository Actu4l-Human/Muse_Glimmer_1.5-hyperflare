#!/usr/bin/env python3
"""Compare local checkpoint trials without treating a model change as a kernel promotion.

  compare_checkpoints.py speed A1.jsonl B1.jsonl B2.jsonl A2.jsonl
  compare_checkpoints.py behavior A.json B.json

Speed takes four independent --local-trial ratchet launches in counterbalanced order (default, comparison,
comparison, default), one decoder and sampling policy. Arm checkpoint names and revisions come from the receipts.
Launch spread and B/A ratios describe observed variation, not a tie threshold. Behavior compares quality_lab.py
behavior receipts. Pair the first request of each task: later tool results and turn counts can legitimately differ,
and their time is charged. Compare pass counts across paired draws once per scenario within each method.
"""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path
import re
from statistics import mean, median

import ratchet_score as score


LAUNCH = ('checkpoint', 'revision', 'model', 'trial_id', 'container_id', 'image_id', 'engine_version', 'build', 'draft_mode')
ENGINE_IDENTITY = ('image_id', 'engine_version', 'build')


def check_launches(headers):
    for h in headers:
        if (not re.fullmatch('[0-9a-f]{40}', h['revision']) or not re.fullmatch('[0-9a-f]{64}', h['container_id'])
                or not re.fullmatch('sha256:[0-9a-f]{64}', h['image_id']) or not score.TRIAL_ID.fullmatch(h['trial_id'])
                or not re.fullmatch('[0-9a-f]{12}', h['build']) or h['draft_mode'] not in ('0', '1', 'dflash2')
                or h['checkpoint'].split('/')[-1] != h['model']):
            raise ValueError('invalid checkpoint or launch evidence')
    for field in ('trial_id', 'container_id'):
        if len({h[field] for h in headers}) != len(headers):
            raise ValueError('reused trial or container')
    for field in (*ENGINE_IDENTITY, 'draft_mode', 'suite'):
        if len({h[field] for h in headers}) != 1:
            raise ValueError(f'different {field} across trials')
    if headers[0]['revision'] == headers[1]['revision']:
        raise ValueError('expected two checkpoint revisions')


def arm_name(header):
    return {key: header[key] for key in ('checkpoint', 'revision', 'draft_mode')}


def performance(trials):
    headers = [next(iter(run.values())) for run in trials]
    check_launches(headers)
    settings = score.sampling(trials)
    for run, head in zip(trials, headers):
        if run.keys() != trials[0].keys():
            raise ValueError('different fixtures or repetitions')
        for key, row in run.items():
            if (any(row[k] != head[k] for k in LAUNCH) or row['drafts_enabled'] != (head['draft_mode'] != '0')
                    or not re.fullmatch('[0-9a-f]{64}', row['workload_sha256'])
                    or any(row[k] != trials[0][key][k] for k in ('workload_sha256', 'prompt_tokens', 'max_tokens', 'seed'))):
                raise ValueError('different input, decoder or launch within a run')
    result = {k: headers[0][k] for k in ENGINE_IDENTITY} | {'sampling': settings or 'greedy'}
    outputs = []
    for name, indexes in (('default', (0, 3)), ('comparison', (1, 2))):
        pair = [trials[i] for i in indexes]
        score.check_work(pair, False)
        replies = score.outputs(pair)
        varying = score.unstable(replies)
        if varying:
            raise ValueError(f'unstable output within {name}: {", ".join(varying)}')
        outputs.append(replies)
        rows, launches = [], []
        for i, run in zip(indexes, pair):
            tokens, elapsed = 0, 0
            for row in run.values():
                tokens += row['completion_tokens']
                elapsed += row['wall_s']
                rows.append(row)
            launches.append(dict(trial_id=headers[i]['trial_id'], container_id=headers[i]['container_id'],
                                 output_tokens=tokens, elapsed_s=elapsed, output_tps=tokens / elapsed))
        rates = [launch['output_tps'] for launch in launches]
        total = sum(launch['output_tokens'] for launch in launches)
        offered = sum(r['drafted'] for r in rows)
        kept = sum(r['accepted'] for r in rows)
        if rows[0]['drafts_enabled'] and not offered:
            raise ValueError('no observed draft proposals')
        result[name] = dict(**arm_name(rows[0]), requests=len(rows), output_tokens=total,
                            output_tps=total / sum(launch['elapsed_s'] for launch in launches),
                            launches=launches, output_tps_relative_range=(max(rates) - min(rates)) / mean(rates),
                            median_decode_tps=median(r['decode_tps'] for r in rows),
                            median_ttft_s=median(r['ttft_s'] for r in rows),
                            accepted=kept, drafted=offered, acceptance=kept / offered if offered else None,
                            tokens_per_round=total / sum(r['rounds'] for r in rows))
    result['paired_output_tps_ratios'] = [b['output_tps'] / a['output_tps']
                                          for a, b in zip(result['default']['launches'], result['comparison']['launches'])]
    default_outputs, comparison_outputs = outputs
    mismatches = []
    for fixture in sorted(default_outputs):
        (a_token, a_answer), = default_outputs[fixture]
        (b_token, b_answer), = comparison_outputs[fixture]
        if a_token != b_token or a_answer != b_answer:
            mismatches.append(dict(fixture=fixture, token_mismatch=a_token != b_token, answer_mismatch=a_answer != b_answer))
    result['output_mismatches'] = mismatches
    return result


def _summarize_scenarios(scenarios):
    rows, wins, losses = [], 0, 0
    for (category, case), counts in sorted(scenarios.items()):
        rows.append(dict(category=category, id=case, **counts))
        wins += counts['comparison_correct'] > counts['default_correct']
        losses += counts['comparison_correct'] < counts['default_correct']
    discordant = wins + losses
    # Under the paired sign-test null, the signs of the non-tied scenario differences are fair coin flips.
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(wins, losses) + 1)) / 2**discordant) if discordant else None
    return dict(scenarios=rows, wins=wins, losses=losses, ties=len(rows) - discordant, sign_test_p_value=p)


def behavior(default, comparison):
    check_launches([default, comparison])
    if (default['suite'] != 'behavior' or default['draft_mode'] != 'dflash2'
            or not re.fullmatch('[0-9a-f]{64}', default['grader_sha256'])
            or any(default[k] != comparison[k] for k in ('grader_sha256', 'reserve'))):
        raise ValueError('different behavior grader or settings')
    result, paired = {k: default[k] for k in ENGINE_IDENTITY}, []
    for name, doc in (('default', default), ('comparison', comparison)):
        tasks = {}
        elapsed = 0
        for row in doc['results']:
            key = (row['category'], row['id'], row['method'], row['seed'])
            calls = row['requests']
            mode = 'greedy' if row['seed'] is None else 'sampled'
            if (key in tasks or type(row['correct']) is not bool or (row['reason'] is None) != row['correct']
                    or not score.positive(row['elapsed_s']) or not calls
                    or any(c['mode'] != mode or not re.fullmatch('[a-f0-9]{64}', c['workload_sha256']) for c in calls)):
                raise ValueError('inconsistent behavior task')
            tasks[key] = row
            elapsed += row['elapsed_s']
        if not tasks:
            raise ValueError('empty behavior receipt')
        passed = sum(r['correct'] for r in tasks.values())
        result[name] = dict(**arm_name(doc), correct=passed, tasks=len(tasks), correct_per_minute=60 * passed / elapsed,
                            reasons=Counter(r['reason'] for r in tasks.values() if not r['correct']))
        paired.append(tasks)
    a, b = paired
    if a.keys() != b.keys():
        raise ValueError('different behavior tasks, policies or seeds')
    categories, by_method = {}, {}
    for key in a:
        first, second = a[key]['requests'][0], b[key]['requests'][0]
        if any(first[k] != second[k] for k in ('workload_sha256', 'prompt', 'seed')):
            raise ValueError('different initial request for a paired task')
        x, y = a[key]['correct'], b[key]['correct']
        category, case, method, _ = key
        group = categories.setdefault(category, Counter())
        group.update(tasks=1, default=int(x), comparison=int(y), wins=int(y and not x), losses=int(x and not y))
        counts = by_method.setdefault(method, {}).setdefault((category, case), Counter())
        counts.update(draws=1, default_correct=int(x), comparison_correct=int(y))
    return result | {'categories': categories,
                     'by_method': {method: _summarize_scenarios(scenarios) for method, scenarios in sorted(by_method.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('speed').add_argument('runs', nargs=4, type=Path)
    sub.add_parser('behavior').add_argument('runs', nargs=2, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == 'speed':
            result = performance([score.read_trial(p, 'decode') for p in args.runs])
        else:
            result = behavior(*(json.loads(p.read_bytes()) for p in args.runs))
        print(json.dumps(result, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'invalid or incomparable receipts: {exc}')


if __name__ == '__main__':
    main()
