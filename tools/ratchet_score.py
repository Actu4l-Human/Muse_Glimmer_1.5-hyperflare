#!/usr/bin/env python3
"""Freeze plain A/A budgets or score counterbalanced A/B trials (A B B A).

Greedy and sampled trials (bench_streams.py --ratchet ... --sampled) are scored the same way and never together: a
comparison needs a baseline frozen at the same sampling settings. A sampled request carries a fixed seed, so equal
output across arms is still required unless --allow-output-change.

A fixture must return the same tokens and answer every time within an arm (the incumbent's two runs, the challenger's
two runs, or the four runs of a baseline). Instability is never allowed: --allow-output-change only accepts a stable
difference between the arms, and a comparison with an unstable arm reports no gains.

Every row must name the mode the server says it decoded in (observed_mode), and it must be the one the request asked
for: greedy requests must be observed greedy and sampled requests exact. A receipt without that evidence, or with an
inverted one, is refused: no mode is ever assumed for it.

A prefill comparison decides a prefill claim only, and only on three things together: both paired prefill gains above
the frozen threshold, neither paired decode change a decrease beyond the decode variation measured on the baseline's
own plain runs, and the latency and memory gates. Only the plain runs set the decode tolerance. When output is
not comparable, neither prefill nor decode gains are reported. A PASS is one suite's decision
(scope: suite): promotion needs the tuning and the held-out suite each to pass on their own evidence.

Use --local-trial when measuring: every run needs its own trial and qualification container, with in-trial
MemAvailable readings. No run or container can be reused from the frozen baseline. All runs use one immutable
image by default; --cross-image allows only the challenger to use a different image.
"""
import argparse
import json
import math
import re
import statistics as stats
import sys
from pathlib import Path

import gpu_telemetry

TIMINGS = ('decode_tps', 'decode_s', 'prefill_s', 'ttft_s', 'wall_s')
WORK = ('suite', 'build', 'model', 'engine_version', 'request_sha256', 'max_tokens',
        'prompt_tokens', 'completion_tokens', 'cached_tokens', 'finish_reason')
IDENTITY = WORK[:4]
SAMPLING = ('temperature', 'top_p', 'top_k')
ARMS = {'incumbent': (0, 3), 'challenger': (1, 2)}   # the A B B A order: runs that share a profile and build
PAIRS = ((0, 1), (3, 2))                             # incumbent against challenger, first half and second half
TOKEN_SHA, ANSWER_SHA = re.compile('[0-9a-fA-F]{1,64}'), re.compile('[0-9a-fA-F]{64}')
TRIAL_ID = re.compile('[0-9a-f]{32}')  # uuid4().hex, as tools/bench_ratchet.py writes it
KIB_PER_GIB = 1 << 20
# Fields verified against the live qualification launch by receipts.local_trial.
BINDING = {key: re.compile(pattern) for key, pattern in {
    'build': '[0-9a-f]{12}', 'container_id': '[0-9a-f]{64}', 'image_id': 'sha256:[0-9a-f]{64}',
    'checkpoint': r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', 'revision': '[0-9a-f]{40}', 'draft_mode': '0|1|dflash2',
}.items()}


def has_evidence(row):
    """Both output hashes are present and well formed: an absent one would otherwise equal another absent one."""
    token, answer = row.get('token_sha'), row.get('answer_sha256')
    return (isinstance(token, str) and TOKEN_SHA.fullmatch(token) is not None
            and isinstance(answer, str) and ANSWER_SHA.fullmatch(answer) is not None)


def outputs(trials):
    """Distinct replies to each fixture across all repetitions and launches of one arm."""
    seen = {}
    for trial in trials:
        for (name, _), row in trial.items():
            seen.setdefault(name, set()).add((row['token_sha'].lower(), row['answer_sha256'].lower()))
    return seen


def unstable(seen):
    return sorted(name for name, found in seen.items() if len(found) > 1)


def replicated(gains, threshold):
    return all(gain > threshold for gain in gains)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def trial_id(row, key, receipt):
    """An older receipt without a trial ID cannot prove independent measurements."""
    value = row.get('trial_id')
    if value is None:
        raise ValueError(f'{receipt}: row {key} has no trial_id; remeasure with tools/bench_streams.py --ratchet')
    if not isinstance(value, str) or TRIAL_ID.fullmatch(value) is None:
        raise ValueError(f'{receipt}: row {key} has an invalid trial_id; expected 32 lowercase hex characters')
    return value


def read_trial(path, metric):
    """Validate a complete fixed-work JSONL run, independently of any promotion budget."""
    timings = TIMINGS + ('prefill_tps',) if metric == 'prefill' else TIMINGS
    rows, ids = {}, set()
    with path.open() as records:
        for line in records:
            row = json.loads(line)
            if not isinstance(row['fixture'], str) or type(row['repetition']) is not int:
                raise ValueError(f'{path}: invalid benchmark row (fixture or repetition)')
            key = (row['fixture'], row['repetition'])
            proposed, accepted = row['drafted'], row['accepted']
            if not has_evidence(row):
                raise ValueError(f'{path}: missing token or answer evidence {key}')
            ids.add(trial_id(row, key, path))
            if (key in rows or not all(positive(row[k]) for k in timings)
                    or any(type(row[k]) is not int for k in ('max_tokens', 'prompt_tokens', 'completion_tokens',
                                                            'cached_tokens', 'drafted', 'accepted', 'rounds'))
                    or row['finish_reason'] != 'length' or row['max_tokens'] != row['completion_tokens']
                    or row['completion_tokens'] < 2 or row['prompt_tokens'] <= 0 or row['cached_tokens'] != 0
                    or type(row['drafts_enabled']) is not bool or not 0 <= accepted <= proposed
                    or not row['drafts_enabled'] and proposed != 0 or row['rounds'] < 1):
                raise ValueError(f'{path}: invalid benchmark row {key}')
            rows[key] = row
    profiles = {row['profile'] for row in rows.values()}
    fixtures = {name for name, _ in rows}
    reps = {rep for _, rep in rows}
    if len(profiles) != 1 or len(fixtures) != 4 or len(reps) < 2 or rows.keys() != {
            (name, rep) for name in fixtures for rep in range(len(reps))}:
        raise ValueError(f'{path}: expected four fixtures with the same repetitions and one profile')
    if len(ids) != 1:
        raise ValueError(f'{path}: {len(ids)} trial_ids in one receipt; every row must carry the same ID')
    return rows


def local_binding(row, where):
    binding = {k: row.get(k) for k in BINDING}
    if (any(not isinstance(binding[k], str) or not pattern.fullmatch(binding[k]) for k, pattern in BINDING.items())
            or binding['checkpoint'].split('/')[1] != row.get('model')):
        raise ValueError(f'{where}: missing or invalid local qualification binding; remeasure with --local-trial')
    return binding


def memory_evidence(row, where):
    memory = row.get('memory')
    if (not isinstance(memory, dict) or memory.keys() != {'trial_id', 'samples', 'min_available_kib'}
            or memory['trial_id'] != row['trial_id']
            or any(type(memory[k]) is not int or memory[k] <= 0 for k in ('samples', 'min_available_kib'))):
        raise ValueError(f'{where}: missing or invalid trial-bound host memory; remeasure with --local-trial')
    return memory


def memory_floor(runs):
    return max(12 * KIB_PER_GIB, min(r['memory']['min_available_kib'] for r in runs) - 8 * KIB_PER_GIB)


def load(path, score, metric):
    rows = read_trial(path / score, metric)
    first = next(iter(rows.values()))
    binding, memory = local_binding(first, path), memory_evidence(first, path)
    for key, row in rows.items():
        where = f'{path}: row {key}'
        if local_binding(row, where) != binding or row['drafts_enabled'] != (binding['draft_mode'] != '0'):
            raise ValueError(f'{where}: mixed local qualification binding')
        if memory_evidence(row, where) != memory:
            raise ValueError(f'{where}: mixed trial-bound host memory')
    fixtures = {name for name, _ in rows}
    reps = range(len(rows) // len(fixtures))
    timings = TIMINGS + ('prefill_tps',) if metric == 'prefill' else TIMINGS
    medians = {name: {field: stats.median(rows[name, rep][field] for rep in reps) for field in timings}
               for name in sorted(fixtures)}
    drafted, accepted = (sum(r[k] for r in rows.values()) for k in ('drafted', 'accepted'))
    return rows, {**identity(rows), **binding, 'trial_id': first['trial_id'], 'profile': first['profile'],
                  'fixtures': medians, 'memory': memory, 'min_memory_gib': memory['min_available_kib'] / KIB_PER_GIB,
                  'drafted': drafted, 'accepted': accepted,
                  # advisory only (never a gate): legacy rows carry no gpu object and malformed ones count as no coverage
                  'gpu': gpu_telemetry.merge([row.get('gpu') for row in rows.values()]),
                  # decode work per verify round: tokens a round is what drafting buys, apart from how long a round takes
                  'tokens_per_round': sum(r['completion_tokens'] for r in rows.values()) / sum(r['rounds'] for r in rows.values())}


def identity(rows):
    row = next(iter(rows.values()))
    return {k: row[k] for k in IDENTITY} | {k: row[k] for k in ('checkpoint', 'revision') if k in row}


def sampling(trials):
    """The sampling settings every row of every trial shares, or None for greedy; mixed settings are an error.
    Every row's observed mode must be the one its settings requested, so the work was what the trial says it was."""
    settings = set()
    for trial in trials:
        for key, row in trial.items():
            temp = row.get('temperature')
            if type(temp) not in (int, float) or not math.isfinite(temp) or temp < 0:
                raise ValueError(f'row {key} has missing or invalid sampling temperature; remeasure')
            if temp and (not positive(row.get('top_p')) or type(row.get('top_k')) is not int or row['top_k'] < 1):
                raise ValueError('sampled trials need positive top_p and integer top_k sampling settings')
            if row.get('observed_mode') != ('exact' if temp else 'greedy'):
                raise ValueError(f'row {key} has missing or contradictory observed sampling mode; remeasure')
            settings.add(tuple(row.get(k) for k in SAMPLING))
    if len(settings) != 1:
        raise ValueError('trials mix sampling settings (greedy and sampled, or different temperature, top_p or top_k)')
    values = dict(zip(SAMPLING, settings.pop()))
    return values if values['temperature'] else None


def workload(rows):
    return {name: {k: row[k] for k in WORK[4:]} for (name, rep), row in rows.items() if rep == 0}


def ratio(a, b, field):
    return math.exp(stats.mean(math.log(b['fixtures'][n][field] / a['fixtures'][n][field])
                               for n in a['fixtures']))


def variation(trials, runs, gains, field):
    """Matched pair gains and each repetition's distance from its own launch's fixture median."""
    noise = max(abs(g) for g in gains)
    for trial, run in zip(trials, runs):
        for (name, _), row in trial.items():
            noise = max(noise, abs(row[field] / run['fixtures'][name][field] - 1))
    return noise


def check_work(trials, cross_build):
    first = trials[0]
    work = tuple(k for k in WORK if not cross_build or k != 'build')
    for trial in trials:
        if trial.keys() != first.keys():
            raise ValueError('trial fixtures or repetition counts differ')
        for key, row in trial.items():
            if any(row[k] != first[key][k] for k in work):
                raise ValueError(f'noncomparable requests or completions: {key}')
            if any(row[k] != first[key[0], 0][k] for k in work):
                raise ValueError(f'inconsistent repeated request: {key}')
        ident = identity(first) | {'build': identity(trial)['build']} if cross_build else identity(first)
        if any(any(row.get(k) != v for k, v in ident.items()) or
               any((k in row) != (k in ident) for k in ('checkpoint', 'revision')) for row in trial.values()):
            raise ValueError('mixed build, engine, model, checkpoint revision or suite')


def separate(paths, runs):
    """A trial or a qualification container fills one slot, regardless of which path names it."""
    for field in ('trial_id', 'container_id'):
        first = {}
        for slot, (path, run) in enumerate(zip(paths, runs), 1):
            ident = run[field]
            earlier = first.setdefault(ident, (slot, path))
            if earlier != (slot, path):
                raise ValueError(f'runs {earlier[0]} ({earlier[1]}) and {slot} ({path}) are one launch, {field} {ident}: '
                                 'measure each run on its own server; a receipt fills one slot only')


def baseline(trials, runs, gains, metric):
    if len({r['image_id'] for r in runs}) != 1:
        raise ValueError('baseline runs must share one immutable image_id')
    field = metric + '_tps'
    varying = unstable(outputs(trials))
    if varying or len({r['profile'] for r in runs}) != 1 or any(
            row['drafts_enabled'] for trial in trials for row in trial.values()):
        raise ValueError(f'baseline must be one exact plain profile with one output per fixture; varying: {varying}')
    noise = variation(trials, runs, gains, field)
    caps = {}
    for name in runs[0]['fixtures']:
        ttft = max(r['fixtures'][name]['ttft_s'] for r in runs)
        wall = max(r['fixtures'][name]['wall_s'] for r in runs)
        caps[name] = {'ttft_s': ttft + max(ttft * .10, .05), 'wall_s': wall * 1.10}
    budget = {'mode': 'baseline', 'metric': metric, 'identity': identity(trials[0]) | {'image_id': runs[0]['image_id']},
              'sampling': sampling(trials), 'observed_mode': next(iter(trials[0].values()))['observed_mode'],
              'noise': noise, 'workload': workload(trials[0]),
              'threshold': max(.02, noise), 'latency_caps': caps,
              'min_memory_gib': memory_floor(runs) / KIB_PER_GIB,
              'pair_gains': gains, 'runs': runs}
    if metric == 'prefill':
        # A prefill claim is also a claim that decode was not lost, so the same plain runs freeze how much decode
        # was seen to vary: a comparison can then tell a loss from noise.
        budget['decode_noise'] = variation(trials, runs, [ratio(runs[i], runs[j], 'decode_tps') - 1
                                                          for i, j in PAIRS], 'decode_tps')
    return budget


def compare(trials, runs, gains, budget, args):
    gpus = [[row.get('gpu') for row in trial.values()] for trial in trials]
    seen = {arm: outputs(trials[i] for i in indexes) for arm, indexes in ARMS.items()}
    varying = {arm: unstable(found) for arm, found in seen.items()}
    # fixtures whose output differs between the arms. An unstable arm's fixtures are listed here as well, but an
    # unstable arm is never allowed, whatever this says and whatever --allow-output-change permits.
    mismatches = sorted(name for name, found in seen['incumbent'].items() if found != seen['challenger'][name])
    unusable = any(varying.values())
    comparable = not unusable and (not mismatches or args.allow_output_change)
    expected = identity(trials[0]) | {'image_id': runs[0]['image_id']}  # neither opt-in frees the incumbent
    if not isinstance(budget, dict):
        raise ValueError('supply a frozen plain baseline budget')
    if budget.get('metric', 'decode') != args.metric:
        raise ValueError('baseline budget metric differs from comparison metric')
    drawn = sampling(trials)
    if budget.get('sampling') != drawn or budget.get('observed_mode') != ('exact' if drawn else 'greedy'):
        raise ValueError('baseline budget sampling settings differ from the comparison (greedy and sampled trials '
                         'need separate baselines)')
    if (budget.get('mode') != 'baseline' or budget.get('identity') != expected
            or budget.get('workload') != workload(trials[0])
            or not positive(budget.get('threshold')) or not positive(budget.get('min_memory_gib'))
            or not isinstance(budget.get('latency_caps'), dict)
            or budget['latency_caps'].keys() != runs[0]['fixtures'].keys()):
        raise ValueError('supply a frozen plain baseline budget for this build, image and fixture suite')
    frozen = budget.get('runs')
    if (not isinstance(frozen, list) or len(frozen) != 4
            or not all(isinstance(r, dict) and isinstance(r.get('trial_id'), str)
                       and TRIAL_ID.fullmatch(r['trial_id']) for r in frozen)):
        raise ValueError('missing or invalid baseline trial IDs; remeasure and freeze a new budget')
    baseline_ids = {r['trial_id'] for r in frozen}
    if len(baseline_ids) != 4:
        raise ValueError('baseline trial IDs must be distinct')
    plain_profile = frozen[0].get('profile')
    if not isinstance(plain_profile, str) or not plain_profile:
        raise ValueError('baseline budget needs a plain profile')
    for run in frozen:
        local_binding(run, 'baseline budget run')
        memory_evidence(run, 'baseline budget run')
        if (any(run.get(k) != v for k, v in expected.items()) or run.get('profile') != plain_profile
                or run['draft_mode'] != '0'):
            raise ValueError('baseline budget runs must share the incumbent qualification identity and one plain profile')
    baseline_containers = {r['container_id'] for r in frozen}
    if len(baseline_containers) != 4:
        raise ValueError('baseline container IDs must be distinct')
    if any(run['trial_id'] in baseline_ids for run in runs):
        raise ValueError('comparison reuses a baseline trial; measure four independent A/B/B/A runs')
    if any(run['container_id'] in baseline_containers for run in runs):
        raise ValueError('comparison reuses a baseline container; launch each run separately')
    floor = memory_floor(frozen)
    if budget['min_memory_gib'] != floor / KIB_PER_GIB:
        raise ValueError('baseline budget memory floor does not match its measured evidence; refreeze')
    for i, j in ARMS.values():
        if any(runs[i][key] != runs[j][key] for key in ('profile', 'build', 'draft_mode', 'image_id')):
            raise ValueError('expected counterbalanced A/B/B/A profile, build, decoder and image order')
    if not args.cross_image and runs[0]['image_id'] != runs[1]['image_id']:
        raise ValueError('trials must share one immutable image_id unless --cross-image is given')
    decode_gains, decode_noise = None, None
    if args.metric == 'prefill':
        # Only the matched baseline can set this tolerance, never the candidate or the 2% gain floor.
        decode_noise = budget.get('decode_noise')
        if type(decode_noise) not in (int, float) or not math.isfinite(decode_noise) or decode_noise < 0:
            raise ValueError('incomplete baseline budget: no measured decode variation; refreeze a prefill budget '
                             'with tools/ratchet_score.py baseline')
        decode_gains = [ratio(runs[i], runs[j], 'decode_tps') - 1 for i, j in PAIRS]
    failures = []
    if unusable:
        failures.append('unstable output within an arm: ' + '; '.join(
            f'{arm} {", ".join(names)}' for arm, names in varying.items() if names))
    elif mismatches and not args.allow_output_change:
        failures.append('seeded sampled output differs' if drawn else 'greedy output differs')
    elif not replicated(gains, budget['threshold']):
        failures.append('both paired gains must exceed threshold')
    if decode_gains is not None and any(g < -decode_noise for g in decode_gains):
        failures.append('a paired decode change is a decrease beyond the decode variation')
    if args.drafted and any(not runs[i]['accepted'] or not all(row['drafts_enabled'] for row in trials[i].values())
                       for i in (1, 2)):
        failures.append('challenger did not accept drafts in both trials')
    if not args.drafted and any(row['drafts_enabled'] for trial in trials[1:3] for row in trial.values()):
        failures.append('unexpected drafts enabled for plain challenger')
    for i in (1, 2):
        if runs[i]['memory']['min_available_kib'] < floor:
            failures.append(f'run {i + 1}: memory floor')
        for name, caps in budget['latency_caps'].items():
            for metric in ('ttft_s', 'wall_s'):
                if runs[i]['fixtures'][name][metric] > caps[metric]:
                    failures.append(f'run {i + 1}, {name}: {metric} cap')
    arms = {arm: gpu_telemetry.merge([r for i in indexes for r in gpus[i]]) for arm, indexes in ARMS.items()}
    return {'mode': 'compare', 'metric': args.metric, 'sampling': drawn,
            # sensor coverage and the range both arms ran in; context for reading the gains, never a decision input
            'gpu': {'arms': arms, 'comparable': gpu_telemetry.comparable(arms['incumbent'], arms['challenger'])},
            'decision': 'REJECT' if failures else 'PASS', 'failures': failures,
            'exactness_mismatches': mismatches, 'unstable_fixtures': varying, 'threshold': budget['threshold'],
            'pair_gains': gains if comparable else None, 'runs': runs,
            'decode_gains': decode_gains if comparable else None, 'decode_noise': decode_noise,
            'scope': 'suite', 'suite': expected['suite'], 'promotion': False}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('baseline', 'compare'))
    cli.add_argument('--budget', type=Path)
    cli.add_argument('--drafted', action='store_true', help='require drafts in both challenger phases')
    cli.add_argument('--metric', choices=('decode', 'prefill'), default='decode')
    cli.add_argument('--score', type=Path, default=Path('score.jsonl'), metavar='FILE')
    cli.add_argument('--cross-build', action='store_true',
                     help='the challenger may be another build; the incumbent must be the baseline\'s own build')
    cli.add_argument('--cross-image', action='store_true',
                     help='both challenger runs may use another image; the incumbent must keep the baseline image')
    cli.add_argument('--allow-output-change', action='store_true',
                     help='accept a stable output difference between the arms; an arm that is not stable still fails')
    cli.add_argument('runs', nargs=4, type=Path, metavar='RUN')
    args = cli.parse_intermixed_args()
    if (args.mode == 'compare') != bool(args.budget) or args.mode == 'baseline' and (
            args.drafted or args.cross_build or args.cross_image or args.allow_output_change):
        cli.error('--budget is required for compare only; --drafted, --cross-build, --cross-image and '
                  '--allow-output-change are compare options')
    try:
        trials, runs = zip(*(load(path, args.score, args.metric) for path in args.runs))
        separate(args.runs, runs)
        check_work(trials, args.cross_build)
        gains = [ratio(runs[i], runs[j], args.metric + '_tps') - 1 for i, j in PAIRS]
        result = (baseline(trials, runs, gains, args.metric) if args.mode == 'baseline' else
                  compare(trials, runs, gains, json.loads(args.budget.read_text()), args))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        print(f'ratchet_score: {exc}', file=sys.stderr)
        return 2
    return int(result.get('decision') == 'REJECT')


if __name__ == '__main__':
    sys.exit(main())
