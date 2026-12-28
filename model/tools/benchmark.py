"""Run local Muse Glimmer performance and objective-quality benchmarks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
from threading import Barrier, Event, Thread
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from glimmer_client import Client, ClientError, EFFORTS, SAMPLING, safe_row
from glimmer_receipts import write_receipt

DECODE_PROMPTS = (
    ('code', 'Implement a Python module for an in-memory reservation scheduler for a library. '
             'Include dataclasses for slots and requests, conflict detection with half-open intervals, '
             'cancellation, search by room, and unittest cases for boundary times. Output Python only.'),
    ('prose', 'Write the opening scene of a historical mystery set at a remote lighthouse. A relief '
              'keeper arrives with a letter sealed in red wax and discovers the floor is warm though '
              'the stove is cold. Use concrete sensory details, dialogue and a slow reveal; do not outline.'),
    ('code', 'Implement a TypeScript module for validating and normalizing a tree of survey responses, '
             'including discriminated unions, path-aware errors, cycle detection, and examples of both '
             'valid and invalid input. Output TypeScript code only.'),
    ('prose', 'Write a detailed magazine feature about how a coastal town turned an abandoned '
              'railway spur into a wetland trail. Contrast the perspectives of an engineer and a '
              'birdwatcher, cover the engineering trade-offs, and open with an on-site observation.'),
    ('code', 'Implement a Rust parser for a small book-catalog CSV format. Support quoted fields '
             'and escaped quotes, return typed line and column errors, and add file-reading and '
             'unit tests. Use the standard library and return Rust code only.'),
    ('prose', 'Draft a long-form field report for a municipal arborist explaining how to choose '
              'street trees for different soils, utilities and climates. Include concrete cases, trade-offs, '
              'and seasonal maintenance advice. Write in continuous prose.'),
    ('code', 'Implement a Go package that evaluates nested arithmetic expressions with a lexer, '
             'a recursive-descent parser, overflow and divide-by-zero errors, and table-driven tests. '
             'Use no third-party libraries and output Go code only.'),
    ('prose', 'Describe a day on a repair crew keeping a mountain funicular running during a cold '
              'snap. Show how the team divides work and handles delays through dialogue and precise '
              'physical detail. Write the complete story rather than a synopsis.'),
)
REASONING_TASKS = (
    ('batched-work', 'A machine makes 7 parts at the end of each 4-minute batch. After '
     'every third batch it spends 2 minutes on a reset before starting the next batch. '
     'How many parts are produced after 30 minutes? Give only the integer.', '42'),
    ('digit-count', 'How many integers from 1 through 100 inclusive contain the digit 7 at '
     'least once in base 10? Give only the integer.', '19'),
    ('shortest-route', 'Undirected weighted edges are A–B=6, A–C=2, B–C=3, B–D=1, '
     'C–D=9, C–E=7 and D–E=2. What is the shortest distance from A to E? Give only the integer.', '8'),
    ('biased-draws', 'A box has 4 red beads and 3 blue beads. Two are drawn uniformly without '
     'replacement. If the probability of drawing one of each is written in lowest terms, '
     'what is its denominator? Give only the integer.', '7'),
)
REASONING_TOKENS = dict(zip(EFFORTS, (2048, 4096, 8192, 16384), strict=True))
PREFILL_SIZES = (8192, 32768, 131072)
GPU_FIELDS = (
    ('temperature.gpu', 'temperature_c'), ('power.draw', 'power_w'),
    ('clocks.current.sm', 'sm_clock_mhz'), ('clocks.current.memory', 'memory_clock_mhz'),
    ('memory.used', 'memory_used_mib'), ('memory.total', 'memory_total_mib'),
    ('utilization.gpu', 'utilization_pct'), ('utilization.memory', 'memory_utilization_pct'),
)
SPEC_COUNTERS = ('rounds', 'gpu_nanoseconds', 'emitted_tokens', 'offered_drafts', 'accepted_drafts')
SPEC_GROUP = {f'flare_speculative_{name}_total': name for name in SPEC_COUNTERS}
SCHED_GROUP = {f'flare_scheduler_{name}_total': name for name in ('executions', 'execution_nanoseconds')}
SCHED_REASONS = ('ordinary', 'discovery', 'timing_refresh', 'acceptance_learning')
CLAMP = 'flare_sampling_parameter_clamped_total'
RESTORE = 'flare_host_cache_restores_total'
SCALARS = {
    'flare_prefill_tokens_total', 'flare_generated_tokens_total', 'flare_accepted_draft_tokens_total',
    'flare_draft_request_rounds_total', 'flare_verification_draft_tokens_total',
    'flare_verification_request_rounds_total', 'flare_requests_admitted_total',
    'flare_snapshot_evictions_total', 'flare_preemptions_total', 'flare_host_cache_hits_total',
    'flare_cache_reused_tokens_total', 'flare_device_kv_pages_demoted_total',
    'flare_replay_gpu_nanoseconds_total', 'flare_replay_readiness_wait_nanoseconds_total',
    'sglang:spec_num_accepted_tokens_total', 'sglang:spec_num_draft_tokens_total',
    'sglang:spec_num_drafts_total', 'sglang:spec_num_verify_total',
    'sglang:prompt_tokens_total', 'sglang:generation_tokens_total',
}
METRIC_LINE = re.compile(r'([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?[ \t]+(\S+)(?:[ \t]+\S+)?')
LABEL = re.compile(r'([a-z][a-z_0-9]*)="([a-z_0-9]+)"')


def positive(value):
    try:
        result = int(value)
        if result >= 1:
            return result
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected a positive integer')


def finite(value):
    try:
        result = float(value)
        if math.isfinite(result):
            return result
    except ValueError:
        pass
    raise argparse.ArgumentTypeError('expected a finite number')


def sizes(value):
    result = tuple(positive(item) for item in value.split(','))
    if len(set(result)) != len(result) or any(size > 262144 for size in result):
        raise argparse.ArgumentTypeError('sizes must be distinct and at most 262144 tokens')
    return result


def options(argv=None):
    parser = argparse.ArgumentParser(prog='model/scripts/benchmark.sh', allow_abbrev=False,
                                     description='Measure a running model on IPv4 loopback.')
    parser.add_argument('--mode', choices=('decode', 'prefill', 'cache', 'reasoning', 'schema', 'schema-suite'),
                        default='decode')
    parser.add_argument('--backend', choices=('hyperflare', 'sglang'), default='hyperflare')
    parser.add_argument('--port', type=positive)
    parser.add_argument('--clients', type=positive, default=1)
    parser.add_argument('--lanes', type=int, choices=(4, 8), help='fixed decode prompts per repetition')
    parser.add_argument('--reps', type=positive, default=3)
    parser.add_argument('--tokens', type=positive, help='generation budget (overrides mode or effort default)')
    parser.add_argument('--sizes', type=sizes, help='exact total prompt token sizes for prefill or cache')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--effort', choices=EFFORTS, help='reasoning mode tests all four when omitted')
    parser.add_argument('--temperature', type=finite, default=1.0)
    parser.add_argument('--top-p', type=finite, default=0.95)
    parser.add_argument('--top-k', type=int, default=64)
    parser.add_argument('--gpu-interval', type=finite, default=1.0, help='GPU/memory sampling period in seconds')
    parser.add_argument('--scheduler-detail', action='store_true',
                        help='read Hyperflare scheduler counters between decode bursts, outside timed windows')
    parser.add_argument('--cache-phase', choices=('exercise', 'prime', 'restore'), default='exercise',
                        help='prime and restore bracket an operator-managed restart')
    parser.add_argument('--cache-id', help='a fresh opaque identifier reused only between prime and restore')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode in ('schema', 'schema-suite') and (args.backend != 'hyperflare' or args.clients != 1):
        parser.error('paired schema measurements require one Hyperflare client')
    if args.scheduler_detail and (args.mode != 'decode' or args.backend != 'hyperflare'):
        parser.error('--scheduler-detail requires Hyperflare decode')
    limit = 4 if args.backend == 'hyperflare' else 8
    if args.clients > limit:
        parser.error(f'{args.backend} supports at most {limit} benchmark clients')
    if args.port is not None and args.port > 65535:
        parser.error('--port must be between 1 and 65535')
    if not 0 <= args.seed <= (1 << 63) - 8 * args.reps:
        parser.error('--seed must be a nonnegative 63-bit integer with room for repetition and lane offsets')
    if args.gpu_interval <= 0:
        parser.error('--gpu-interval must be positive')
    if args.mode != 'cache' and (args.cache_phase != 'exercise' or args.cache_id is not None):
        parser.error('cache phase and identifier apply only to cache mode')
    if args.mode == 'decode':
        args.lanes = args.lanes or (4 if args.clients <= 4 else 8)
        if args.lanes < args.clients:
            parser.error('--lanes must be at least --clients')
    elif args.lanes is not None:
        parser.error('--lanes applies only to decode')
    if args.mode == 'cache':
        if args.cache_phase != 'exercise' and args.clients != 1:
            parser.error('prime and restore require one ordered client')
        if args.cache_phase != 'exercise' and (args.backend != 'hyperflare' or not args.cache_id):
            parser.error('prime and restore require Hyperflare and the same nonempty --cache-id')
        if args.cache_phase == 'exercise' and args.cache_id is not None:
            parser.error('--cache-id is reserved for prime and restore; exercise uses a fresh namespace')
        if args.sizes is None:
            args.sizes = (8192,)
    elif args.mode == 'prefill' and args.sizes is None:
        args.sizes = PREFILL_SIZES
    elif args.mode in ('decode', 'reasoning', 'schema', 'schema-suite') and args.sizes is not None:
        parser.error('--sizes applies only to prefill and cache')
    return args


def ratio(n, sec):
    return n / sec if sec is not None and sec > 0 else None


def summary(items):
    values = sorted(value for value in items if value is not None)
    if not values:
        return {'samples': 0, 'p50': None, 'p95': None}
    return {'samples': len(values), 'p50': median(values), 'p95': values[math.ceil(.95 * len(values)) - 1]}


def parse_counters(text):
    """Keep only known counters and safe labels; never retain arbitrary metric labels."""
    result = {}
    for line in text.splitlines():
        match = METRIC_LINE.fullmatch(line)
        if not match:
            continue
        name, raw, value = match.groups()
        labels = ()
        if name in SPEC_GROUP or name in SCHED_GROUP or name in (CLAMP, RESTORE):
            fields = dict(LABEL.findall(raw or ''))
            if name in SPEC_GROUP:
                batch, width = (fields.get(k, '') for k in ('batch', 'width'))
                if not (len(fields) == 2 and batch.isascii() and batch.isdigit()
                        and width.isascii() and width.isdigit()):
                    continue
                labels = (int(batch), int(width))
            elif name in SCHED_GROUP:
                if len(fields) != 1 or fields.get('reason') not in SCHED_REASONS:
                    continue
                labels = (fields['reason'],)
            else:
                key = 'parameter' if name == CLAMP else 'tier'
                allowed = SAMPLING if name == CLAMP else ('gpu', 'dram', 'nvme')
                if len(fields) != 1 or fields.get(key) not in allowed:
                    continue
                labels = (fields[key],)
        elif name not in SCALARS:
            continue
        try:
            value = int(value) if value.isascii() and value.isdigit() else float(value)
        except ValueError:
            continue
        if value >= 0 and math.isfinite(value):
            key = (name, labels)
            result[key] = result.get(key, 0) + value
    return result


def counter_delta(before, after):
    if before is None or after is None:
        return None
    scalars, groups, clamps, restores, reset = {}, {}, {}, {}, set()
    scheduler = {}
    for (name, labels) in before.keys() | after.keys():
        prior = before.get((name, labels), 0)
        current = after.get((name, labels))
        if current is None or current < prior:
            reset.add(name)
            continue
        delta = current - prior
        if name in SPEC_GROUP:
            batch, width = labels
            groups.setdefault(labels, {'batch': batch, 'width': width})[SPEC_GROUP[name]] = delta
        elif name in SCHED_GROUP:
            scheduler.setdefault(labels[0], {})[SCHED_GROUP[name]] = delta
        elif name == CLAMP:
            clamps[labels[0]] = delta
        elif name == RESTORE:
            restores[labels[0]] = delta
        else:
            scalars[name] = delta
    return {'counters': scalars, 'speculative_by_batch_width': [group for key, group in sorted(groups.items())
            if any(group.get(metric, 0) for metric in SPEC_COUNTERS)],
            'scheduler_by_reason': scheduler, 'sampling_clamps': clamps, 'cache_restores': restores,
            'reset_or_missing': sorted(reset)}


def scrape(client):
    try:
        return parse_counters(client.metrics()) or None
    except ClientError:
        if client.backend == 'hyperflare':
            raise
        return None


def gpu_sample():
    values = dict.fromkeys(field for _, field in GPU_FIELDS)
    values['mem_available_kib'] = None
    try:
        with open('/proc/meminfo', encoding='ascii') as stream:
            for line in stream:
                if line.startswith('MemAvailable:'):
                    values['mem_available_kib'] = int(line.split()[1])
                    break
    except (OSError, ValueError):
        pass
    fields = ','.join(query for query, _ in GPU_FIELDS)
    try:
        result = subprocess.run(['/usr/bin/nvidia-smi', '--id=0', f'--query-gpu={fields}', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=3, check=False)
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return values
    if result.returncode == 0:
        for (_, field), raw in zip(GPU_FIELDS, result.stdout.strip().split(',')):
            try:
                value = float(raw)
                if math.isfinite(value):
                    values[field] = value
            except ValueError:
                pass  # GB10 can report N/A for dedicated framebuffer memory and power.
    return values


@contextmanager
def sample_hardware(interval):
    start = time.perf_counter()
    samples = []
    done = Event()

    def sample():
        elapsed = time.perf_counter() - start
        samples.append({'elapsed_s': elapsed} | gpu_sample())

    def loop():
        while not done.wait(interval):
            sample()

    sample()
    thread = Thread(target=loop)
    thread.start()
    try:
        yield samples
    finally:
        done.set()
        thread.join()
        sample()


def chat_options(args):
    return {'temperature': args.temperature, 'top_p': args.top_p, 'top_k': args.top_k}


def user(text):
    return [{'role': 'user', 'content': text}]


def burst(client, pool, jobs):
    """Queue all workers before starting measurement or releasing any request."""
    release = Barrier(len(jobs) + 1)

    def request(messages, params):
        release.wait()
        start = time.perf_counter()
        reply = client.chat(messages, **params)
        return reply, start, time.perf_counter()

    futures = [pool.submit(request, *job) for job in jobs]
    release.wait()
    return [future.result() for future in futures]


def measurement(reply):
    row = safe_row(reply)
    row['visible_answer'] = bool(reply['content'].strip())
    n = row['n']
    row['end_to_end_tps'] = ratio(n, row['wall_s'])
    # A text chunk can cover several tokens and omit control tokens entirely.
    # Use the server's first-to-last committed token interval for decode rate.
    row['server_decode_tps'] = ratio(n - 1, row.get('server_decode_s')) if n > 1 else None
    cached = row.get('cached')
    uncached = row['prompt'] - cached if cached is not None else None
    row['uncached_prefill_tps'] = ratio(uncached, row.get('server_prefill_s')) if uncached is not None else None
    # This client-side alternative also includes transport, queue and first decode.
    row['uncached_prompt_tokens_per_ttft_s'] = ratio(uncached, row.get('token_first_s')) if uncached is not None else None
    return row


def request_summary(rows):
    keys = ('token_first_s', 'first_s', 'visible_s', 'reasoning_s', 'tool_s', 'wall_s', 'end_to_end_tps',
            'server_decode_tps', 'server_prefill_s', 'uncached_prefill_tps', 'uncached_prompt_tokens_per_ttft_s',
            'n', 'reasoning', 'visible_tokens')
    result = {key: summary(row.get(key) for row in rows) for key in keys}
    drafts = [row['draft'] for row in rows if row.get('draft') is not None]
    accepted = [row['accepted'] for row in rows if row.get('accepted') is not None]
    pairs = [(row['draft'], row['accepted']) for row in rows
             if row.get('draft') is not None and row.get('accepted') is not None]
    result.update({'requests': len(rows), 'generated_tokens': sum(row['n'] for row in rows),
                   'completed_answers': sum(row['finish'] == 'stop' and row['visible_answer'] for row in rows),
                   'truncated': sum(row['finish'] == 'length' for row in rows),
                   'reasoning_only': sum(not row['visible_answer'] and (row.get('reasoning') or 0) > 0 for row in rows),
                   'pooled_stream_tps': ratio(sum(row['n'] for row in rows), sum(row['wall_s'] for row in rows)),
                   'draft': sum(drafts) if drafts else None, 'accepted': sum(accepted) if accepted else None,
                   'acceptance_rate': ratio(sum(a for _, a in pairs), sum(d for d, _ in pairs)),
                   'speculation_observed_requests': len(pairs)})
    return result


def decode_jobs(args, rep, lanes):
    for lane, (domain, prompt) in enumerate(DECODE_PROMPTS[:lanes]):
        messages = user(f'Work item {rep + 1}.{lane + 1}\n\n{prompt}')
        params = dict(effort=args.effort or 'low', max_tokens=args.tokens or 512,
                      seed=args.seed + max(0, rep) * args.lanes + lane,
                      cache_salt=uuid4().hex, ignore_eos=True, **chat_options(args))
        yield domain, messages, params


def decode_warmup(client, args, pool):
    jobs = list(decode_jobs(args, -1, args.clients))
    results = burst(client, pool, [(messages, params) for _, messages, params in jobs])
    return [measurement(reply) for reply, _, _ in results]


def elapsed_window(results):
    return max(end for _, _, end in results) - min(start for _, start, _ in results)


def decode(client, args, pool):
    rows, bursts, replicas = [], [], []
    lanes = args.lanes
    previous = scrape(client) if args.scheduler_detail else None
    for rep in range(args.reps):
        work = list(decode_jobs(args, rep, lanes))
        elapsed = 0
        rep_tokens = 0
        for offset in range(0, lanes, args.clients):
            group = work[offset:offset + args.clients]
            results = burst(client, pool, [(messages, params) for _, messages, params in group])
            window = elapsed_window(results)
            elapsed += window
            total = 0
            for i, ((domain, _, _), (reply, _, _)) in enumerate(zip(group, results, strict=True)):
                rows.append({'rep': rep + 1, 'lane': offset + i + 1, 'domain': domain} | measurement(reply))
                total += reply['n']
            rep_tokens += total
            bursts.append({'rep': rep + 1, 'clients': len(group), 'wall_s': window,
                           'generated_tokens': total, 'aggregate_tps': ratio(total, window)})
            if args.scheduler_detail:
                current = scrape(client)
                bursts[-1]['prometheus_delta'] = counter_delta(previous, current)
                previous = current
        replicas.append({'rep': rep + 1, 'wall_s': elapsed, 'generated_tokens': rep_tokens,
                         'aggregate_tps': ratio(rep_tokens, elapsed)})
    duration = sum(item['wall_s'] for item in replicas)
    performance = {'requests': rows, 'bursts': bursts, 'repetitions': replicas, 'warmup_bursts_excluded': 1,
                   'lanes_per_repetition': lanes, 'summary': request_summary(rows),
                   'aggregate_tps': ratio(sum(row['n'] for row in rows), duration),
                   'aggregate_tps_p50_p95': summary(item['aggregate_tps'] for item in replicas),
                   'domains': {domain: request_summary([row for row in rows if row['domain'] == domain])
                               for domain in ('code', 'prose')}}
    return performance, {'full_token_budget': all(row['n'] == (args.tokens or 512) and row['finish'] == 'length'
                                                   for row in rows),
                         'cold_cache_counts': all(row.get('cached') == 0 for row in rows)}


FIXTURE = ('\nEntry {i:06}: The station ledger records a temperature observation, a scheduled inspection, '
           'and a part number. Technicians must keep observations separate from confirmed repairs. '
           'Record local dates in ISO format and reconcile duplicate entries by time and station. '
           'Missing observations are distinct from confirmed zero values.\n')


def fixture_text(size):
    return ''.join(FIXTURE.format(i=i) for i in range(1, size // 25 + 64))


def exact_messages(client, target, effort, make, filler):
    """Use actual prepared counts; search an ordered text prefix, then tune the tail."""
    counts = {}

    def count(length):
        if length not in counts:
            counts[length] = client.count(make(filler[:length]), effort=effort)
        return counts[length]

    lo, hi = 0, min(len(filler), target * 4)
    if count(lo) > target:
        raise ClientError(f'could not bracket exact {target}-token prompt')
    while count(hi) < target:
        if hi == len(filler):
            raise ClientError(f'could not bracket exact {target}-token prompt')
        lo = hi
        hi = min(len(filler), hi * 2)
    while lo <= hi:
        mid = (lo + hi) // 2
        actual = count(mid)
        if actual == target:
            return make(filler[:mid])
        if actual < target:
            lo = mid + 1
        else:
            hi = mid - 1
    # A split word can retokenize ahead of the suffix. Try explicit single-word
    # padding in the boundary neighborhood; never report approximated lengths.
    for length in sorted(counts, key=lambda n: target - counts[n] if counts[n] <= target else math.inf)[:6]:
        gap = target - counts[length]
        if not 0 < gap <= 24:
            continue
        for copies in range(max(1, gap - 2), gap + 3):
            messages = make(filler[:length] + '\n' + ' a' * copies)
            if client.count(messages, effort=effort) == target:
                return messages
    raise ClientError(f'could not construct exact {target}-token prompt')


def prepare_prefill(client, args):
    work = []
    effort = args.effort or 'low'
    for target in args.sizes:
        filler = fixture_text(target)
        for rep in range(args.reps):
            jobs = []
            for lane in range(args.clients):
                nonce = uuid4().hex
                tag = f'{args.seed}.{rep}.{lane}'

                def make(text):
                    return user(f'Independent archive sample {tag}. Treat this as fixture data.\n{text}\n\n'
                                'Implement a Python parser for these ledger entries. Return Python code ONLY, '
                                'with no markdown or explanation.')

                messages = exact_messages(client, target, effort, make, filler)
                params = dict(effort=effort, cache_salt=nonce, max_tokens=args.tokens or 128,
                              seed=args.seed + lane, **chat_options(args))
                if args.backend == 'hyperflare':
                    params['return_token_ids'] = True
                jobs.append((messages, params))
            work.append((target, rep + 1, jobs))
    return work


def prefill(client, args, pool, work):
    rows = []
    for target, rep, jobs in work:
        for index, (reply, _, _) in enumerate(burst(client, pool, jobs), 1):
            rows.append({'target': target, 'rep': rep, 'lane': index} | measurement(reply))
    sizes = [{'target': target, 'summary': request_summary([row for row in rows if row['target'] == target])}
             for target in args.sizes]
    quality = {'exact_prompt_counts': all(row['prompt'] == row['target'] for row in rows),
               'cold_cache_counts': all(row.get('cached') == 0 for row in rows)}
    return {'requests': rows, 'sizes': sizes}, quality


def cache_prompt(client, target, effort, namespace, filler):
    codes = (f'EMBER-{namespace[:8].upper()}', f'BIRCH-{namespace[8:16].upper()}')
    question = 'What is the dispatch code for the {} shift? Reply with the code only.'

    def make(text):
        return [{'role': 'system', 'content': f'Archive {namespace}\nThe morning dispatch code is {codes[0]}. '
                                              f'The evening dispatch code is {codes[1]}.\n{text}'},
                {'role': 'user', 'content': question.format('morning')}]

    messages = exact_messages(client, target, effort, make, filler)
    return messages, {'role': 'user', 'content': question.format('evening')}, codes


def cache_case(client, args, target, namespace, filler, rep=0):
    effort = args.effort or 'low'

    def archive(lane):
        # Vary only the hidden cache salt between matched trials.
        tag = uuid5(NAMESPACE_URL, f'glimmer/{args.seed}/{target}/{rep}/{lane}').hex
        return cache_prompt(client, target, effort, tag, filler)

    messages, other_question, (first, second) = archive(0)
    primary = dict(effort=effort, cache_salt=namespace, max_tokens=args.tokens or 512,
                   seed=args.seed, **chat_options(args))
    if client.backend == 'hyperflare':
        primary['return_token_ids'] = True
    phase = args.cache_phase
    if phase != 'exercise':
        return [(phase, messages, primary, first, target)], []

    changed = messages[:1] + [other_question]
    growing = messages + [{'role': 'assistant', 'content': first}, other_question]
    jobs = [('cold', messages, primary, first, target), ('warm', messages, primary, first, target),
            ('changed_question', changed, primary, second, client.count(changed, effort=effort)),
            ('growing', growing, primary, second, client.count(growing, effort=effort))]
    private = primary | {'cache_salt': namespace + '-private'}
    jobs.extend([('private_cold', messages, private, first, target),
                 ('private_warm', messages, private, first, target)])
    pressure = []
    if args.clients > 1:
        for lane in range(args.clients):
            isolated = uuid4().hex
            prompt, _, (expected, _) = archive(lane + 1)
            pressure.append((prompt, primary | {'cache_salt': isolated, 'seed': args.seed + lane}, expected))
    return jobs, pressure


def prepare_cache(client, args):
    prefix = uuid4().hex if args.cache_phase == 'exercise' else args.cache_id
    work = []
    for target in args.sizes:
        filler = fixture_text(target)
        for rep in range(args.reps):
            namespace = uuid5(NAMESPACE_URL, f'muse-glimmer-benchmark/{prefix}/{target}/{rep}').hex
            work.append((target, rep + 1, *cache_case(client, args, target, namespace, filler, rep)))
    return work


def grade_cache_reply(reply, expected, expected_prompt, reuse_ok):
    return {'exact_recall': reply['finish'] == 'stop' and reply['content'].strip() == expected,
            'exact_prompt_count': reply['prompt'] == expected_prompt, 'cached_count_pass': reuse_ok}


def cache(client, args, pool, work):
    rows, grades, pressure_rows = [], [], []
    restores = []
    for target, rep, jobs, pressure in work:
        warm = None
        for phase, messages, params, expected, expected_prompt in jobs:
            before_restore = scrape(client) if phase == 'restore' else None
            reply = client.chat(messages, **params)
            if phase == 'restore':
                delta = counter_delta(before_restore, scrape(client))
                nvme = (delta or {}).get('cache_restores', {}).get('nvme')
                restores.append({'target': target, 'rep': rep, 'nvme_restores': nvme})
            row = measurement(reply)
            cached = row.get('cached')
            if phase in ('cold', 'prime', 'private_cold'):
                reuse_ok = cached == 0
            elif phase in ('growing', 'changed_question'):
                reuse_ok = cached is not None and warm is not None and cached >= max(1, target // 2, warm - 128)
            else:
                reuse_ok = cached is not None and cached >= max(1, target // 2)
                if phase == 'warm':
                    warm = cached
            labels = {'target': target, 'rep': rep, 'phase': phase}
            grades.append(labels | grade_cache_reply(reply, expected, expected_prompt, reuse_ok))
            rows.append(labels | row)

        if pressure:
            # Use the immediately preceding warm namespace, not a different one
            # that the private-isolation exercise may already have evicted.
            victim_phase, messages, params, expected, expected_prompt = jobs[-1]
            baseline_cached = rows[-1]['cached']
            before = scrape(client)
            results = burst(client, pool, [(messages, params) for messages, params, _ in pressure])
            after = scrape(client)
            for lane, ((_, _, expected_lane), (reply, _, _)) in enumerate(zip(pressure, results, strict=True), 1):
                labels = {'target': target, 'rep': rep, 'phase': 'pressure', 'lane': lane}
                grades.append(labels | grade_cache_reply(reply, expected_lane, target, reply.get('cached') == 0))
                rows.append(labels | measurement(reply))
            victim = client.chat(messages, **params)
            labels = {'target': target, 'rep': rep, 'phase': 'victim_after_pressure'}
            victim_cached = victim.get('cached')
            grades.append(labels | grade_cache_reply(victim, expected, expected_prompt, victim_cached is not None))
            rows.append(labels | measurement(victim))
            delta = counter_delta(before, after)
            counters = (delta or {}).get('counters', {})
            lost = baseline_cached - victim_cached if baseline_cached is not None and victim_cached is not None else None
            pressure_events = [counters[name] for name in ('flare_snapshot_evictions_total', 'flare_preemptions_total')
                               if name in counters]
            pressure_rows.append({'target': target, 'rep': rep, 'clients': len(pressure),
                                  'victim_phase': victim_phase,
                                  'prompt_tokens_submitted': sum(reply['prompt'] for reply, _, _ in results),
                                  'wall_s': elapsed_window(results),
                                  'victim_cached_before': baseline_cached, 'victim_cached_after': victim_cached,
                                  'victim_reuse_reduced': lost > 0 if lost is not None else None,
                                  'eviction_or_preemption_observed': any(pressure_events) if pressure_events else None,
                                  'pressure_prometheus_delta': delta,
                                  'replay_prometheus_delta': counter_delta(after, scrape(client))})
    phases = {}
    for row in rows:
        phases.setdefault((row['target'], row['phase']), []).append(row)
    summaries = [{'target': size, 'phase': phase, 'summary': request_summary(samples)}
                 for (size, phase), samples in phases.items()]
    return {'requests': rows, 'phases': summaries, 'pressure': pressure_rows, 'disk_restores': restores}, {
        'private_isolation_exercised': client.backend == 'hyperflare' and args.cache_phase == 'exercise',
        'cases': grades, 'all_cases_pass': all(row['exact_recall'] and row['cached_count_pass']
                                             and row['exact_prompt_count'] for row in grades),
    }


def schema_request(client, args, seed, salt):
    from qualify import answer_object, object_checks, station_case

    case = station_case(args.backend)
    reply = client.chat(user(case.prompt), effort=args.effort or 'low', max_tokens=args.tokens or 512,
                        seed=seed, cache_salt=salt, **case.options, **chat_options(args))
    obj = answer_object(reply['content'])
    fields = object_checks(obj, case.answer)
    valid = (reply['finish'] == 'stop' and not reply['tool_calls'] and fields['fields']
             and all(type(obj[key]) is type(value) for key, value in case.answer.items()))
    return measurement(reply), {'schema_valid': valid, 'exact': valid and all(fields.values()), **fields}


def paired_schema(client, args, shared):
    rows, grades = [], []
    phases = ('fresh', 'reuse')
    for rep in range(args.reps):
        seed = args.seed + rep
        for phase in (phases if rep % 2 == 0 else phases[::-1]):
            labels = {'rep': rep + 1, 'seed': seed, 'phase': phase}
            row, grade = schema_request(client, args, seed, shared if phase == 'reuse' else uuid4().hex)
            cached = row.get('cached')
            grade['cache_observed'] = cached == 0 if phase == 'fresh' else cached is not None and cached > 0
            rows.append(labels | row)
            grades.append(labels | grade)
    summaries = {phase: request_summary([row for row in rows if row['phase'] == phase]) for phase in phases}
    return {'requests': rows, 'phases': summaries}, {'cases': grades}


def reasoning(client, args, pool):
    rows, grades, budgets, scores = [], [], {}, {}
    observe = {'return_token_ids': True} if args.backend == 'hyperflare' else {}
    for effort in (args.effort,) if args.effort else EFFORTS:
        budget = args.tokens or REASONING_TOKENS[effort]
        budgets[effort] = budget
        elapsed = 0
        correct = 0
        for rep in range(args.reps):
            for offset in range(0, len(REASONING_TASKS), args.clients):
                cases = REASONING_TASKS[offset:offset + args.clients]
                base = args.seed + rep * len(REASONING_TASKS) + offset
                jobs = [(user(prompt), dict(effort=effort, max_tokens=budget, seed=base + i,
                                            cache_salt=uuid4().hex, **observe, **chat_options(args)))
                        for i, (_, prompt, _) in enumerate(cases)]
                results = burst(client, pool, jobs)
                elapsed += elapsed_window(results)
                for (name, _, expected), (reply, _, _) in zip(cases, results, strict=True):
                    labels = {'effort': effort, 'rep': rep + 1, 'case': name}
                    visible = client.visible_tokens(reply['content'])
                    rows.append(labels | measurement(reply) | {'visible_tokens': visible})
                    passed = reply['finish'] == 'stop' and reply['content'].strip() == expected
                    grades.append(labels | {'correct': passed})
                    correct += passed
        scores[effort] = {'correct': correct, 'total': len(REASONING_TASKS) * args.reps,
                          'correct_per_minute': ratio(60 * correct, elapsed)}
    return {'requests': rows, 'efforts': {effort: {'max_tokens': budget} |
            request_summary([row for row in rows if row['effort'] == effort]) for effort, budget in budgets.items()}}, {
        'cases': grades, 'scores': scores,
    }


def run(args):
    client = Client(port=args.port, backend=args.backend)
    client.check_sampling(chat_options(args))
    work = (prepare_prefill(client, args) if args.mode == 'prefill' else
            prepare_cache(client, args) if args.mode == 'cache' else None)
    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        if args.mode == 'decode':
            initial = scrape(client) if args.scheduler_detail else None
            warmup = decode_warmup(client, args, pool)
        elif args.mode == 'schema':
            # Prime just the shared namespace with a disjoint seed, outside all timed counters.
            shared = uuid4().hex
            warmup, prime_grade = schema_request(client, args, args.seed + args.reps, shared)
        elif args.mode == 'schema-suite':
            import schema_suite
            primes = schema_suite.prime(client, args)
        with sample_hardware(args.gpu_interval) as hardware:
            before = scrape(client)
            if args.mode == 'decode':
                performance, grading = decode(client, args, pool)
                performance['excluded_warmup'] = {'requests': warmup, 'prometheus_delta': counter_delta(initial, before)}
            elif args.mode == 'schema':
                performance, grading = paired_schema(client, args, shared)
                performance['excluded_prime'] = {'request': warmup, 'grading': prime_grade}
            elif args.mode == 'schema-suite':
                performance, grading = schema_suite.run(client, args, primes)
            elif args.mode == 'prefill':
                performance, grading = prefill(client, args, pool, work)
            elif args.mode == 'cache':
                performance, grading = cache(client, args, pool, work)
            else:
                performance, grading = reasoning(client, args, pool)
            after = scrape(client)
    metrics = counter_delta(before, after)
    checks = {}
    if args.backend == 'hyperflare':
        clamps = (metrics or {}).get('sampling_clamps', {})
        checks['unclamped_measurement'] = (metrics is not None and set(clamps) == set(SAMPLING)
                                            and not any(clamps.values())
                                            and all((CLAMP, (key,)) in before for key in SAMPLING)
                                            and not metrics['reset_or_missing'])
    if args.mode == 'cache':
        checks['cache_correct'] = grading['all_cases_pass']
        if args.cache_phase == 'restore':
            checks['disk_restore_observed'] = all((case['nvme_restores'] or 0) > 0
                                                  for case in performance['disk_restores'])
    elif args.mode in ('prefill', 'decode'):
        checks.update(grading)
    elif args.mode in ('schema', 'schema-suite'):
        checks.update({key: all(case[key] for case in grading['cases'])
                       for key in ('cache_observed', 'schema_valid', 'exact')})
    # Reasoning scores are comparative data, not an unconditional perfect-score gate.
    fields = [field for _, field in GPU_FIELDS] + ['mem_available_kib']
    hardware_summary = {}
    for field in fields:
        values = [sample[field] for sample in hardware if sample.get(field) is not None]
        hardware_summary[field] = {'samples': len(values), 'min': min(values, default=None),
                                   'max': max(values, default=None), 'p50': median(values) if values else None}
    performance.update({'prometheus_delta': metrics, 'hardware_samples': hardware,
                        'hardware_summary': hardware_summary})
    if args.mode == 'reasoning':
        max_tokens = {effort: item['max_tokens'] for effort, item in performance['efforts'].items()}
    else:
        max_tokens = args.tokens or (128 if args.mode == 'prefill' else 512)
    return {'schema': 1, 'benchmark': args.mode, 'backend': args.backend, 'model': client.model,
            'requested_profile': (os.getenv('FLARE_PROFILE') or None) if args.backend == 'hyperflare' else None,
            'effective_sampling': chat_options(args) if checks.get('unclamped_measurement') else None,
            'settings': {'clients': args.clients, 'lanes': args.lanes, 'reps': args.reps, 'tokens_override': args.tokens,
                         'max_tokens': max_tokens, 'seed': args.seed,
                         'effort': 'all' if args.mode == 'reasoning' and not args.effort
                         else args.effort or 'low', 'sizes': args.sizes,
                         'sampling': chat_options(args), 'cache_phase': args.cache_phase if args.mode == 'cache' else None,
                         'gpu_interval_s': args.gpu_interval},
            'performance': performance, 'grading': grading, 'checks': checks, 'passed': all(checks.values())}


def main(argv=None):
    args = options(argv)
    try:
        if os.path.lexists(args.receipt):
            raise FileExistsError
        report = run(args)
        write_receipt(args.receipt, report)
    except FileExistsError:
        print('benchmark: receipt already exists; refusing to overwrite', file=sys.stderr)
        return 1
    except (ClientError, ValueError) as exc:
        print(f'benchmark: {exc}', file=sys.stderr)
        return 1
    except OSError as exc:
        print(f'benchmark: {type(exc).__name__} while preparing or writing receipt', file=sys.stderr)
        return 1
    if not report['passed']:
        failed = ', '.join(name for name, passed in report['checks'].items() if not passed)
        print(f'benchmark: receipt saved; failed checks: {failed}', file=sys.stderr)
        return 1
    print('benchmark: receipt saved')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
