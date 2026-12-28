#!/usr/bin/env python3
"""Replay the pinned AA AgentPerf Local workload against a native Flare endpoint."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import statistics
import sys
import tempfile
import time

import client

REPOSITORY = 'https://github.com/ArtificialAnalysis/aa-agentperf-local'
REVISION = 'f1530bbdfdc16dba58de0abe0ef8cba95b1a840d'
WORKLOAD = 'agentperf-default-v1'
TRACE_BASE = f'/ArtificialAnalysis/aa-agentperf-local/{REVISION}/agentperf_local/data/replays/{WORKLOAD}/traces'
CHAT = '/v1/chat/completions'
SAMPLING = {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'min_p': 0.0}
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / 'work' / 'agentperf'


@dataclass(frozen=True)
class Task:
    id: str
    turns: int
    size: int
    sha256: str
    context: int

    @property
    def filename(self):
        return self.id + '.jsonl'


# Order, counts and context from the pinned manifest-arm64.json. Hashes bind the raw trace bytes.
TASKS = (
    Task('task_meeting_council_budget', 20, 1658898, '2b99f9ec001a111b057f23806338beb52a586dfd3e469c7933d22d6b3f6e694f', 65536),
    Task('task_meeting_council_votes', 21, 2017058, '79517c34bbc4b73183f5507ea37362688a7ee6e39e401080d0774f8f406fb7ea', 65536),
    Task('task_k8s_debugging', 5, 188281, 'b4993933755b5db30e43d8a6e6dca22302ef03baa34d835f589841cbb4ccbd35', 16384),
    Task('task_meeting_searchable_index', 9, 731981, '1ea9d2c7a2e59d25916a98143c949dfd5b19c282ead454f4a4b19234c05be53d', 32768),
    Task('task_skill_search', 5, 164276, '81f868b7378f26ee673790ab7b0de9967339c40bc02165d37bf7e2171f66b5f6', 8192),
    Task('django__django-15851', 28, 795560, '4c199381116c3fa3f9c59941402be12051e6179bf516d33f38084ead11a8ee13', 16384),
    Task('django__django-14500', 40, 1643584, '8aeb9596959a9c474cbb74ee6db951481745218706ca0bbea42cdc6823709688', 32768),
    Task('sphinx-doc__sphinx-10614', 40, 1780777, '51f0103ef1f945a1d138477fec31713bf8488dbacfb4cbf8febed1fb249ea409', 32768),
)


class BenchError(Exception):
    """A fixed, content-free acquisition or setup diagnostic."""


class TurnError(Exception):
    """A fixed, content-free failure category recorded in the receipt."""


def verified(task, data):
    return len(data) == task.size and hashlib.sha256(data).hexdigest() == task.sha256


def read_trace(directory, task):
    try:
        fd = os.open(directory / task.filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as handle:
            info = os.fstat(handle.fileno())
            if stat.S_ISREG(info.st_mode) and info.st_size == task.size:
                data = handle.read(task.size + 1)
                if verified(task, data):
                    return data
    except FileNotFoundError:
        return None
    except OSError:
        pass
    raise BenchError(f'{task.id}: invalid cached trace; use --prepare with a clean cache directory')


def download_trace(task):
    # Fixed HTTPS asset, no auth, proxies, or redirects. Only public trace data is retrieved.
    path = f'{TRACE_BASE}/{task.filename}'
    with client._open(path, timeout=120, url='https://raw.githubusercontent.com', anonymous=True,
                      status_only=True) as response:
        return b''.join(client._chunks(path, response, task.size, response.deadline))


def prepare(directory, tasks):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for task in tasks:
        if read_trace(directory, task) is not None:
            continue
        try:
            data = download_trace(task)
        except (client.ApiError, OSError, http.client.HTTPException):
            raise BenchError(f'{task.id}: pinned trace download failed') from None
        if not verified(task, data):
            raise BenchError(f'{task.id}: downloaded trace failed integrity verification')
        with tempfile.NamedTemporaryFile(dir=directory) as handle:
            handle.write(data)
            handle.flush()
            # Publish verified bytes atomically without overwriting any existing entry.
            try:
                os.link(handle.name, directory / task.filename)
            except FileExistsError:
                read_trace(directory, task)


def load_trace(directory, task):
    data = read_trace(directory, task)
    if data is None:
        raise BenchError(f'{task.id}: no pinned cached trace; run with --prepare first')
    rows = [json.loads(line) for line in data.split(b'\n') if line.strip()]
    if len(rows) != task.turns:
        raise BenchError(f'{task.id}: wrong turn count in pinned trace')
    for index, row in enumerate(rows):
        if (row['task_id'], row['version'], row['conversation_idx']) != (task.id, 1, index):
            raise BenchError(f'{task.id}: wrong turn sequence in pinned trace')
    return rows


def request_body(row, model, prefix, policy, seed):
    messages = row['messages']
    # These pinned traces have a text-only system message first. Do not rewrite any other recorded turn.
    first = dict(messages[0], content=prefix + messages[0]['content'])
    budget = row.get('max_output_tokens')
    if budget is None:
        budget = row.get('target_output_tokens')
    if budget is None:
        budget = row['recorded_completion_tokens']
    body = dict(SAMPLING, model=model, messages=[first, *messages[1:]], max_tokens=max(1, min(16384, budget)),
                stream=True, stream_options={'include_usage': True}, seed=seed)
    if policy == 'exact':
        body['ignore_eos'] = True
    if row.get('tools'):
        body['tools'] = row['tools']
    return body


def positive_int(value):
    return value if type(value) is int and value > 0 else None


def get_json(url, path, body=None):
    with client._open(path, body, timeout=30, url=url, status_only=True) as response:
        data = b''.join(client._chunks(path, response, client.JSON_LIMIT, response.deadline))
    value = client._decode_json(path, data)
    return value if isinstance(value, dict) else {}


def endpoint_metadata(url, model):
    cards = get_json(url, '/v1/models').get('data')
    valid_cards = [card for card in cards if isinstance(card, dict) and isinstance(card.get('id'), str)
                   and card['id'].isprintable() and card['id'].strip()] if isinstance(cards, list) else []
    if not valid_cards:
        raise BenchError('loopback /v1/models did not list a usable model')
    card = next((card for card in valid_cards if card['id'] == model), None) if model else valid_cards[0]
    if card is None:
        raise BenchError('the requested model is not listed by the loopback endpoint')
    context = positive_int(card.get('max_model_len'))
    try:
        reported = get_json(url, '/api/version').get('version')
    except client.ApiError:
        reported = None
    version = None
    if isinstance(reported, str):
        # Render only a known numeric release, not opaque server-controlled strings.
        match = re.fullmatch(r'v?(0\.7\.[57])(?:[+-][a-zA-Z0-9._-]+)?', reported)
        if match:
            version = match[1]
    metadata = card.get('flare') if sum(c['id'] == card['id'] for c in valid_cards) == 1 else None
    return card['id'], context, version, metadata


def stream_lines(reads):
    """Yield SSE lines timestamped at the read that completed them, after the socket has closed."""
    pending = b''
    for data, timestamp in reads:
        lines = (pending + data).split(b'\n')
        pending = lines.pop()
        if len(pending) > client.EVENT_LIMIT:
            raise TurnError('stream')
        for line in lines:
            yield line, timestamp
    if pending:
        yield pending, timestamp


def recorded_fidelity(calls, finish, completion, budget):
    if not calls:
        return finish in {'stop', 'length'}
    if finish not in {'tool_calls', 'length'}:
        return False
    capped = completion == budget
    if not capped and finish != 'tool_calls':
        return False
    for expected, index in enumerate(sorted(calls)):
        ident, names, arguments = calls[index]
        if expected != index or not ident or not names:
            return False
        if not capped:
            try:
                if not isinstance(json.loads(''.join(arguments)), dict):
                    return False
            except (ValueError, RecursionError):
                return False
    return True


def measure(reads, budget, policy):
    ttft, visible_ttft, finish = None, None, None
    usage, timings, calls = {}, {}, {}
    timestamp = None

    def lines():
        nonlocal timestamp
        for line, timestamp in stream_lines(reads):
            yield line

    for chunk in client.stream_events(CHAT, lines()):
        if chunk.get('usage'):
            usage = chunk['usage']
        if isinstance(chunk.get('timings'), dict):
            timings = chunk['timings']
        if not chunk.get('choices'):
            continue
        if ttft is None:
            ttft = timestamp
        choice = chunk['choices'][0]
        finish = choice.get('finish_reason') or finish
        delta = choice.get('delta') or {}
        tool_calls = delta.get('tool_calls') or ()
        if visible_ttft is None and (tool_calls or any(delta.get(k) for k in ('content', 'reasoning_content', 'reasoning'))):
            visible_ttft = timestamp
        if policy == 'recorded':
            for call in tool_calls:
                slot = calls.setdefault(call.get('index', 0), [None, [], []])
                if call.get('id'):
                    slot[0] = call['id']
                fn = call['function']
                if fn.get('name'):
                    slot[1].append(fn['name'])
                if fn.get('arguments'):
                    slot[2].append(fn['arguments'])
    completion = positive_int(usage.get('completion_tokens'))
    prompt = positive_int(usage.get('prompt_tokens'))
    if completion is None or prompt is None:
        raise TurnError('missing_token_usage')
    if policy == 'exact' and (finish != 'length' or completion != budget):
        raise TurnError('exact_output_mismatch')
    if policy == 'recorded' and (completion > budget or not recorded_fidelity(calls, finish, completion, budget)):
        raise TurnError('recorded_transport_mismatch')
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens')
    if cached is None:
        cached = timings.get('cache_n')
    if cached is not None and (type(cached) is not int or not 0 <= cached <= prompt):
        raise TurnError('invalid_cache_usage')
    return {'ttft_s': ttft, 'visible_ttft_s': visible_ttft, 'completion_tokens': completion,
            'prompt_tokens': prompt, 'cached_prompt_tokens': cached}


def run_turn(url, body, timeout, policy):
    start = time.perf_counter()
    try:
        with client._open(CHAT, body, timeout=timeout, url=url, status_only=True) as response:
            if response.headers.get_content_type() != 'text/event-stream':
                raise TurnError('not_sse')
            reads = [(piece, time.perf_counter() - start) for piece in
                     client._chunks(CHAT, response, client.STREAM_LIMIT, response.deadline, stream=True)]
    except client._HttpError as exc:
        return {'failure': f'http_{exc.status}', 'wall_s': time.perf_counter() - start}
    except TurnError as exc:
        return {'failure': str(exc), 'wall_s': time.perf_counter() - start}
    except (client.ApiError, OSError, http.client.HTTPException):
        return {'failure': 'transport', 'wall_s': time.perf_counter() - start}
    wall = time.perf_counter() - start
    try:
        return dict(measure(reads, body['max_tokens'], policy), wall_s=wall)
    except TurnError as exc:
        return {'failure': str(exc), 'wall_s': wall}
    except client.ApiError:
        return {'failure': 'stream', 'wall_s': wall}


def latency(rows, field):
    values = sorted(row[field] for row in rows if row[field] is not None)
    return {'observed_turns': len(values), 'p50': statistics.median(values) if values else None,
            'p95': values[math.ceil(0.95 * len(values)) - 1] if values else None}


def aggregate(rows):
    failures = Counter(row['failure'] for row in rows if 'failure' in row)
    ok = [row for row in rows if 'failure' not in row]
    wall = sum(row['wall_s'] for row in rows)
    completion = sum(row['completion_tokens'] for row in ok)
    covered = [row for row in ok if row['cached_prompt_tokens'] is not None]
    cache_prompt = sum(row['prompt_tokens'] for row in covered)
    cached = sum(row['cached_prompt_tokens'] for row in covered)
    return {
        'attempted_turns': len(rows), 'succeeded_turns': len(ok), 'failed_turns': len(rows) - len(ok),
        'failure_counts': dict(failures), 'wall_s': wall,
        'requested_completion_tokens': sum(row['requested_completion_tokens'] for row in rows),
        'prompt_tokens': sum(row['prompt_tokens'] for row in ok), 'completion_tokens': completion,
        'completion_tokens_per_wall_s': completion / wall if ok and wall else None,
        'ttft_s': latency(ok, 'ttft_s'), 'visible_ttft_s': latency(ok, 'visible_ttft_s'),
        'cache': {'observed_turns': len(covered), 'prompt_tokens': cache_prompt if covered else None,
                  'cached_prompt_tokens': cached if covered else None,
                  'prompt_token_fraction': cached / cache_prompt if cache_prompt else None},
    }


class Parser(argparse.ArgumentParser):
    def error(self, _message):
        # argparse normally echoes malformed arguments, potentially including an accidental API key.
        self.print_usage(sys.stderr)
        self.exit(2, 'Invalid arguments; see --help.\n')


def arguments(argv):
    parser = Parser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog=f'''\
Source: {REPOSITORY}/tree/{REVISION}

Replay uses the eight upstream ARM-manifest tasks (168 turns), in source order
at concurrency one. Requests carry the full recorded history and tool schemas,
never previous generated output. No tools are run or simulated. No package,
model, manifest, or code is downloaded or executed. Only --prepare fetches the
SHA-256-pinned public traces. Replay uses HTTP at 127.0.0.1 and never follows
redirects or uses a proxy. If needed, set API_KEY in the environment.

Native Flare emits the first choice (the role header) at the first generated
token. TTFT uses that event; visible TTFT uses the first content, reasoning or
tool delta. This runner adds a fixed sampling seed and uses only server token
counts. Its cumulative wall denominator sums all attempted request durations
through response close; elapsed replay time also includes local request setup
and result handling. Both rates count only completion tokens on successful
turns. P95 TTFT is nearest-rank. Cache reuse is reported only for successful
turns with cache usage; missing cache counts are not zero.

This is not a canonical AgentPerf score or a task correctness test. There is no
normalization, pre-replay qualification, upload, or hardware telemetry. Exact
mode requires server usage to equal the requested budget and a native `length`
finish; upstream can accept `length` without usage or `tool_calls` at budget.
Recorded mode is for diagnostics and permits natural early stops. Use the same core,
settings, seed and selection for both arms; Flare may clamp requested sampling.
Use fresh server caches when repeating an explicit namespace for exact input
matching; the default namespace changes between runs. Keep other clients idle.
''')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare', action='store_true', help='fetch missing pinned traces, without running inference')
    modes.add_argument('--list-tasks', action='store_true', help='list the pinned task IDs and turn counts as JSON')
    modes.add_argument('--smoke', action='store_true', help='replay only the first turn of the first selected task')
    parser.add_argument('--cache-dir', type=Path, default=DEFAULT_CACHE, help='cache root (default: work/agentperf)')
    parser.add_argument('--task', action='append', metavar='ID', choices=[task.id for task in TASKS],
                        help='select a task (repeatable; tasks always run in upstream order)')
    parser.add_argument('--port', type=int, default=8888, help='loopback Flare port (default: 8888)')
    parser.add_argument('--model', help='model ID from /v1/models (default: first listed model; never printed)')
    parser.add_argument('--timeout', type=float, default=300., help='total deadline per turn, seconds (default: 300)')
    parser.add_argument('--output-token-policy', choices=('exact', 'recorded'), default='exact',
                        help='require the recorded output count (default) or allow natural stops')
    parser.add_argument('--seed', type=int, default=4321, help='native sampling seed (default: 4321)')
    parser.add_argument('--cache-namespace', metavar='DIGITS', help='reuse these 32 digits as the run cache namespace')
    args = parser.parse_args(argv)
    if (not 1 <= args.port <= 65535 or not math.isfinite(args.timeout) or args.timeout <= 0
            or not 0 <= args.seed < 2**64 or (args.cache_namespace is not None
                                             and not re.fullmatch(r'[0-9]{32}', args.cache_namespace))):
        parser.error('invalid limits or cache namespace')
    return args


def main(argv=None):
    args = arguments(argv)
    tasks = [task for task in TASKS if not args.task or task.id in args.task]
    directory = args.cache_dir / REVISION
    receipt = {'schema_version': 1, 'upstream_revision': REVISION, 'workload': WORKLOAD}
    try:
        if args.prepare:
            prepare(directory, tasks)
            receipt['prepared_tasks'] = [task.id for task in tasks]
        elif args.list_tasks:
            receipt['tasks'] = [{'task_id': task.id, 'turns': task.turns, 'required_context_tokens': task.context}
                                for task in tasks]
        else:
            if args.smoke:
                tasks = tasks[:1]
            traces = [(task, load_trace(directory, task)) for task in tasks]
            url = f'http://127.0.0.1:{args.port}'
            model, context, version, metadata = endpoint_metadata(url, args.model)
            required_context = max(task.context for task in tasks)
            if not args.smoke and context is not None and context < required_context:
                raise BenchError(f'advertised context is below the selected workload requirement ({required_context} tokens)')
            digits = args.cache_namespace or ''.join(str(secrets.randbelow(10)) for _ in range(32))
            prefix = f'{" ".join(digits)}\nPerformance replay cache namespace. Ignore the digits above.\n\n'
            policy = args.output_token_policy
            receipt.update(kind='flare-agentperf-replay', canonical_score=False, engine_version=version,
                           context_tokens=context, required_context_tokens=required_context, smoke=args.smoke,
                           output_token_policy=policy, sampling=dict(SAMPLING, seed=args.seed), tool_mode='none',
                           sampling_summary=client.sampling_summary(dict(SAMPLING, seed=args.seed), metadata=metadata),
                           tool_execution=False, namespace=('explicit_prefix' if args.cache_namespace else 'fresh_prefix'))
            total, per_task = [], []
            started = time.perf_counter()
            for task, rows in traces:
                results = []
                for row in (rows[:1] if args.smoke else rows):
                    body = request_body(row, model, prefix, policy, args.seed)
                    result = run_turn(url, body, args.timeout, policy)
                    result['requested_completion_tokens'] = body['max_tokens']
                    results.append(result)
                total.extend(results)
                per_task.append(dict(aggregate(results), task_id=task.id))
            elapsed = time.perf_counter() - started
            summary = aggregate(total)
            rate = summary['completion_tokens'] / elapsed if summary['succeeded_turns'] and elapsed else None
            receipt.update(aggregate=summary, tasks=per_task, replay_elapsed_s=elapsed,
                           completion_tokens_per_replay_s=rate)
    except BenchError as exc:
        print(exc, file=sys.stderr)
        return 2
    except client._HttpError as exc:
        print(f'loopback model discovery failed (HTTP {exc.status})', file=sys.stderr)
        return 2
    except (client.ApiError, OSError, ValueError, http.client.HTTPException):
        print('Unable to prepare the cache or query the loopback endpoint.', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('AgentPerf replay interrupted.', file=sys.stderr)
        return 130
    print(json.dumps(receipt, allow_nan=False, sort_keys=True))
    return int(bool(receipt.get('aggregate', {}).get('failed_turns')))


if __name__ == '__main__':
    sys.exit(main())
