#!/usr/bin/env python3
"""Measure a cold prompt arriving mid-stream on a dedicated Flare server.

Run once per scheduler policy. SSE delivery gaps are client-observed, not
model-token intervals. Prometheus p95s are bounds across all the requests.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import secrets
import statistics
import time
from urllib.parse import urlsplit

import bench_prefill as bp
import client
from receipts import write_receipt


HISTOGRAMS = ('request_queue_seconds', 'request_prefill_seconds', 'time_to_first_token_seconds')
SHORT_PROMPTS = (129, 343, 1483)
LONG_PROMPTS = (4096, 16384, 32768)
TIMEOUT_S = 360
NEWCOMER_MAX_TOKENS = 24
STALL_NS = 250_000_000
GAP_WINDOWS = ('all', 'before_arrival', 'overlapping_newcomer_ttft', 'after_newcomer_first')


def histograms():
    metrics = bp.server_call(client.response_bytes, '/metrics?format=prometheus', timeout=10).decode()
    result = {name: {} for name in HISTOGRAMS}
    for name, limit, count in re.findall(r'^flare_(\w+)_bucket\{le="([0-9.e+-]+|\+Inf)"\} (\d+)$', metrics, re.M):
        if name in result:
            result[name][float(limit)] = int(count)
    return result


def histogram_p95(before, after, requests):
    if not before or before.keys() != after.keys() or math.inf not in before:
        return None
    previous, p95 = 0, None
    for limit in sorted(after):
        count = after[limit] - before[limit]
        if count < previous:
            return None
        if p95 is None and count >= math.ceil(0.95 * requests) and math.isfinite(limit):
            p95 = limit
        previous = count
    return p95 if previous == requests else None


def _exact_prompt(model, seed, target, padding):
    code = str(100000 + seed % 900000)
    messages = [dict(role='system', content=padding),
                dict(role='user', content=f'Return the following ID verbatim and nothing else: {code}')]
    fill = 0
    for _ in range(6):
        messages[0]['content'] = padding + ' a' * fill
        count = bp.tokenize(model=model, messages=messages, max_tokens=NEWCOMER_MAX_TOKENS,
                            chat_template_kwargs={'enable_thinking': False})
        if count == target:
            return messages, code
        fill += target - count
        if fill < 0:
            # If a future tokenizer counts the prose more densely, back off in
            # one step, then pad the rest with the existing one-token word.
            padding = padding[:int(len(padding) * .97 * target / count)].rpartition(' ')[0]
            fill = 0
        if fill > target:
            break
    raise client.ApiError(f'the tokenizer could not produce an exact {target}-token scheduler fixture')


def short_prompt(model, seed, target):
    return _exact_prompt(model, seed, target, 'Ignore the padding.')


def arrival_prompt(model, seed, target):
    if target in SHORT_PROMPTS:
        return short_prompt(model, seed, target)
    # The 27k prefill fixture produces roughly 14–16 tokens per sentence;
    # leave measured slack but avoid a long run of identical filler tokens.
    return _exact_prompt(model, seed, target, bp.long_system(random.Random(seed), target // 17))


def _prompt_sizes(text):
    parts = text.split(',')
    allowed = {str(n): n for n in SHORT_PROMPTS + LONG_PROMPTS}
    if any(part not in allowed for part in parts) or len(set(parts)) != len(parts):
        raise ValueError('use distinct comma-separated sizes from 129,343,1483,4096,16384,32768')
    return tuple(allowed[part] for part in parts)


@dataclass(frozen=True)
class _Stream:
    start: int
    end: int
    deltas: list[int]
    usage: dict
    correct: bool | None


def _stream(body, *, expected=None, ready=None, arrival_after_deltas=None):
    output = [] if expected is not None else None
    deltas = []
    usage = finish = None
    start = time.perf_counter_ns()
    with bp.server_call(client._open, bp.CHAT, body, TIMEOUT_S, status_only=True) as response:
        for event in client.stream_events(bp.CHAT, response):
            choices = event.get('choices')
            if not choices:
                if finish is not None and event.get('usage') is not None:
                    usage = bp.exact_usage(event['usage'])
                continue
            choice = choices[0]
            content = (choice.get('delta') or {}).get('content')
            if content:
                deltas.append(time.perf_counter_ns())
                if ready is not None and len(deltas) == arrival_after_deltas:
                    ready.set_result(True)
                if output is not None:
                    output.append(content)
            finish = choice.get('finish_reason')
    end = time.perf_counter_ns()
    if not deltas or usage is None:
        raise client.ApiError('stream did not report visible content and terminal usage')
    correct = None if output is None else finish == 'stop' and ''.join(output).strip() == expected
    return _Stream(start, end, deltas, usage, correct)


def _gap_samples(deltas, arrival, first):
    groups = {window: [] for window in GAP_WINDOWS}
    for i in range(1, len(deltas)):
        left, right = deltas[i - 1], deltas[i]
        gap = right - left
        groups['all'].append(gap)
        if right <= arrival:
            window = 'before_arrival'
        elif left >= first:
            window = 'after_newcomer_first'
        else:
            window = 'overlapping_newcomer_ttft'
        groups[window].append(gap)
    return groups


def _seconds(ns):
    return ns / 1_000_000_000


def _gap_stats(gaps):
    gaps.sort()
    n = len(gaps)
    return dict(samples=n, p99_s=_seconds(gaps[math.ceil(.99 * n) - 1]) if n else None,
                max_s=_seconds(gaps[-1]) if n else None,
                stalls_gt_250ms=sum(gap > STALL_NS for gap in gaps))


def probe(pool, model, seed, target, tokens, *, decoders=1, arrival_after_deltas=8):
    messages, answer = arrival_prompt(model, seed, target)
    namespace = secrets.token_hex(16)
    background = [{'role': 'user', 'content': 'List consecutive integers starting at 1, separated by commas, up to 3000.'}]
    settings = dict(model=model, temperature=0.7, stream=True, stream_options={'include_usage': True},
                    chat_template_kwargs={'enable_thinking': False})
    newcomer_body = dict(settings, messages=messages, max_tokens=NEWCOMER_MAX_TOKENS, seed=seed,
                         cache_salt=f'arrival-{namespace}')

    def decode(lane, ready):
        body = dict(settings, messages=background, max_tokens=tokens, seed=seed + lane, ignore_eos=True,
                    cache_salt=f'decoder-{namespace}-{lane}')
        try:
            stream = _stream(body, ready=ready, arrival_after_deltas=arrival_after_deltas)
            if stream.usage['completion_tokens'] != tokens or stream.usage['cached_tokens'] != 0:
                raise client.ApiError('decoder did not run cold for the requested number of tokens')
            return stream
        finally:
            if not ready.done():
                ready.set_result(False)

    readiness = [Future() for _ in range(decoders)]
    running = [pool.submit(decode, lane, ready) for lane, ready in enumerate(readiness)]
    for ready, future in zip(readiness, running):
        if not ready.result():
            future.result()  # Preserve the stream error, if one occurred.
            raise client.ApiError('decoder finished before reaching the visible-delta trigger')
    if any(future.done() for future in running):
        raise client.ApiError('a decoder finished before newcomer dispatch')
    newcomer = _stream(newcomer_body, expected=answer)
    if (newcomer.usage['prompt_tokens'] != target or newcomer.usage['cached_tokens'] != 0
            or not 1 <= newcomer.usage['completion_tokens'] <= NEWCOMER_MAX_TOKENS):
        raise client.ApiError('missing or mismatched cold newcomer measurements')

    decodes = [future.result() for future in running]
    arrival, first = newcomer.start, newcomer.deltas[0]
    if not all(stream.deltas[arrival_after_deltas - 1] <= arrival < stream.deltas[-1] for stream in decodes):
        raise client.ApiError('the newcomer was not dispatched during visible generation on every decoder')
    epoch = min(stream.start for stream in decodes)
    pooled = {window: [] for window in GAP_WINDOWS}
    streams = []
    for lane, stream in enumerate(decodes):
        gaps = _gap_samples(stream.deltas, arrival, first)
        for window, samples in gaps.items():
            pooled[window].extend(samples)
        wall = _seconds(stream.end - stream.start)
        streams.append(dict(lane=lane, prompt_tokens=stream.usage['prompt_tokens'], completion_tokens=tokens,
                            cached_tokens=stream.usage['cached_tokens'], visible_deltas=len(stream.deltas),
                            first_content_offset_s=_seconds(stream.deltas[0] - epoch),
                            last_content_offset_s=_seconds(stream.deltas[-1] - epoch),
                            wall_s=wall, completion_tokens_per_s=tokens / wall,
                            gaps={window: _gap_stats(samples) for window, samples in gaps.items()}))
    wall = _seconds(max(stream.end for stream in decodes) - epoch)
    active_at_first = sum(first < stream.deltas[-1] for stream in decodes)
    arrival_wall = _seconds(newcomer.end - arrival)
    ttft = _seconds(first - arrival)
    completion = newcomer.usage['completion_tokens']
    row = dict(seed=seed, newcomer=dict(prompt_tokens=target, cached_tokens=0, completion_tokens=completion,
                                        ttft_s=ttft, wall_s=arrival_wall, completion_tokens_per_s=completion / arrival_wall,
                                        decoder_streams_with_later_visible_output=active_at_first),
               correct=newcomer.correct, arrival_offset_s=_seconds(arrival - epoch), decoder_wall_s=wall,
               decoder_tps=tokens * decoders / wall, decoder_streams=streams,
               decoder_gaps={window: _gap_stats(samples) for window, samples in pooled.items()})
    if target in SHORT_PROMPTS:
        row.update(short_tokens=target, short_ttft_s=ttft, short_wall_s=arrival_wall,
                   short_first_before_decoder_finished=active_at_first == decoders)
    return row


def _summarize(rows, decoders):
    return dict(newcomer_ttft_s=bp.distribution(row['newcomer']['ttft_s'] for row in rows),
                newcomer_completion_tokens_per_s=bp.distribution(row['newcomer']['completion_tokens_per_s']
                                                                  for row in rows),
                exact=sum(row['correct'] for row in rows),
                first_before_finish=sum(row['newcomer']['decoder_streams_with_later_visible_output'] == decoders
                                        for row in rows),
                decoder_tps=statistics.median(row['decoder_tps'] for row in rows),
                decoder_gap_p99_s={window: bp.distribution(row['decoder_gaps'][window]['p99_s'] for row in rows)
                                   for window in GAP_WINDOWS},
                decoder_gap_samples={window: sum(row['decoder_gaps'][window]['samples'] for row in rows)
                                     for window in GAP_WINDOWS},
                decoder_stalls_gt_250ms={window: sum(row['decoder_gaps'][window]['stalls_gt_250ms'] for row in rows)
                                         for window in GAP_WINDOWS})


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--reps', type=int, default=4)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--seed', type=int, default=14123)
    parser.add_argument('--prompt-tokens', default='129,343,1483',
                        help='exact rendered sizes: comma-separated 129,343,1483,4096,16384,32768 (default: 129,343,1483)')
    parser.add_argument('--decoders', type=int, default=1, help='1–7 busy decoder streams (default: 1)')
    parser.add_argument('--arrival-after-deltas', type=int, default=8,
                        help='wait for this many visible SSE content deltas from every decoder (default: 8)')
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    try:
        targets = _prompt_sizes(args.prompt_tokens)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.reps <= 32 or not 128 <= args.tokens <= 8192 or not 1 <= args.decoders <= 7:
        parser.error('use 1–32 repetitions, 128–8192 decode tokens and 1–7 decoders')
    if not 1 <= args.arrival_after_deltas <= min(128, args.tokens - 1):
        parser.error('--arrival-after-deltas must be 1–128 and less than --tokens')
    if not 0 <= args.seed <= min(2**31 - 100, 2**31 - args.reps * len(targets) - args.decoders + 1):
        parser.error('use a nonnegative 31-bit seed with room for request offsets')
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated local Flare endpoint')
    model, lanes = bp.preflight(args.decoders + 1)
    sampling = client.sampling_summary({'temperature': 0.7}, metadata=client.model_sampling(model, lookup=True))
    before = histograms()
    rows = []
    with ThreadPoolExecutor(max_workers=args.decoders) as pool:
        for i, target in enumerate(targets * args.reps):
            rows.append(probe(pool, model, args.seed + i, target, args.tokens, decoders=args.decoders,
                              arrival_after_deltas=args.arrival_after_deltas))
            bp.require_idle(previous_burst=True)
    after = histograms()
    bounds = {name: histogram_p95(before[name], after[name], (args.decoders + 1) * len(rows)) for name in HISTOGRAMS}
    short_rows = [row for row in rows if 'short_tokens' in row]
    by_size = {n: _summarize([r for r in rows if r['newcomer']['prompt_tokens'] == n], args.decoders) for n in targets}
    summary = dict(_summarize(rows, args.decoders), by_prompt_tokens=by_size,
                   short_ttft_s=bp.distribution(row['short_ttft_s'] for row in short_rows),
                   per_length_p50_s={n: s['newcomer_ttft_s']['p50'] for n, s in by_size.items()},
                   server_p95_upper_bounds=bounds)
    write_receipt(args.receipt, dict(schema='bench-scheduler-v2', model=client._one_line(model), lanes=lanes,
                                    decoder_tokens=args.tokens, sampling_summary=sampling,
                                    decoders=args.decoders, prompt_tokens=targets, seed=args.seed, reps=args.reps,
                                    arrival_after_deltas=args.arrival_after_deltas, stall_threshold_s=_seconds(STALL_NS),
                                    rows=rows, summary=summary, limitations={
                                        'gaps': ('Adjacent nonempty SSE content deltas on each decoder. Transport '
                                                 'buffering can group model tokens. A window includes the entire '
                                                 'gap when the gap crosses its boundaries. No gap is inferred '
                                                 'after a stream’s last content. Summary p99 values are '
                                                 'distributions of per-trial pooled p99s.'),
                                        'throughput': ('Usage completion tokens divided by wall time from HTTP '
                                                       'dispatch to terminal SSE, including TTFT. Decoder '
                                                       'aggregate wall spans the first dispatch to the last end.'),
                                    }))
    print(json.dumps(summary, indent=2))
    return int(summary['exact'] != len(rows) or not all(row['short_first_before_decoder_finished'] for row in short_rows))


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (client.ApiError, OSError, ValueError, TypeError, AttributeError, KeyError) as exc:
        print(f'Could not measure scheduling ({type(exc).__name__}): {client._one_line(exc)}')
        raise SystemExit(2)
