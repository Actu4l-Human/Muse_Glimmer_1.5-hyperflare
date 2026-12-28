#!/usr/bin/env python3
"""Compare bounded local image, video and PDF preparation on a native Flare endpoint.

Only generated inputs. Run against a fresh, dedicated loopback server, not the media gateway.
No media bytes, questions, replies or credentials are written to the receipt.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import math
from pathlib import Path
import resource
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit

import client
import media_input
from receipts import write_receipt
from stack import MAX_PARALLEL

MODES = {'image': ('native', 'low', 'auto', 'high'), 'video': ('uniform', 'scene'), 'pdf': ('visual', 'auto')}


def measurements(reply, prepare_s, images, *, history=False):
    """Only explicit history probes may reuse more than a short text prefix."""
    prompt, cached = reply.prompt_tokens, reply.cached_tokens
    if not prompt or cached is None or not 0 <= cached < prompt or (not history and cached > 64):
        raise client.ApiError('missing or excessive prefix reuse; benchmark with a fresh server')
    details = reply.usage.get('prompt_tokens_details') or {}
    multi = details.get('multimodal_tokens') or {}
    visual = multi.get('image', 0) if isinstance(multi, dict) else None
    # Flare reports all visual tokens, including those in a resumed prefix.
    if (type(visual) is not int or not 0 <= visual <= (prompt if history else prompt - cached) or
            (images and not visual) or (not images and visual)):
        raise client.ApiError('unknown or inconsistent image token accounting')
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0
               for x in (reply.first_token_s, reply.seconds, reply.prefill_seconds)):
        raise client.ApiError('missing or inconsistent request timings')
    return dict(prepare_s=prepare_s, prefill_s=reply.prefill_seconds, ttft_s=prepare_s + reply.first_token_s,
                elapsed_s=prepare_s + reply.seconds, prompt_tokens=prompt, cached_tokens=cached,
                image_tokens=visual, images=images, output_tokens=reply.usage.get('completion_tokens'))


def prepare(case, mode, frames):
    if case.kind == 'pdf':
        from document_input import DocumentSession
        return DocumentSession(cache_bytes=0).parts(case.data, mode=mode)
    if case.kind == 'video':
        return media_input.video_parts(case.data, frames=frames, sampling=mode)
    if mode == 'native':
        # This baseline is only for our synthetic images, not user-supplied content.
        data = base64.b64encode(case.data).decode('ascii')
        return [{'type': 'image_url', 'image_url': {'url': f'data:{case.mime};base64,{data}'}}]
    return [media_input.image_part(case.data, detail=mode)]


def summarize(records):
    groups = {}
    for row in records:
        groups.setdefault((row['kind'], row['mode']), []).append(row)
    for (kind, mode), rows in groups.items():
        result = {'kind': kind, 'mode': mode, 'correct': sum(r['correct'] for r in rows), 'total': len(rows)}
        for key in ('prepare_s', 'ttft_s', 'prefill_s', 'elapsed_s', 'image_tokens', 'prompt_tokens'):
            result[key] = statistics.median(r[key] for r in rows)
        if 'burst' in rows[0]:
            bursts = {}
            for row in rows:
                bursts.setdefault(row['burst'], []).append(row)
            result['requests_per_second'] = statistics.median(
                len(batch) / batch[0]['burst_s'] for batch in bursts.values())
        yield result


def run_case(case, mode, seed, trial, frames):
    # Change the leading text before each attachment to prevent full-image cache hits.
    marker = {'type': 'text', 'text': f'Sample {trial:08d}.\n'}
    start = time.perf_counter()
    parts = prepare(case, mode, frames)
    images = sum(p['type'] == 'image_url' for p in parts)
    content = [marker, *parts, {'type': 'text', 'text': '\n' + case.question}]
    elapsed = time.perf_counter() - start
    reply = client.chat([{'role': 'user', 'content': content}], stream=True, max_tokens=96, temperature=.7,
                        top_p=.95, top_k=20, seed=seed, timeout=180)
    row = measurements(reply, elapsed, images)
    row.update(case=case.name, kind=case.kind, mode=mode, seed=seed, source_bytes=len(case.data),
               input_sha256=hashlib.sha256(case.data).hexdigest(), finish=reply.finish_reason,
               correct=reply.finish_reason == 'stop' and not reply.tool_calls and case.correct(reply.content))
    return row


def run_batch(pool, inputs, mode, seed, trial, frames):
    if pool is None:
        return [run_case(inputs[0], mode, seed, trial, frames)]

    # Generate fixtures outside the timer. Release every caller together before
    # conversion, so CPU decoding, admission and reply streaming all count.
    started = None

    def release():
        nonlocal started
        started = time.perf_counter()

    gate = threading.Barrier(len(inputs), action=release, timeout=15)

    def send(lane):
        gate.wait()
        row = run_case(inputs[lane], mode, seed + lane, trial + lane, frames)
        return row, time.perf_counter() - started

    complete = list(pool.map(send, range(len(inputs))))
    duration = max(elapsed for _, elapsed in complete)
    for lane, (row, _) in enumerate(complete):
        row.update(burst=trial, lane=lane, burst_s=duration)
    return [row for row, _ in complete]


def main():
    parser = client.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--kind', action='append', choices=MODES, help='repeat to select types (default: all)')
    parser.add_argument('--seed', type=int, default=6131)
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--clients', type=int, choices=range(1, MAX_PARALLEL + 1), default=1,
                        help='simultaneous independent requests per case, including local decoding')
    parser.add_argument('--frames', type=int, default=8)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.reps <= 100 or not 0 <= args.seed < 2**31 or not 2 <= args.frames <= 16:
        parser.error('choose 1–100 repetitions, 2–16 frames and a nonnegative 31-bit seed')
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback Flare endpoint')
    if args.receipt.exists() or args.receipt.is_symlink():
        parser.error('choose a new receipt path')
    from media_cases import cases
    rows = []
    receipt = dict(schema='hyperflare-media-v1', model=client.model_id(), frames=args.frames,
                   seed=args.seed, reps=args.reps, clients=args.clients, rows=rows, complete=False)
    write_receipt(args.receipt, receipt)
    kinds = tuple(dict.fromkeys(args.kind or MODES))
    with (ThreadPoolExecutor(args.clients) if args.clients > 1 else nullcontext()) as pool:
        for rep in range(args.reps):
            seed = args.seed + rep * args.clients
            suites = [cases(seed + lane, kinds) for lane in range(args.clients)]
            for inputs in zip(*suites, strict=True):
                modes = MODES[inputs[0].kind]
                split = rep % len(modes)
                for mode in modes[split:] + modes[:split]:
                    batch = run_batch(pool, inputs, mode, seed, len(rows), args.frames)
                    rows.extend(batch)
                    first = statistics.median(row['ttft_s'] for row in batch)
                    correct = sum(row['correct'] for row in batch)
                    print(inputs[0].name, mode, f'{correct}/{len(batch)} correct, {first:.3f}s to first token',
                          flush=True)
                write_receipt(args.receipt, receipt)
    if not rows:
        raise client.ApiError('no benchmark inputs')
    receipt.update(complete=True, summary=list(summarize(rows)),
                   peak_worker_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    write_receipt(args.receipt, receipt)
    for group in receipt['summary']:
        rate = f", {group['requests_per_second']:.2f} req/s" if args.clients > 1 else ''
        print(f"{group['kind']:6} {group['mode']:7} {group['correct']}/{group['total']} correct, "
              f"median {group['ttft_s']:.3f}s to first token, {group['image_tokens']:g} visual tokens{rate}")
    return client.PASS if all(r['correct'] for r in rows) else client.FAIL


if __name__ == '__main__':
    client.run(main)
