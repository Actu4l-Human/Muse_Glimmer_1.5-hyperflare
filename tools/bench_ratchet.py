"""Fixed-work, single-stream trials for bench_streams.py and ratchet_score.py.

Trials are greedy unless --sampled, which sends the sampling settings the launcher serves by default (SERVED) with
the same fixed seed, so a repeated request draws the same tokens and two arms of a comparison do the same work.
Every row carries the mode the server says it decoded in (`observed_mode`), which must be the one requested: a reply
that does not say, or says the other mode, is refused instead of written as a row.
Every row also carries the server's token hash and an answer hash over the reply's text and tool calls; a reply
without a token hash, or with nothing to hash as an answer, is refused instead of written as a row.
Each invocation stamps one random `trial_id` on all its rows so the scorer can detect reused receipts. Only a completed
local qualification trial carries host memory evidence and a binding to its checked container and image.
"""
from contextlib import contextmanager
import hashlib
import json
import math
import re
import threading
import uuid

import bench
import client
import concurrent_vision
import gpu_telemetry
import receipts
import visioncheck

SEED = 4321
SERVED = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20}  # TEMPERATURE, TOP_P and TOP_K in scripts/config.sh


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def fixtures(suite):
    if suite in ('prefill', 'prefill-heldout'):
        heldout = suite == 'prefill-heldout'
        cases = (
            ('prefill-24k', 24000, 949), ('prefill-48k', 48000, 950),
            ('prefill-72k-image', 72000, 951), ('prefill-180k', 180000, 952),
        ) if heldout else (
            ('prefill-16k', 16000, 501), ('prefill-64k', 64000, 502),
            ('prefill-64k-image', 64000, 503), ('prefill-200k', 200000, 504),
        )
        inputs = {}
        for name, size, seed in cases:
            text = bench.prose(size, seed) + '\n\nSummarize the text above in one sentence.'
            inputs[name] = ([visioncheck.image_part(visioncheck.png(alternate=heldout)), {'type': 'text', 'text': text}]
                            if name.endswith('-image') else text)
        return inputs
    if suite == 'tune':
        seed = 731
        prose = 'Write an in-depth tutorial on how rain shadows form. Include five worked geographical examples and explain why each differs.'
        code = 'Write a Python task scheduler with dependencies, retry policy, cycle detection, a usage example, and comprehensive tests. Include full implementations and explain the tradeoffs.'
        image = 'Describe the supplied illustration. Then write a detailed SVG tutorial to recreate it, with complete examples covering scaling, alignment and export.'
        medium = 'Describe the supplied illustration and write a long illustrated museum catalog entry using it as the centerpiece. Cover geometry, color, layout, and five alternative compositions in detail.'
    elif suite == 'heldout':
        seed = 919
        prose = 'Write a detailed field guide to tidal wetlands, with sections on sediment, food webs, seasonal changes, and five specific restoration examples.'
        code = 'Write a Python log aggregation library with streaming parsing, time buckets, mergeable summaries, error handling, complete tests, and a detailed usage guide.'
        image = 'Identify the shapes and colors, then write a detailed lesson plan based on this image. Include exercises, instructor notes, and five worked variations.'
        medium = 'Identify the shapes and colors and use this image to anchor a detailed guide to making accessible charts. Cover contrast, labels, redundancies, and five worked examples.'
    else:
        raise ValueError(f'unknown suite: {suite}')
    image_part = visioncheck.image_part(visioncheck.png(alternate=suite == 'heldout'))
    def padded(prompt, offset):
        return bench.prose(3700, seed + offset) + '\n\nIgnore the unrelated text above. ' + prompt
    def visual(prompt):
        return [image_part, {'type': 'text', 'text': prompt}]
    return {'short-prose': prose, 'medium-code': padded(code, 0),
            'short-image': visual(image), 'medium-image': visual(padded(medium, 1))}


def observed_mode(reply, sampled=False):
    """The mode the server says it decoded in, which must be the one this trial requested ('exact' when sampled,
    'greedy' otherwise). A server that does not say cannot confirm the work that was done."""
    mode = reply.tensorfold.get('sampling')
    wanted = 'exact' if sampled else 'greedy'
    if mode != wanted:
        raise ValueError(f"the server did not confirm {wanted} decoding (sampling mode missing or inconsistent)")
    return mode


def metrics(reply, tokens, sampled=False):
    mode = observed_mode(reply, sampled)
    completion = reply.usage.get('completion_tokens')
    if type(completion) is not int or completion != tokens or reply.finish_reason != 'length':
        count = completion if type(completion) is int and 0 <= completion <= tokens else 'invalid'
        reason = reply.finish_reason if reply.finish_reason in ('length', 'stop', 'tool_calls', 'content_filter') else 'invalid'
        raise ValueError(f'completion: expected {tokens} tokens with length finish, got {count} ({reason})')
    timings = {'prefill_s': reply.prefill_seconds, 'decode_s': reply.tensorfold.get('seconds'),
               'decode_tps': reply.tensorfold.get('tokens_per_second'),
               'ttft_s': reply.first_token_s, 'wall_s': reply.seconds}
    for name, value in timings.items():
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'missing or invalid {name}')
    drafts = reply.tensorfold.get('drafts')
    counts = {key: reply.speculative.get(key) for key in ('drafted', 'accepted', 'rounds')}
    if (type(drafts) is not bool or any(type(v) is not int or v < 0 for v in counts.values())
            or not counts['rounds'] or counts['accepted'] > counts['drafted']
            or (not drafts and counts['drafted'])):
        raise ValueError('missing or inconsistent draft telemetry')
    if (type(reply.prompt_tokens) is not int or reply.prompt_tokens <= 0
            or type(reply.cached_tokens) is not int or reply.cached_tokens != 0):
        raise ValueError('missing prompt accounting or prompt cache reused')
    if not re.fullmatch('[0-9a-fA-F]{1,64}', reply.token_sha or ''):
        raise ValueError('missing output token hash')
    if not (reply.content or reply.reasoning or reply.tool_calls):
        raise ValueError('empty reply: nothing to compare as an answer')
    output = [reply.content, reply.reasoning, [(c['name'], c['arguments']) for c in reply.tool_calls]]
    return {**timings, **counts, 'prefill_tps': reply.prompt_tokens / timings['prefill_s'],
            'prompt_tokens': reply.prompt_tokens, 'completion_tokens': completion,
            'cached_tokens': reply.cached_tokens, 'finish_reason': reply.finish_reason, 'token_sha': reply.token_sha,
            'answer_sha256': digest(output), 'drafts_enabled': drafts, 'observed_mode': mode}


@contextmanager
def memory_window(trial_id):
    """Summarize MemAvailable from before the first request through the end of the local trial."""
    halt = threading.Event()
    memory = {'trial_id': trial_id, 'samples': 0, 'min_available_kib': None}
    incomplete = False

    def read():
        nonlocal incomplete
        kib = concurrent_vision.read_meminfo()
        if type(kib) is not int or kib <= 0:
            incomplete = True
            return
        low = memory['min_available_kib']
        memory['min_available_kib'] = kib if low is None else min(low, kib)
        memory['samples'] += 1

    def monitor():
        while not halt.wait(.2):
            read()

    read()
    worker = threading.Thread(target=monitor)
    worker.start()
    try:
        yield memory
    finally:
        halt.set()
        worker.join()
    read()
    if incomplete:
        raise client.ApiError('cannot measure MemAvailable throughout the local trial')


def run(args):
    client.API_URL = args.url
    version = client.server_version()
    status = client.load_status()  # /v1/load answers with and without API keys; /health names no lanes once keys are set
    window = client.window()
    if status['lanes'] != 1 or window != 262144:
        raise client.ApiError(f'ratchet requires a single-stream 262144-token server (lanes {status["lanes"]}, window {window})')
    try:
        running, waiting = client.load_counts(status)
    except client.ApiError as exc:
        raise client.ApiError(f'ratchet requires an idle server: {exc}') from None
    if running or waiting:
        raise client.ApiError(f'server is not idle (running {running}, waiting {waiting}): a trial measures only its own work')
    requests = fixtures(args.ratchet)
    model = client.model_id()
    binding = receipts.local_trial(model, args.build) if args.local_trial else {}
    sensor = gpu_telemetry.Sampler(client.API_URL)  # GPU evidence is advisory only
    trial_id = uuid.uuid4().hex
    try:
        rows = trial(args, requests, model, version, sensor, binding=binding, trial_id=trial_id)
        if binding:
            with memory_window(trial_id) as memory:
                rows = list(rows)
            if binding != receipts.local_trial(model, args.build):
                raise client.ApiError('qualification container changed during the benchmark')
            for row in rows:
                row['memory'] = memory
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)
        return client.PASS
    finally:
        sensor.close()


def trial(args, requests, model, version, sensor, *, binding, trial_id):
    prefill = args.ratchet in ('prefill', 'prefill-heldout')
    timeout = 900 if prefill else 90
    for name, content in requests.items():
        messages = [{'role': 'user', 'content': content}]
        settings = {'seed': SEED, 'max_tokens': args.tokens, 'temperature': 0.0, 'thinking': False}
        if args.sampled:
            settings.update(SERVED)
        if prefill:
            settings['ignore_eos'] = True
        body = client.chat_body(messages, stream=True, **settings)
        request_hash = digest(body)
        # The raw request hash binds the model; a cross-checkpoint benchmark also needs the work without its ID.
        workload_hash = digest({k: v for k, v in body.items() if k != 'model'})
        if not prefill:
            client.chat(messages, max_tokens=16, seed=SEED, stream=True, timeout=timeout)
        for rep in range(args.reps):
            with sensor.window() as measured:  # only the measured request: not the warmup, the scoring or client idle
                reply = client.chat(messages, stream=True, timeout=timeout, **settings)
            try:
                sample = metrics(reply, args.tokens, args.sampled)
            except ValueError as exc:
                raise client.ApiError(f'{name}, repetition {rep + 1}: {exc}') from None
            if binding and sample['drafts_enabled'] != (binding['draft_mode'] != '0'):
                raise client.ApiError('draft evidence differs from the qualification launch')
            yield {**binding, 'workload_sha256': workload_hash, 'suite': args.ratchet, 'trial_id': trial_id,
                   'fixture': name, 'profile': args.profile, 'build': args.build,
                   'model': model, 'engine_version': version, 'repetition': rep,
                   'request_sha256': request_hash, **settings, **sample, 'gpu': measured['gpu']}
