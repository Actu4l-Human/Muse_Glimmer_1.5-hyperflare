#!/usr/bin/env python3
"""Measure earlier-prefix survival in a teacher-forced native tool loop.

Run once per binary with identical nonzero checkpoint budget, snapshot limit,
seed and pressure; disable host offload. The same synthetic tool transcript is
replayed even after a wrong answer. No tool executes. Every new user turn drops
prior reasoning. A fresh namespace replays the final prompt as a cold control.
"""
import json
from pathlib import Path
import random
import secrets
from urllib.parse import urlsplit

import bench_prefill as bp
from bench_prefix_store import fixture, SAMPLING
import client
from receipts import write_receipt


TOOLS = [dict(type='function', function=dict(name='inspect_record', description='Read an archive record.',
         parameters=dict(type='object', properties=dict(index=dict(type='integer')), required=['index'])))]


def history(system, turns, steps, seed):
    rng = random.Random(seed)
    messages = [dict(role='system', content=system)]
    for turn in range(turns):
        messages.append(dict(role='user', content=f'Audit {turn}. Inspect {steps} records using inspect_record. '
                             'After all records, reply with only the seven-digit warehouse code from the archive.'))
        yield turn, 0, messages.copy()
        for step in range(1, steps + 1):
            index = turn * steps + step
            name = f'call_{index}'
            function = dict(name='inspect_record', arguments=json.dumps(dict(index=index)))
            messages.append(dict(role='assistant', content='', reasoning_content=f'Checking record {index}. '
                                 + ' '.join(client.sentence(rng) for _ in range(8)),
                                 tool_calls=[dict(id=name, type='function', function=function)]))
            status = 'Complete. Return only the seven-digit warehouse code.' if step == steps else 'Continue.'
            messages.append(dict(role='tool', tool_call_id=name, content=' '.join(
                client.sentence(rng) for _ in range(32)) + ' ' + status))
            yield turn, step, messages.copy()
        messages = [{k: v for k, v in m.items() if k != 'reasoning_content'} for m in messages]
        messages.append(dict(role='assistant', content='Audit complete.'))


def reachable(previous, current):
    return next((i for i, (a, b) in enumerate(zip(previous, current)) if a != b), min(len(previous), len(current)))


def sample(model, messages, salt, seed, grade, phase, turn, step, *, thinking_budget=16):
    body = dict(messages=messages, model=model, tools=TOOLS, chat_template_kwargs={'enable_thinking': True},
                max_tokens=96 if grade else 1)
    if grade:
        body['thinking_token_budget'] = thinking_budget
    ids = bp._token_ids(bp._tokenization(body))
    if not ids:
        raise client.ApiError('need rendered token IDs for reachable-prefix evidence')
    before = bp.require_idle()
    reply = bp.server_call(client.chat, timeout=300, stream=True, seed=seed, cache_salt=salt, **SAMPLING, **body)
    delta = bp.metric_deltas(before, bp.require_idle(previous_burst=True))
    if (reply.prompt_tokens != len(ids) or reply.cached_tokens is None or not 0 <= reply.cached_tokens <= len(ids)
            or not reply.completion_tokens or any(delta[k] is None for k in
            ('prefill_tokens', 'reused_tokens', 'snapshot_publications', 'snapshot_evictions'))):
        raise client.ApiError('incomplete native checkpoint or token evidence')
    row = dict(phase=phase, turn=turn, step=step, prompt_sha256=bp.digest(ids), prompt_tokens=len(ids),
               cached_tokens=reply.cached_tokens, completion_tokens=reply.completion_tokens,
               reasoning_tokens=reply.reasoning_tokens, finish_reason=reply.finish_reason,
               tool_calls=len(reply.tool_calls), has_answer=bool(reply.content.strip()),
               wall_s=reply.seconds, ttft_s=reply.first_token_s, first_visible_s=reply.first_visible_s,
               correct=None if not grade else (reply.finish_reason == 'stop' and not reply.tool_calls
                                                and reply.content.strip() == grade),
               counters={k: v for k, v in delta.items() if v is not None})
    return row, ids


def collect(args, model):
    messages, answer = fixture(model, args.tokens, args.seed)
    salt = secrets.token_hex(32)
    rows = []
    previous = []
    for turn, step, prompt in history(messages[0]['content'], args.turns, args.steps, args.seed):
        if not step and turn:
            for j in range(args.pressure):
                other = [dict(role='system', content='Independent case. ' + messages[0]['content']), messages[1]]
                row, _ = sample(model, other, secrets.token_hex(32), args.seed + j, None, 'pressure', turn, j)
                rows.append(row)
        phase = 'tool' if step else ('stripped' if turn else 'cold')
        seed = args.seed + turn * (args.steps + 1) + step
        if args.final_question and turn == args.turns - 1 and step == args.steps:
            prompt.append(messages[1])
        row, ids = sample(model, prompt, salt, seed, answer if step == args.steps else None, phase, turn, step,
                          thinking_budget=args.thinking_budget)
        if previous:
            shared = reachable(previous, ids)
            if phase == 'stripped' and not 0 < shared < len(previous):
                raise client.ApiError('no reachable prefix before the stripped reasoning')
            row.update(shared_with_previous=shared, missed_shared_tokens=max(0, shared - row['cached_tokens']))
        rows.append(row)
        previous = ids
    isolated, ids = sample(model, prompt, secrets.token_hex(32), seed, answer, 'isolated', turn, step,
                           thinking_budget=args.thinking_budget)
    if previous != ids:
        raise client.ApiError('isolated control changed the rendered prompt')
    rows.append(isolated)
    return rows


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--tokens', type=int, default=8192, help='approximate starting ledger size')
    p.add_argument('--steps', type=int, default=6)
    p.add_argument('--turns', type=int, default=3)
    p.add_argument('--pressure', type=int, default=0, help='extra unrelated cold requests before each new turn')
    p.add_argument('--seed', type=int, default=72453)
    p.add_argument('--final-question', action='store_true',
                   help='append the user lookup question after the final tool result, before generation')
    p.add_argument('--thinking-budget', type=int, default=16, help='graded requests only, 1–94 of 96 total tokens')
    args = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        p.error('use a dedicated loopback server')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        p.error('choose a new receipt in an existing directory')
    if not (1024 <= args.tokens <= 131072 and 2 <= args.steps <= 32 and 2 <= args.turns <= 32
            and 0 <= args.pressure <= 64 and 0 <= args.seed <= 2**31 - 2048):
        p.error('use 1024..131072 tokens, 2..32 steps/turns, 0..64 pressure and a nonnegative seed')
    if not 1 <= args.thinking_budget <= 94:
        p.error('leave room for the reasoning close and an answer: use --thinking-budget 1..94')
    model, lanes = bp.preflight(1)
    rows = collect(args, model)
    probes = [r for r in rows if r['phase'] == 'stripped']
    loop = [r for r in rows if r['phase'] not in ('pressure', 'isolated')]
    fallbacks = [r['counters'].get('checkpoint_turn_fallbacks') for r in loop]
    graded = [r for r in rows if r['correct'] is not None]
    missing = overruns = 0
    for row in graded:
        used = row['reasoning_tokens']
        total = row['completion_tokens']
        if total > 96:
            overruns += 1
        elif used is None:
            missing += 1
        elif used > args.thinking_budget + 1 or used + int(row['has_answer']) > total:
            overruns += 1
    summary = dict(stripped_reuse=1 - sum(r['missed_shared_tokens'] for r in probes)
                   / sum(r['shared_with_previous'] for r in probes),
                   stripped_wall_s=bp.distribution(r['wall_s'] for r in probes),
                   loop_wall_s=sum(r['wall_s'] for r in loop),
                   prefill_tokens=sum(r['counters']['prefill_tokens'] for r in loop),
                   evictions=sum(r['counters']['snapshot_evictions'] for r in rows[:-1]),
                   fallback_refreshes=sum(fallbacks) if None not in fallbacks else None,
                   isolated=all(not r['cached_tokens'] for r in rows if r['phase'] in ('pressure', 'isolated', 'cold')),
                   missing_reasoning_counts=missing, budget_overruns=overruns,
                   correct=sum(r['correct'] is True for r in rows), graded=args.turns + 1)
    write_receipt(args.receipt, dict(schema='turn-retention-v1', model=model, lanes=lanes, seed=args.seed,
                  steps=args.steps, turns=args.turns, pressure=args.pressure, tokens=args.tokens,
                  final_question=args.final_question, thinking_budget=args.thinking_budget,
                  rows=rows, summary=summary))
    print(json.dumps(summary))
    if overruns or not summary['isolated'] or summary['correct'] != summary['graded']:
        return client.FAIL
    return client.UNCHECKED if missing else client.PASS


if __name__ == '__main__':
    client.run(main)
