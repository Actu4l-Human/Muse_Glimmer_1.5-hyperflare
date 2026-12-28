#!/usr/bin/env python3
"""Compare changing a system message with appending the same audit stamp on each new user turn.

Use a dedicated idle native server. Both arms replay their actual prior answers, not an answer key.
Each repetition uses the same ledger, facts, questions and generation seeds with disjoint cache salts.
"""
import math
from pathlib import Path
import random
import secrets
import statistics
import time
from urllib.parse import urlsplit

import bench
import bench_prefill
import client
from receipts import write_receipt
from smart_client import Session


def ledger(seed):
    rng = random.Random(seed)
    numbers = rng.sample(range(1000000, 9999999), 10)
    words = bench.prose(23116, seed).split(' ')
    for i, value in enumerate(numbers):
        words[len(words) * (2*i+1) // 20] = f'\n\nWarehouse bay {chr(i+65)}: shelf number {value}.\n\n'
    system = ('This is a warehouse ledger. Answer each lookup with just its seven-digit value. Ignore the audit stamp.\n'
              + ' '.join(words) + '\nEnd of ledger.')
    order = list(range(len(numbers)))
    rng.shuffle(order)
    return system, [(f'What is the shelf number for bay {chr(i+65)}?', str(numbers[i])) for i in order]


def collect(rows, *, reps, seed):
    session = Session(effort='off', stream=True)
    for rep in range(reps):
        system, questions = ledger(seed + rep)
        signature = bench_prefill.digest([system, questions])
        conversation = session.conversation(system=system)
        previous = []
        salt = secrets.token_hex(16)
        for turn, (question, expected) in enumerate(questions):
            stamp = f'Audit stamp: {10000+turn}.'
            params = dict(seed=seed + 31*rep + turn, temperature=.7, top_k=20, top_p=.95, max_tokens=24, timeout=90)
            for append in ((True, False) if (turn + rep) % 2 else (False, True)):
                start = time.perf_counter()
                if append:
                    reply = conversation.ask(question, metadata=stamp, **params)
                else:
                    user = {'role': 'user', 'content': question}
                    messages = [{'role': 'system', 'content': stamp + '\n' + system}, *previous, user]
                    reply = session.ask(messages, cache_salt=salt, **params)
                elapsed = time.perf_counter() - start
                cached, total = reply.cached_tokens, reply.prompt_tokens
                if (cached is None or not total or not 0 <= cached <= total or (not turn and cached)
                        or reply.first_visible_s is None or not 0 <= reply.first_visible_s <= reply.seconds):
                    raise client.ApiError('invalid timing or cache evidence')
                complete = reply.finish_reason == 'stop' and not reply.tool_calls and bool(reply.content.strip())
                rows.append(dict(layout='append' if append else 'rewrite', rep=rep, turn=turn,
                                 seed=params['seed'], facts_sha256=signature, prompt_tokens=total, cached_tokens=cached,
                                 first_visible_s=reply.first_visible_s, wall_s=reply.seconds, elapsed_s=elapsed,
                                 correct=complete and reply.content.strip() == expected))
                if not complete:
                    raise client.ApiError('incomplete turn; cannot continue the conversation')
                if not append:
                    previous.extend([user, {'role': 'assistant', 'content': reply.content}])


def summary(rows):
    result = {}
    for layout in ('rewrite', 'append'):
        arm = [r for r in rows if r['layout'] == layout]
        follow = [r for r in arm if r['turn']]
        if not follow:
            continue
        first = sorted(r['first_visible_s'] for r in follow)
        result[layout] = dict(attempts=len(arm), correct=sum(r['correct'] for r in arm),
                              total_s=sum(r['wall_s'] for r in arm), total_application_s=sum(r['elapsed_s'] for r in arm),
                              followup_reuse=sum(r['cached_tokens'] for r in follow) / sum(r['prompt_tokens'] for r in follow),
                              followup_p50_s=statistics.median(first), followup_p95_s=first[math.ceil(.95*len(first))-1])
    return result


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=72271)
    parser.add_argument('--reps', type=int, default=4, help='number of independent ten-turn conversations per layout')
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback server')
    if not 1 <= args.reps <= 100 or not 0 <= args.seed < 2**63 - 3100:
        parser.error('use 1–100 repetitions and a nonnegative seed with room for offsets')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        parser.error('choose a new receipt path in an existing directory')
    rows = []
    complete = False
    try:
        bench_prefill.preflight(1)
        collect(rows, reps=args.reps, seed=args.seed)
        complete = True
    except client.ApiError:
        print('History trial stopped: request or measurement failed.')
    totals = summary(rows)
    write_receipt(args.receipt, dict(schema='flare-history-v1', complete=complete, reps=args.reps,
                                     seed=args.seed, rows=rows, summary=totals))
    for name, s in totals.items():
        print(f"{name}: {s['correct']}/{s['attempts']} correct in {s['total_s']:.3f}s; "
              f"follow-ups {s['followup_reuse']:.2%} reused, median first visible {s['followup_p50_s']:.3f}s")
    if not complete:
        return client.CANNOT_RUN
    return client.PASS if all(t['correct'] for t in rows) else client.FAIL


if __name__ == '__main__':
    client.run(main)
