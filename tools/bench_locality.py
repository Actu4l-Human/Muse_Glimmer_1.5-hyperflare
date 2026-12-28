#!/usr/bin/env python3
"""Time the same exact edit with the source far back or close to the instruction.

The cached experiment never rewrites history. It pays for an independent cold
setup in each arm, then measures whether appending a short copy helps. No model
output is executed or stored. The samples are not a general code-quality score.
"""
import hashlib
from pathlib import Path
import random
import secrets
import statistics
import time
from urllib.parse import urlsplit

import bench_prefill
import client
from receipts import write_receipt


WORDS = ('apple cold east field forest green hill house island lake market new north path road '
         'sand silver small stone summer train tree warm water west window winter').split()


def fixture(seed, *, extra_notes=0):
    rng = random.Random(seed)
    notes = [' ' + rng.choice(WORDS) for _ in range(8448)]
    lines = [f'    "part_{i:02d}": "{rng.choice(WORDS)}-{rng.randint(1000, 9999)}-{rng.choice(WORDS)}",'
             for i in range(16)]
    index = rng.randrange(len(lines))
    source = 'REGISTRY = {\n' + '\n'.join(lines) + '\n}'
    replacement = f'    "part_{index:02d}": "revised-{rng.randint(1000, 9999)}",'
    lines[index] = replacement
    expected = 'REGISTRY = {\n' + '\n'.join(lines) + '\n}'

    # Draw the extra context after the task, so the same seed always means
    # the same source, edit and grading reference across sequence lengths.
    middle = ''.join(notes[328:-60])
    if extra_notes:
        middle += ' ' + ' '.join(rng.choices(WORDS, k=extra_notes))

    def document(first, last):
        return ('Inspect the Python dictionary. Ignore the surrounding filler notes.\n' + ''.join(notes[:328])
                + '\n\n' + first + '\n\n' + middle + '\n\n' + last + '\n\n' + ''.join(notes[-60:]))

    return document(source, ''), document('', source), source, replacement, expected


def measurement(reply, expected, cached):
    prompt, reused, output = reply.prompt_tokens, reply.cached_tokens, reply.completion_tokens
    if (not prompt or not output or prompt < 0 or output < 0 or reused is None or not 0 <= reused <= prompt
            or not cached and reused != 0 or not reply.seconds or reply.seconds < 0
            or reply.first_visible_s is None and reply.content.strip()
            or reply.first_visible_s is not None and not 0 <= reply.first_visible_s <= reply.seconds):
        raise client.ApiError('missing timing, token counts or unexpected prompt reuse')
    offered, accepted = reply.timings.get('draft_n'), reply.timings.get('draft_n_accepted')
    if (offered is not None or accepted is not None) and (
            type(offered) is not int or type(accepted) is not int or not 0 <= accepted <= offered):
        raise client.ApiError('inconsistent speculative counters')
    rate = reply.timings.get('predicted_per_second')
    if rate is not None and (type(rate) not in (int, float) or not 0 < rate < 1e9):
        raise client.ApiError('invalid server decode rate')
    # Allow one terminal line ending, but preserve indentation and all other whitespace.
    source = reply.content.removesuffix('\n').removesuffix('\r')
    return dict(correct=reply.finish_reason == 'stop' and not reply.tool_calls and source == expected,
                prompt=prompt, cached=reused, output=output, offered=offered, accepted=accepted,
                first_visible_s=reply.first_visible_s, wall_s=reply.seconds, decode_tps=rate)


def assembled_prompt(session, sources, question, *, focused, cached):
    """Time the actual client assembly, keeping the citation check outside the measurement."""
    from context_select import verify

    if cached and not focused:
        return question, 0.
    start = time.perf_counter()
    messages, selection = session.append_sources([], sources, question, focus='auto' if focused else None,
                                                  excerpt_only=cached, budget=4 << 20)
    elapsed = time.perf_counter() - start
    verify(selection, sources)
    if focused and selection.ranges[-1][0] != 'registry.py':
        raise client.ApiError('the requested registry was not placed last')
    return messages[0]['content'], elapsed


def pair(seed, *, cached, reverse, assembled=False, extra_notes=0):
    far, near, source, replacement, expected = fixture(seed, extra_notes=extra_notes)
    question = ('Replace just the matching line with the following line, including the trailing comma:\n'
                + replacement + '\nReturn the entire updated REGISTRY dictionary exactly. Preserve every other '
                'character including indentation and line breaks. No comments or Markdown.')
    if assembled:
        from smart_client import Session
        session = Session(effort='off')
        before, after = far.split(source)
        sources = {'prompt.txt': before.strip(), 'registry.py': source, 'notes.txt': after.strip()}
    options = dict(seed=seed, stream=True, temperature=.7, top_p=.95, top_k=20, timeout=120)
    rows = []
    for focus in (True, False) if reverse else (False, True):
        salt = secrets.token_hex(16)
        setup, setup_exact, assembly_s = 0., None, 0.
        if assembled:
            text, assembly_s = assembled_prompt(session, sources, question, focused=focus, cached=cached)
        elif cached:
            text = 'Current source excerpt:\n' + source + '\n\n' + question if focus else question
        else:
            text = (near if focus else far) + '\n\n' + question
        if cached:
            messages = [dict(role='user', content=far + '\n\nKeep the dictionary for the next turn. Reply only OK.')]
            initial = bench_prefill.server_call(client.chat, messages, max_tokens=12, cache_salt=salt, **options)
            if initial.cached_tokens != 0 or not initial.prompt_tokens or not initial.seconds:
                raise client.ApiError('could not establish a fresh history')
            # Always replay the same reference turn. A sampled variant such as
            # "OK." is not a transport failure; record it along with actual reuse.
            setup_exact = initial.finish_reason == 'stop' and not initial.tool_calls and initial.content == 'OK'
            setup = initial.seconds
            messages.extend([dict(role='assistant', content='OK'), dict(role='user', content=text)])
        else:
            messages = [dict(role='user', content=text)]
        reply = bench_prefill.server_call(client.chat, messages, max_tokens=384, cache_salt=salt, **options)
        row = measurement(reply, expected, cached)
        rows.append(dict(seed=seed, focused=focus, setup_s=setup, setup_exact=setup_exact, assembly_s=assembly_s,
                         request_sha256=bench_prefill.digest(messages),
                         expected_sha256=hashlib.sha256(expected.encode()).hexdigest(), **row))
    if not cached and abs(rows[0]['prompt'] - rows[1]['prompt']) > 2:
        raise client.ApiError('unmatched prompt lengths')
    return rows


def summary(rows):
    wall = sum(r['wall_s'] for r in rows)
    correct = sum(r['correct'] for r in rows)
    rates = [r['decode_tps'] for r in rows if r['decode_tps'] is not None]
    visible = [r['first_visible_s'] for r in rows if r['first_visible_s'] is not None]
    offered = sum(r['offered'] or 0 for r in rows)
    accepted = sum(r['accepted'] or 0 for r in rows)
    return dict(n=len(rows), correct=correct, total_s=wall, seconds_per_correct=wall / correct if correct else None,
                total_setup_s=sum(r['setup_s'] for r in rows), total_assembly_s=sum(r['assembly_s'] for r in rows),
                median_wall_s=statistics.median(r['wall_s'] for r in rows),
                median_first_visible_s=statistics.median(visible) if len(visible) == len(rows) else None,
                median_decode_tps=statistics.median(rates) if len(rates) == len(rows) else None,
                acceptance=accepted / offered if offered else None,
                cached_fraction=sum(r['cached'] for r in rows) / sum(r['prompt'] for r in rows))


def main():
    parser = client.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=19649)
    parser.add_argument('--reps', type=int, default=8)
    parser.add_argument('--extra-notes', type=int, default=0,
                        help='add filler words between the two possible source positions; see actual prompt tokens in rows')
    parser.add_argument('--cached', action='store_true', help='keep the old document fixed; repeat only the edited block')
    parser.add_argument('--assembled', action='store_true', help='use the smart client’s cited --focus auto layout')
    args = parser.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        parser.error('use a dedicated loopback Flare endpoint')
    if not 1 <= args.reps <= 100 or not 0 <= args.seed < 2**63:
        parser.error('expected 1–100 repetitions and a nonnegative 63-bit seed')
    if not 0 <= args.extra_notes <= 245760:
        parser.error('expected 0–245760 extra note words')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        parser.error('choose a new receipt path in an existing directory')
    rows = []
    try:
        bench_prefill.preflight(1)
        for i in range(args.reps):
            rows.extend(pair(args.seed + i, cached=args.cached, reverse=i % 2 == 1, assembled=args.assembled,
                             extra_notes=args.extra_notes))
    except client.ApiError:
        # A partial pair cannot be compared. Keep earlier pairs, but never
        # serialize transport or server diagnostics that could include content.
        print(f'Cannot complete pair {len(rows) // 2 + 1}; reporting only complete pairs.')
    complete = len(rows) == 2 * args.reps
    stats = {arm: summary([r for r in rows if r['focused'] == flag])
             for arm, flag in (('baseline', False), ('focused', True))} if rows else {}
    write_receipt(args.receipt, dict(schema='flare-edit-locality-v1', cached=args.cached, seed=args.seed,
                                     assembled=args.assembled, extra_notes=args.extra_notes,
                                     complete=complete, requested_pairs=args.reps, completed_pairs=len(rows) // 2,
                                     error=None if complete else 'request-or-measurement-failed',
                                     summary=stats, rows=rows))
    for arm, s in stats.items():
        print(f"{arm}: {s['correct']}/{s['n']} exact; median {s['median_wall_s']:.3f}s, "
              f"total {s['total_s']:.3f}s + {s['total_setup_s']:.3f}s history setup"
              + (f" + {s['total_assembly_s']:.4f}s assembly" if args.assembled else ""))
    if not complete:
        return client.CANNOT_RUN
    return client.PASS if all(r['correct'] for r in rows) else client.FAIL


if __name__ == '__main__':
    client.run(main)
