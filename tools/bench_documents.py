#!/usr/bin/env python3
"""Compare the agent's two PDFs under rewrite, native append, and selective append on a keyed cached server.

Use a dedicated loopback `SERVING_PRESET=shared PDF=1` server with two test keys. Results contain no documents,
answers or credentials. Times include client preparation. Isolation and reuse are checked separately from quality.
"""
import argparse
import base64
import os
from pathlib import Path
import re
import time
from urllib.parse import urlsplit
import uuid

import agent_cache as agent
import applied_cases
import cache_parity
import client
from document_input import DocumentSession
import pdfcheck
from receipts import write_receipt
from smart_client import Session

ARMS = ('rewrite', 'append', 'selective')


def decode(part):
    return base64.b64decode(part['file']['file_data'].split(',', 1)[1], validate=True)


def turns(plan, mode, pages):
    """Replay the existing agent questions and assistant history, changing only placement and representation."""
    old = [t['messages'] for t in plan]
    if mode == 'rewrite':
        yield from old
        return
    first, intro = old[0][-1]['content']
    second = old[2][1]['content'][1]
    if mode == 'selective':
        history = pages.append(old[0][:-1], decode(first), intro['text'])
    else:
        history = old[0]
    yield history
    history = history + old[1][len(old[0]):]
    yield history
    history = history + [old[2][-2]]
    question = old[2][-1]['content']
    if mode == 'selective':
        history = pages.append(history, decode(second), question)
    else:
        history = history + [agent.user([second, {'type': 'text', 'text': question}])]
    yield history
    for prev, curr in zip(old[2:], old[3:]):
        history = history + curr[len(prev):]
        yield history


def correct(turn, text):
    if turn == 0:
        return not pdfcheck.missing_codes(text, 2)
    if turn == 1:
        return re.fullmatch(r'(?:CODE )?AMBER-41', text.strip(), re.I) is not None
    return text.strip() == ('3', 'A', 'C')[turn-2]


def ask(session, messages, tools, salt, start):
    sent = time.monotonic()
    reply = session.ask(messages, tools=tools, cache_salt=salt, max_tokens=256, seed=agent.SETTINGS['seed'])
    elapsed = time.monotonic() - start
    if (type(reply.prompt_tokens) is not int or not reply.prompt_tokens or type(reply.cached_tokens) is not int
            or not 0 <= reply.cached_tokens <= reply.prompt_tokens or reply.prefill_seconds is None
            or reply.tensorfold.get('drafts') is not True or reply.tensorfold.get('sampling') != 'greedy'
            or not re.fullmatch('[0-9a-fA-F]{1,64}', reply.token_sha or '')):
        raise client.ApiError('missing or contradictory document timing, cache or decode evidence')
    return reply, {'prompt': reply.prompt_tokens, 'cached': reply.cached_tokens, 'token_sha': reply.token_sha,
                   'prepare_s': sent - start, 'prefill_s': reply.prefill_seconds, 'elapsed_s': elapsed,
                   'stopped': reply.finish_reason == 'stop' and not reply.tool_calls}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--profile', choices=('instant', 'balanced', 'auto'), default='instant')
    args = p.parse_args(argv)
    client_session = Session(profile=args.profile)
    if urlsplit(client.API_URL).hostname not in ('127.0.0.1', 'localhost', '::1'):
        p.error('use a dedicated loopback server')
    agent.keys()
    load = client.settled_load()
    budget = cache_parity.funded()
    if not budget or client.load_counts(load) != (0, 0) or client.window() != 262144:
        raise client.ApiError('use an idle 256K server with a funded per-key cache')
    cpt, measured = client.calibrate(client.sentence, 11)
    if not measured:
        raise client.ApiError('tokenizer required')
    plan = [turn for turn in agent.program(cpt, True, 128) if turn['label'].startswith('document/')][:5]
    doc = {'schema': 'document-bench-v1', 'model': client.model_id(), 'engine_version': client.server_version(),
           'trial_id': uuid.uuid4().hex, 'lanes': load['lanes'], 'cache_bytes': budget, 'profile': args.profile, 'rows': []}
    failed = []
    for rep, arms in enumerate((ARMS, reversed(ARMS))):
        for mode in arms:
            salt = uuid.uuid4().hex
            pages = DocumentSession() if mode == 'selective' else None
            it = turns(plan, mode, pages)
            for turn, t in enumerate(plan):
                start = time.monotonic()
                history = next(it)
                r, row = ask(client_session, history, t['tools'], salt, start)
                row.update(mode=mode, rep=rep, turn=turn, correct=row['stopped'] and correct(turn, r.content))
                if turn == 0 and row['cached']:
                    failed.append('opening reused a fresh salt')
                doc['rows'].append(row)
                print(mode, rep, turn, row['correct'], row['prompt'], row['cached'], round(row['elapsed_s'], 3), flush=True)
    case, _ = applied_cases.pdf_case()
    part, question = case.messages[0]['content']
    pdf = decode(part)
    session, salt = DocumentSession(), uuid.uuid4().hex
    checks = doc['chart'] = []
    for label, name in (('A', 'API_KEY'), ('B', 'SECOND_API_KEY'), ('A', 'API_KEY')):
        with client.using_key(os.environ[name]):
            start = time.monotonic()
            hits = session.hits
            history = session.append([], pdf, question['text'])
            r, row = ask(client_session, history, [], salt, start)
            row.update(key=label, hits=session.hits - hits,
                       visuals=sum(p['type'] == 'image_url' for p in history[0]['content']),
                       correct=row['stopped'] and case.grade(r.content, r.tool_calls) is None)
            checks.append(row)
    if [r['hits'] for r in checks] != [0, 0, 3] or any(r['visuals'] != 2 for r in checks):
        failed.append('page selection or authenticated page reuse mismatch')
    if checks[0]['cached'] or checks[1]['cached'] or checks[2]['cached'] < .9 * checks[2]['prompt']:
        failed.append('A/B/A prompt partition not established')
    if len({r['token_sha'] for r in checks}) != 1:
        failed.append('visual replay token mismatch')
    doc['failures'] = failed
    doc['correct'] = sum(r['correct'] for r in doc['rows'])
    write_receipt(args.receipt, doc)
    print('Document turns correct:', doc['correct'], '/', len(doc['rows']), 'chart:', checks[0]['correct'],
          'isolation/replay:', failed or 'PASS')
    return client.FAIL if failed or not all(r['correct'] for r in doc['rows'] + checks) else client.PASS


if __name__ == '__main__':
    client.run(main)
