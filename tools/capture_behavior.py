#!/usr/bin/env python3
"""Replay the failing behavior tasks against a live qualification server and record the actual conversation:
every request sent, every reply's finish_reason, content and tool calls, and the grader's verdict.

Usage: python3 capture_failures.py OUT.json [task-id ...]   (API_URL / API_KEY as in client.py)

This is a diagnostic. Unlike the quality receipts it KEEPS reply text, in a private file, so a grader verdict can be
checked against what the model actually said. Nothing here is executed: the tools are answered by behavior_cases' own
pure simulated desk.
"""
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import behavior_cases as bc
import client
import quality_lab as lab

WANTED = ('agent-ineligible', 'agent-clarify', 'agent-approval', 'agent-declined', 'agent-recover')


def main():
    out = Path(sys.argv[1])
    wanted = sys.argv[2:] or WANTED
    identity = {'model': client.model_id(), 'engine': client.server_version()}
    doc = {'identity': identity, 'tasks': {}}
    cases = {cid: (cat, task) for cid, cat, task in bc.cases()}
    for cid in wanted:
        cat, task = cases[cid]
        for label, seed in (('greedy', None), ('seed4321', 4321)):
            trial = lab.Trial('instant', seed)
            real_ask = trial.ask
            trace = []

            def ask(messages, *, max_tokens, **extra):
                reply = real_ask(messages, max_tokens=max_tokens, **extra)
                trace.append({'sent': messages, 'max_tokens': max_tokens, 'extra': {k: v for k, v in extra.items() if k != 'tools'},
                              'finish_reason': reply.finish_reason,
                              'content': reply.content, 'reasoning_chars': len(reply.reasoning),
                              'tool_calls': [{'name': c['name'], 'arguments': c['arguments']} for c in reply.tool_calls],
                              'completion_tokens': reply.usage.get('completion_tokens')})
                return reply

            try:
                reason = task(ask)
            except lab.Truncated:
                reason = 'truncated'
            doc['tasks'].setdefault(cid, {'category': cat})[label] = {'reason': reason, 'trace': trace}
            print(f'{cid} {label}: {reason}', flush=True)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        json.dump(doc, f, indent=1, ensure_ascii=False)
    print(f'wrote {out}')


if __name__ == '__main__':
    client.run(main)
