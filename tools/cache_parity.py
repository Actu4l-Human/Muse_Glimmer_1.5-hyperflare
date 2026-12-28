#!/usr/bin/env python3
"""Record cold greedy replies or check their token parity and ≥90% follow-up cache reuse.

  cache_parity.py --record FILE                     on a server with PROMPT_CACHE_GIB=0
  cache_parity.py --compare FILE [--receipt PATH]   on a fresh server with a funded prompt cache
Both on a dedicated, idle server: the same model, engine release, lane count, window and DRAFTS each time.

Two conversations, greedy with thinking off: about 30K tokens of text, and an inline image with about 3K; each has an
opening turn and three follow-ups. --record sends each conversation twice, cache off, and keeps it only when the
second pass repeats the first request for request and token for token. --compare sends the recorded requests byte
for byte: each follow-up is rebuilt from the reply the record keeps, never from a reply of its own. It passes when
every reply carries the cold reply's generated tokens, text, finish and completion count, in the same drafting mode,
and every follow-up resumes at least 90% of its prompt. An opening turn that is mostly resumed shows the server was
not fresh; a count or hash the server does not report cannot be checked: both are UNCHECKED, never a pass.

The private record (schema cache-parity-v2) names the model, engine release, lanes, window, request settings, the
server's funded cache budget and a trial id, and keeps per turn the request hash, token counts, finish, generated-
token hash, reply text and decode telemetry. The comparison refuses a legacy, malformed or edited record, another
model, release, lanes, window or settings, a server without a funded budget (GET /v1/memory), or a request this build
cannot rebuild, before anything is sent. --receipt writes the warm run's hashes, counts and verdict without reply
text. Reply text is never printed. Exit codes as client.py.

--long turns the check into one long inline-image conversation (tools/cache_long.py):
  --long --record FILE [--prompt-tokens N]              on a server with PROMPT_CACHE_GIB=0
  --long --compare FILE [--prompt-tokens N] [--receipt PATH]
                                                        on a fresh server with a prompt cache and DASHBOARD=1
  --long --compare FILE --retention --expected-cache-gib GIB --receipt PATH
                                                        one budget of a sweep, on a fresh server launched with it
Use a dedicated, idle server. N is the first turn's text size (default 250000).
"""
import argparse
import hashlib
import json
import re
import sys
import uuid
from pathlib import Path

sys.dont_write_bytecode = True
import cache_long
import client
from receipts import write_receipt
import visioncheck

SCHEMA = 'cache-parity-v2'                   # the cold record --record writes
RECEIPT_SCHEMA = 'cache-parity-receipt-v2'   # what --compare --receipt writes
# The 30K field-note summary can exceed 128 tokens. Both passes and replay must reach natural EOS.
SETTINGS = {'max_tokens': 1024, 'seed': 4321, 'thinking': False, 'temperature': 0.0}
EVIDENCE = ('request', 'prompt', 'completion', 'finish', 'sampling', 'drafts', 'token_sha', 'text_sha256')
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')


def text_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def ask(body):
    request = cache_long.body_hash(body)
    r = client._parse_whole(client.post_json('/v1/chat/completions', body, 1800))
    numbers = {'prompt': r.prompt_tokens, 'cached': r.cached_tokens, 'completion': r.usage.get('completion_tokens')}
    return {'request': request, 'text': r.content, 'text_sha256': text_hash(r.content),
            'token_sha': r.token_sha if re.fullmatch('[0-9a-fA-F]{1,64}', r.token_sha or '') else None,
            'finish': r.finish_reason if r.finish_reason in ('stop', 'length', 'tool_calls', 'content_filter') else None,
            'sampling': r.tensorfold.get('sampling') if r.tensorfold.get('sampling') in ('exact', 'greedy') else None,
            **{k: n if type(n) is int else None for k, n in numbers.items()},
            'prefill': cache_long._timing(r.prefill_seconds), **cache_long.telemetry(r)}


def check_turn(v, label, row, expected, warm, index):
    """Missing measurements do not count as matches. Contradictions take precedence over gaps."""
    if not row['text'].strip() or client.degenerate(row['text']):
        v.failures.append(f'{label}: empty or degenerate reply')
    for field in (*EVIDENCE, 'cached'):
        if row[field] is None:
            v.unchecked.append(f'{label}: missing {field}')
        elif field == 'cached':
            if not warm and row[field] != 0:
                v.failures.append(f'{label}: cold request reused cached tokens')
        elif expected is not None and row[field] != expected[field]:
            v.failures.append(f'{label}: {field} differs from the cold reply')
    if row['finish'] not in (None, 'stop'):
        v.failures.append(f'{label}: finish {row["finish"]}, expected stop (limit {SETTINGS["max_tokens"]} tokens)')
    if row['sampling'] not in (None, 'greedy'):
        v.failures.append(f'{label}: expected greedy decoding')
    if row['completion'] is not None and not 0 < row['completion'] <= SETTINGS['max_tokens']:
        v.failures.append(f'{label}: invalid completion count')
    if row['prompt'] is None or row['cached'] is None:
        return
    if not cache_long.counted(row):
        v.failures.append(f'{label}: invalid prompt/cache counts')
    elif warm:
        enough = 10 * row['cached'] >= 9 * row['prompt']
        if index and not enough:
            v.failures.append(f'{label}: resumed {row["cached"]} of {row["prompt"]} prompt tokens (need ≥90%)')
        elif not index and enough:
            v.unchecked.append(f'{label}: opening already cached; use a fresh server')


def public(row):
    """Only the first cold pass needs to retain generated text to reconstruct follow-ups."""
    return {k: val for k, val in row.items() if k != 'text'}


def requests(conversation, history):
    """Read each assistant turn from history. Only on the first pass does this run supply that history."""
    opening, followups = conversation
    messages = [{'role': 'user', 'content': opening}]
    yield client.chat_body(messages, **SETTINGS)
    for i, question in enumerate(followups):
        messages = messages + [{'role': 'assistant', 'content': history[i]['text']},
                               {'role': 'user', 'content': question}]
        yield client.chat_body(messages, **SETTINGS)


def collect(v, fixtures, phase, reference=None):
    result = {}
    for name, conversation in fixtures.items():
        rows = result[name] = []
        history = reference[name] if reference is not None else rows
        for i, body in enumerate(requests(conversation, history)):
            row = ask(body)
            label = f'{phase} {name}/{i}'
            cache_long.show(label, row)
            check_turn(v, label, row, history[i] if reference is not None else None, phase == 'warm', i)
            if reference is None and v.status != client.PASS:
                return None  # never build a new prompt from an unusable reply
            rows.append(row if reference is None else public(row))
    return result


def valid_evidence(row):
    return (isinstance(row, dict) and type(row.get('prompt')) is int and row['prompt'] > 0
            and type(row.get('completion')) is int and 0 < row['completion'] <= SETTINGS['max_tokens']
            and type(row.get('cached')) is int and row['cached'] == 0
            and row.get('sampling') == 'greedy' and row.get('finish') == 'stop' and type(row.get('drafts')) is bool
            and isinstance(row.get('token_sha'), str) and re.fullmatch('[0-9a-fA-F]{1,64}', row['token_sha'])
            and all(isinstance(row.get(k), str) and re.fullmatch('[0-9a-f]{64}', row[k])
                    for k in ('request', 'text_sha256')))


def checked_history(data, fixtures, identity):
    """Validate both conversations and reconstruct every request before sending even the first one."""
    doc = json.loads(data)
    if not isinstance(doc, dict) or doc.get('schema') != SCHEMA:
        raise ValueError('legacy or unknown schema')
    if (doc.get('verdict') != 'PASS' or type(doc.get('budget_bytes')) is not int or doc['budget_bytes'] != 0
            or not isinstance(doc.get('trial_id'), str) or not re.fullmatch('[0-9a-f]{32}', doc['trial_id'])
            or doc.get('settings') != SETTINGS):
        raise ValueError('invalid run identity, settings or cache budget')
    for key, value in identity.items():
        if type(doc.get(key)) is not type(value) or doc[key] != value:
            raise ValueError(f'server {key} differs')
    saved = doc.get('conversations')
    if not isinstance(saved, dict) or saved.keys() != fixtures.keys():
        raise ValueError('conversation set differs')
    history = {}
    for name, conversation in fixtures.items():
        entry = saved[name]
        if not isinstance(entry, dict):
            raise ValueError(f'{name}: missing evidence')
        turns, repeat = entry.get('turns'), entry.get('repeat')
        if not all(isinstance(rows, list) and len(rows) == len(conversation[1]) + 1 for rows in (turns, repeat)):
            raise ValueError(f'{name}: incomplete cold passes')
        for i, (first, second) in enumerate(zip(turns, repeat)):
            if (not valid_evidence(first) or not valid_evidence(second)
                    or any(first[k] != second[k] for k in EVIDENCE)
                    or not isinstance(first.get('text'), str) or not first['text'].strip()
                    or text_hash(first['text']) != first['text_sha256']):
                raise ValueError(f'{name}/{i}: missing or inconsistent cold evidence')
        for i, body in enumerate(requests(conversation, turns)):
            if cache_long.body_hash(body) != turns[i]['request']:
                raise ValueError(f'{name}/{i}: recorded request does not match this fixture and history')
        history[name] = turns
    return doc['trial_id'], history


def measure(args, v, identity, budget):
    fixtures = conversations()
    run = {'trial_id': uuid.uuid4().hex, **identity, 'settings': SETTINGS, 'budget_bytes': budget}
    if args.record:
        first = collect(v, fixtures, 'cold')
        if first is None:
            return
        repeat = collect(v, fixtures, 'cold repeat', first)
        if funded() != 0:
            v.unchecked.append('cache budget changed during the cold run')
        if v.status == client.PASS:
            recorded = {k: {'turns': first[k], 'repeat': repeat[k]} for k in fixtures}
            write_receipt(args.record, {**run, 'schema': SCHEMA, 'verdict': 'PASS', 'conversations': recorded})
            print(f'cold record written to {args.record}')
        return

    data = args.compare.read_bytes()
    try:
        cold_id, history = checked_history(data, fixtures, identity)
    except (ValueError, RecursionError) as exc:
        reason = 'malformed JSON' if isinstance(exc, (json.JSONDecodeError, RecursionError, UnicodeError)) else str(exc)
        v.failures.append(f'invalid cold record: {reason}; re-record using --record')
        return
    warm = collect(v, fixtures, 'warm', history)
    if funded() != budget:
        v.unchecked.append('cache budget changed during replay')
    if args.receipt:
        for rows in warm.values():
            for row in rows:
                row['resumed'] = cache_long.resumed(row)
        write_receipt(args.receipt, {**run, 'schema': RECEIPT_SCHEMA, 'cold_trial_id': cold_id,
                                   'record_sha256': hashlib.sha256(data).hexdigest(), 'verdict': OUTCOME[v.status],
                                   'failures': v.failures, 'unchecked': v.unchecked, 'conversations': warm})


def funded():
    """The prompt-cache budget the server says it funded, in bytes (GET /v1/memory), or None when it does not say:
    unknown is never taken for zero."""
    try:
        memory = client.get_json('/v1/memory', timeout=30)
    except client.ApiError as exc:
        if str(exc).startswith('/v1/memory answered HTTP 404'):
            return None
        raise
    plan = memory.get('prompt_cache_plan') if isinstance(memory, dict) else None
    budget = plan.get('budget_bytes') if isinstance(plan, dict) else None
    return budget if type(budget) is int and budget >= 0 else None


def conversations():
    cpt, measured = client.calibrate(client.sentence, 11)
    if not measured or not 0 < cpt <= cache_long.MAX_CHARS_PER_TOKEN:
        raise client.ApiError('cache parity needs a usable server tokenizer count for fixture sizing')
    text = ' '.join(client.filler_units(client.sentence, 30000, 11, cpt))
    prose = ' '.join(client.filler_units(client.sentence, 3000, 12, cpt))
    image = [visioncheck.image_part(visioncheck.png()), {'type': 'text', 'text': prose +
             '\n\nWhich shapes and colours are in the illustration?'}]
    return {
        'text': (text + '\n\nSummarize the field notes in one sentence.', (
            'Name one recurring subject in the notes.', 'Give one concrete example from the notes.',
            'Give the notes a short title.')),
        'image': (image, ('What shape is on the left?', 'What colour is the other shape?',
                          'Name both shapes and their colours.')),
    }


def short(args):
    """Without --long: two conversations, cold twice (--record) or cached (--compare). The exit code is client.py's."""
    v = cache_long.Verdict()
    try:
        load = client.load_status()
        if any(client.load_counts(load)):
            raise client.ApiError('short cache parity needs a dedicated idle server')
        identity = {'model': client._one_line(client.model_id()), 'engine_version': client.server_version(),
                    'lanes': load['lanes'], 'window': client.window()}
        budget = funded()
        if budget is None or identity['window'] is None:
            v.unchecked.append('server did not confirm its context window and funded cache budget')
        elif args.record and budget != 0:
            v.failures.append('cold recording needs PROMPT_CACHE_GIB=0')
        elif args.compare and not budget:
            v.failures.append('comparison needs a funded prompt cache')
        else:
            measure(args, v, identity, budget)
    except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
        # the exception's text can quote a reply or a record: name its kind and the file, never what it says
        raise client.ApiError(f'cache parity: {type(exc).__name__} while reading a reply or the cold record '
                              f'{args.compare}') from None
    for line in v.failures:
        print('FAIL:', line)
    for line in v.unchecked:
        print('UNCHECKED:', line)
    print(f'cache_parity: {OUTCOME[v.status]}')
    return v.status


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--record', type=Path, metavar='FILE')
    mode.add_argument('--compare', type=Path, metavar='FILE')
    parser.add_argument('--long', action='store_true', help='one long inline-image conversation, with eviction (a dedicated server)')
    parser.add_argument('--retention', action='store_true',
                        help='--long --compare with --receipt: check the funded budget, token reuse and decode '
                             'measurements without requiring eviction')
    parser.add_argument('--expected-cache-gib', type=int, metavar='N',
                        help='--retention only: the PROMPT_CACHE_GIB the server was launched with; any other budget is refused')
    parser.add_argument('--prompt-tokens', type=int, metavar='N',
                        help="--long only: the first turn's text size in tokens (default 250000; a comparison needs the recorded size)")
    parser.add_argument('--receipt', type=Path, metavar='PATH',
                        help='with --compare: write the counts and hashes of the run to PATH (no reply text)')
    args = parser.parse_args()
    if args.receipt and not args.compare:
        parser.error('--receipt is written by --compare; --record writes the cold record itself')
    if args.receipt and args.receipt.resolve() == args.compare.resolve():
        parser.error('--receipt would overwrite the cold record it compares with')
    if not args.long:
        if args.prompt_tokens is not None or args.retention or args.expected_cache_gib is not None:
            parser.error('--prompt-tokens, --retention and --expected-cache-gib go with --long')
        return short(args)
    if args.retention and not (args.compare and args.receipt):
        parser.error('--retention goes with --long --compare and --receipt (one receipt per budget of a sweep)')
    if args.retention and args.expected_cache_gib is None:
        parser.error('--retention needs --expected-cache-gib N: the PROMPT_CACHE_GIB the server was launched with')
    if args.expected_cache_gib is not None and not args.retention:
        parser.error('--expected-cache-gib goes with --retention')
    if args.expected_cache_gib is not None and not 1 <= args.expected_cache_gib <= 64:
        parser.error('--expected-cache-gib must be 1 to 64')
    if args.prompt_tokens is None:
        args.prompt_tokens = 250000
    if not 64 <= args.prompt_tokens <= 262144 - cache_long.OVERHEAD:
        parser.error(f'--prompt-tokens must be 64 to {262144 - cache_long.OVERHEAD}')
    return cache_long.main(args)


if __name__ == '__main__':
    client.run(main)
