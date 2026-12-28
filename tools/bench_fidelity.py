#!/usr/bin/env python3
"""Compare native Flare first-token distributions after fixed, uncached raw prefixes."""
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import statistics
import sys
import tempfile
from urllib.parse import urlsplit

import client


SCHEMA = 'flare-prefill-fidelity-v1'
SCORE_KIND = 'native_raw_first_position_natural_top_full_vocab_logprob_fp32'
# The reported FP32 scores do not resolve a residual this close to zero.
MASS_EPSILON = 1e-5
LABEL = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}')
CHECKPOINT = re.compile(r'[a-zA-Z0-9_.-]{1,128}/[a-zA-Z0-9_.-]{1,128}@[0-9a-f]{40}(?:[0-9a-f]{24})?')
DIGEST = re.compile(r'[0-9a-f]{64}')
TOKEN_LABEL = re.compile(r'token_id:(0|[1-9][0-9]{0,9})')


def harbor_log():
    records = []
    for i in range(240):
        name = ('Ibis', 'Tern', 'Orca', 'Ray')[i % 4]
        wind = ('calm', 'southwest', 'northeast')[i % 3]
        owner = ('Leena', 'Mateo', 'Noor', 'Pia', 'Sam')[i % 5]
        records.append(
            f'Dock {i:04d}: tug {name} moved crate {i * 17 % 997:03d} from berth {i % 31} '
            f'to berth {(i * 7 + 3) % 31} at {i % 24:02d}:{i * 13 % 60:02d}. '
            f'Wind {wind}; seal {i * 23 % 7919:04d}; supervisor {owner}.')
    records = '\n'.join(records)
    return ('Harbor log: Dock 9000 used a bronze latch.\n' + records
            + '\nWhat material was the latch at Dock 9000? The latch was made of')


def code_archive():
    functions = '\n'.join(
        f'def window_{i:03d}(samples):\n'
        f'    """Collect the {("even", "new", "retained", "stable", "local")[i % 5]} samples for stage {i}."""\n'
        f'    result = [value for value in samples if value % {i % 23 + 2} == {i % 2}]\n'
        f'    return result[{i % 11}:{i % 11 + 6}]\n'
        for i in range(240)
    )
    return ('# Data windows\nDEFAULT_WINDOW = "sliding"\n\n' + functions
            + '\n# Choose the literal value of DEFAULT_WINDOW.\nselected =')


def probes(panel='mixed'):
    """Independent synthetic prefixes, fixed before either server is queried."""
    short = {
        'python': 'def sorted_counts(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 0) + 1\n    return sorted(',
        'rust': 'fn squared_sum(xs: &[i64]) -> i64 {\n    xs.iter().map(|x|',
        'sql': 'CREATE TABLE visits (day DATE, city TEXT, customers INTEGER);\n'
               'SELECT city, SUM(customers) AS total FROM visits GROUP BY',
        'arithmetic': 'The least common multiple of 18 and 24 is',
        'logic': 'If every wug is a dax, and no dax is a fep, then no wug is a',
        'json': 'Return JSON with the item "ink", quantity 3 and verified false.\n{"item":"ink","quantity":',
        'french': 'Pour ouvrir le fichier en lecture seule, choisissez le mode',
        'chinese': '小雨从家步行到车站花了十五分钟。问：小雨怎样去车站？答：小雨',
        'translation': 'Translate Spanish to English.\n"Olvidé las llaves en la mesa."\nEnglish: "I',
        'science': 'During photosynthesis, chlorophyll absorbs energy from',
        'dialogue': 'Mira: Did you find out why the bell was ringing?\nSol: Yes. The clock was broken, so',
        'continuation': 'The recipe called for fresh basil, but the garden was buried under snow. To make do, Ada reached for',
    }
    if panel == 'mixed':
        return {**short, 'harbor-long': harbor_log(), 'source-long': code_archive()}
    require(panel == 'prefill', 'unknown fidelity panel')
    # Cover the actual SM121 >512-row path, not mostly short questions. Rotate
    # both code and records across the same twelve continuations at eight depths.
    logs = harbor_log().splitlines()[1:241]
    functions = code_archive().split('\n', 2)[2].split('\n\n')[:240]
    result = {}
    for depth, count in enumerate((24, 40, 64, 80, 96, 128, 160, 200)):
        for i, (name, suffix) in enumerate(short.items()):
            records = logs if (i + depth) % 2 else functions
            offset = (17 * i + 13 * depth) % (len(records) - count)
            prefix = '\n'.join(records[offset:offset + count])
            result[f'{name}-{depth}'] = f'{prefix}\n\n---\n{suffix}'
    return result


def require(condition, message):
    if not condition:
        raise client.ApiError(message)


def matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def integer(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), 'duplicate JSON keys in fidelity evidence')
    return result


def decode(raw, source):
    try:
        return json.loads(raw, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        raise client.ApiError(f'{source}: invalid JSON') from None


def loopback(url):
    url = client.normalize_api_url(url)
    parts = urlsplit(url)
    try:
        host = ipaddress.ip_address(parts.hostname)
    except ValueError:
        host = None
    require(parts.path == '' and host is not None and host.is_loopback,
            '--url must be a numeric loopback origin, e.g. http://127.0.0.1:8888')
    return url


def request(url, path, body, timeout):
    # Deliberately ignore API_KEY, proxies, redirects and server-provided error text.
    with client._open(path, body, timeout, url=url, anonymous=True, status_only=True) as response:
        data = b''.join(client._chunks(path, response, client.JSON_LIMIT, response.deadline))
    return decode(data, path)


def tokenizer_digest(path):
    try:
        require(path.is_file() and 0 < path.stat().st_size <= 64 << 20,
                '--tokenizer must point to the trusted local tokenizer.json used in the export')
        with path.open('rb') as handle:
            return hashlib.file_digest(handle, 'sha256').hexdigest()
    except OSError:
        raise client.ApiError('cannot read --tokenizer') from None


def model_card(url, top_k, timeout):
    cards = request(url, '/v1/models', None, timeout)['data']
    require(isinstance(cards, list) and len(cards) == 1, 'expected one native Flare model on the dedicated server')
    card = cards[0]
    model, flare = card['id'], card['flare']
    require(isinstance(model, str) and 0 < len(model) <= 256 and model.isprintable(), 'invalid native served name')
    require(integer(flare['vocab_size'], top_k, 2**32 - 1), 'invalid native vocabulary size')
    require(integer(flare['max_top_logprobs'], top_k, 20),
            'core does not advertise the requested native generation logprobs; check the export or --alternatives')
    chunk = flare.get('prefill_chunk_size')
    require(chunk is None or integer(chunk, 1, 2**32 - 1), 'invalid native prefill chunk size')
    return card


def tokenize(url, model, text, vocab, timeout):
    reply = request(url, '/tokenize', dict(model=model, prompt=text, add_special_tokens=False), timeout)
    ids = reply['tokens']
    require(isinstance(ids, list) and 0 < len(ids) <= 65536 and all(integer(t, 0, vocab - 1) for t in ids)
            and integer(reply['count'], len(ids), len(ids)), 'invalid /tokenize token IDs or count')
    require(integer(reply.get('max_model_len'), len(ids) + 1, 2**32 - 1),
            'the model context must fit this probe and one additional token')
    return ids


def token_id(value, vocab):
    if matches(TOKEN_LABEL, value):
        ident = int(value[9:])
        if ident < vocab:
            return ident
    raise client.ApiError('invalid logprob token ID; native token_id:<id> labels are required')


def logprob(value):
    # Flare maps non-finite scores to -9999.0. Never turn that sentinel into an observed probability.
    require(type(value) in (int, float) and -9999 < value <= 0, 'invalid or non-finite native logprob')
    return value


def mass(scores):
    return math.fsum(map(math.exp, scores))


def read_top(top, k, vocab):
    require(isinstance(top, dict) and len(top) == k, 'missing natural top-logprobs evidence or wrong alternative count')
    parsed = {token_id(label, vocab): logprob(value) for label, value in top.items()}
    observed = mass(parsed.values())
    require(observed <= 1 + MASS_EPSILON, 'native top-logprob mass exceeds one')
    # Outside the natural top k, no entry can exceed the kth probability.
    require(observed + (vocab - k) * math.exp(min(parsed.values())) >= 1 - MASS_EPSILON,
            'native top logprobs and vocabulary size cannot explain full-vocabulary normalization')
    return parsed


def first_position(response, model, prompt_count, k, vocab):
    require(response.get('model') == model, 'completion model does not match the native model card')
    usage = response['usage']
    require(integer(usage['prompt_tokens'], prompt_count, prompt_count)
            and integer(usage['completion_tokens'], 1, 1)
            and integer(usage['total_tokens'], prompt_count + 1, prompt_count + 1),
            'completion usage does not match the forced prefix and one output position')
    details = usage.get('prompt_tokens_details')
    require(isinstance(details, dict) and integer(details.get('cached_tokens'), 0, 0),
            'cold prefill not established: missing cache accounting or cached prompt tokens')
    choices = response['choices']
    require(isinstance(choices, list) and len(choices) == 1, 'expected one raw completion choice')
    choice = choices[0]
    require(integer(choice['index'], 0, 0) and choice['finish_reason'] == 'length',
            'raw completion did not finish at the single-token length limit')
    scores = choice.get('logprobs')
    require(isinstance(scores, dict), 'missing native generation logprobs; check core export')
    labels, chosen, alternatives = (scores.get(field) for field in ('tokens', 'token_logprobs', 'top_logprobs'))
    require(all(isinstance(seq, list) and len(seq) == 1 for seq in (labels, chosen, alternatives)),
            'expected exactly one generated position with logprobs')
    sampled_id, sampled_lp = token_id(labels[0], vocab), logprob(chosen[0])
    top = read_top(alternatives[0], k, vocab)
    if sampled_id in top:
        require(top[sampled_id] == sampled_lp, 'sampled and natural logprob disagree for the same token')
    else:
        require(sampled_lp <= min(top.values()), 'natural top logprobs omit a higher-scoring sampled token')
    return alternatives[0]


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def write_capture(path, data):
    staged = None
    try:
        with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.fidelity-', delete=False, encoding='utf-8') as handle:
            staged = Path(handle.name)
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write('\n')
        # Publish only a complete file, without ever replacing earlier evidence.
        os.link(staged, path)
    except FileExistsError:
        raise client.ApiError('fidelity output already exists') from None
    except OSError:
        raise client.ApiError('cannot write fidelity capture') from None
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def capture(args):
    url = loopback(args.url)
    require(matches(LABEL, args.label), '--label must be a short label with letters, numbers, dot, dash or underscore')
    require(matches(CHECKPOINT, args.checkpoint), '--checkpoint must be a source checkpoint in OWNER/REPO@COMMIT form')
    require(math.isfinite(args.timeout) and 0 < args.timeout <= 600, '--timeout must be in (0, 600] seconds')
    require(args.output.parent.is_dir() and not (args.output.exists() or args.output.is_symlink()),
            'choose a new output file in an existing directory')
    tokenizer_hash = tokenizer_digest(args.tokenizer)
    timeout, k = args.timeout, args.alternatives
    name = 'model discovery'
    try:
        card = model_card(url, k, timeout)
        model, vocab = card['id'], card['flare']['vocab_size']
        rows, seen = [], set()
        salt = secrets.token_hex(16)
        for name, text in probes(args.panel).items():
            ids = tokenize(url, model, text, vocab, timeout)
            require(args.panel != 'prefill' or len(ids) > 512, 'prefill probe did not exceed 512 tokens')
            require(not name.endswith('-long') or len(ids) > 4096, 'long-context probe did not exceed 4096 tokens')
            ids_hash = sha_bytes(json.dumps(ids, separators=(',', ':')).encode())
            require(ids_hash not in seen, 'two independent probes tokenized to the same prompt')
            seen.add(ids_hash)
            body = dict(model=model, prompt=ids, max_tokens=1, stream=False, ignore_eos=True,
                        seed=1, temperature=0, logprobs=k, return_tokens_as_token_ids=True,
                        cache_salt=f'{salt}-{name}')
            evidence = first_position(request(url, '/v1/completions', body, timeout), model, len(ids), k, vocab)
            rows.append(dict(probe=name, text_sha256=sha_bytes(text.encode()), prompt_ids_sha256=ids_hash,
                             prompt_tokens=len(ids), cached_prompt_tokens=0, top_logprobs=evidence))
        name = 'model discovery'
        require(model_card(url, k, timeout) == card, 'native model discovery changed during capture')
    except client.ApiError as exc:
        raise client.ApiError(f'{name}: {exc}') from None
    except (KeyError, TypeError, AttributeError, IndexError):
        raise client.ApiError(f'{name}: malformed native response') from None
    write_capture(args.output, dict(schema=SCHEMA, score_kind=SCORE_KIND, label=args.label, checkpoint=args.checkpoint,
                                   tokenizer_sha256=tokenizer_hash, vocab_size=vocab,
                                   prefill_chunk_size=card['flare'].get('prefill_chunk_size'), alternatives=k,
                                   panel=args.panel, probes=rows))
    print(f'Captured {len(rows)} cold prefill positions for {args.label}; largest prompt: '
          f'{max(row["prompt_tokens"] for row in rows)} tokens.')
    return 0


def load_capture(path):
    try:
        with path.open('rb') as handle:
            raw = handle.read((1 << 20) + 1)
        require(0 < len(raw) <= 1 << 20, 'invalid fidelity capture size')
        result = decode(raw, 'capture')
        require((result.get('schema'), result.get('score_kind')) == (SCHEMA, SCORE_KIND),
                'not a supported native Flare fidelity capture')
        k, vocab = result['alternatives'], result['vocab_size']
        require(integer(k, 2, 20) and integer(vocab, k, 2**32 - 1), 'invalid fidelity capture vocabulary or width')
        require(matches(LABEL, result['label']) and matches(CHECKPOINT, result['checkpoint'])
                and matches(DIGEST, result['tokenizer_sha256']), 'invalid capture label, checkpoint or tokenizer digest')
        chunk = result['prefill_chunk_size']
        require(chunk is None or integer(chunk, 1, 2**32 - 1), 'invalid capture prefill chunk size')
        rows = result['probes']
        panel = result.get('panel', 'mixed')
        expected = probes(panel)
        require(isinstance(rows, list) and len(rows) == len(expected), 'incomplete fidelity capture')
        seen = set()
        for row, (name, text) in zip(rows, expected.items(), strict=True):
            require(row['probe'] == name and row['text_sha256'] == sha_bytes(text.encode()),
                    'fidelity probe suite or order does not match')
            digest = row['prompt_ids_sha256']
            require(matches(DIGEST, digest) and digest not in seen, 'invalid or repeated prompt token IDs digest')
            seen.add(digest)
            minimum = 513 if panel == 'prefill' else 4097 if name.endswith('-long') else 1
            require(integer(row['prompt_tokens'], minimum, 65536)
                    and integer(row['cached_prompt_tokens'], 0, 0), 'invalid prompt position or cache evidence')
            row['top_logprobs'] = read_top(row['top_logprobs'], k, vocab)
    except OSError:
        raise client.ApiError('cannot read fidelity capture file') from None
    except (KeyError, IndexError, AttributeError, TypeError):
        raise client.ApiError('malformed fidelity capture') from None
    return result


def compare_rows(reference, candidate):
    ref_top = min(reference, key=lambda t: (-reference[t], t))
    cand_top = min(candidate, key=lambda t: (-candidate[t], t))
    shared = sorted(reference.keys() & candidate.keys())
    p = mass(reference[t] for t in shared)
    q = mass(candidate[t] for t in shared)
    # Coarsen the vocabulary to individual common observations and one bucket for everything else.
    # Missing top candidates are neither zero nor known; the log-sum inequality gives a lower bound.
    kl = None
    if p < 1 - MASS_EPSILON and q < 1 - MASS_EPSILON:
        kl = max(0., math.fsum(math.exp(reference[t]) * (reference[t] - candidate[t]) for t in shared)
                 + (1 - p) * (math.log1p(-p) - math.log1p(-q)))
    deltas = [reference[t] - candidate[t] for t in shared]
    relative = None
    if len(deltas) > 1:
        anchor = min(shared, key=lambda t: (-reference[t], t))
        offset = reference[anchor] - candidate[anchor]
        relative = math.fsum(abs(delta - offset) for delta in deltas) / (len(deltas) - 1)
    return dict(reference_top1=ref_top, candidate_top1=cand_top, top1_match=ref_top == cand_top,
                reference_top1_margin_nats=reference[ref_top] - max(v for t, v in reference.items() if t != ref_top),
                candidate_top1_margin_nats=candidate[cand_top] - max(v for t, v in candidate.items() if t != cand_top),
                shared_tokens=len(shared), reference_top_mass=min(1., mass(reference.values())),
                candidate_top_mass=min(1., mass(candidate.values())), reference_shared_mass=p, candidate_shared_mass=q,
                shared_plus_other_kl_ref_to_candidate_nats=kl,
                mean_abs_shared_logprob_delta_nats=statistics.mean(map(abs, deltas)) if deltas else None,
                mean_abs_relative_logit_delta_nats=relative)


def summary(rows):
    result = dict(positions=len(rows), top1_matches=sum(row['top1_match'] for row in rows))
    for field in ('reference_top_mass', 'candidate_top_mass', 'reference_shared_mass', 'candidate_shared_mass',
                  'shared_plus_other_kl_ref_to_candidate_nats', 'mean_abs_shared_logprob_delta_nats',
                  'mean_abs_relative_logit_delta_nats'):
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = dict(positions=len(values), mean=statistics.mean(values) if values else None)
    return result


def compare(args):
    reference = load_capture(args.reference)
    results = []
    for path in args.candidates:
        candidate = load_capture(path)
        require(reference.get('panel', 'mixed') == candidate.get('panel', 'mixed'), 'fidelity panel differs')
        same = reference['checkpoint'] == candidate['checkpoint']
        require(same or args.allow_different_checkpoints,
                'source checkpoint differs; use --allow-different-checkpoints only to measure distribution shift')
        require(reference['tokenizer_sha256'] == candidate['tokenizer_sha256'], 'tokenizer file digests differ')
        require(reference['vocab_size'] == candidate['vocab_size'], 'native output vocabulary sizes differ')
        require(reference['alternatives'] == candidate['alternatives'], 'natural alternatives widths differ')
        rows = []
        for ref, cand in zip(reference['probes'], candidate['probes'], strict=True):
            require((ref['prompt_ids_sha256'], ref['prompt_tokens']) == (cand['prompt_ids_sha256'], cand['prompt_tokens']),
                    f'{ref["probe"]}: forced prompt token IDs or position differ')
            rows.append(dict(probe=ref['probe'], prompt_tokens=ref['prompt_tokens'],
                             **compare_rows(ref['top_logprobs'], cand['top_logprobs'])))
        results.append(dict(candidate=candidate['label'], checkpoint=candidate['checkpoint'],
                            candidate_prefill_chunk_size=candidate['prefill_chunk_size'],
                            scope='same_checkpoint_relative_fidelity' if same else 'cross_checkpoint_distribution_shift',
                            summary=summary(rows), at_most_4096=summary([row for row in rows if row['prompt_tokens'] <= 4096]),
                            over_4096=summary([row for row in rows if row['prompt_tokens'] > 4096]), probes=rows))
    print(json.dumps(dict(
        reference=reference['label'], reference_checkpoint=reference['checkpoint'],
        reference_prefill_chunk_size=reference['prefill_chunk_size'],
        tokenizer_sha256=reference['tokenizer_sha256'], alternatives=reference['alternatives'],
        interpretation=(
            'Relative to the supplied reference, not unquantized ground truth. Checkpoint and tokenizer file identity '
            'are operator attestations; the benchmark verifies matching prompt token IDs and native vocabulary size. '
            'Shared+other KL is a coarsened lower bound up to native FP32 rounding, not full-vocabulary KL. '
            'Null KL means the complement is unresolved near unit mass. Disjoint support gives a vacuous zero bound. '
            'Absolute logprob differences are for shared tokens only; relative logit differences are anchored to the '
            'highest-reference-scoring shared token and do not recover absolute logits. Top-1 breaks ties by token ID. '
            'No chat template, reasoning parser, continuation trajectory or cache-hit path is measured. '
            'A probe exercises multiple prefill chunks only when longer than that core’s advertised chunk size.'),
        comparisons=results), indent=2, allow_nan=False))
    return 0


def main(argv=None):
    cli = client.ArgumentParser(description=__doc__, epilog=(
        'Capture each profile separately from a dedicated unauthenticated Flare 0.7.5/0.7.7 loopback server. '
        'For numerical fidelity use a safer export of the very same source weights as the reference; for '
        'example, original target precision with conservative kernels and no speculation. The model alias '
        'does not identify the weights. Compare cannot certify absolute model accuracy.'))
    commands = cli.add_subparsers(dest='command', required=True)
    record = commands.add_parser('capture', help='save one native first-position capture', description=(
        'Tokenize only the built-in synthetic probes, then send their exact IDs as raw prefixes. A one-token '
        'budget exposes the target next-token distribution without feeding any generated token back. Start '
        'with a fresh, private server; the client requires zero cached prompt tokens and native logprobs.'))
    record.add_argument('--url', required=True, help='numeric loopback origin')
    record.add_argument('--checkpoint', required=True, help='actual source checkpoint OWNER/REPO@COMMIT, not served name')
    record.add_argument('--tokenizer', required=True, type=Path, help='trusted exported source tokenizer.json for identity')
    record.add_argument('--label', required=True, help='profile label, e.g. reference-nvfp4')
    record.add_argument('--panel', choices=('mixed', 'prefill'), default='mixed',
                        help='14 mixed positions (default) or 96 cold positions beyond the 512-row boundary')
    record.add_argument('--output', required=True, type=Path, help='new capture JSON path')
    record.add_argument('--alternatives', type=int, choices=range(2, 21), default=20, help='native top candidates (default: 20)')
    record.add_argument('--timeout', type=float, default=90, help='deadline in seconds per request (default: 90)')
    record.set_defaults(handler=capture)
    report = commands.add_parser('compare', help='compare one or more candidate JSON files offline; report JSON to stdout')
    report.add_argument('reference', type=Path)
    report.add_argument('candidates', nargs='+', type=Path)
    report.add_argument('--allow-different-checkpoints', action='store_true',
                        help='report cross-checkpoint distribution shifts, still requiring identical tokenizer and inputs')
    report.set_defaults(handler=compare)
    args = cli.parse_args(argv)
    return args.handler(args)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    client.run(main)
