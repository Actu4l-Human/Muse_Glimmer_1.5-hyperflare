"""Measure only M16 target verification and KV commit on recorded DFlash2 trajectories."""
from dataclasses import replace
import hashlib
import json
import re
from statistics import median
from unittest.mock import patch

import benchmark
import glimmer_stack as bootstrap
from glimmer_checkpoint import ASSISTANT, TARGET
from profiles import PROFILES
from glimmer_receipts import write_receipt


FORMAT = 'glimmer-dflash2-trajectory-v1'
LINEAR = ('control', 'verify', 'matched', 'matched-stream', 'mlp-pipeline', 'scale-layout')
TREE = ('tree-verify', 'tree-context')
WIDTH = 16
EXTRA_PROMPTS = (
    ('reasoning', 'A ferry loads 11 cars per crossing. Loading takes 3 minutes, crossing takes 12, and unloading '
                  'takes 4. It returns empty in 12 minutes. How soon can 46 cars reach the far shore? Explain.'),
    ('extraction', 'Read this log in order: Jun 2, Elm 3 red crates; Jun 3, Ash 6 blue; Jun 5, Elm 2 red '
                   'returned; Jun 8, Ash 1 red. Return one JSON object with net counts by depot and color.'),
    ('reasoning', 'Find all ways to pay 48 cents with exactly eight coins using pennies, nickels, dimes and '
                  'quarters. Show why your list is complete, including the possibility of no solution.'),
    ('extraction', 'Make a chronological table of train, platform and time. The 19:12 Birch service moves from '
                   '3 to 8. Oak at 19:05 stays on 1. The 18:58 Pine is cancelled. Exclude cancellations.'),
)


def prompts(workload, corpus):
    # Keep original inputs and seeds byte-for-byte compatible with v1 recordings.
    lanes = 4 if corpus == 'original' else 8
    for domain, messages, params in benchmark.decode_jobs(workload, 0, lanes):
        yield domain, messages, params['seed']
    if corpus == 'extended':
        for i, (domain, prompt) in enumerate(EXTRA_PROMPTS):
            yield domain, benchmark.user(prompt), 16600 + i


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate(rounds, budget, vocab):
    # Validate before indexing an embedding or writing KV. Positions are derived
    # from these counts, never loaded from a file as device pointers or offsets.
    if not isinstance(rounds, list) or not 1 <= len(rounds) < budget:
        raise ValueError('invalid number of trajectory rounds')
    generated = 1
    for row in rounds:
        if not isinstance(row, dict):
            raise ValueError('expected a trajectory round')
        count = row.get('commit')
        if generated >= budget or type(count) is not int or not 1 <= count <= WIDTH:
            raise ValueError('invalid trajectory commit')
        checksum = row.get('logits_sha256')
        if not isinstance(checksum, str) or not re.fullmatch('[0-9a-f]{64}', checksum):
            raise ValueError('invalid target logit digest in trajectory')
        for field in ('candidates', 'top1'):
            ids = row.get(field)
            if not isinstance(ids, list) or len(ids) != WIDTH or not all(type(i) is int and 0 <= i < vocab for i in ids):
                raise ValueError(f'invalid {field} in trajectory')
        generated += count
    if generated < budget:
        raise ValueError('truncated trajectory')


def signature(logits):
    import torch

    values = logits.reshape(WIDTH, -1)
    if not torch.isfinite(values).all():
        raise RuntimeError('non-finite target logits')
    raw = values.view(torch.uint8).cpu().numpy()
    return dict(logits_sha256=hashlib.sha256(raw).hexdigest(), top1=values.argmax(-1).tolist())


def record(spec, requests, sequence, prompt_size, budget):
    from ignition.components.sampling import RUNNING

    sampler = spec.operations[0]
    sample = sampler.run
    captured = {}

    def observe(logits, *args, **kwargs):
        captured['logits'] = logits
        return sample(logits, *args, **kwargs)

    rows, generated = [], 1
    with patch.object(sampler, 'run', observe):
        while generated < budget:
            sequence.add_(1)
            _, (m, acceptance, committed) = spec._round()
            count = int(committed.emitted_count[0])
            if (not acceptance.valid[0] or count != int(acceptance.accepted_drafts[0]) + 1
                    or int(m.lengths[0]) != WIDTH or int(m.starts[0]) != prompt_size + generated - 1
                    or int(requests.status[0]) != RUNNING or not 1 <= count <= WIDTH):
                raise RuntimeError('unexpected reference verification or commit')
            rows.append(dict(candidates=m.token_ids.tolist(), commit=count, **signature(captured.pop('logits'))))
            generated += count
    return rows


def replay(decoder, buffers, rounds, prompt_size, reset, tree, reps):
    import torch
    from hyperflare_recipes.components.paged_batch import Metadata

    inputs = torch.tensor([r['candidates'] for r in rounds], device='cuda', dtype=torch.int64)
    counts = torch.tensor([r['commit'] for r in rounds], device='cuda', dtype=torch.int32)
    offsets = counts.cumsum(0) - counts + prompt_size
    start, candidates, count = offsets[:1].clone(), inputs[:1].clone(), counts[:1].clone()
    length = torch.full_like(count, WIDTH)
    state = buffers['request_state_rows'][:1, 0].long().contiguous()
    if tree:
        depth = torch.arange(WIDTH, dtype=torch.int32, device='cuda')
        mask = (2 << depth) - 1

    def target():
        m = Metadata.pack(start, length, state, buffers['page_tables'][:1], candidates, buffers['live_rows'],
                          token_capacity=WIDTH, sample_count=WIDTH, max_query_tokens=WIDTH,
                          fuse_decode_prologue=True)
        if tree:
            # Compare the same causal paths, not a different topology or an alternate leaf.
            m = replace(m, tree_depth=depth, tree_mask=mask)
        _, logits, _, records = decoder(m)
        decoder.commit(count, records, m)
        return logits

    for _ in range(2):
        target()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        logits = target()
    events = []
    comparisons = []
    for rep in range(reps + 1):
        reset()
        pairs = []
        for i, row in enumerate(rounds):
            start.copy_(offsets[i:i + 1])
            candidates.copy_(inputs[i:i + 1])
            count.copy_(counts[i:i + 1])
            if rep == 0:
                # A complete untimed pass checks the graph against the natural
                # control round, including all hypothetical suffix logits.
                graph.replay()
                actual = signature(logits)
                comparisons.append(dict(logits_sha256=actual['logits_sha256'],
                                        exact=actual['logits_sha256'] == row['logits_sha256'],
                                        top1_misses=sum(a != b for a, b in zip(actual['top1'], row['top1'], strict=True))))
            else:
                before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                before.record()
                graph.replay()
                after.record()
                pairs.append((before, after))
        if pairs:
            events.append(pairs)
    torch.cuda.synchronize()
    times = [[a.elapsed_time(b) for a, b in pairs] for pairs in events]
    return dict(rounds=len(rounds), committed=int(counts.sum()), times_ms=times,
                logits=comparisons, median_ms=median(t for run in times for t in run))


def study(model, snapshot, tokenizer, workload, args):
    from draft_study import PREFILL, ROUND, admit, encode

    forwards = next(x for x in model.resources if isinstance(x, dict) and ROUND in x)
    spec = forwards[ROUND]
    jobs = [(domain, encode(snapshot, tokenizer, messages), seed)
            for domain, messages, seed in prompts(workload, args.trajectory_corpus)]
    meta = dict(format=FORMAT, target=TARGET.revision, assistant=ASSISTANT.revision,
                recipes=bootstrap.RECIPES, control=PROFILES['control'].fingerprint(),
                budget=args.tokens, prompts_sha256=digest(jobs))
    if args.trajectory_corpus != 'original':
        meta['corpus'] = args.trajectory_corpus
    traces = []
    if args.replay_trajectory:
        with args.replay_trajectory.open('rb') as source:
            raw = source.read(4 << 20)
            if source.read(1):
                raise ValueError('trajectory exceeds 4 MiB')
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get('metadata') != meta:
            raise ValueError('trajectory does not match the pinned workload, budget or checkpoint')
        traces = data.get('traces')
        if not isinstance(traces, list) or len(traces) != len(jobs) or data.get('sha256') != digest(traces):
            raise ValueError('incomplete or changed trajectory')
        for rows in traces:
            validate(rows, args.tokens, spec.owner.requests.vocab_size)

    results = []
    generation = 100
    for index, (domain, tokens, seed) in enumerate(jobs):
        def reset():
            nonlocal generation
            generation += 1
            requests = admit(model, forwards, tokens, generation, seed, args.tokens)
            forwards[f'prefill{PREFILL}']()
            if int(requests.generated_tokens[0]) != 1 or int(requests.consumed_tokens[0]) != len(tokens):
                raise RuntimeError('unexpected trajectory prefill')
            model.buffers['query_lengths'][0] = WIDTH
            return requests

        requests = reset()
        if args.record_trajectory:
            rows = record(spec, requests, model.buffers['submission_sequence'], len(tokens), args.tokens)
            validate(rows, args.tokens, requests.vocab_size)
            traces.append(rows)
            reset()
        result = replay(spec.decoder, model.buffers, traces[index], len(tokens), reset,
                        args.profile in TREE, args.reps)
        results.append(dict(domain=domain, seed=seed, prompt_tokens=len(tokens), **result))
        print(f"{domain} {seed}: {result['rounds']} fixed rounds, {result['median_ms']:.3f} ms median", flush=True)
    key = digest(traces)
    comparisons = [r for item in results for r in item['logits']]
    exact = sum(r['exact'] for r in comparisons)
    passed = exact == len(comparisons)
    if args.record_trajectory and passed:
        write_receipt(args.record_trajectory, dict(metadata=meta, traces=traces, sha256=key))
    return dict(metadata=meta, profile=args.profile, export_fingerprint=PROFILES[args.profile].fingerprint(),
                execution='uncompiled_tp1_cuda_graph_target_pack_forward_kv_commit', trajectory_sha256=key,
                repetitions=args.reps, prompts=results, rounds=len(comparisons), exact_rounds=exact,
                top1_misses=sum(row['top1_misses'] for row in comparisons), passed=passed)
