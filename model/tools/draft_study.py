"""Offline DFlash2 acceptance diagnostics and selector distillation on one GB10."""
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import replace
import os
from pathlib import Path
from unittest.mock import patch

import benchmark
import glimmer_stack as bootstrap
import branches
import context_tree
from glimmer_checkpoint import ASSISTANT, MODEL_ID, TARGET, verified_view
import distillation
import draft_adapter
from gpu_diagnostic import gpu_config
from profiles import PROFILES
from glimmer_receipts import write_receipt
from study_service import locked_state, service
import trajectory


# Separate synthetic training prompts. Never train on benchmark or quality examples.
TRAIN = (
    'Write a Python function to merge overlapping numeric ranges. Include a worked example and tests.',
    'Describe a naturalist unpacking an old field notebook after a storm in a pine forest. Use dialogue.',
    'Write a JavaScript function to count the frequency of words in lines of text. Explain Unicode handling.',
    'Explain how to make a small urban garden attractive to bees through all four seasons.',
    'Implement a C function to reverse a singly linked list. Show allocation and cleanup in a runnable example.',
    'Draft a science column explaining why the stars seem to move through the sky during the night.',
    'Write a SQL query for a rolling seven-day sales average, with an explanation of missing days.',
    'Describe an evening rehearsal in a small theatre during a power outage, from the pianist’s perspective.',
)
WIDTH = 16
DEPTH = WIDTH - 1
PREFILL = 256
ROUND = 'speculative1x16-tokens16'
TEMPERATURES = (0.75, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.25)


def summarize(rounds):
    """Only a round that survived j-1 proposals can reject proposal j."""
    histogram = Counter(r['accepted'] for r in rounds)
    if not rounds or not all(type(n) is int and 0 <= n <= DEPTH for n in histogram):
        raise ValueError('expected nonempty full-width rounds with valid prefix lengths')
    counts = [histogram[i] for i in range(WIDTH)]
    accepted = sum(i * count for i, count in enumerate(counts))
    depth = []
    for j in range(DEPTH):
        eligible = [r for r in rounds if r['accepted'] >= j]
        n = len(eligible)
        depth.append(dict(position=j + 1, reached=n, first_rejections=counts[j],
                          conditional_acceptance=(n - counts[j]) / n if n else None,
                          **{key: sum(r[key][j] for r in eligible) / n if n else None
                             for key in ('shortlist_mass', 'overlap', 'survival')}))
    return dict(rounds=len(rounds), accepted=accepted, offered=DEPTH * len(rounds),
                mean_emitted=1 + accepted / len(rounds), accepted_prefix_histogram=counts,
                all_accepted=counts[-1], depth=depth)


def proposal_costs(rounds):
    """Replay prefix cuts of the same proposal, not a new sampling trajectory."""
    total = sum(1 + r['accepted'] for r in rounds)
    cuts = []
    for width in (4, 8, WIDTH):
        emitted = sum(min(width, r['accepted'] + 1) for r in rounds)
        cuts.append(dict(width=width, mean_emitted=emitted / len(rounds),
                         break_even_round_cost_fraction=emitted / total))
    # Calibrate the actual post-selector, filtered draft distribution, not
    # raw unary logits. Never count an unreachable token after a rejection.
    buckets = defaultdict(Counter)
    for row in rounds:
        for j, confidence in enumerate(row['confidence'][:row['accepted'] + 1]):
            b = buckets[min(int(10 * confidence), 9)]
            b['reached'] += 1
            b['confidence'] += confidence
            b['overlap'] += row['overlap'][j]
            b['accepted'] += int(j < row['accepted'])
    return dict(prefix_cuts=cuts, top_probability_bins=[
        dict(lower_tenth=i, reached=b['reached'], mean_top_probability=b['confidence'] / b['reached'],
             mean_overlap=b['overlap'] / b['reached'], acceptance=b['accepted'] / b['reached'])
        for i, b in sorted(buckets.items())])


def align_mass(ids, reference_ids, reference_probs):
    # A real token 0 can coexist with zero-probability padding at ID 0.
    matches = ids.unsqueeze(-1) == reference_ids.unsqueeze(-2)
    return (matches * reference_probs.unsqueeze(-2)).sum(dim=-1)


def fit(samples):
    """Distill a diagonal update to the assistant's successor codebook, not the target."""
    import torch
    unary, terms, labels = (torch.cat(values) for values in zip(*samples, strict=True))
    if not torch.isfinite(terms).all() or not torch.isfinite(unary).all() or not labels.sum() > 0:
        raise ValueError('invalid distillation examples')
    gains = torch.ones(terms.shape[-1], device=terms.device, requires_grad=True)
    optimizer = torch.optim.Adam([gains], lr=.01)
    # No supervision for target mass outside the shortlist. Penalize movement from the base assistant.
    for _ in range(50):
        optimizer.zero_grad(set_to_none=True)
        logits = unary + terms @ gains
        loss = -(labels * logits.log_softmax(-1)).sum() / labels.sum() + .5 * (gains - 1).square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            gains.clamp_(.75, 1.25)
    base = unary + terms.sum(-1).bfloat16().float()
    adjusted = unary + (terms @ gains.detach()).bfloat16().float()

    def score(logits, temperature):
        return torch.minimum(labels, distillation.filtered(logits, temperature)).sum(-1).mean().item()

    sweep = {t: score(base, t) for t in TEMPERATURES}
    best = max(sweep, key=sweep.get)
    if not torch.isfinite(gains).all() or gains.numel() != 256:
        raise ValueError('invalid assistant selector gains')
    return dict(target=TARGET.revision, assistant=ASSISTANT.revision, training_positions=len(labels),
                temperature=best, successor_gain=[round(x, 6) for x in gains.tolist()]), {
                    'training_overlap_by_temperature': sweep, 'fitted_overlap_at_temperature_one': score(adjusted, 1.)}


def phase_at_positions(tokenizer, ids):
    """Classify proposals from the already committed recipient header, never from a rejected suffix."""
    phase, header, result = 'header', 'assistant', []
    for token in ids:
        if token == 200022:
            phase, header = 'header', ''
        elif token == 200023:
            phase = {'assistant to=self': 'reasoning', 'assistant to=user': 'answer'}.get(header.strip(), 'other')
        elif token in (200007, 200008, 200001):
            phase, header = 'header', ''
        elif phase == 'header':
            header += tokenizer.decode([token], skip_special_tokens=False)
        result.append(phase)
    return result


def proposal_phases(rounds):
    """Count each reachable decision in the phase *before* its proposed token."""
    counts = defaultdict(Counter)
    for row in rounds:
        for index, phase in enumerate(row['proposal_phases']):
            counts[phase]['reached'] += 1
            counts[phase]['accepted'] += int(index < row['accepted'])
    return {name: dict(stats, acceptance=stats['accepted'] / stats['reached']) for name, stats in counts.items()}


def encode(snapshot, tokenizer, messages):
    from transformers.utils.chat_template_utils import render_jinja_template
    rendered, _ = render_jinja_template([messages], chat_template=(snapshot / 'chat_template.jinja').read_text(),
                                        bos_token='<|begin_of_text|>', reasoning_effort='low', add_generation_prompt=True)
    return tokenizer.encode(rendered[0], add_special_tokens=False).ids


def admit(model, forwards, tokens, generation, seed, budget):
    import torch
    from ignition.components.sampling import RequestAdmission
    from hyperflare_recipes.recipes.muse_glimmer.config import PAGE_TOKENS
    prefill = forwards[f'prefill{PREFILL}']
    pool, requests, buffers = prefill.decoder.pool, prefill.batch.requests, model.buffers
    pages = (len(tokens) + budget + WIDTH - 1 + PAGE_TOKENS - 1) // PAGE_TOKENS
    if not 0 < len(tokens) <= PREFILL or pages > model.memory_report['pages']:
        raise ValueError('input does not fit the backed study pages')
    pool.clear_for_preparation()
    requests.generation.zero_()
    requests.status.zero_()
    requests.error_code.zero_()
    requests.pending_token.fill_(-1)
    requests.admit(0, RequestAdmission(generation=generation, seed=seed, top_k=64, max_new_tokens=budget + WIDTH), tokens)
    for key in ('row_generations', 'request_state_rows', 'query_lengths', 'token_ids', 'frame_index',
                'logprob_requested', 'logprob_token_id_counts'):
        buffers[key].zero_()
    buffers['row_slot_ids'].fill_(-1)
    buffers['row_slot_ids'][0] = 0
    buffers['row_generations'][0] = generation
    buffers['request_state_rows'][0, 0] = 1
    buffers['live_rows'].fill_(1)
    buffers['sample_enabled'].fill_(1)
    buffers['page_tables'].fill_(-1)
    buffers['page_tables'][0, :pages].copy_(torch.arange(pages, device='cuda', dtype=torch.int32))
    buffers['token_ids'][:len(tokens)].copy_(torch.tensor(tokens, device='cuda'))
    buffers['query_lengths'][0] = len(tokens)
    buffers['submission_sequence'].fill_(generation * 1024)
    return requests


def observe(model, tokens, seed, generation, budget, samples, domain, tokenizer):
    import torch
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.components.candidate_selector import PreparedCandidateSelector
    from ignition.components.sampling import RUNNING
    forwards = next(x for x in model.resources if isinstance(x, dict) and ROUND in x)
    spec = forwards[ROUND]
    requests = admit(model, forwards, tokens, generation, seed, budget)
    forwards[f'prefill{PREFILL}']()
    if int(requests.generated_tokens[0]) != 1 or int(requests.consumed_tokens[0]) != len(tokens):
        raise RuntimeError('prefill did not consume the complete prompt and sample a token')
    ids = [int(requests.pending_token[0])]
    model.buffers['query_lengths'][0] = WIDTH
    verifier = spec.operations[2]
    original_walk, original_verify = parallel_draft.fused_selector_draft_walk, verifier.run
    captured = {}

    def walk(weights, features, unary, shortlist, previous, *args, **kwargs):
        captured['walk'] = weights, features[0], unary[0], shortlist[0], previous.clone()
        return original_walk(weights, features, unary, shortlist, previous, *args, **kwargs)

    def verify(qids, q, drafts, pids, p, **kwargs):
        captured['support'] = qids[0], q[0], drafts[0], pids[0, :-1], p[0, :-1]
        return original_verify(qids, q, drafts, pids, p, **kwargs)

    hidden_fit = isinstance(samples, draft_adapter.Examples)
    original_project = PreparedCandidateSelector.prepare_features

    def project(selector, hidden):
        features = original_project(selector, hidden)
        if selector is spec.draft.selector:
            captured['projection'] = hidden, features
        return features

    rows = []
    low_rank = isinstance(samples, distillation.Examples)
    projection = patch.object(PreparedCandidateSelector, 'prepare_features', project) if hidden_fit else nullcontext()
    with projection, patch.object(parallel_draft, 'fused_selector_draft_walk', walk), patch.object(verifier, 'run', verify):
        while len(ids) < budget:
            model.buffers['submission_sequence'].add_(1)
            result = spec.observe()
            accepted = int(result['acceptance.accepted_drafts'][0])
            emitted = int(result['commit.emitted_count'][0])
            if (not result['acceptance.valid'][0] or int(result['acceptance.offered_drafts'][0]) != DEPTH
                    or emitted != accepted + 1 or int(requests.status[0]) != RUNNING
                    or int(requests.consumed_tokens[0]) != len(tokens) + len(ids) + emitted - 1):
                raise RuntimeError('invalid or truncated speculative round')
            weights, features, unary, shortlist, previous = captured.pop('walk')
            qids, q, drafts, pids, p = captured.pop('support')
            target = align_mass(shortlist, pids, p)
            overlap = torch.minimum(q, align_mass(qids, pids, p)).sum(-1)
            if samples is not None:
                # Include the first rejection, never train on hypothetical continuations after it.
                n = min(DEPTH, emitted)
                pred = torch.cat((previous.flatten(), drafts[:-1]))[:n]
                if hidden_fit:
                    hidden, projected = captured.pop('projection')
                    offset = 0 if spec.draft.selector_pre_sliced else spec.owner.logit_offset
                    if projected[0, offset:offset + DEPTH].data_ptr() != features.data_ptr():
                        raise RuntimeError('draft selector inputs do not align with reached proposals')
                    samples.record(weights, hidden[0, offset:offset + n], features[:n], pred, unary[:n],
                                   shortlist[:n], target[:n], align_mass(shortlist[:n], qids[:n], q[:n]))
                else:
                    coded = weights['predecessor'][pred] * features[:n]
                    if low_rank:
                        samples.record(weights['successor'], coded, unary[:n], shortlist[:n], target[:n],
                                       align_mass(shortlist[:n], qids[:n], q[:n]))
                    else:
                        terms = weights['successor'][shortlist[:n]].float() * coded.float().unsqueeze(1)
                        samples.append((unary[:n].float().clone(), terms, target[:n].clone()))
            rows.append(dict(domain=domain, context=len(tokens) + len(ids) - 1, offset=len(ids) - 1,
                             accepted=accepted, overlap=overlap.tolist(), shortlist_mass=target.sum(-1).tolist(),
                             survival=result['acceptance.survival'][0, :DEPTH].tolist()))
            if samples is None:
                rows[-1]['confidence'] = q.amax(dim=-1).tolist()
            ids.extend(result['commit.emitted_ids'][0, :emitted].tolist())
    phases = phase_at_positions(tokenizer, ids)
    for row in rows:
        offset = row.pop('offset')
        row['proposal_phases'] = phases[offset:offset + min(DEPTH, row['accepted'] + 1)]
        row['phase'] = phases[offset]
    if low_rank or hidden_fit:
        samples.finish_prompt([phase == 'answer' for row in rows for phase in row['proposal_phases']])
    return rows


def observe_tree(model, tokens, seed, generation, budget, *, contextual):
    """Replay the first reroute, plus a chain for contextual prompts that may never branch."""
    import torch
    from hyperflare_recipes.components import parallel_draft
    from hyperflare_recipes.recipes.muse_glimmer.config import PAGE_TOKENS
    from ignition.components.sampling import RUNNING

    forwards = next(x for x in model.resources if isinstance(x, dict) and ROUND in x)
    spec = forwards[ROUND]
    requests = admit(model, forwards, tokens, generation, seed, budget)
    forwards[f'prefill{PREFILL}']()
    model.buffers['query_lengths'][0] = WIDTH
    if int(requests.generated_tokens[0]) != 1 or int(requests.consumed_tokens[0]) != len(tokens):
        raise RuntimeError('unexpected tree prefill')
    rows, checks = [], []
    route, compact = parallel_draft.finish_tree, parallel_draft.compact_path
    current = {}

    def trace(m, proposal, primary, limit, *args):
        acceptance, path = route(m, proposal, primary, limit, *args)
        current.update(metadata=m, hit=int(acceptance.accepted_drafts[0]) > int(primary.accepted_drafts[0]),
                       leaves=WIDTH - int(limit[0]), offset=int(proposal.base_offset[0]))
        return acceptance, path

    def cache_rows():
        m, pool = current['metadata'], spec.decoder.pool
        pos = m.positions
        pages = m.page_table[0, pos // PAGE_TOKENS]
        page_slot = pos % PAGE_TOKENS
        result = []
        for i in range(pool.config.layers):
            window = pool.config.attention(i).window
            index = (m.state_rows[0], pos % window) if window > 0 else (pages, page_slot)
            for name in ('key', 'value'):
                result.append(pool.cache(i, name)[index])
        return torch.stack(result)

    def check_path(path, *args):
        result = compact(path, *args)
        if (contextual and not rows) or (current['hit'] and not any(check['rerouted'] for check in checks)):
            # The tree decoder is read-only until commit. Replay the exact same
            # prefix from the same physical cache, moving the leaf next to its parent.
            inputs, hidden, logits, auxiliary, records = result
            m = current['metadata']
            depth = torch.arange(WIDTH, dtype=torch.int32, device=path.device)
            linear = replace(m, token_ids=inputs[0], tree_mask=(2 << depth) - 1, tree_depth=depth)
            other_hidden, other_logits, other_aux, _ = spec.decoder(linear)
            current.update(before=cache_rows(), expected=torch.stack([v for pair in records for v in pair]),
                           actual=(hidden, logits, auxiliary), linear=(other_hidden, other_logits, other_aux))
        return result

    generated = 1
    limit = int(requests.max_new_tokens[0])
    with patch.object(parallel_draft, 'finish_tree', trace), patch.object(parallel_draft, 'compact_path', check_path):
        while generated < budget:
            current.clear()
            model.buffers['submission_sequence'].add_(1)
            result = spec.observe()
            emitted = int(result['commit.emitted_count'][0])
            eligible = not contextual or context_tree.use_tree(limit, generated, current['offset'])
            if not eligible and current['leaves']:
                raise RuntimeError('ineligible contextual round used a tree leaf')
            generated += emitted
            if (not result['acceptance.valid'][0] or emitted != int(result['commit.accepted_drafts'][0]) + 1
                    or int(requests.status[0]) != RUNNING or int(requests.consumed_tokens[0]) != len(tokens) + generated - 1):
                raise RuntimeError('invalid or truncated tree commit')
            rows.append(dict(emitted=emitted, leaves=current['leaves'], hit=current['hit'], eligible=eligible))
            if 'before' not in current:
                continue
            after = cache_rows().view(torch.int16)
            expected = current['expected'].view(torch.int16)
            before = current['before'].view(torch.int16)
            replay = dict(round=len(rows), rerouted=current['hit'], accepted_inputs=emitted, layers=after.shape[0] // 2,
                          committed_kv_mismatches=int((after[:, :emitted] != expected[:, :emitted]).sum()),
                          uncommitted_kv_changes=int((after[:, emitted:] != before[:, emitted:]).sum()))
            checks.append(replay)
            for name, actual, linear in zip(('hidden', 'logits', 'auxiliary'), current['actual'], current['linear'], strict=True):
                a, b = actual[:emitted].float(), linear[:emitted].float()
                replay[name] = dict(min_cosine=float(torch.nn.functional.cosine_similarity(a, b).min()),
                                    unequal_values=int((a != b).sum()))
                if name == 'logits':
                    replay[name]['top1_disagreements'] = int((a.argmax(-1) != b.argmax(-1)).sum())
    return rows, checks


def tree_report(model, snapshot, tokenizer, workload, args):
    rounds, replays, prompts = [], [], []
    for rep in range(args.reps):
        for i, (domain, messages, settings) in enumerate(benchmark.decode_jobs(workload, rep, 4)):
            tokens = encode(snapshot, tokenizer, messages)
            rows, checks = observe_tree(model, tokens, settings['seed'], 100 + rep * 4 + i, args.tokens,
                                        contextual=args.profile == 'tree-context')
            rounds.extend(rows)
            prompts.append(dict(domain=domain, seed=settings['seed'], rounds=len(rows),
                                eligible=sum(r['eligible'] for r in rows), branched=sum(r['leaves'] > 0 for r in rows),
                                reroutes=sum(r['hit'] for r in rows), emitted=sum(r['emitted'] for r in rows)))
            replays.extend(dict(domain=domain, seed=settings['seed'], **check) for check in checks)
            print(f"Tree {rep + 1}.{i + 1}: {sum(r['hit'] for r in rows)} reroutes in {len(rows)} rounds", flush=True)
    evaluation = dict(rounds=len(rounds), mean_emitted=sum(r['emitted'] for r in rounds) / len(rounds),
                      leaves=sum(r['leaves'] for r in rounds), reroutes=sum(r['hit'] for r in rounds),
                      leaf_histogram=dict(Counter(r['leaves'] for r in rounds)))
    contextual = args.profile == 'tree-context'
    chain_only = contextual and args.tokens + WIDTH < context_tree.MIN_BUDGET
    rerouted = sum(r['rerouted'] for r in replays)
    chains = len(replays) - rerouted
    coverage = dict(chain_only=chain_only, chains=chains, reroutes=rerouted)
    # A first-round chain must not certify a planner that never uses a leaf.
    covered = (not contextual or chains == len(prompts)) and (
        not evaluation['leaves'] if chain_only else rerouted > 0)
    passed = covered and all(
        not r['committed_kv_mismatches'] and not r['uncommitted_kv_changes']
        and not r['logits']['top1_disagreements'] and r['logits']['min_cosine'] >= .99
        and (not contextual or not any(r[key]['unequal_values'] for key in ('logits', 'hidden', 'auxiliary')))
        for r in replays)
    return dict(target=TARGET.revision, assistant=ASSISTANT.revision, recipes=bootstrap.RECIPES,
                profile=args.profile, export_fingerprint=PROFILES[args.profile].fingerprint(),
                execution='eager_bf16_kv_tp1', minimum_tokens=args.tokens, repetitions=args.reps,
                evaluation=evaluation, prompts=prompts, admitted_tokens=args.tokens + WIDTH,
                path_coverage=coverage, path_replays=replays, passed=passed)


def collect(snapshot, assistant, config, args):
    import torch
    from tokenizers import Tokenizer
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import prepare, PreparationConfig, RECIPE
    from numerical import study_parameters
    tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
    budget = 4 if PROFILES[args.profile].extra_widths else 2
    spec = replace(RECIPE.parameters.speculation, adaptive=False, graph_budget=budget,
                   draft_tokens=DEPTH, token_capacity=WIDTH)
    params = study_parameters(speculation=spec, max_concurrency=1, prefill_chunk=PREFILL)
    options = PreparationConfig(parameters=params, context=65536, snapshot_budget_bytes=512 << 20,
                                kernel_cache=config.directory('kernel_cache'), headroom_bytes=10 << 30,
                                draft_snapshot=assistant)
    samples = [] if args.fit else None
    output = args.distill or args.fit_hidden
    trainer = draft_adapter if args.fit_hidden else distillation
    corpus = (*distillation.TRAIN, *distillation.VALIDATION) if output else ()
    fixed = args.record_trajectory or args.replay_trajectory
    # A prompt can overshoot the requested budget by at most one full round minus one token.
    examples = trainer.Examples(len(corpus) * (args.tokens + DEPTH)) if corpus else None
    train, validation, evaluation = [], [], []
    workload = benchmark.options(['--clients', '1', '--tokens', str(args.tokens), '--seed', '9187',
                                  '--receipt', str(args.receipt)])
    with torch.no_grad(), prepare(snapshot, options) as model:
        if fixed:
            return trajectory.study(model, snapshot, tokenizer, workload, args)
        if args.native_switch:
            import native_switch
            return native_switch.study(model, snapshot, tokenizer, workload, args)
        if args.profile in ('tree', 'tree-context', *branches.TREES):
            return tree_report(model, snapshot, tokenizer, workload, args)
        if samples is not None:
            for i, prompt in enumerate(TRAIN):
                tokens = encode(snapshot, tokenizer, benchmark.user(prompt))
                train.extend(observe(model, tokens, 5333 + i, i + 1, args.tokens, samples, 'fit', tokenizer))
                print(f'Fit prompt {i + 1}: {len(train)} rounds collected', flush=True)
        for i, (domain, prompt) in enumerate(corpus):
            partition = train if i < len(distillation.TRAIN) else validation
            tokens = encode(snapshot, tokenizer, benchmark.user(prompt))
            partition.extend(observe(model, tokens, distillation.SEED + i, i + 1,
                                     args.tokens, examples, domain, tokenizer))
            print(f'Distillation prompt {i + 1}/{len(corpus)}: {examples.size} reached decisions collected', flush=True)
        for rep in range(args.reps):
            for i, (domain, messages, settings) in enumerate(benchmark.decode_jobs(workload, rep, 4)):
                tokens = encode(snapshot, tokenizer, messages)
                evaluation.extend(observe(model, tokens, settings['seed'], 100 + rep * 4 + i,
                                          args.tokens, None, domain, tokenizer))
                print(f'Evaluation {rep + 1}.{i + 1}: {len(evaluation)} rounds collected', flush=True)
    report = dict(target=TARGET.revision, assistant=ASSISTANT.revision, recipes=bootstrap.RECIPES,
                  profile=args.profile, export_fingerprint=PROFILES[args.profile].fingerprint(),
                  execution='eager_bf16_kv_tp1', minimum_tokens=args.tokens, repetitions=args.reps,
                  policy=dict(temperature=1., top_p=.95, top_k=64, effort='low'),
                  evaluation=summarize(evaluation), reached_by_phase=proposal_phases(evaluation),
                  proposal_costs=proposal_costs(evaluation))
    for row in evaluation:
        row['context_bin'] = str(row['context'] // 64 * 64)
    for field in ('domain', 'phase', 'context_bin'):
        report[field] = {v: summarize([r for r in evaluation if r[field] == v]) for v in {r[field] for r in evaluation}}
    if samples:
        adapter, metrics = fit(samples)
        report['training'] = dict(prompts=len(TRAIN), **metrics, **summarize(train))
        write_receipt(args.fit, adapter)
    if examples is not None:
        adapter, metrics = trainer.fit(examples, len(distillation.TRAIN))
        for name, rows in (('training', train), ('validation', validation)):
            metrics[name]['committed_policy'] = summarize(rows)
            metrics[name]['reached_by_phase'] = proposal_phases(rows)
        report['hidden_projection' if args.fit_hidden else 'distillation'] = metrics
        write_receipt(output, adapter)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--profile', choices=('solo', 'selector', 'calibrated', 'distilled', 'hidden', 'tree',
                                             *branches.TREES, 'tree-context', *trajectory.LINEAR), default='solo',
                        help='evaluate assistant proposals or replay verification paths')
    training = parser.add_mutually_exclusive_group()
    parser.add_argument('--trajectory-corpus', choices=('original', 'extended'),
                        help='four original prompts or twelve across code, prose, reasoning and extraction')
    training.add_argument('--record-trajectory', type=Path, help='save control candidates and committed counts privately')
    training.add_argument('--replay-trajectory', type=Path, help='time target verification with fixed control inputs')
    training.add_argument('--native-switch', action='store_true',
                          help='compare host-routed native chains and contextual tree CUDA graphs offline')
    training.add_argument('--fit', type=Path, help='train the legacy diagonal selector JSON file')
    training.add_argument('--distill', type=Path, help='train a low-rank selector with prompt-level validation')
    training.add_argument('--fit-hidden', type=Path, help='fit the hidden-feature projection with prompt-level validation')
    parser.add_argument('--tokens', type=int, default=128, help='stop after reaching this many tokens in full rounds')
    parser.add_argument('--reps', type=int, default=1)
    args = parser.parse_args()
    if args.native_switch and args.profile != 'tree-context':
        parser.error('--native-switch requires --profile tree-context')
    if args.trajectory_corpus and not (args.record_trajectory or args.replay_trajectory or args.native_switch):
        parser.error('--trajectory-corpus requires recording, replay or --native-switch')
    args.trajectory_corpus = args.trajectory_corpus or 'original'
    if args.record_trajectory:
        if args.profile != 'control':
            parser.error('recording a trajectory requires --profile control')
        if (os.path.lexists(args.record_trajectory) or not args.record_trajectory.parent.is_dir()
                or args.record_trajectory.resolve() == args.receipt.resolve()):
            parser.error('--record-trajectory requires a separate new path in an existing directory')
    elif args.replay_trajectory:
        if args.profile not in (*trajectory.LINEAR, *trajectory.TREE):
            parser.error('unsupported replay profile')
    elif args.profile in trajectory.LINEAR:
        parser.error('use --record-trajectory or --replay-trajectory for this profile')
    if (args.fit or args.distill or args.fit_hidden) and args.profile != 'solo':
        parser.error('training requires the original solo proposal distribution')
    if not 16 <= args.tokens <= 224 or not 1 <= args.reps <= 10:
        parser.error('tokens must be 16..224 and reps 1..10')
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        parser.error('run model/scripts/study.sh for managed offline execution')
    state = Path(os.environ['STATE_DIR'])
    with locked_state(state), service.owned_process(state / 'service.json') as active:
        if active:
            parser.error('stop the managed service first')
        snapshot, assistant = state / MODEL_ID, ASSISTANT.directory(state / 'verified-hub')
        for repo, dest in ((TARGET, snapshot), (ASSISTANT, assistant)):
            verified_view(repo, Path(os.environ['HF_CACHE']) / 'hub', dest, bootstrap.EXPORTER / 'venv/bin/ignition')
        with gpu_config(state, args.profile, native_switch=args.native_switch) as config:
            report = collect(snapshot, assistant, config, args)
        write_receipt(args.receipt, report)
        if args.native_switch:
            if not all(row['exact_logits'] and row['exact_commits'] for row in report['prompts']):
                raise SystemExit('native switch eager or repeated commit comparison failed; inspect the receipt')
            if not report['coverage_passed']:
                raise SystemExit('native switch coverage incomplete; inspect reroutes and tree_to_native_returns')
            return
        if args.record_trajectory or args.replay_trajectory:
            print(f"{report['exact_rounds']}/{report['rounds']} rounds with identical target logits, "
                  f"{report['top1_misses']} top-1 disagreements")
            if not report['passed']:
                raise SystemExit('fixed target logits differ; inspect the receipt')
            return
        print(f"{report['evaluation']['rounds']} evaluation rounds, {report['evaluation']['mean_emitted']:.3f} tokens/round")
        if 'path_coverage' in report:
            coverage = report['path_coverage']
            scope = 'chain-only budget' if coverage['chain_only'] else 'reroute required'
            print(f"Path replays ({scope}): {coverage['chains']} chains, {coverage['reroutes']} reroutes")
        if not report.get('passed', True):
            raise SystemExit('tree path replay missing or failed; inspect the receipt')


if __name__ == '__main__':
    main()
