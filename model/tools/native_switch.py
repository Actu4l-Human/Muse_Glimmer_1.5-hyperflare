"""Offline B1W16 host dispatch between native and contextual tree verification graphs."""
from dataclasses import dataclass, replace
import hashlib
from itertools import pairwise
from statistics import median
from time import perf_counter
from unittest.mock import patch

import glimmer_stack as bootstrap
from glimmer_checkpoint import ASSISTANT, TARGET
from context_tree import MIN_BUDGET
from profiles import PROFILES
from single_user import _replace
from trajectory import WIDTH, digest, prompts, signature


def stage(directory):
    # Only the private diagnostic copy accepts a planner returning untouched
    # metadata. That must also bypass tree acceptance, compaction and KV commit.
    path = directory / 'hyperflare_recipes/components/parallel_draft.py'
    plan = '            metadata, main_limit, tree_seed = plan_tree(metadata, proposal, o.requests, row_slots)'
    path.write_text(_replace(path.read_text(), plan, plan + '\n            tree = metadata.tree_mask is not None'))


@dataclass(frozen=True)
class PlanInputs:
    token_ids: object
    lengths: object
    tree_mask: object = None
    tree_depth: object = None


def route(limit, switch):
    # The four reserved leaves are the only rows the M16 planner may remove.
    if not WIDTH - 4 <= limit <= WIDTH:
        raise ValueError('invalid primary length for a full-width proposal')
    return 'native' if switch and limit == WIDTH else 'tree'


def _capture(spec, sequence):
    import torch
    from hyperflare_recipes.components import parallel_draft

    owner = spec.owner
    if not spec.sparse_verification or (spec.batch, spec.width, spec.target_token_capacity) != (1, WIDTH, WIDTH):
        raise ValueError('native switching requires one sparse, full-width M16 proposal')

    def propose():
        sequence.add_(1)
        proposal = spec.propose(probabilities=None)
        # This study admits one live lane and never schedules a partial tail.
        m = PlanInputs(proposal.candidates.view(WIDTH), owner.inputs.query_lengths[:1])
        plan = parallel_draft.plan_tree(m, proposal, owner.requests, owner.inputs.row_slot_ids[:1])
        return proposal, plan

    propose_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(propose_graph):
        proposal, (nodes, limit, seed) = propose()
    propose_graph.replay()

    def native(m, *_):
        return m, None, None

    def tree(m, *_):
        return replace(m, token_ids=nodes.token_ids, tree_mask=nodes.tree_mask, tree_depth=nodes.tree_depth), limit, seed

    graphs = {}
    for name, planner in (('native', native), ('tree', tree)):
        graph = torch.cuda.CUDAGraph()
        with patch.object(parallel_draft, 'plan_tree', planner), torch.cuda.graph(graph):
            outputs = _verify(spec, proposal)
        if (outputs[0].tree_mask is None) != (name == 'native'):
            raise RuntimeError('verification graph used the wrong attention path')
        graphs[name] = graph, outputs

    def step(switch):
        propose_graph.replay()
        # The scalar read is intentionally *between* captures. Include its
        # synchronization cost in both arms, and execute exactly one verifier.
        primary = int(limit[0])
        name = route(primary, switch)
        graph, outputs = graphs[name]
        graph.replay()
        return name, primary, outputs

    return step


def _verify(spec, proposal):
    from hyperflare_recipes.components import parallel_draft

    target = spec.operations[0]
    sample, finish = target.run, parallel_draft.finish_tree
    observed = {}

    def observe(logits, *args, **kwargs):
        observed['logits'] = logits
        return sample(logits, *args, **kwargs)

    def path(*args):
        acceptance, indices = finish(*args)
        observed['path'] = indices
        return acceptance, indices

    with patch.object(target, 'run', observe), patch.object(parallel_draft, 'finish_tree', path):
        result = spec.verify(probabilities=None, proposal=proposal)
    return *result, observed['logits'], observed.get('path')


def _eager(spec, sequence, switch):
    from hyperflare_recipes.components import parallel_draft
    plan = parallel_draft.plan_tree
    selected = {}

    def select(m, *args):
        nodes, limit, seed = plan(m, *args)
        selected['limit'] = int(limit[0])
        name = route(selected['limit'], switch)
        return (m if name == 'native' else nodes), limit, seed

    sequence.add_(1)
    # Independently plan from the real packed metadata, not from PlanInputs.
    with patch.object(parallel_draft, 'plan_tree', select):
        outputs = _verify(spec, spec.propose(probabilities=None))
    limit = selected['limit']
    return route(limit, switch), limit, outputs


def _committed_kv(pool, end):
    import torch
    from hyperflare_recipes.recipes.muse_glimmer.config import PAGE_TOKENS

    # admit() gives this lane state row 1 and contiguous pages starting at 0.
    # Global native attention may stage beyond end. Those slots are not history.
    key = hashlib.sha256()
    for layer in range(pool.config.layers):
        window = pool.config.attention(layer).window
        for kind in ('key', 'value'):
            cache = pool.cache(layer, kind)
            if window > 0:
                valid = cache[1, :end]
            else:
                valid = cache[:(end + PAGE_TOKENS - 1) // PAGE_TOKENS].flatten(0, 1)[:end]
            key.update(valid.contiguous().view(torch.uint8).cpu().numpy())
    return key.hexdigest()


def _run(step, requests, pool, size, budget, switch, *, check_logits):
    import torch
    from ignition.components.sampling import RUNNING

    generated = 1
    trace, signatures, times = [], [], []
    torch.cuda.synchronize()
    begin = perf_counter()
    while generated < budget:
        start = perf_counter()
        name, limit, (m, acceptance, commit, logits, path) = step(switch)
        count = int(commit.emitted_count[0])
        times.append(1000 * (perf_counter() - start))
        if (not acceptance.valid[0] or not 1 <= count <= WIDTH or count != int(acceptance.accepted_drafts[0]) + 1
                or int(m.lengths[0]) != WIDTH or int(m.starts[0]) != size + generated - 1
                or int(requests.status[0]) != RUNNING or int(requests.consumed_tokens[0]) != size + generated - 1 + count
                or (path is None) != (name == 'native')):
            raise RuntimeError('invalid native/tree verification or commit')
        generated += count
        reroute = path is not None and int(path[count - 1]) != count - 1
        trace.append((name, limit, reroute, commit.emitted_ids[0, :count].tolist()))
        if check_logits:
            signatures.append(signature(logits)['logits_sha256'])
    elapsed = perf_counter() - begin
    routes = [r[0] for r in trace]
    return dict(rounds=len(trace), routes=routes, primary_lengths=[r[1] for r in trace],
                native=routes.count('native'), tree=routes.count('tree'), branched=sum(r[1] < WIDTH for r in trace),
                reroutes=sum(r[2] for r in trace), emitted=generated - 1, trace_sha256=digest(trace),
                kv_sha256=_committed_kv(pool, size + generated - 1), logits=signatures,
                round_ms=times, wall_s=elapsed)


def _covered(switched, chain_only):
    # A tree round alone only tests entry into the tree graph. Verify the
    # native graph also resumes from tree-committed history in the same request.
    if not switched or not all(row['routes'] and row['routes'][0] == 'native' for row in switched):
        return False
    if chain_only:
        return all('tree' not in row['routes'] for row in switched)
    return any(row['reroutes'] for row in switched) and any(
        ('tree', 'native') in pairwise(row['routes']) for row in switched)


def study(model, snapshot, tokenizer, workload, args):
    from draft_study import PREFILL, ROUND, admit, encode

    forwards = next(x for x in model.resources if isinstance(x, dict) and ROUND in x)
    spec = forwards[ROUND]
    sequence = model.buffers['submission_sequence']
    generation = 100
    step = None
    results = []
    for i, (domain, messages, seed) in enumerate(prompts(workload, args.trajectory_corpus)):
        tokens = encode(snapshot, tokenizer, messages)

        def reset():
            nonlocal generation
            generation += 1
            requests = admit(model, forwards, tokens, generation, seed, args.tokens)
            forwards[f'prefill{PREFILL}']()
            if int(requests.generated_tokens[0]) != 1 or int(requests.consumed_tokens[0]) != len(tokens):
                raise RuntimeError('unexpected switch prefill')
            model.buffers['query_lengths'][0] = WIDTH
            return requests

        if step is None:
            for switch in (False, True):
                reset()
                _eager(spec, sequence, switch)
            reset()
            step = _capture(spec, sequence)

        def run(fn, switch, *, check=True):
            return _run(fn, reset(), spec.decoder.pool, len(tokens), args.tokens, switch, check_logits=check)

        for switch in (bool(i % 2), not bool(i % 2)):
            ref = run(lambda mode: _eager(spec, sequence, mode), switch)
            check = run(step, switch)
            exact = ref['logits'] == check['logits']
            samples = [run(step, switch, check=False) for _ in range(args.reps)]
            stable = all(r['trace_sha256'] == ref['trace_sha256'] and r['kv_sha256'] == ref['kv_sha256']
                         for r in (check, *samples))
            mode = 'switch' if switch else 'tree-context'
            row = dict(domain=domain, seed=seed, mode=mode, exact_logits=exact, exact_commits=stable,
                       **{k: v for k, v in check.items() if k not in ('logits', 'round_ms', 'wall_s')},
                       wall_s=[r['wall_s'] for r in samples], round_ms=[r['round_ms'] for r in samples])
            results.append(row)
            ms = median(t for run_ms in row['round_ms'] for t in run_ms)
            print(f"{mode} {domain} {seed}: {row['native']} native, {row['tree']} tree, {row['reroutes']} reroutes, "
                  f"{ms:.2f} ms median; eager match={exact and stable}", flush=True)
    switched = [r for r in results if r['mode'] == 'switch']
    short = args.tokens + WIDTH < MIN_BUDGET
    covered = _covered(switched, short)
    return dict(target=TARGET.revision, assistant=ASSISTANT.revision, recipes=bootstrap.RECIPES,
                base_fingerprint=PROFILES['tree-context'].fingerprint(), execution='offline_host_routed_split_cuda_graphs',
                minimum_tokens=args.tokens, admitted_tokens=args.tokens + WIDTH, repetitions=args.reps,
                corpus=args.trajectory_corpus, prompts=results, chain_only=short, coverage_passed=covered,
                tree_to_native_returns=sum(pair == ('tree', 'native') for row in switched
                                           for pair in pairwise(row['routes'])),
                passed=covered and all(r['exact_logits'] and r['exact_commits'] for r in results))
