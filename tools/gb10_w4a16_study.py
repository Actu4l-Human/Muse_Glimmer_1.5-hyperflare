"""Compare signed-control and GB10 W4A16 Glimmer attention projections on GPU 0."""
from dataclasses import replace
import random
from statistics import median

import gb10_w4a16 as gb10


STOCK = 'gemm.blockscaled.nvfp4_tc_gemv'


def _capture(weight, source, *, exact, expect_candidate, compile_graph):
    import torch
    from b12x._lib.compile_plan import observe_programs, program_keys
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default

    rows = source.shape[0]
    shape = weight.in_features, weight.out_features
    out = source.new_empty((rows, shape[1]))
    # Removing expected_m bypasses the experimental dispatch without changing
    # the launch: both kernels still see the same M, tiles, split-K and inputs.
    query = blockscaled.query_from_call(source, weight, out=out, activation_mode='a16',
                                       expected_m=rows if exact else None)
    query = replace(query, workspace_form='provided')
    config = blockscaled.BlockscaledConfig(**gb10.config(shape))
    plan = blockscaled.plan(query, override=config)
    values, scales, gain, _ = blockscaled.weight_parts(weight)
    activation_scale = weight.activation_global_scale
    workspace = None

    def prepare(state):
        nonlocal workspace
        workspace = torch.empty(state.required_workspace, dtype=torch.uint8, device=source.device)
        return PreparedCall(run=lambda: state.run(source, values, scales, gain, out=out,
                                                  workspace=workspace, activation_scale=activation_scale))

    prepared = prepare_default(plan.request(name=f'glimmer.w4a16.{rows}.{exact}', prepare_call=prepare))
    if plan.selection.config != config:
        raise RuntimeError('b12x did not bind the signed control geometry')
    expected_program = gb10.PROGRAM if expect_candidate else STOCK
    keys = program_keys(prepared.state.programs['gemm'])
    if len(keys) != 1 or keys[0].name != expected_program or keys[0].dialect != 'cute':
        raise RuntimeError(f'expected CuTe {expected_program}, got {keys!r}')

    mm = blockscaled.mm

    def run(source, out, workspace):
        return mm(source, weight, out=out, workspace=workspace, plan=plan)

    if compile_graph:
        run = torch.compile(run, fullgraph=True, backend='inductor')
    with observe_programs() as observed:
        run(source, out, workspace)
    if keys[0] not in observed:
        raise RuntimeError(f'{expected_program} was prepared but did not dispatch')
    for _ in range(3):
        run(source, out, workspace)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(source, out, workspace)
    # Keep prepared state and graph buffers live for replays.
    return graph, out, (plan, workspace, run), dict(name=keys[0].name, key=keys[0].key)


def _precision(executions, source, rng, *, patterned):
    import torch

    def normal(magnitude):
        return source.normal_(generator=rng).mul_(magnitude)

    cases = [('zero', source.zero_), ('small', lambda: normal(.03125)),
             ('unit', lambda: normal(1.)), ('large', lambda: normal(4.))]
    if patterned:
        def impulses():
            source.zero_()
            rows = torch.arange(source.shape[0], device=source.device)
            # Separate lanes in both XOR parity classes, including last K and
            # the start/end of adjacent K256 chunks.
            cols = torch.tensor([0, 7, 8, 31, 32, 63, 64, 127, 128, 255, 256, 263,
                                 511, 512, source.shape[1] - 2, source.shape[1] - 1], device=source.device)
            source[rows, cols] = (1 - 2 * (rows % 2)).to(source.dtype)
        cases.append(('row_impulses', impulses))

    report = {}
    for name, fill in cases:
        fill()
        for graph, *_ in executions.values():
            graph.replay()
        control = executions['control'][1]
        trial = executions['candidate'][1]
        finite = bool(torch.isfinite(control).all() & torch.isfinite(trial).all())
        control_ok = bool(control.count_nonzero()) == (name != 'zero')
        report[name] = dict(finite=finite, control_ok=control_ok,
                            different_bf16=int((trial.view(torch.int16) != control.view(torch.int16)).sum()),
                            max_abs=float((trial.float() - control.float()).abs().max()) if finite else None)
    return report


def _latency(executions, seed, trials, *, flush):
    import torch

    shuffle = random.Random(seed)
    order = list(executions)
    samples = {key: [] for key in order}
    for iteration in range(trials + 4):
        shuffle.shuffle(order)
        for key in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if flush is not None:
                flush.zero_()
            else:
                # Match each warm sample's immediate predecessor and ensure an
                # unrelated candidate was not the only warmup for this kernel.
                executions[key][0].replay()
            start.record()
            executions[key][0].replay()
            end.record()
            if iteration >= 4:
                samples[key].append((start, end))
    torch.cuda.synchronize()
    result = {}
    for key, pairs in samples.items():
        times = [start.elapsed_time(end) * 1000 for start, end in pairs]
        result[key] = dict(median_us=median(times), min_us=min(times), max_us=max(times), times_us=times)
    return result


def _race(weight, seed, trials, flush, *, compile_graph, edge='exact16'):
    import torch

    rows = 15 if edge == 'rows15' else gb10.ROWS
    rng = torch.Generator(device='cuda').manual_seed(seed)
    k = weight.in_features
    cols = k + 8 if edge == 'strided' else k
    source = torch.zeros((rows, cols), dtype=torch.bfloat16, device='cuda')[:, :k]
    source.normal_(generator=rng)
    if edge == 'reciprocal':
        weight = replace(weight, global_scale=weight.global_scale.reciprocal(), global_scale_kind='reciprocal')
    executions = {
        name: _capture(weight, source, exact=is_candidate,
                       expect_candidate=is_candidate and edge in ('exact16', 'reciprocal'),
                       compile_graph=compile_graph)
        for name, is_candidate in (('control', False), ('candidate', True))
    }
    precision = _precision(executions, source, rng, patterned=rows == gb10.ROWS)
    dispatch = {name: execution[3] for name, execution in executions.items()}
    report = dict(rows=rows, k=k, n=weight.out_features, precision=precision, dispatch=dispatch,
                  config=gb10.config((k, weight.out_features)), calibration=weight.global_scale_kind)
    report['passed'] = all(row['finite'] and row['control_ok'] and not row['different_bf16']
                           for row in precision.values())
    if edge == 'exact16':
        report['latency'] = {
            'warm': _latency(executions, seed, trials, flush=None),
            'cold': _latency(executions, seed, trials, flush=flush),
        }
        for cache, timing in report['latency'].items():
            old, new = (timing[name]['median_us'] for name in ('control', 'candidate'))
            print(f'K={k} N={weight.out_features} {cache}: {old:.2f} -> {new:.2f} us; '
                  f'bitwise={report["passed"]}', flush=True)
    return report


def study(snapshot, trials=21):
    import torch
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader, ModelConfig, PREFIX
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    device = torch.device('cuda', 0)
    prop = torch.cuda.get_device_properties(device)
    if (prop.major, prop.minor, prop.multi_processor_count) != (12, 1, 48):
        raise RuntimeError('expected a 48-SM GB10')
    manifest = inspect_indexed_checkpoint(snapshot)
    model = ModelConfig.load(manifest.metadata_path)
    shape = model.attention(0)
    q_width = shape.heads * shape.key_dim
    kv_width = shape.kv_heads * shape.key_dim
    base = PREFIX + '.layers.0.self_attn.'
    results = {}
    with torch.inference_mode(), GlimmerLoader(manifest, device, prefixes=(PREFIX + '.',)) as loader:
        # Replicate the target TP1 loader's exact packed layer-0 projections,
        # without bringing unrelated MLP/norm weights into the benchmark.
        shard = TensorParallelShard(0, 1)
        q = shard.partition(q_width, alignment=shape.key_dim)
        kv = shard.partition(kv_width, alignment=shape.key_dim)
        qkv = loader.load_linear_group(tuple(base + name + '_proj' for name in ('q', 'k', 'v', 'gate')),
                                       row_ranges=(q, kv, kv, q), temporary=True)
        output = loader.load_linear(base + 'o_proj', columns=q, temporary=True)
        flush = torch.empty(128 << 20, device=device, dtype=torch.uint8)
        projections = (('qkv_gate', qkv, (model.hidden, 2 * (q_width + kv_width))),
                       ('attention_output', output, (q_width, model.hidden)))
        for seed, (name, weight, expected) in enumerate(projections, 9187):
            if (weight.in_features, weight.out_features) != expected or expected not in gb10.SPLITS:
                raise RuntimeError(f'{name} does not match the pinned TP1 Glimmer geometry')
            results[name] = {'exact16': _race(weight, seed, trials, flush, compile_graph=True)}
        for edge in ('rows15', 'strided', 'reciprocal'):
            results['attention_output'][edge] = _race(output, 9188, trials, flush, compile_graph=False, edge=edge)
    return results
