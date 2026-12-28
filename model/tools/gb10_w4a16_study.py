"""Compare signed-control and specialized W4A16 Glimmer projections on GPU 0."""
from dataclasses import replace
import random
from statistics import median

import gb10_w4a16 as gb10


STOCK = 'gemm.blockscaled.nvfp4_tc_gemv'


def _prepare(weight, source, *, exact, program, compile_graph):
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
    # A repeated plan (aligned view or another layer) can skip priming. Each
    # graph still needs its own live caller-owned split-K workspace.
    workspace = torch.empty(plan.memory_requirements().scratch_nbytes, dtype=torch.uint8, device=source.device)

    def prepare(state):
        return PreparedCall(run=lambda: state.run(source, values, scales, gain, out=out,
                                                  workspace=workspace, activation_scale=activation_scale))

    prepared = prepare_default(plan.request(name=f'glimmer.w4a16.{rows}.{exact}', prepare_call=prepare))
    if plan.selection.config != config:
        raise RuntimeError('b12x did not bind the signed control geometry')
    keys = program_keys(prepared.state.programs['gemm'])
    if len(keys) != 1 or keys[0].name != program or keys[0].dialect != 'cute':
        raise RuntimeError(f'expected CuTe {program}, got {keys!r}')

    mm = blockscaled.mm

    def launch(source, out, workspace):
        return mm(source, weight, out=out, workspace=workspace, plan=plan)

    if compile_graph:
        launch = torch.compile(launch, fullgraph=True, backend='inductor')

    def run():
        launch(source, out, workspace)

    with observe_programs() as observed:
        run()
    if keys[0] not in observed:
        raise RuntimeError(f'{program} was prepared but did not dispatch')
    return run, out, dict(name=keys[0].name, key=keys[0].key)


def _capture(calls):
    import torch

    for _ in range(3):
        for run, _, _ in calls:
            run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for run, _, _ in calls:
            run()
    # Keep each plan, input weight, workspace and graph output live for replays.
    return graph, calls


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
        for graph, _ in executions.values():
            graph.replay()
        (_, control, _), = executions['control'][1]
        (_, trial, _), = executions['candidate'][1]
        finite = bool(torch.isfinite(control).all() & torch.isfinite(trial).all())
        control_ok = bool(control.count_nonzero()) == (name != 'zero')
        report[name] = dict(finite=finite, control_ok=control_ok,
                            different_bf16=int((trial.view(torch.int16) != control.view(torch.int16)).sum()),
                            max_abs=float((trial.float() - control.float()).abs().max()) if finite else None)
    return report


def _latency(executions, seed, trials, *, flush, projections=1):
    import torch

    shuffle = random.Random(seed)
    order = list(executions)
    samples = {key: [] for key in order}
    for iteration in range(trials + 4):
        shuffle.shuffle(order)
        for key in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            if flush is not None:
                flush()
            else:
                # Match each sample's immediate predecessor. For rotation,
                # the tail and head are consecutive with no synthetic flush.
                executions[key][0].replay()
            start.record()
            executions[key][0].replay()
            end.record()
            if iteration >= 4:
                samples[key].append((start, end))
    torch.cuda.synchronize()
    result = {}
    for key, pairs in samples.items():
        times = [start.elapsed_time(end) * 1000 / projections for start, end in pairs]
        result[key] = dict(median_us=median(times), min_us=min(times), max_us=max(times), times_us=times)
    return result


def _race(weight, seed, trials, flush, *, compile_graph, program, edge='exact16'):
    import torch

    rows = 15 if edge == 'rows15' else gb10.ROWS
    rng = torch.Generator(device='cuda').manual_seed(seed)
    k = weight.in_features
    cols = k + 8 if edge == 'strided' else k
    source = torch.zeros((rows, cols), dtype=torch.bfloat16, device='cuda')[:, :k]
    source.normal_(generator=rng)
    if edge == 'reciprocal':
        weight = replace(weight, global_scale=weight.global_scale.reciprocal(), global_scale_kind='reciprocal')
    elif edge == 'weight_align16':
        values = weight.values
        storage = values.new_empty(values.numel() + 16)
        values = storage[16:].view_as(values).copy_(values)
        if values.data_ptr() % 32 != 16:
            raise RuntimeError('the allocator did not return a 16-mod-32 weight view')
        weight = replace(weight, values=values)
    executions = {
        name: _capture([_prepare(weight, source, exact=exact,
                                 program=program if exact and edge in ('exact16', 'reciprocal', 'weight_align16')
                                 else STOCK, compile_graph=compile_graph)])
        for name, exact in (('control', False), ('candidate', True))
    }
    precision = _precision(executions, source, rng, patterned=rows == gb10.ROWS)
    dispatch = {name: calls[0][2] for name, (_, calls) in executions.items()}
    report = dict(rows=rows, k=k, n=weight.out_features, precision=precision, dispatch=dispatch,
                  config=gb10.config((k, weight.out_features)), calibration=weight.global_scale_kind)
    report['passed'] = all(row['finite'] and row['control_ok'] and not row['different_bf16']
                           for row in precision.values())
    if edge == 'exact16':
        report['latency'] = {
            'warm': _latency(executions, seed, trials, flush=None),
            'cold': _latency(executions, seed, trials, flush=flush.zero_),
        }
        if program != gb10.PROGRAM:
            # Writing the eviction buffer can leave dirty lines whose writeback
            # cost depends on the candidate's L2 eviction hints. Read the same
            # initialized buffer instead; the read is outside the timed events.
            sink = torch.empty((), dtype=torch.float32, device=flush.device)
            report['latency']['after_read'] = _latency(
                executions, seed, trials, flush=lambda: torch.sum(flush, dim=0, dtype=sink.dtype, out=sink))
        for cache, timing in report['latency'].items():
            old, new = (timing[name]['median_us'] for name in ('control', 'candidate'))
            print(f'K={k} N={weight.out_features} {cache}: {old:.2f} -> {new:.2f} us; '
                  f'bitwise={report["passed"]}', flush=True)
    return report


def _rotation_layers(values_bytes, l2_bytes):
    # Packed values alone span strictly more than three L2 capacities; a scale
    # tensor or the repeated activation must not count toward the capacity gate.
    if l2_bytes <= 0:
        raise RuntimeError('GPU reported no L2 capacity for weight rotation')
    return max(3, 3 * l2_bytes // values_bytes + 1)


def _streaming(load, layer_count, weight, seed, trials, l2_bytes, program):
    import torch

    values_bytes = weight.values.nbytes
    layer_count_needed = _rotation_layers(values_bytes, l2_bytes)
    if layer_count_needed > layer_count:
        raise RuntimeError('not enough distinct checkpoint layers for the L2 rotation')
    weights = [weight, *(load(layer) for layer in range(1, layer_count_needed))]
    count = len(weights)
    if (len({w.values.data_ptr() for w in weights}) != count
            or len({w.scale_mma.data_ptr() for w in weights}) != count
            or any(w.values.shape != weight.values.shape for w in weights)):
        raise RuntimeError('rotation needs disjoint packed values and scales for the same projection shape')
    source = torch.randn((gb10.ROWS, weight.in_features), device=weight.values.device,
                         dtype=torch.bfloat16, generator=torch.Generator(device=weight.values.device).manual_seed(seed))
    executions = {
        name: _capture([_prepare(w, source, exact=exact, program=selected, compile_graph=False) for w in weights])
        for name, exact, selected in (('control', False, STOCK), ('candidate', True, program))
    }
    for graph, _ in executions.values():
        graph.replay()
    precision = []
    for (_, control, _), (_, candidate, _) in zip(executions['control'][1], executions['candidate'][1], strict=True):
        precision.append(dict(finite=bool(torch.isfinite(control).all() & torch.isfinite(candidate).all()),
                              control_ok=bool(control.count_nonzero()),
                              different_bf16=int((control.view(torch.int16) != candidate.view(torch.int16)).sum())))
    passed = all(row['finite'] and row['control_ok'] and not row['different_bf16'] for row in precision)
    latency = _latency(executions, seed, trials, flush=None, projections=count)
    old, new = (latency[name]['median_us'] for name in ('control', 'candidate'))
    print(f'K={weight.in_features} N={weight.out_features} streaming ({count} layers): '
          f'{old:.2f} -> {new:.2f} us/projection; bitwise={passed}', flush=True)
    return dict(passed=passed, layers=list(range(count)), l2_bytes=l2_bytes,
                packed_weight_bytes=count * values_bytes, precision=precision, latency=latency,
                dispatch={name: [call[2] for call in calls] for name, (_, calls) in executions.items()})


def study(snapshot, trials=21, *, profile='w4a16'):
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
    program = gb10.PROGRAM
    if profile == 'stream':
        from stream_w4a16 import PROGRAM
        program = PROGRAM
    shape = model.attention(0)
    q_width = shape.heads * shape.key_dim
    kv_width = shape.kv_heads * shape.key_dim

    def prefix(layer):
        return f'{PREFIX}.layers.{layer}.self_attn.'

    results = {}
    with torch.inference_mode(), GlimmerLoader(manifest, device, prefixes=(PREFIX + '.',)) as loader:
        # Replicate the target TP1 loader's exact packed layer-0 projections,
        # without bringing unrelated MLP/norm weights into the benchmark.
        shard = TensorParallelShard(0, 1)
        q = shard.partition(q_width, alignment=shape.key_dim)
        kv = shard.partition(kv_width, alignment=shape.key_dim)

        def load_qkv(layer):
            base = prefix(layer)
            return loader.load_linear_group(tuple(base + name + '_proj' for name in ('q', 'k', 'v', 'gate')),
                                            row_ranges=(q, kv, kv, q), temporary=True)

        def load_output(layer):
            return loader.load_linear(prefix(layer) + 'o_proj', columns=q, temporary=True)

        qkv, output = load_qkv(0), load_output(0)
        flush = torch.empty(128 << 20, device=device, dtype=torch.uint8)
        projections = (('qkv_gate', qkv, load_qkv, (model.hidden, 2 * (q_width + kv_width))),
                       ('attention_output', output, load_output, (q_width, model.hidden)))
        for seed, (name, weight, load, expected) in enumerate(projections, 9187):
            if (weight.in_features, weight.out_features) != expected or expected not in gb10.SPLITS:
                raise RuntimeError(f'{name} does not match the pinned TP1 Glimmer geometry')
            results[name] = {'exact16': _race(weight, seed, trials, flush, compile_graph=True, program=program)}
            if profile == 'stream':
                results[name]['weight_align16'] = _race(weight, seed, trials, flush, compile_graph=False,
                                                        program=program, edge='weight_align16')
                results[name]['streaming'] = _streaming(load, model.layers, weight, seed, trials,
                                                        prop.L2_cache_size, program)
        for edge in ('rows15', 'strided', 'reciprocal'):
            results['attention_output'][edge] = _race(output, 9188, trials, flush, compile_graph=False,
                                                      program=program, edge=edge)
    return results
