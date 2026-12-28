"""GB10 M16 compact K512 with asynchronous NVFP4 scale staging."""
from dataclasses import replace
import hashlib
from pathlib import Path

import depth
import gb10_projection as gb10
from gb10_w4a16_study import _capture, _latency, _rotation_layers
from single_user import _replace


INPUTS = ('mlp_pipeline.py',)
PROGRAM = 'gemm.dense.glimmer_mlp_pipeline'
STOCK = 'gemm.dense'
ROWS = 16
_DENSE = Path('b12x/_lib/dense_gemm')


def _compiler(text):
    # The compact path already launches B TMA before gathering scales. Replace
    # the intervening register loads/stores with direct G2S copies so the warp
    # can issue every scale group without waiting for a loaded register first.
    # Keep the shared layout, transaction byte count and late A TMA doorbell.
    text = _replace(text, 'from b12x._lib.intrinsics.memory import cp_async4_shared_global', '''from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global, cp_async_u32_shared_global, cp_async_u64_shared_global, st_shared_u64,
)''')
    start = '                            if lane < Int32(16):\n                                shared_a[\n'
    end = '                        # Delay A until every scale store is visible to consumers.'
    before, match, rest = text.partition(start)
    if not match or text.count(start) != 1 or rest.count(end) != 1:
        raise RuntimeError('compact K512 producer no longer matches the pinned scale gather')
    _, after = rest.split(end, 1)
    text = before + '''                            stage = mainloop_producer_state.index
                            if lane < Int32(16):
                                a_dst = shared_ptr_to_u32(elem_pointer(shared_a, (Int32(scale_group * 16) + lane, stage)))
                                a_src = get_ptr_as_int64(global_a, scale_k * Int32(128) + lane * Int32(4))
                                cp_async_u32_shared_global(a_dst, a_src)
                            b_dst = shared_ptr_to_u32(elem_pointer(shared_b, (Int32(scale_group * 32) + lane, stage)))
                            if scale_n_tile < scale_n_tiles:
                                b_src = get_ptr_as_int64(
                                    global_b, (scale_n_tile * scale_k_tiles + scale_k) * Int32(scale_words_per_atom)
                                    + lane * Int32(scale_subtiles) + scale_n_subtile,
                                )
                                cp_async_u64_shared_global(b_dst, b_src)
                            else:
                                st_shared_u64(b_dst, Uint64(0))
                        # Each lane waits for its own copies before the warp
                        # hands the stage to the unchanged TMA completion path.
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        # Delay A until every scale store is visible to consumers.''' + after
    # Only the 64-column compact branch can reach this private compiler.
    text = _replace(text, 'scale_word = Uint32 if self.tile_shape_mnk[1] == 32 else Uint64', 'scale_word = Uint64')
    text = text.replace('GlimmerK512DenseGemmKernel', 'GlimmerMlpPipelineDenseGemmKernel')
    text = _replace(text, '"glimmer_compact_k512",', '"glimmer_mlp_pipeline",')
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    return _replace(text, 'KernelCompileSpec.from_key("gemm.dense", 15, compile_key)',
                    f'KernelCompileSpec.from_key({PROGRAM!r}, 1, (*compile_key, {fingerprint!r}))')


def _dispatch(text):
    # The keyword is for the diagnostic's alternate compile only; it creates
    # no mutable switch and affects neither plan metadata nor signed core keys.
    text = _replace(text, 'def _compile_dense_lowering(payload, device_ordinal):',
                    'def _compile_dense_lowering(payload, device_ordinal, *, glimmer_pipeline=True):')
    return _replace(text, '                from b12x._lib.dense_gemm.glimmer_compile import _get_compiled_dense_gemm as build', '''                if (
                    glimmer_pipeline and p.expected_m == 16
                    and p.ab_dtype == "float4_e2m1fn" and p.sf_dtype == "float8_e4m3fn"
                    and p.c_dtype == "bfloat16" and p.cluster_shape_mn == (1, 1)
                    and p.target_occupancy_override == 1 and not p.sfb_k_reuse
                    and torch.cuda.get_device_capability(device_ordinal) == (12, 1)
                ):
                    from b12x._lib.dense_gemm.glimmer_mlp_pipeline import _get_compiled_dense_gemm as build
                else:
                    from b12x._lib.dense_gemm.glimmer_compile import _get_compiled_dense_gemm as build''')


def build(site: Path, stage: Path):
    """Keep verify intact except for the two exact M16 projection launches."""
    depth.build('verify', site, stage)
    dense = stage / _DENSE
    (dense / 'glimmer_mlp_pipeline.py').write_text(_compiler((dense / 'glimmer_compile.py').read_text()))
    preparation = dense / 'preparation.py'
    preparation.write_text(_dispatch(preparation.read_text()))


def _prepare(weight, source, *, fuse):
    import torch
    from b12x._lib.compile_plan import load_programs, observe_programs, program_keys
    from b12x._lib.dense_gemm.preparation import _compile_dense_lowering
    from b12x.gemm import blockscaled
    from b12x.preparation import PreparedCall, prepare_default

    shape = weight.in_features, weight.out_features
    outputs = {name: source.new_empty((ROWS, shape[1])) for name in ('control', 'candidate')}
    scale = weight.activation_global_scale
    query = blockscaled.query_from_call(source, weight, out=outputs['candidate'], activation_mode='quantized',
                                       expected_m=ROWS, activation_global_scale=scale,
                                       source_activation='swiglu_bf16' if fuse else 'identity')
    query = replace(query, workspace_form='provided', workspace_nbytes=None)
    config = blockscaled.BlockscaledConfig(mode='quantized', dense_config=gb10.config(shape, gb10.OCCUPANCY[shape]),
                                           fuse_swiglu=fuse)
    plan = blockscaled.plan(query, override=config)
    workspace = torch.empty(plan.memory_requirements().scratch_nbytes, device=source.device, dtype=torch.uint8)
    values, scales, gain, _ = blockscaled.weight_parts(weight)

    def launch(state, out):
        return lambda: state.run(source, values, scales, gain, out=out, workspace=workspace, activation_scale=scale)

    prepared = prepare_default(plan.request(name='glimmer.mlp_pipeline',
                                            prepare_call=lambda state: PreparedCall(run=launch(state, outputs['candidate']))))
    if plan.selection.config != config:
        raise RuntimeError('b12x did not bind the verify projection tactic')
    candidate = prepared.state
    # Bind the identical lowering with its original compact kernel. Reuse
    # everything else, including the quantizer and serialized scratch address.
    dense = candidate.dense
    original = _compile_dense_lowering(dense.lowering.to_dict(), source.device.index, glimmer_pipeline=False)['gemm']
    load_programs(original)
    control = replace(candidate, dense=replace(dense, gemm=original), programs={**candidate.programs, 'gemm': original})
    calls = {}
    for name, state, program in (('control', control, STOCK), ('candidate', candidate, PROGRAM)):
        keys = program_keys(state.dense.gemm)
        if len(keys) != 1 or keys[0].name != program or keys[0].dialect != 'cute':
            raise RuntimeError(f'expected CuTe {program} for {shape}, got {keys!r}')
        run = launch(state, outputs[name])
        with observe_programs() as dispatched:
            run()
        if keys[0] not in dispatched:
            raise RuntimeError(f'{program} prepared but did not dispatch for {shape}')
        calls[name] = run, outputs[name], dict(name=keys[0].name, key=keys[0].key)
    if calls['control'][2]['key'] == calls['candidate'][2]['key']:
        raise RuntimeError('pipeline unexpectedly shares the verify CuTe key')
    return calls


def _precision(executions, source, rng, k, fuse):
    import torch

    def impulses():
        source.zero_()
        rows = torch.arange(ROWS, device=source.device)
        # Exercise scale lanes, K64/K512 boundaries and the last tile.
        cols = torch.tensor([0, 7, 15, 16, 31, 32, 47, 48, 63, 64, 127, 128, 511, 512, k - 2, k - 1],
                            device=source.device)
        source[rows, cols] = 1 - 2 * (rows % 2).to(source.dtype)
        if fuse:
            source[rows, cols + k] = 2

    controls = executions['control'][1]
    candidates = executions['candidate'][1]
    report = {}
    for name, magnitude in (('zero', 0.), ('small', .03125), ('unit', 1.), ('large', 4.), ('impulses', None)):
        if magnitude is None:
            impulses()
        elif magnitude == 0.:
            source.zero_()
        else:
            source.normal_(generator=rng).mul_(magnitude)
        for graph, _ in executions.values():
            graph.replay()
        report[name] = []
        for (_, old, _), (_, new, _) in zip(controls, candidates, strict=True):
            finite = bool(torch.isfinite(old).all() & torch.isfinite(new).all())
            # A tiny fused SwiGLU product can legitimately quantize to zero.
            control_ok = True if fuse and name == 'small' else bool(old.count_nonzero()) == (name != 'zero')
            report[name].append(dict(finite=finite, control_ok=control_ok,
                                     different_bf16=int((old.view(torch.int16) != new.view(torch.int16)).sum())))
    return report


def _race(load, layer_count, shape, device, l2_bytes, seed, trials, *, fuse):
    import torch

    first = load(0)
    packed_bytes = first.values.nbytes
    count = _rotation_layers(packed_bytes, l2_bytes)
    if count > layer_count:
        raise RuntimeError('not enough checkpoint layers for an L2-exceeding MLP rotation')
    weights = [first, *(load(i) for i in range(1, count))]
    if (any((w.in_features, w.out_features) != shape or w.values.shape != first.values.shape for w in weights)
            or len({w.values.data_ptr() for w in weights}) != count
            or len({w.scale_mma.data_ptr() for w in weights}) != count):
        raise RuntimeError('rotation needs disjoint checkpoint weights/scales of the exact verify shape')
    k, n = shape
    rng = torch.Generator(device=device).manual_seed(seed)
    source = torch.randn((ROWS, k * (2 if fuse else 1)), device=device, dtype=torch.bfloat16, generator=rng)
    calls = [_prepare(w, source, fuse=fuse) for w in weights]
    executions = {name: _capture([call[name] for call in calls]) for name in ('control', 'candidate')}
    precision = _precision(executions, source, rng, k, fuse)
    passed = all(row['finite'] and row['control_ok'] and not row['different_bf16']
                 for case in precision.values() for row in case)
    source.normal_(generator=rng)
    latency = _latency(executions, seed, trials, flush=None, projections=count)
    old, new = (latency[name]['median_us'] for name in ('control', 'candidate'))
    print(f'M{ROWS} K={k} N={n} rotating {count} layers: {old:.2f} -> {new:.2f} us/projection; bitwise={passed}',
          flush=True)
    return dict(passed=passed, k=k, n=n, layers=list(range(count)), packed_weight_bytes=count * packed_bytes,
                fused_swiglu=fuse, precision=precision, latency=latency, median_change_pct=100 * (new / old - 1),
                dispatch={name: [call[2] for call in execution[1]] for name, execution in executions.items()})


def study(snapshot, trials=21):
    """Compare production verify and async-scale dispatch in a staged gpu_config worker."""
    import torch
    from b12x._lib.dense_gemm import preparation
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader, ModelConfig, PREFIX
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    if preparation.__file__ is None or not Path(preparation.__file__).with_name('glimmer_mlp_pipeline.py').is_file():
        raise RuntimeError('stage the MLP pipeline before importing b12x')
    if type(trials) is not int or trials < 1:
        raise ValueError('the MLP pipeline study requires at least one timing trial')
    device = torch.device('cuda', 0)
    prop = torch.cuda.get_device_properties(device)
    if (prop.major, prop.minor, prop.multi_processor_count) != (12, 1, 48):
        raise RuntimeError('expected a 48-SM GB10')
    manifest = inspect_indexed_checkpoint(snapshot)
    model = ModelConfig.load(manifest.metadata_path)
    intermediate = TensorParallelShard(0, 1).partition(model.intermediate, alignment=128)
    l2_bytes = prop.L2_cache_size
    with torch.inference_mode(), GlimmerLoader(manifest, device, prefixes=(PREFIX + '.',)) as loader:
        def gate_up(layer):
            base = f'{PREFIX}.layers.{layer}.mlp.'
            return loader.load_linear_group((base + 'gate_proj', base + 'up_proj'),
                                            row_ranges=(intermediate, intermediate), temporary=True)

        def down(layer):
            return loader.load_linear(f'{PREFIX}.layers.{layer}.mlp.down_proj', columns=intermediate, temporary=True)

        results = {
            name: _race(load, model.layers, shape, device, l2_bytes, seed, trials, fuse=fuse)
            for seed, (name, load, shape, fuse) in enumerate((('gate_up', gate_up, gb10.GATE, False),
                                                              ('down', down, gb10.DOWN, True)), 9187)
        }
    return dict(passed=all(row['passed'] for row in results.values()), rows=ROWS, trials=trials, l2_bytes=l2_bytes,
                measurements=results)
