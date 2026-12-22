"""GB10 M16 compact K512 with a CTA-resident NVFP4 activation-scale cache."""
from dataclasses import replace
import hashlib
from pathlib import Path
from textwrap import indent

import depth
import gb10_projection as gb10
from gb10_w4a16_study import _capture, _latency, _rotation_layers
from mlp_pipeline import _precision
from single_user import _replace


INPUTS = ('scale_layout.py', 'mlp_pipeline.py', 'gb10_w4a16_study.py', 'gb10_w4a16.py')
PROGRAM = 'gemm.dense.glimmer_scale_layout'
KERNEL = 'GlimmerScaleLayoutDenseGemmKernel'
ROWS = 16
_DENSE = Path('_lib/dense_gemm')
_PACKED = Path('gemm/blockscaled')
_MODULE = 'glimmer_scale_layout'


def _gather_source():
    return '''@cute.jit
def _load_glimmer_sfa_cache(source, shared, tidx, threads: cutlass.Constexpr, groups: cutlass.Constexpr):
    # One uint32 = four E4M3 scale bytes (one for each K16 in a K64 group).
    # Only row-in-32 in [0, 16) and row-block 0 of the 128-row atom are live.
    # Compact the live 16 words into 64 contiguous shared bytes per group.
    words = groups * 16
    gmem = cute.make_tensor(cute.recast_ptr(source.iterator, dtype=Uint32), cute.make_layout(groups * 128))
    smem = cute.make_tensor(cute.recast_ptr(shared.iterator, dtype=Uint32), cute.make_layout(words))
    for idx in range(tidx, words, threads):
        smem[idx] = gmem[(idx // 16) * 128 + (idx % 16) * 4]


'''


def _compact_layout_source():
    return '''@staticmethod
def _compact_scale_layouts(stages, tile_n, groups, sfa_tiles):
    return (
        cute.make_layout(
            ((16, 1), ((16, 4), 1, groups), sfa_tiles),
            stride=((4, 64), ((0, 1), 4, 64), groups * 64),
        ),
        cute.make_layout(
            ((32, tile_n // 32), ((16, 4), 1, groups), stages),
            stride=((tile_n // 8, 4), ((0, 1), 4, tile_n * 4), tile_n * 4 * groups),
        ),
    )
'''


def _compiler(text):
    # Verify uses a persistent N scheduler. Every N tile of an M16 L1 launch
    # consumes identical packed activation bytes. Keep SFA indexed by absolute
    # K512 rather than by the AB ring slot and load it once before warp dispatch.
    # SFB, A/B TMA traffic, transaction accounting and MMA arithmetic are unchanged.
    # The fixed cache leaves room for four AB stages on gate/up but only three on down.
    for old, new in (
        ('class GlimmerK512DenseGemmKernel:', _gather_source() + f'class {KERNEL}:'),
        ('self._compact_scale_layouts(1, self.tile_shape_mnk[1], self.tile_shape_mnk[2] // 64)',
         'self._compact_scale_layouts(1, self.tile_shape_mnk[1], self.tile_shape_mnk[2] // 64, 1)'),
        ('                    decode_stage3=self.mxfp6_fmt_a is not None,',
         '''                    decode_stage3=self.mxfp6_fmt_a is not None,
                    # M16 x (K / 16) E4M3 bytes; shared across all AB stages.
                    fixed_sfa_bytes=reduction_extent if self.compact_nvfp4_sf else 0,'''),
        ('            self.compact_nvfp4_sf,\n        )',
         '            self.compact_nvfp4_sf,\n            reduction_extent,\n        )'),
        ('        compact_nvfp4_sf: bool = False,\n    ) -> tuple:',
         '        compact_nvfp4_sf: bool = False,\n        reduction_extent: int | None = None,\n    ) -> tuple:'),
        ('GlimmerK512DenseGemmKernel._compact_scale_layouts(ab_stage, tile_shape_mnk[1], tile_shape_mnk[2] // 64)',
         f'''{KERNEL}._compact_scale_layouts(
                    ab_stage, tile_shape_mnk[1], tile_shape_mnk[2] // 64, reduction_extent // tile_shape_mnk[2]
                )'''),
        ('''    @staticmethod
    def _compact_scale_layouts(stages, tile_n, groups):
        return (
            cute.make_layout(
                ((16, 1), ((16, 4), 1, groups), stages),
                stride=((4, 64), ((0, 1), 4, 64), groups * 64),
            ),
            cute.make_layout(
                ((32, tile_n // 32), ((16, 4), 1, groups), stages),
                stride=((tile_n // 8, 4), ((0, 1), 4, tile_n * 4), tile_n * 4 * groups),
            ),
        )
''', indent(_compact_layout_source(), '    ')),
        ('        minimum_ab_stage: int = 1,\n    ) -> tuple:',
         '        minimum_ab_stage: int = 1,\n        fixed_sfa_bytes: int = 0,\n    ) -> tuple:'),
        ('''        sf_bytes_per_stage = (
            cute.size(cute.filter_zeros(sfa_smem_layout).shape) * sf_dtype.width // 8
            + cute.size(cute.filter_zeros(sfb_smem_layout).shape) * sf_dtype.width // 8
        )''',
         '''        sf_bytes_per_stage = cute.size(cute.filter_zeros(sfb_smem_layout).shape) * sf_dtype.width // 8
        if not fixed_sfa_bytes:
            sf_bytes_per_stage += cute.size(cute.filter_zeros(sfa_smem_layout).shape) * sf_dtype.width // 8'''),
        ('            - mbar_helpers_bytes\n            - epi_bytes',
         '            - mbar_helpers_bytes\n            - epi_bytes\n            - fixed_sfa_bytes'),
        ('''        # Cluster/thread sync
        if cute.size(self.cluster_shape_mnk) > 1:''',
         '''        if cutlass.const_expr(self.compact_nvfp4_sf):
            _load_glimmer_sfa_cache(
                directSFA_mkl, sSFA, Int32(tidx), self.threads_per_cta,
                cute.size(directA_mkl, mode=[1]) // 64,
            )

        # Cluster/thread sync also publishes the immutable SFA cache.
        if cute.size(self.cluster_shape_mnk) > 1:'''),
        ('''                    tCsSFA_p = tCsSFA_tile_copy_view[
                        None, None, None, mainloop_consumer_state.index
                    ]''',
         '''                    if cutlass.const_expr(self.compact_nvfp4_sf):
                        sfa_slot = k_tile_start + mainloop_consumer_state.count
                    else:
                        sfa_slot = mainloop_consumer_state.index
                    tCsSFA_p = tCsSFA_tile_copy_view[None, None, None, sfa_slot]'''),
        ('''                                tCsSFA_p = tCsSFA_tile_copy_view[
                                    None, None, None, mainloop_consumer_state.index
                                ]''',
         '''                                if cutlass.const_expr(self.compact_nvfp4_sf):
                                    sfa_slot = k_tile_start + mainloop_consumer_state.count
                                else:
                                    sfa_slot = mainloop_consumer_state.index
                                tCsSFA_p = tCsSFA_tile_copy_view[None, None, None, sfa_slot]'''),
        ('''                        # Global atoms retain their 32x4 row and four-scale packing.
                        global_a = cute.make_tensor(
                            cute.recast_ptr(directSFA_mkl.iterator, dtype=Uint32),
                            cute.make_layout(scale_k_tiles * Int32(128)),
                        )
                        global_b = cute.make_tensor(''',
         '''                        # Keep the checkpoint's interleaved 128-row SFB atoms.
                        global_b = cute.make_tensor('''),
        ('''                        shared_a = cute.make_tensor(
                            cute.recast_ptr(sSFA.iterator, dtype=Uint32),
                            cute.make_layout((scale_groups * 16, self.ab_stage), stride=(1, scale_groups * 16)),
                        )
                        shared_b = cute.make_tensor(''',
         '                        shared_b = cute.make_tensor('),
        ('''                            if lane < Int32(16):
                                shared_a[
                                    (
                                        Int32(scale_group * 16) + lane,
                                        mainloop_producer_state.index,
                                    )
                                ] = global_a[scale_k * Int32(128) + lane * Int32(4)]
                            packed_b_scale = scale_word(0)''',
         '                            packed_b_scale = scale_word(0)'),
        ('DenseGemmKernel = GlimmerK512DenseGemmKernel', f'DenseGemmKernel = {KERNEL}'),
        ('"glimmer_compact_k512",', f'"{_MODULE}",'),
    ):
        text = _replace(text, old, new)
    fingerprint = hashlib.sha256(text.encode()).hexdigest()
    return _replace(text, 'KernelCompileSpec.from_key("gemm.dense", 15, compile_key)',
                    f'KernelCompileSpec.from_key({PROGRAM!r}, 1, (*compile_key, {fingerprint!r}))')


def _dense_dispatch(text):
    text = _replace(text, 'def _compile_dense_lowering(payload, device_ordinal):',
                    'def _compile_dense_lowering(payload, device_ordinal, *, glimmer_scale_layout=False):')
    return _replace(text, '                from b12x._lib.dense_gemm.glimmer_compile import _get_compiled_dense_gemm as build', f'''                if (
                    glimmer_scale_layout and p.expected_m == 16 and p.kernel_c_l == 1 and p.mma_k == 64
                    and p.ab_dtype == "float4_e2m1fn" and p.sf_dtype == "float8_e4m3fn"
                    and p.c_dtype == "bfloat16" and p.cluster_shape_mn == (1, 1)
                    and p.target_occupancy_override == 1 and not p.sfb_k_reuse
                    and not (p.strided_a or p.direct_m1_wo_a_inputs or p.fused_quant or p.b_packed)
                    and torch.cuda.get_device_capability(device_ordinal) == (12, 1)
                ):
                    from b12x._lib.dense_gemm.{_MODULE} import _get_compiled_dense_gemm as build
                else:
                    from b12x._lib.dense_gemm.glimmer_compile import _get_compiled_dense_gemm as build''')


def _packed_guard_source():
    return f'''def _use_glimmer_scale_layout(query, config, sm_count, capability):
    shape = (query.in_features, query.out_features)
    return (
        sm_count == 48 and capability == (12, 1) and query.recipe == "nvfp4"
        and query.num_tokens == query.expected_m == {ROWS}
        and query.in_features == query.padded_in_features
        and config.mode == "quantized"
        and (
            (shape == {gb10.GATE!r} and query.source_activation == "identity" and not config.fuse_swiglu)
            or (shape == {gb10.DOWN!r} and query.source_activation == "swiglu_bf16" and config.fuse_swiglu)
        )
    )


'''


def _packed_dispatch(text):
    anchor = '@program_cache(scope="preparation", context_key=_packed_pdl_key)\ndef compile_packed('
    text = _replace(text, anchor, _packed_guard_source() + anchor)
    return _replace(text, '''            _module__lib_dense_gemm_preparation._compile_dense_lowering(
                dense_payload, ordinal
            )''', '''            _module__lib_dense_gemm_preparation._compile_dense_lowering(
                dense_payload, ordinal,
                glimmer_scale_layout=_use_glimmer_scale_layout(query, config, sm_count, capability),
            )''')


def build(site: Path, stage: Path):
    """Stage verify plus a separately keyed kernel for its exact two M16 MLPs."""
    depth.build('verify', site, stage)
    overlay = stage / 'b12x'
    dense = overlay / _DENSE
    (dense / f'{_MODULE}.py').write_text(_compiler((dense / 'glimmer_compile.py').read_text()))
    preparation = dense / 'preparation.py'
    preparation.write_text(_dense_dispatch(preparation.read_text()))

    source = site / 'flashinfer/experimental/b12x'
    # Select by the packed activation contract as well as the dense tactic;
    # dense metadata alone cannot distinguish fused SwiGLU from identity.
    for package in (_PACKED.parent, _PACKED):
        (overlay / package).mkdir()
        original = source / package
        (overlay / package / '__init__.py').write_text((original / '__init__.py').read_text()
                                                       + f'\n__path__.append({str(original)!r})\n')
    packed_source = source / _PACKED / '_preparation.py'
    (overlay / _PACKED / packed_source.name).write_text(_packed_dispatch(packed_source.read_text()))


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

    prepared = prepare_default(plan.request(
        name='glimmer.scale_layout',
        prepare_call=lambda state: PreparedCall(run=launch(state, outputs['candidate'])),
    ))
    candidate = prepared.state
    if plan.selection.config != config:
        raise RuntimeError('b12x did not bind the verify projection tactic')
    # Keep the same quantizer, weight scales, and scratch address. Only bind a
    # different GEMM launcher for verify; neither compilation needs a mutable switch.
    dense = candidate.dense
    original = _compile_dense_lowering(dense.lowering.to_dict(), source.device.index)['gemm']
    load_programs(original)
    control = replace(candidate, dense=replace(dense, gemm=original), programs={**candidate.programs, 'gemm': original})
    calls = {}
    for name, state, program in (('control', control, 'gemm.dense'), ('candidate', candidate, PROGRAM)):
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
        raise RuntimeError('scale layout unexpectedly shares the verify CuTe key')
    return calls


def _stage_budget(shape):
    """Model the pinned M16 stage policy, not a runtime pipeline counter."""
    import cutlass.utils as utils

    config = gb10.config(shape, gb10.OCCUPANCY[shape])
    m, n, k = config['tile_m'], config['tile_n'], config['tile_k']
    # Full BF16 epilogue: a half tile is smaller than the M16 MMA atom.
    capacity = utils.get_smem_capacity_in_bytes('sm_120')
    usable = capacity // config['target_occupancy'] - 1024 - 1024 - 2 * m * n
    data = (m + n) * k // 2
    sfa, sfb = m * k // 16, n * k // 16
    cache = m * shape[0] // 16
    return dict(usable_bytes=usable, candidate_cache_bytes=cache, estimated_ab_stages={
        'control': min(4, usable // (data + sfa + sfb)),
        'candidate': min(4, (usable - cache) // (data + sfb)),
    })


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
                fused_swiglu=fuse, stage_budget=_stage_budget(shape), precision=precision,
                latency=latency, median_change_pct=100 * (new / old - 1),
                dispatch={name: [call[2] for call in execution[1]] for name, execution in executions.items()})


def study(snapshot, trials=21):
    """Compare verify and the CTA scale cache in a staged gpu_config worker."""
    import torch
    from b12x._lib.dense_gemm import preparation
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader, ModelConfig, PREFIX
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint

    if preparation.__file__ is None or not Path(preparation.__file__).with_name(f'{_MODULE}.py').is_file():
        raise RuntimeError('stage the scale layout before importing b12x')
    if type(trials) is not int or trials < 1:
        raise ValueError('the scale-layout study requires at least one timing trial')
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
