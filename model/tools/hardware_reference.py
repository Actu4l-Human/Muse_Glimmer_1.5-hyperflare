# SPDX-License-Identifier: Apache-2.0
"""Independent one-token Transformers orchestration with pinned b12x projection arithmetic."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from statistics import median
from time import perf_counter

from parity_trace import compare_vectors, reference_layer, summarize_components


_PREFILL_ROWS = 128
_TIMED_LAUNCHES = 3
_LAYER_GROUPS = (
    ('qkv_gate', 'self_attn', ('q_proj', 'k_proj', 'v_proj', 'gate_proj'), False),
    ('attention_output', 'self_attn', ('o_proj',), False),
    ('mlp_gate_up', 'mlp', ('gate_proj', 'up_proj'), True),
    ('mlp_down', 'mlp', ('down_proj',), True),
)


def _join_weights(parts, *, activation_scaled, row_alignment):
    """Join checkpoint rows without changing nibbles/scales; pad as the TP1 loader does."""
    import torch

    first = parts[0]
    gain, activation = first.weight_scale_2, first.input_scale
    if (activation is not None) != activation_scaled or any(
        not torch.equal(part.weight_scale_2.reshape(()), gain.reshape(()))
        or (part.input_scale is None) != (activation is None)
        or (activation is not None and not torch.equal(part.input_scale.reshape(()), activation.reshape(())))
        for part in parts[1:]
    ):
        raise ValueError('NVFP4 projection group does not share the expected checkpoint calibration')
    logical_k = first.packed.shape[1] * 2
    padded_k = (logical_k + 127) // 128 * 128
    rows = sum(part.packed.shape[0] for part in parts)
    padded_n = (rows + row_alignment - 1) // row_alignment * row_alignment
    if len(parts) == 1 and rows == padded_n and logical_k == padded_k:
        return first.packed, first.scales, logical_k
    # FP8 tensor slicing/copy support varies; operate on the exact stored bytes.
    packed = first.packed.new_empty((padded_n, padded_k // 2))
    scales = first.packed.new_empty((padded_n, padded_k // 16))
    if padded_n != rows:
        packed[rows:].zero_()
        scales[rows:].zero_()
    if padded_k != logical_k:
        packed[:rows, logical_k // 2:].zero_()
        scales[:rows, logical_k // 16:].zero_()
    start = 0
    for part in parts:
        end = start + part.packed.shape[0]
        packed[start:end, :logical_k // 2].copy_(part.packed)
        scales[start:end, :logical_k // 16].copy_(part.scales.view(torch.uint8))
        start = end
    return packed, scales.view(torch.float8_e4m3fn), logical_k


def _activation_row(workspace, scale_start, logical_k, padded_k, dequant_scale):
    """Decode row zero from the bytes the actual b12x GEMM just consumed."""
    import torch
    from hyperflare_recipes.reference.qwen38_quant import decode_nvfp4

    # F8_128x4: at m=0, the four scales in each K tile are the first
    # four bytes of its 512-byte tile. Skip both the other M rows and K padding.
    tiles = (padded_k + 63) // 64
    block_bytes = workspace[scale_start:scale_start + tiles * 512].view(tiles, 512)
    scales = block_bytes[:, :4].flatten()[:logical_k // 16]
    packed = workspace[:logical_k // 2].view(1, -1)
    return decode_nvfp4(packed, scales.view(torch.float8_e4m3fn).view(1, -1), dequant_scale)[0]


def _describe_plan(plan):
    """Use the materialized launch, not a label inferred solely from an input scale."""
    state = plan.prepared.state
    query, config = state.query, state.config
    if config.mode == 'quantized' and query.recipe == 'nvfp4':
        kernel = 'b12x_triton_nvfp4_pack_and_dense_blockscaled_gemm'
    elif config.mode == 'a16' and query.recipe == 'nvfp4':
        kernel = ('b12x_nvfp4_tc_gemv' if config.a16_backend == 'tc_gemv'
                  else 'b12x_nvfp4_w4a16_dense_gemm')
    else:
        raise ValueError(f'unexpected SM121 Glimmer projection: {query.recipe}/{config.mode}')
    payload = plan.contract.encode_query(query)
    payload['codegen'] = query.codegen.to_dict()
    return {
        'kernel': kernel,
        'query': payload,
        'config': config.to_dict(),
        'dense_lowering': None if state.dense is None else state.dense.lowering.to_dict(),
        'scratch_bytes': state.required_workspace,
    }


def runtime_projection_plans(decoder):
    """Read metadata only: these plans/weights/results never enter the reference forward."""
    plans = {}
    for i, layer in enumerate(decoder.layers):
        attn, mlp = layer.self_attn, layer.mlp
        for name, projection in (('qkv_gate', attn.projection), ('attention_output', attn.output_projection),
                                 ('mlp_gate_up', mlp.gate_up), ('mlp_down', mlp.down_proj)):
            plans[i, name] = _describe_plan(projection.plan)
    plans[None, 'lm_head'] = _describe_plan(decoder.head.projection.plan)
    return plans


class _NativeProjections:
    def __init__(self, session):
        self.session = session
        self.executions = {}
        self.launches = {}
        self.measure = True
        self.timing = defaultdict(list)
        self.same_input = []
        self.qdq = {'micro': [], 'flashinfer': []}

    def _run(self, values, parts, *, layer, component, activation_scaled, rows, row_alignment):
        import torch
        from b12x.gemm import blockscaled
        from b12x.preparation import PreparedCall
        from b12x.quantization import swizzle_block_scale

        packed, scales, logical_k = _join_weights(parts, activation_scaled=activation_scaled,
                                                  row_alignment=row_alignment)
        gain, activation = parts[0].weight_scale_2, parts[0].input_scale
        # The target loader reciprocates the stored FP32 scale on CPU, then stages it.
        reciprocal = None if activation is None else activation.cpu().reciprocal().to(values.device)
        weight = replace(blockscaled.pack_weight(
            packed, swizzle_block_scale(scales), recipe='nvfp4', global_scale=gain,
            global_scale_kind='multiplier', activation_global_scale=reciprocal), in_features=logical_k)
        flat = values.view(1, logical_k)
        geometry = rows, logical_k, weight.padded_in_features, weight.out_features, activation_scaled
        if geometry not in self.executions:
            source = flat if rows == 1 else flat.new_zeros((rows, logical_k))
            output = flat.new_empty((rows, weight.out_features))
            mode = 'quantized' if activation_scaled else 'a16'
            query = blockscaled.query_from_call(source, weight, out=output, activation_mode=mode,
                                               expected_m=rows, allow_bf16_atomic_reduction=True)
            plan = blockscaled.plan(replace(query, workspace_form='provided', workspace_nbytes=None))

            workspace = None

            def bind(state):
                nonlocal workspace
                workspace = torch.empty(state.required_workspace, dtype=torch.uint8, device=values.device)
                payload, scale_mma, multiplier, _ = blockscaled.weight_parts(weight)
                return PreparedCall(run=lambda: state.run(source, payload, scale_mma, multiplier, out=output,
                                                          workspace=workspace, activation_scale=reciprocal))

            self.session.prepare((plan.request(name=f'hardware_reference.{component}', prepare_call=bind),))
            state = plan.prepared.state
            if state.config.mode != mode:
                raise RuntimeError(f'{component}: native plan did not select {mode} arithmetic')
            self.executions[geometry] = (plan, source if rows != 1 else None, output, workspace, _describe_plan(plan))
        plan, staged, output, workspace, desc = self.executions[geometry]
        self.launches[layer, component] = desc
        if staged is not None:
            staged[:1].copy_(flat)
        source = flat if staged is None else staged

        def launch():
            blockscaled.mm(source, weight, out=output, plan=plan, workspace=workspace)

        # The paired norm-shape replay needs the same projections but no
        # duplicate timings, micro-reference comparisons or QDQ measurements.
        width = sum(part.packed.shape[0] for part in parts)
        launch()
        if not self.measure:
            return output[:1, :width].clone()
        # CUDA-event intervals contain only the warmed native launch.
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                  for _ in range(_TIMED_LAUNCHES)]
        for start, end in events:
            start.record()
            launch()
            end.record()
        self.timing[component].append((layer, events))
        if activation_scaled:
            state = plan.prepared.state
            # The packed state leaves E2M1 payload and swizzled scales in scratch.
            # Restore physical units with the quantizer's FP32 1/g, not the stored scale.
            qdq = _activation_row(workspace, state.offsets[0], logical_k, weight.padded_in_features,
                                  reciprocal.reciprocal())
            self._compare_qdq(layer, component, flat[0], qdq, activation)
        return output[:1, :width].clone()

    def _compare_qdq(self, layer, component, values, candidate, input_scale):
        from hyperflare_recipes.reference.qwen38_quant import _nvfp4_activation_unscaled

        native = candidate.cpu()
        scale = input_scale.reshape(())
        for math in self.qdq:
            expected = _nvfp4_activation_unscaled(values, scale, scale_math=math) * scale
            self.qdq[math].append({'layer_index_0_based': layer, 'component': component,
                                   'checkpoint_input_scale': scale.item(),
                                   **compare_vectors(native, expected.cpu())})

    def group(self, values, parts, *, layer, component, names, activation_scaled, rows, row_alignment=1):
        import torch
        from hyperflare_recipes.reference.qwen38_quant import nvfp4_linear_reference

        raw = self._run(values, parts, layer=layer, component=component, activation_scaled=activation_scaled,
                        rows=rows, row_alignment=row_alignment)
        widths = tuple(part.packed.shape[0] for part in parts)
        results = raw.view(*values.shape[:-1], -1).split(widths, dim=-1)
        if not self.measure:
            return results
        for part, result, name in zip(parts, results, names, strict=True):
            if component == 'lm_head':
                # Native uses the full N in one launch. Bound only the independent FP32 math memory.
                chunks = []
                for start in range(0, part.packed.shape[0], 4096):
                    extent = slice(start, start + 4096)
                    block = replace(part, packed=part.packed[extent], scales=part.scales[extent])
                    chunks.append(nvfp4_linear_reference(values, block).bfloat16().flatten().cpu())
                expected = torch.cat(chunks)
            else:
                expected = nvfp4_linear_reference(values, part).bfloat16().flatten().cpu()
            self.same_input.append({'layer_index_0_based': layer, 'component': name,
                                    **compare_vectors(result.flatten().cpu(), expected)})
        return results

    def report(self, runtime, minimum_cosine):
        import torch

        torch.cuda.synchronize(self.session.device.ordinal)
        timing = {}
        for component, trials in self.timing.items():
            calls = [(layer, [start.elapsed_time(end) for start, end in events]) for layer, events in trials]
            instances = [{'layer_index_0_based': layer, 'median_ms': median(ms)} for layer, ms in calls]
            timing[component] = {'projection_instances': len(instances),
                                 'median_across_launches_ms': median(ms for _, group in calls for ms in group),
                                 'sum_of_instance_medians_ms': sum(row['median_ms'] for row in instances),
                                 'instances': instances}
        return {
            'sequence_rows': 1, 'layer_projection_rows': _PREFILL_ROWS, 'head_projection_rows': 1,
            'orchestration': 'independent_checkpoint_reads_and_transformers_eager_text_forward',
            'shared_with_runtime': 'b12x_native_projection_implementations_not_weights_buffers_or_outputs',
            'remaining_differences': (
                'Transformers embedding decode/norm, RMS/QK norms, RoPE, eager attention, gating, SwiGLU '
                'and residuals are not replaced by runtime stages. No paged KV or runtime request state is used.'),
            'centered_norm_shape_control': (
                'All three forwards use 128-row native decoder projections and one real token. Centered '
                'norms use a single row, [128, hidden_size] padding with row zero selected, or a fixed '
                'FP32 addition tree. Q/K, embedding and final norms are unchanged. Timings and same-input '
                'comparisons use the native single-row norm path only.'),
            'runtime_launches': _launch_comparison(self.launches, runtime),
            'same_input_bf16_projection_native_vs_pinned_micro': summarize_components(self.same_input, minimum_cosine),
            'same_input_qdq_scope': (
                'one physical-scale row per scaled native call; fused gate and up share one activation pack. '
                'Native bytes are decoded with 1/round_fp32(1/checkpoint_input_scale); '
                'pinned math uses its original checkpoint-scale convention.'),
            'same_input_nvfp4_qdq_native_vs_pinned_math': {
                name: summarize_components(rows, minimum_cosine) for name, rows in self.qdq.items()},
            'native_projection_cuda_events': {
                'timed_launches_per_instance': _TIMED_LAUNCHES, 'untimed_warmup_per_instance': 1,
                'scope': 'same_stream_eager_call_including_w4a4_pack_excluding_setup_io_math_and_trace_not_token_latency',
                'components': timing,
                'sum_of_instance_medians_ms': sum(row['sum_of_instance_medians_ms'] for row in timing.values()),
            },
        }


def _launch_comparison(native, runtime):
    descriptions = []
    for key, candidate in native.items():
        layer, component = key
        actual = runtime.get(key)
        for row in descriptions:
            if (component, candidate, actual) == (row['component'], row['reference'], row['runtime']):
                row['layer_indices_0_based'].append(layer)
                break
        else:
            descriptions.append({'component': component, 'layer_indices_0_based': [layer],
                                 'reference': candidate, 'runtime': actual,
                                 'matches_runtime_plan_metadata': actual is not None and candidate == actual})
    return descriptions


@contextmanager
def stable_norms():
    """Replace only Glimmer's four centered norms in this isolated eager replay."""
    from unittest.mock import patch
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextCenteredRMSNorm
    from norm_study import stable_centered_rms_norm

    def forward(module, values):
        return stable_centered_rms_norm(values, module.weight, module.eps)

    with patch.object(MuseGlimmerTextCenteredRMSNorm, 'forward', forward):
        yield


def first_token(snapshot, token, device, tape, padded_tape, stable_tape, runtime_plans, minimum_cosine):
    """Read checkpoint weights afresh, with no Hyperflare model alive or runtime tensors as inputs."""
    import json
    import torch
    from b12x.preparation import PreparationSession, autotune_effort
    from hyperflare_recipes.reference.muse_spark import CheckpointReader
    from hyperflare_recipes.reference.qwen38_quant import decode_nvfp4, read_nvfp4_projection
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding,
    )

    from norm_study import CenteredNormStudy

    start = perf_counter()
    study = CenteredNormStudy(padded_rows=_PREFILL_ROWS)
    reader = CheckpointReader(inspect_indexed_checkpoint(snapshot), device)
    cfg = MuseGlimmerConfig.from_dict(json.loads((snapshot / 'config.json').read_text())).text_config
    cfg._attn_implementation = 'eager'
    prefix = 'model.language_model'
    embed = prefix + '.embed_tokens'
    extent = slice(token, token + 1)
    inputs = decode_nvfp4(reader.read(embed + '.weight', extent), reader.read(embed + '.weight_scale', extent),
                          reader.read(embed + '.weight_scale_2')).bfloat16()[None]
    hidden = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(inputs)
    padded_hidden = stable_hidden = hidden
    for target in (tape, padded_tape, stable_tape):
        target.record(None, 'embedding', inputs[0, 0])
        target.record(None, 'embedding_norm', hidden[0, 0])
    pos = torch.zeros((1, 1), dtype=torch.long, device=device)
    rotary = MuseGlimmerTextRotaryEmbedding(cfg).to(device)(hidden, pos)
    kwargs = dict(config=cfg, inputs_embeds=hidden, attention_mask=None, past_key_values=None, position_ids=pos)
    masks = {'full_attention': create_causal_mask(**kwargs),
             'sliding_attention': create_sliding_window_causal_mask(**kwargs)}

    norm_input = hidden.new_zeros((_PREFILL_ROWS, cfg.hidden_size))

    class PaddedNorm(torch.nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, values):
            norm_input[0].copy_(values[0, 0])
            return self.module(norm_input)[:1].view_as(values)

    class Projection(torch.nn.Module):
        def __init__(self, group, index):
            super().__init__()
            self.group, self.index = group, index

        def forward(self, values):
            return self.group(values)[self.index]

    def make_group(index, component, names, scaled):
        parts = tuple(read_nvfp4_projection(reader, f'{prefix}.layers.{index}.{name}') for name in names)
        source = result = None

        def project(values):
            nonlocal source, result
            # Transformers calls each member on the identical Tensor object.
            if values is not source:
                result = native.group(values, parts, layer=index, component=component, names=names,
                                      activation_scaled=scaled, rows=_PREFILL_ROWS)
                source = values
            return result

        return project

    with autotune_effort('off'), PreparationSession(device=device, autotune=False, compile_workers=0, prime=False) as session:
        native = _NativeProjections(session)
        for i, layer_type in enumerate(cfg.layer_types):
            with torch.device('meta'):
                layer = MuseGlimmerTextDecoderLayer(cfg, i)
            for component, owner, members, scaled in _LAYER_GROUPS:
                group = make_group(i, component, tuple(f'{owner}.{name}' for name in members), scaled)
                module = getattr(layer, owner)
                for j, name in enumerate(members):
                    setattr(module, name, Projection(group, j))
            reader.install(layer, f'{prefix}.layers.{i}')
            layer.eval()
            options = dict(attention_mask=masks[layer_type], position_ids=pos,
                           position_embeddings=rotary if cfg.layer_rope_theta[i] else None)
            names = ('input_layernorm', 'post_attention_layernorm',
                     'pre_feedforward_layernorm', 'post_feedforward_layernorm')
            native.measure = True
            with ExitStack() as hooks, reference_layer(tape, layer, i):
                for name in names:
                    def observe(module, inputs, output, key=name):
                        study.observe(i, key, inputs[0], module.weight, module.eps, native_output=output)
                    hooks.callback(getattr(layer, name).register_forward_hook(observe).remove)
                hidden = layer(hidden, **options)
            native.measure = False
            with stable_norms(), reference_layer(stable_tape, layer, i):
                stable_hidden = layer(stable_hidden, **options)
            for name in names:
                setattr(layer, name, PaddedNorm(getattr(layer, name)))
            with reference_layer(padded_tape, layer, i):
                padded_hidden = layer(padded_hidden, **options)
            del layer, module, group
        norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.weight = torch.nn.Parameter(reader.read(prefix + '.norm.weight'), requires_grad=False)
        head = read_nvfp4_projection(reader, 'lm_head')

        def finish(values, target, *, measure):
            native.measure = measure
            normalized = norm(values[0]).contiguous()
            target.record(None, 'final_norm', normalized[0])
            raw, = native.group(normalized, (head,), layer=None, component='lm_head', names=('lm_head',),
                                activation_scaled=False, rows=1, row_alignment=64)
            return (torch.tanh(raw[0, :cfg.vocab_size] * cfg.output_multiplier / cfg.final_logit_softcapping)
                    * cfg.final_logit_softcapping).float().cpu()

        logits = finish(hidden, tape, measure=True)
        padded_logits = finish(padded_hidden, padded_tape, measure=False)
        stable_logits = finish(stable_hidden, stable_tape, measure=False)
        report = native.report(runtime_plans, minimum_cosine)
        report['centered_norms'] = study.report()
    report['diagnostic_wall_seconds_including_checkpoint_plan_preparation_and_comparisons'] = perf_counter() - start
    return logits, padded_logits, stable_logits, report
