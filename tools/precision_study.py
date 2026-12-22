# SPDX-License-Identifier: Apache-2.0
"""Offline first-position Glimmer NVFP4 packing and accumulation diagnostic."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import bootstrap
from checkpoint import MODEL_ID, TARGET, verified_view
from precision_study_math import (
    Activation, activation_differences, bf16_rne, dequantize, fp64_dots, independent_linear,
    native_activation, quantize, staged_alpha, staged_mlp,
)
from receipts import write_receipt


_HEAD_TILE = 4096
_NATIVE_ROWS = 128
_NATIVE_REPEATS = 3
_PROBE = 'The capital of France is'


@dataclass(frozen=True)
class NativeRow:
    layer: int | None
    group: str
    names: tuple
    source: object
    result: object
    activation: Activation | None
    alpha: object
    input_reciprocal: object
    geometry: object | None


@contextmanager
def _capture_projections(decoder, records):
    """Copy invocation-local scratch before it is reused, without altering the launch."""
    import torch
    from hardware_reference import _LAYER_GROUPS
    from w4a16_reference import Geometry

    def hook(projection, layer, group, names, scaled):
        state = projection.plan.prepared.state
        query, config = state.query, state.config
        if (query.recipe != 'nvfp4' or query.global_scale_kind != 'multiplier'
                or config.mode != ('quantized' if scaled else 'a16') or config.fuse_swiglu):
            raise RuntimeError(f'unexpected native projection lowering: {group}')
        original = projection.run_into
        reciprocal = projection.activation_scale.cpu() if scaled else None
        geometry = None if scaled else Geometry.from_prepared(state)

        def capture(source, output, workspace, **kwargs):
            result = original(source, output, workspace, **kwargs)
            expected_rows = 1 if layer is None else _NATIVE_ROWS
            if (source.shape != (expected_rows, query.in_features) or source.dtype != torch.bfloat16
                    or result.shape != (expected_rows, query.out_features) or result.dtype != torch.bfloat16
                    or (geometry is not None and (geometry.rows != expected_rows or projection.bias is not None))):
                raise RuntimeError(f'unexpected native projection shape or dtype: {group}')
            activation = None
            alpha = None
            if scaled:
                scale_start, alpha_start, *_ = state.offsets
                row = native_activation(workspace, scale_start, query.in_features, query.padded_in_features)
                activation = Activation(row.packed.cpu(), row.scales.cpu())
                alpha = workspace[alpha_start:alpha_start + 4].view(torch.float32).cpu()
            records.append(NativeRow(layer, group, names, source[0].cpu(), result[0].cpu(),
                                     activation, alpha, reciprocal, geometry))
            return result

        return patch.object(projection, 'run_into', capture)

    if decoder.weights.shard.world_size != 1:
        raise RuntimeError('precision study requires the TP1 Glimmer target')
    targets = {'qkv_gate': ('self_attn', 'projection'), 'attention_output': ('self_attn', 'output_projection'),
               'mlp_gate_up': ('mlp', 'gate_up'), 'mlp_down': ('mlp', 'down_proj')}
    with ExitStack() as stack:
        for i, layer in enumerate(decoder.layers):
            for group, owner, members, scaled in _LAYER_GROUPS:
                module, projection = targets[group]
                if module != owner:
                    raise RuntimeError(f'unexpected Glimmer projection owner: {group}')
                stack.enter_context(hook(getattr(getattr(layer, module), projection), i, group,
                                         tuple(f'{owner}.{member}' for member in members), scaled))
        stack.enter_context(hook(decoder.head.projection, None, 'lm_head', ('lm_head',), False))
        yield
    if len(records) != len(decoder.layers) * len(_LAYER_GROUPS) + 1:
        raise RuntimeError('incomplete first-row native projection coverage')


def _native(snapshot, config, tokens):
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig, RECIPE, prepare
    from numerical import observe

    params = replace(RECIPE.parameters, speculation=None, max_concurrency=2, prefill_chunk=_NATIVE_ROWS,
                     autotune_effort='off', compiled_forwards=False, compile_workers=2)
    options = PreparationConfig(parameters=params, context=65536, snapshot_budget_bytes=256 << 20,
                                kernel_cache=config.directory('kernel_cache'), headroom_bytes=10 << 30,
                                kv_cache_dtype='bf16')
    timing = {}
    start = perf_counter()
    with prepare(snapshot, options) as model:
        timing['prepare_wall_seconds'] = perf_counter() - start

        def run():
            return observe(model, tokens, ('prefill128', 0, 1), ())[0]

        run()  # Untimed warmup of this exact first-position prefill.
        samples, warmed = [], []
        for _ in range(_NATIVE_REPEATS):
            start = perf_counter()
            result = run()
            samples.append(perf_counter() - start)
            warmed.append(result)
        timing['warmed_first_position_observe_wall_seconds'] = {
            'samples': samples, 'median': median(samples), 'min': min(samples), 'max': max(samples)}
        records = []
        forwards = next(resource for resource in model.resources if isinstance(resource, dict) and 'prefill128' in resource)
        start = perf_counter()
        with _capture_projections(forwards['prefill128'].decoder, records):
            captured = run()
        timing['instrumented_observe_wall_seconds'] = perf_counter() - start
        del forwards
    # Report differences if the instrumented trajectory changed; the strict
    # logits observation remains from the uninstrumented forward.
    repeatability = [_score(result, captured) for result in warmed]
    return warmed[-1], records, timing, repeatability


def _activation_inputs(record, values, part):
    import torch
    from hyperflare_recipes.reference.qwen38_quant import _nvfp4_activation_unscaled
    from parity_trace import compare_vectors

    if record.activation is None:
        if part.input_scale is not None:
            raise RuntimeError(f'unexpected activation calibration on {record.group}')
        return values.double()[None], None
    if part.input_scale is None:
        raise RuntimeError(f'missing activation calibration on {record.group}')
    activation = Activation(record.activation.packed.to(values.device), record.activation.scales.to(values.device))
    ideal, staged = quantize(values, part.input_scale), quantize(values, part.input_scale, staged=True)
    native_unscaled, ideal_unscaled, staged_unscaled = (dequantize(row) for row in (activation, ideal, staged))
    pinned_unscaled = _nvfp4_activation_unscaled(values, part.input_scale).double()
    d = part.input_scale.reshape(()).double()
    native_g = record.input_reciprocal.reshape(()).to(values.device)
    kernel_d = native_g.double().reciprocal().float().double()
    comparisons = {}
    for name, pack, physical in (
        ('ideal', ideal, ideal_unscaled * d), ('staged_fp32', staged, staged_unscaled * kernel_d),
        ('pinned_micro', None, pinned_unscaled * d),
    ):
        comparisons[name] = {
            'native_vs_reference_qdq': compare_vectors(native_unscaled * kernel_d, physical),
            'reference_qdq_vs_source': compare_vectors(physical, values),
        }
        if pack is not None:
            comparisons[name]['native_vs_reference_bytes'] = activation_differences(activation, pack)
    comparisons['native_qdq_vs_source'] = compare_vectors(native_unscaled * kernel_d, values)
    rows = torch.stack((native_unscaled, ideal_unscaled, staged_unscaled, pinned_unscaled))
    return rows, comparisons


def _score(first, second):
    from parity_trace import compare_vectors

    return compare_vectors(first.flatten(), second.flatten())


def _same_input(snapshot, records, device):
    """Hold each actual runtime BF16 source fixed; read checkpoint weights independently."""
    import torch
    from hyperflare_recipes.reference.muse_spark import CheckpointReader
    from hyperflare_recipes.reference.qwen38_quant import Nvfp4Projection, nvfp4_linear_reference, read_nvfp4_projection
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from w4a16_reference import projection

    reader = CheckpointReader(inspect_indexed_checkpoint(snapshot), device)
    packing, projections = [], []
    for record in records:
        values = record.source.to(device)
        is_head = record.layer is None
        if is_head:
            gain = reader.read('lm_head.weight_scale_2')
            n = reader.manifest.tensors['lm_head.weight'].shape[0]

            def head_blocks():
                for start in range(0, n, _HEAD_TILE):
                    extent = slice(start, min(start + _HEAD_TILE, n))
                    yield Nvfp4Projection(reader.read('lm_head.weight', extent),
                                          reader.read('lm_head.weight_scale', extent), gain, None)

            parts = ((name, head_blocks()) for name in record.names)
        else:
            prefix = f'model.language_model.layers.{record.layer}'
            parts = ((name, (read_nvfp4_projection(reader, f'{prefix}.{name}'),)) for name in record.names)
        offset = 0
        rows = None
        for name, blocks in parts:
            component_start = offset
            chunks = {}
            for part in blocks:
                if rows is None:
                    rows, comparison = _activation_inputs(record, values, part)
                    input_scale = part.input_scale
                    if comparison is not None:
                        packing.append({'layer_index_0_based': record.layer, 'group': record.group, **comparison})
                elif (part.input_scale is None) != (input_scale is None) or (
                    input_scale is not None and not torch.equal(part.input_scale.reshape(()), input_scale.reshape(()))
                ):
                    raise RuntimeError(f'checkpoint activation calibration differs within {record.group}')
                dots = fp64_dots(rows, part.packed, part.scales.view(torch.uint8))
                width = part.packed.shape[0]
                native = record.result[offset:offset + width].to(device)
                offset += width
                weight_gain = part.weight_scale_2.reshape(())
                if input_scale is None:
                    native_dot = pinned_dot = ideal_dot = dots[0]
                    native_alpha = pinned_alpha = ideal_alpha = weight_gain.double()
                    for key, row in projection(values, part.packed, part.scales, weight_gain,
                                               record.geometry, compare=True).items():
                        chunks.setdefault(key, []).append(row)
                else:
                    native_dot, ideal_dot, staged_dot, pinned_dot = dots.unbind(0)
                    native_alpha = record.alpha.reshape(()).to(device).double()
                    pinned_alpha = (weight_gain / input_scale.reshape(()).reciprocal()).double()
                    ideal_alpha = weight_gain.double() * input_scale.reshape(()).double()
                    for key, row in (
                        ('fp64_ideal_pack_native_alpha', ideal_dot * native_alpha),
                        ('fp64_staged_pack_native_alpha', staged_dot * native_alpha),
                        ('staged_pack_fp32_epilogue', staged_dot.float() * staged_alpha(weight_gain, input_scale)),
                        ('fp64_pinned_pack_native_alpha', pinned_dot * native_alpha),
                    ):
                        chunks.setdefault(key, []).append(row)
                for key, row in (
                    ('native', native),
                    ('fp64_native_pack_native_alpha', native_dot * native_alpha),
                    ('fp64_native_pack_fp32_epilogue', native_dot.float() * native_alpha.float()),
                    ('fp64_pinned_pack_pinned_alpha', pinned_dot * pinned_alpha),
                    ('fp64_ideal_pack_ideal_alpha', ideal_dot * ideal_alpha),
                    ('pinned', nvfp4_linear_reference(values, part)),
                ):
                    chunks.setdefault(key, []).append(row)
            metrics = _paired_projection_metrics({key: torch.cat(values) if len(values) > 1 else values[0]
                                                  for key, values in chunks.items()})
            projections.append({'layer_index_0_based': record.layer, 'component': name,
                                'arithmetic': 'w4a16' if input_scale is None else 'w4a4',
                                'output_values': offset - component_start, **metrics})
            if record.geometry is not None:
                projections[-1]['w4a16_geometry'] = asdict(record.geometry)
        if offset != record.result.numel() and not (is_head and 0 <= record.result.numel() - offset < 64):
            raise RuntimeError(f'checkpoint rows do not match native projection width: {record.group}')
    return packing, projections


@dataclass(frozen=True)
class _ReplayProjection:
    name: str
    checkpoint: object
    geometry: object


class _TacticReplay:
    """Associate independently read layer weights with the corresponding launch geometry."""
    def __init__(self, records, read, *, staged=False):
        self.read = read
        self.staged = staged
        self.layers = {f'model.language_model.layers.{record.layer}.{name}': record.geometry
                       for record in records if record.layer is not None and record.geometry is not None
                       for name in record.names}
        self.head = next(record.geometry for record in records if record.layer is None)
        self.head_columns = 0
        self.used = set()

    def read_projection(self, reader, name):
        checkpoint = self.read(reader, name)
        if checkpoint.input_scale is not None:
            return checkpoint
        if name not in self.layers:
            raise RuntimeError(f'missing native W4A16 geometry for reference layer: {name}')
        return _ReplayProjection(name, checkpoint, self.layers[name])

    def linear(self, values, part, *, quant_scale_math='micro'):
        from w4a16_reference import MODEL, projection

        if quant_scale_math != 'micro' or values.numel() != values.shape[-1]:
            raise ValueError('tactic replay requires the one-row micro reference plan')
        if isinstance(part, _ReplayProjection):
            checkpoint, geometry = part.checkpoint, part.geometry
        elif part.input_scale is not None:
            return staged_mlp(values, part) if self.staged else independent_linear(values, part)
        else:
            # numerical.reference constructs the streamed head blocks directly.
            checkpoint, geometry = part, self.head
        output = projection(values, checkpoint.packed, checkpoint.scales, checkpoint.weight_scale_2.reshape(()),
                            geometry, compare=False)[MODEL].view(*values.shape[:-1], -1)
        if isinstance(part, _ReplayProjection):
            self.used.add(part.name)
        else:
            self.head_columns += part.packed.shape[0]
        return output

    def check_coverage(self):
        if self.used != self.layers.keys() or not 0 <= self.head.n - self.head_columns < 64:
            raise RuntimeError('incomplete independent W4A16 first-position replay')


@contextmanager
def _padded_centered_norms():
    """Change only the reduction shape of centered norms, never the causal sequence."""
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextCenteredRMSNorm

    forward = MuseGlimmerTextCenteredRMSNorm.forward
    scratch = None

    def padded(module, values):
        nonlocal scratch
        if scratch is None:
            scratch = values.new_zeros((_NATIVE_ROWS, values.shape[-1]))
        scratch[0].copy_(values.view(-1))
        return forward(module, scratch)[:1].view_as(values)

    with patch.object(MuseGlimmerTextCenteredRMSNorm, 'forward', padded):
        yield


def _summarize_metrics(rows, names, identity):
    summary = {}
    for key, path in names.items():
        pairs = []
        for row in rows:
            value = row
            for name in path:
                value = value[name]
            pairs.append((row, value))
        comparable = [(row, value) for row, value in pairs if value.get('finite')]
        changed = [(row, value) for row, value in comparable if value['different_values']]
        summary[key] = {'sites': len(pairs), 'finite_sites': len(comparable), 'different_sites': len(changed),
                        'different_values': sum(value['different_values'] for _, value in changed),
                        'first_different': {name: changed[0][0][name] for name in identity} if changed else None,
                        'max_absolute_error': max((value['max_absolute_error'] for _, value in comparable), default=None)}
    return summary


def _paired_projection_metrics(rows):
    native = rows['native']
    ideal = rows['fp64_ideal_pack_ideal_alpha']
    native_fixed = rows['fp64_native_pack_native_alpha']
    pinned = rows['pinned']
    pinned_fixed = rows['fp64_pinned_pack_pinned_alpha']
    epilogue = rows['fp64_native_pack_fp32_epilogue'].bfloat16()
    old_pair = _score(native, epilogue)
    metrics = {
        'native_bf16_vs_pinned_bf16': _score(native, pinned.bfloat16()),
        'native_bf16_vs_ideal_bf16': _score(native, bf16_rne(ideal)),
        'native_bf16_vs_rounded_fp64_same_pack_and_alpha': _score(native, bf16_rne(native_fixed)),
        'native_bf16_vs_fp64_dot_fp32_epilogue_same_pack_and_alpha': old_pair,
        'pinned_fp32_vs_fp64_same_pack_and_alpha': _score(pinned, pinned_fixed),
        'pinned_bf16_vs_rounded_fp64_same_pack_and_alpha': _score(pinned.bfloat16(), bf16_rne(pinned_fixed)),
    }
    if 'fp64_ideal_pack_native_alpha' in rows:
        ideal_fixed = rows['fp64_ideal_pack_native_alpha']
        metrics['fp64_same_native_alpha_pack_error'] = {
            kind: _score(rows[f'fp64_{kind}_pack_native_alpha'], native_fixed)
            for kind in ('ideal', 'staged', 'pinned')}
        metrics['fp64_same_ideal_pack_alpha_error'] = _score(ideal_fixed, ideal)
        metrics['native_bf16_vs_staged_pack_fp32_epilogue'] = _score(native, rows['staged_pack_fp32_epilogue'].bfloat16())
    else:
        from w4a16_reference import HYPOTHESES

        before = native != epilogue
        changes = {}
        for name in HYPOTHESES:
            candidate = rows[name]
            pair = _score(native, candidate)
            metrics[f'native_bf16_vs_{name}'] = pair
            metrics[f'fp64_dot_fp32_epilogue_vs_{name}'] = _score(epilogue, candidate)
            if pair.get('finite') and old_pair.get('finite'):
                after = native != candidate
                fixed = int((before & ~after).count_nonzero())
                changes[name] = {'fixed': fixed, 'introduced': pair['different_values'] - old_pair['different_values'] + fixed}
        metrics['changes_vs_old_fp64_dot_fp32_epilogue'] = changes
    return metrics


def _w4a16_summary(rows, paths, hypotheses):
    changes = {name: {'comparable_sites': 0, 'fixed': 0, 'introduced': 0} for name in hypotheses}
    for row in rows:
        for name, result in row['changes_vs_old_fp64_dot_fp32_epilogue'].items():
            changes[name]['comparable_sites'] += 1
            changes[name]['fixed'] += result['fixed']
            changes[name]['introduced'] += result['introduced']
    return dict(output_values=sum(row['output_values'] for row in rows),
                metrics=_summarize_metrics(rows, paths, ('layer_index_0_based', 'component')),
                changes_vs_old_fp64_dot_fp32_epilogue=changes)


def _compare_logits(native, pinned, pinned_one, improved, tactic, staged, padded):
    from numerical import compare_logits, MIN_COSINE

    return {'input_position_1_based': 1, 'strict_cosine_threshold': MIN_COSINE,
            'unchanged_strict_position_check': compare_logits('native_prefill/pinned_five_row_micro', 1, native, pinned),
            'diagnostic_only': [
                compare_logits('independent_one_row/native_prefill', 1, improved, native),
                compare_logits('independent_one_row/pinned_five_row_micro', 1, improved, pinned),
                compare_logits('independent_one_row/pinned_one_row_micro', 1, improved, pinned_one),
                compare_logits('pinned_one_row_micro/pinned_five_row_micro', 1, pinned_one, pinned),
                compare_logits('tactic_one_row/native_prefill', 1, tactic, native),
                compare_logits('tactic_one_row/independent_one_row', 1, tactic, improved),
                compare_logits('tactic_one_row/pinned_one_row_micro', 1, tactic, pinned_one),
                compare_logits('tactic_one_row/pinned_five_row_micro', 1, tactic, pinned),
                compare_logits('staged_one_row/native_prefill', 1, staged, native),
                compare_logits('staged_one_row/tactic_one_row', 1, staged, tactic),
                compare_logits('staged_padded_norms/native_prefill', 1, padded, native),
                compare_logits('staged_padded_norms/staged_one_row', 1, padded, staged),
            ]}


def collect(snapshot, config):
    import torch
    from hyperflare_recipes.reference import qwen38_quant
    from numerical import EXECUTION_MODE, reference
    from tokenizers import Tokenizer
    from w4a16_reference import HYPOTHESES, MODEL

    device = torch.device('cuda:0')
    tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
    tokens = tokenizer.encode(_PROBE, add_special_tokens=False).ids
    if len(tokens) != 5:
        raise RuntimeError('precision study requires the pinned five-token probe')
    with torch.no_grad():
        native, records, timing, repeatability = _native(snapshot, config, tokens)
        torch.cuda.empty_cache()
        print('Running same-input NVFP4 attribution', flush=True)
        start = perf_counter()
        packing, projections = _same_input(snapshot, records, device)
        timing['same_input_checkpoint_reads_and_comparison_wall_seconds'] = perf_counter() - start
        replays = {name: _TacticReplay(records, qwen38_quant.read_nvfp4_projection, staged=name != 'tactic')
                   for name in ('tactic', 'staged', 'staged_padded_norms')}
        del records
        print('Running unchanged five-row Transformers reference', flush=True)
        start = perf_counter()
        # The strict short/trace check projects all five observed head rows in
        # one call. Selecting only position one here would change that math.
        pinned = reference(snapshot, tokens, tuple(range(1, len(tokens) + 1)), device)[1]
        timing['pinned_five_row_reference_wall_seconds'] = perf_counter() - start
        print('Running unchanged one-row Transformers reference', flush=True)
        start = perf_counter()
        pinned_one = reference(snapshot, tokens[:1], (1,), device)[1]
        timing['pinned_one_row_reference_wall_seconds'] = perf_counter() - start
        print('Running independent one-row FP64 projection reference', flush=True)
        start = perf_counter()
        # Scope the override to one diagnostic replay. Both the strict baseline
        # and native target already ran unmodified; no external file is changed.
        with patch.object(qwen38_quant, 'nvfp4_linear_reference', independent_linear):
            improved = reference(snapshot, tokens[:1], (1,), device)[1]
        timing['independent_reference_wall_seconds'] = perf_counter() - start
        logits = {}
        for name, replay in replays.items():
            print(f'Running independent one-row W4A16 reference: {name}', flush=True)
            start = perf_counter()
            with ExitStack() as stack:
                stack.enter_context(patch.object(qwen38_quant, 'read_nvfp4_projection', replay.read_projection))
                stack.enter_context(patch.object(qwen38_quant, 'nvfp4_linear_reference', replay.linear))
                if name == 'staged_padded_norms':
                    stack.enter_context(_padded_centered_norms())
                logits[name] = reference(snapshot, tokens[:1], (1,), device)[1]
            replay.check_coverage()
            timing[f'{name}_reference_wall_seconds'] = perf_counter() - start
    packing_summary = _summarize_metrics(packing, {kind: (kind, 'native_vs_reference_qdq')
                                                  for kind in ('pinned_micro', 'ideal', 'staged_fp32')},
                                         ('layer_index_0_based', 'group'))
    for kind in ('ideal', 'staged_fp32'):
        comparisons = [row[kind]['native_vs_reference_bytes'] for row in packing]
        packing_summary[kind]['native_vs_reference_bytes'] = {
            name: sum(row[name] for row in comparisons) for name in (
                'different_e2m1_values', 'e2m1_values', 'different_e4m3_blocks', 'e4m3_blocks')}
    paired_keys = ('native_bf16_vs_pinned_bf16', 'native_bf16_vs_ideal_bf16',
                   'native_bf16_vs_rounded_fp64_same_pack_and_alpha',
                   'native_bf16_vs_fp64_dot_fp32_epilogue_same_pack_and_alpha',
                   'pinned_fp32_vs_fp64_same_pack_and_alpha', 'pinned_bf16_vs_rounded_fp64_same_pack_and_alpha')
    paired_paths = {key: (key,) for key in paired_keys}
    scaled_paths = {f'fp64_same_native_alpha_pack_error_{kind}': ('fp64_same_native_alpha_pack_error', kind)
                    for kind in ('ideal', 'staged', 'pinned')}
    scaled_paths['fp64_same_ideal_pack_alpha_error'] = ('fp64_same_ideal_pack_alpha_error',)
    scaled_paths['native_bf16_vs_staged_pack_fp32_epilogue'] = ('native_bf16_vs_staged_pack_fp32_epilogue',)
    tactic_paths = {key: (key,) for name in HYPOTHESES
                    for key in (f'native_bf16_vs_{name}', f'fp64_dot_fp32_epilogue_vs_{name}')}
    w4a16_rows = [row for row in projections if row['arithmetic'] == 'w4a16']
    w4a16_paths = paired_paths | tactic_paths
    w4a16_summary = _w4a16_summary(w4a16_rows, w4a16_paths, HYPOTHESES)
    projection_summary = {
        'w4a4': _summarize_metrics([row for row in projections if row['arithmetic'] == 'w4a4'],
                                   paired_paths | scaled_paths, ('layer_index_0_based', 'component')),
        'w4a16': w4a16_summary['metrics'],
    }
    by_geometry = {}
    for row in w4a16_rows:
        key = tuple(row['w4a16_geometry'].items())
        by_geometry.setdefault(key, []).append(row)
    geometry_summary = [dict(geometry=dict(key), **_w4a16_summary(rows, w4a16_paths, HYPOTHESES))
                        for key, rows in by_geometry.items()]
    return {'execution_mode': EXECUTION_MODE, 'torch': torch.__version__,
            'cuda_compute_capability': list(torch.cuda.get_device_capability(0)),
            'native_prefill_rows': _NATIVE_ROWS, 'native_warmups': 1,
            'timing_scope': 'Host wall time, including synchronization; observer includes request reset and logits transfer; '
                            'reference timings include weight IO. These are not throughput or token latency comparisons.',
            'timing': timing,
            'logits': _compare_logits(native, pinned, pinned_one, improved, logits['tactic'], logits['staged'],
                                      logits['staged_padded_norms']),
            'staged_padded_norms_vs_native': _score(logits['staged_padded_norms'], native),
            'warmed_native_logits_vs_instrumented': repeatability,
            'same_input': {'packing': packing, 'projections': projections,
                           'packing_summary': packing_summary, 'projection_summary': projection_summary,
                           'w4a16_output_values': w4a16_summary['output_values'],
                           'w4a16_changes_vs_old_fp64_dot_fp32_epilogue':
                               w4a16_summary['changes_vs_old_fp64_dot_fp32_epilogue'],
                           'w4a16_geometry_summary': geometry_summary},
            'attribution_scope': {
                'ideal': 'Checkpoint calibration, exact-boundary FP64 scaling and nearest-even E4M3FN and E2M1; '
                         'FP64 sum of scaled products and single BF16 rounding.',
                'staged_fp32': 'Independent table rounding with the staged FP32 operations of the dense Triton pack.',
                'packing': 'E2M1/E4M3 bytes captured from actual W4A4 GEMM scratch, and activation QDQ in physical units. '
                           'Pinned micro and ideal use checkpoint scale; native and staged use the kernel reciprocal.',
                'sum_and_epilogue': 'Native BF16 vs rounded FP64 holds actual activation bytes and captured alpha fixed. '
                                    'A second control rounds the FP64 dot to FP32, multiplies alpha in FP32, and casts '
                                    'to BF16. Residual error against this control is not explained by that epilogue model; '
                                    'native intermediate accumulators are not observed.',
                'w4a16': {
                    'operands': 'Both stock paths multiply BF16 E2M1 by BF16 E4M3; every finite product is '
                                'exactly representable in BF16. The old W4A16 FP64 baseline already has the same '
                                'BF16 source and decoded weight values. Weight gain is never folded into BF16 weights.',
                    'schedule': 'Actual stock prepared projection metadata, using independently decoded checkpoint '
                                'rows and only row zero of the operand; dense uses contiguous K16, TC-GEMV uses '
                                'two K16 instructions per q with four values per lane quad. CTA/warp and split '
                                'reductions are FP32 in index order. Dense scales each split first; GEMV scales last.',
                    'fp64_tactic_fp32_partials': 'FP64 sum within each logical warp partition, cast to FP32 at its end.',
                    'k16_tactic_rne': 'FP64 sum of BF16 products plus prior accumulator, FP32 nearest-even per K16.',
                    'k16_tactic_rtz': 'The same K16 recurrence with FP32 truncation toward zero.',
                    MODEL: 'Denormalized exact products and prior FP32 accumulator aligned to the largest exponent '
                           'with 25 fractional bits; signed truncation on alignment and FP32 truncation after '
                           'each K16. This published H100/B200-style hypothesis is not a GB10 hardware contract.',
                    'source_for_25bit_hypothesis': 'https://arxiv.org/abs/2512.07004v2',
                    'limits': 'Independent SIMT implementation (no b12x projection or tensor-core MMA). Only the first '
                              'query row is computed, even at M128. No claim for nonfinite/subnormal silicon corner '
                              'semantics, sign-of-zero parity, alternate tactics, or overall serving performance.',
                    'prior_documented_fp64_dot_fp32_epilogue': {
                        'different_values': 951, 'different_sites': 201, 'sites': 261,
                    },
                },
                'logits': 'Independent replays use Transformers and one causal row. Tactic changes only W4A16. '
                          'Staged adds software W4A4 packing, calibration and FP32 epilogue. The last replay also '
                          'pads only centered norm inputs to 128 rows and selects row zero. '
                          'No captured activation or projection result enters any replay. The strict observation '
                          'uses the unchanged five-row decoder and head reference; a pinned one-row control '
                          'separates the effect of reference row geometry.',
            }}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True, help='new path for private aggregate JSON')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--positions', action='store_true', help='compare multiple probes at every prefill position')
    mode.add_argument('--attention-replay', action='store_true', help='isolate multi-token causal attention arithmetic')
    args = parser.parse_args(argv)
    if (Path(sys.prefix).resolve() != (bootstrap.TOOLS / 'exporter/venv').resolve()
            or os.getenv('HF_HUB_OFFLINE') != '1' or os.getenv('TRANSFORMERS_OFFLINE') != '1'):
        parser.error('run scripts/precision.sh for managed offline execution')
    if args.receipt.exists() or args.receipt.is_symlink() or not args.receipt.parent.is_dir():
        parser.error('--receipt requires a new file in an existing directory')
    from gpu_diagnostic import gpu_config
    from service import LaunchError, locked_state, owned_process

    state = Path(os.environ['STATE_DIR'])
    try:
        with locked_state(state), owned_process(state / 'service.json') as active:
            if active:
                parser.error('stop the managed service first')
            snapshot = state / MODEL_ID
            start = perf_counter()
            verified_view(TARGET, Path(os.environ['HF_CACHE']) / 'hub', snapshot,
                          bootstrap.TOOLS / 'exporter/venv/bin/ignition')
            verification_seconds = perf_counter() - start
            with gpu_config(state, 'control') as config:
                if args.attention_replay:
                    import attention_replay
                    suite = 'glimmer-nvfp4-attention-v1'
                    report = attention_replay.collect(snapshot, config)
                elif args.positions:
                    import position_study
                    suite = 'glimmer-nvfp4-positions-v1'
                    report = position_study.collect(snapshot, config)
                else:
                    suite = 'glimmer-nvfp4-precision-v2'
                    report = collect(snapshot, config)
            write_receipt(args.receipt, {
                'suite': suite,
                'checkpoint': TARGET.repo, 'checkpoint_revision': TARGET.revision,
                'checkpoint_verified': True, 'checkpoint_verification_wall_seconds': verification_seconds,
                'hyperflare_version': bootstrap.VERSION, 'recipes_revision': bootstrap.RECIPES,
                'qualification': 'diagnostic_only_does_not_modify_or_replace_the_strict_gate', **report,
            })
    except (LaunchError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'precision study: {error}\n')
    if args.positions or args.attention_replay:
        print(f"Recorded {len(report['probes'])} multi-position probes; diagnostic only")
        return 0
    print(f"Recorded {len(report['same_input']['packing'])} W4A4 packs and "
          f"{len(report['same_input']['projections'])} projections; "
          f"strict first-position check passed: {report['logits']['unchanged_strict_position_check']['passed']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
