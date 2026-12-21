# SPDX-License-Identifier: Apache-2.0
"""Offline first-position Glimmer NVFP4 packing and accumulation diagnostic."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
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
    native_activation, quantize,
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


@contextmanager
def _capture_projections(decoder, records):
    """Copy invocation-local scratch before it is reused, without altering the launch."""
    import torch
    from hardware_reference import _LAYER_GROUPS

    def hook(projection, layer, group, names, scaled):
        state = projection.plan.prepared.state
        query, config = state.query, state.config
        if (query.recipe != 'nvfp4' or query.global_scale_kind != 'multiplier'
                or config.mode != ('quantized' if scaled else 'a16') or config.fuse_swiglu):
            raise RuntimeError(f'unexpected native projection lowering: {group}')
        original = projection.run_into
        reciprocal = projection.activation_scale.cpu() if scaled else None

        def capture(source, output, workspace, **kwargs):
            result = original(source, output, workspace, **kwargs)
            expected_rows = 1 if layer is None else _NATIVE_ROWS
            if source.shape != (expected_rows, query.in_features) or result.shape[0] != expected_rows:
                raise RuntimeError(f'unexpected native projection rows: {group}')
            activation = None
            alpha = None
            if scaled:
                scale_start, alpha_start, *_ = state.offsets
                row = native_activation(workspace, scale_start, query.in_features, query.padded_in_features)
                activation = Activation(row.packed.cpu(), row.scales.cpu())
                alpha = workspace[alpha_start:alpha_start + 4].view(torch.float32).cpu()
            records.append(NativeRow(layer, group, names, source[0].cpu(), result[0].cpu(),
                                     activation, alpha, reciprocal))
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
                else:
                    native_dot, ideal_dot, staged_dot, pinned_dot = dots.unbind(0)
                    native_alpha = record.alpha.reshape(()).to(device).double()
                    pinned_alpha = (weight_gain / input_scale.reshape(()).reciprocal()).double()
                    ideal_alpha = weight_gain.double() * input_scale.reshape(()).double()
                    for key, row in (
                        ('fp64_ideal_pack_native_alpha', ideal_dot * native_alpha),
                        ('fp64_staged_pack_native_alpha', staged_dot * native_alpha),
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
                                'arithmetic': 'w4a16' if input_scale is None else 'w4a4', **metrics})
        if offset != record.result.numel() and not (is_head and 0 <= record.result.numel() - offset < 64):
            raise RuntimeError(f'checkpoint rows do not match native projection width: {record.group}')
    return packing, projections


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
    metrics = {
        'native_bf16_vs_pinned_bf16': _score(native, pinned.bfloat16()),
        'native_bf16_vs_ideal_bf16': _score(native, bf16_rne(ideal)),
        'native_bf16_vs_rounded_fp64_same_pack_and_alpha': _score(native, bf16_rne(native_fixed)),
        'native_bf16_vs_fp64_dot_fp32_epilogue_same_pack_and_alpha': _score(
            native, rows['fp64_native_pack_fp32_epilogue'].bfloat16()),
        'pinned_fp32_vs_fp64_same_pack_and_alpha': _score(pinned, pinned_fixed),
        'pinned_bf16_vs_rounded_fp64_same_pack_and_alpha': _score(pinned.bfloat16(), bf16_rne(pinned_fixed)),
    }
    if 'fp64_ideal_pack_native_alpha' in rows:
        ideal_fixed = rows['fp64_ideal_pack_native_alpha']
        metrics['fp64_same_native_alpha_pack_error'] = {
            kind: _score(rows[f'fp64_{kind}_pack_native_alpha'], native_fixed)
            for kind in ('ideal', 'staged', 'pinned')}
        metrics['fp64_same_ideal_pack_alpha_error'] = _score(ideal_fixed, ideal)
    return metrics


def _compare_logits(native, pinned, pinned_one, improved):
    from numerical import compare_logits, MIN_COSINE

    return {'input_position_1_based': 1, 'strict_cosine_threshold': MIN_COSINE,
            'unchanged_strict_position_check': compare_logits('native_prefill/pinned_five_row_micro', 1, native, pinned),
            'diagnostic_only': [
                compare_logits('independent_one_row/native_prefill', 1, improved, native),
                compare_logits('independent_one_row/pinned_five_row_micro', 1, improved, pinned),
                compare_logits('independent_one_row/pinned_one_row_micro', 1, improved, pinned_one),
                compare_logits('pinned_one_row_micro/pinned_five_row_micro', 1, pinned_one, pinned),
            ]}


def collect(snapshot, config):
    import torch
    from hyperflare_recipes.reference import qwen38_quant
    from numerical import EXECUTION_MODE, reference
    from tokenizers import Tokenizer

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
    projection_summary = {
        kind: _summarize_metrics([row for row in projections if row['arithmetic'] == kind],
                                 paths, ('layer_index_0_based', 'component'))
        for kind, paths in (('w4a4', paired_paths | scaled_paths), ('w4a16', paired_paths))}
    return {'execution_mode': EXECUTION_MODE, 'torch': torch.__version__,
            'cuda_compute_capability': list(torch.cuda.get_device_capability(0)),
            'native_prefill_rows': _NATIVE_ROWS, 'native_warmups': 1,
            'timing_scope': 'Host wall time, including synchronization; observer includes request reset and logits transfer; '
                            'reference timings include weight IO. These are not throughput or token latency comparisons.',
            'timing': timing, 'logits': _compare_logits(native, pinned, pinned_one, improved),
            'warmed_native_logits_vs_instrumented': repeatability,
            'same_input': {'packing': packing, 'projections': projections,
                           'packing_summary': packing_summary, 'projection_summary': projection_summary},
            'attribution_scope': {
                'ideal': 'Checkpoint calibration, exact-boundary FP64 scaling and nearest-even E4M3FN and E2M1; '
                         'FP64 sum of scaled products and single BF16 rounding.',
                'staged_fp32': 'Independent table rounding with the staged FP32 operations of the dense Triton pack.',
                'packing': 'E2M1/E4M3 bytes captured from actual W4A4 GEMM scratch, and activation QDQ in physical units. '
                           'Pinned micro and ideal use checkpoint scale; native and staged use the kernel reciprocal.',
                'sum_and_epilogue': 'Native BF16 vs rounded FP64 holds actual activation bytes and captured alpha fixed. '
                                    'A second control rounds the FP64 dot to FP32, multiplies alpha in FP32, and casts '
                                    'to BF16. Residual error against this control is not explained by that epilogue model; '
                                    'native intermediate accumulators and reduction order are not exposed.',
                'logits': 'The independent replay shares Transformers non-projection operations and uses one causal row. '
                          'The strict observation uses the unchanged five-row decoder and head reference; '
                          'a pinned one-row control separates the effect of reference row geometry.',
            }}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True, help='new path for private aggregate JSON')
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
                report = collect(snapshot, config)
            write_receipt(args.receipt, {
                'suite': 'glimmer-nvfp4-precision-v1', 'checkpoint': TARGET.repo, 'checkpoint_revision': TARGET.revision,
                'checkpoint_verified': True, 'checkpoint_verification_wall_seconds': verification_seconds,
                'hyperflare_version': bootstrap.VERSION, 'recipes_revision': bootstrap.RECIPES,
                'qualification': 'diagnostic_only_does_not_modify_or_replace_the_strict_gate', **report,
            })
    except (LaunchError, OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'precision study: {error}\n')
    print(f"Recorded {len(report['same_input']['packing'])} W4A4 packs and "
          f"{len(report['same_input']['projections'])} projections; "
          f"strict first-position check passed: {report['logits']['unchanged_strict_position_check']['passed']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
