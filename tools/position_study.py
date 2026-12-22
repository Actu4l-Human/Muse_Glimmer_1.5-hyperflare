# SPDX-License-Identifier: Apache-2.0
"""Offline multi-position diagnostic of the checkpoint-only Glimmer software replay."""
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from statistics import median
from time import perf_counter
from unittest.mock import patch

from hardware_reference import _LAYER_GROUPS, _PREFILL_ROWS
from numerical import EXECUTION_MODE, MIN_COSINE, compare_logits, observe, reference
from parity_trace import (
    LAYER_COMPONENTS, _after, _before, _capture_layer, _wrap, compare_vectors, summarize_components,
)


_PROMPTS = (('original_five', 'The capital of France is'), ('train', 'A train travels from London to Paris.'))
_NATIVE_REPEATS = 3
_PREFIX = 'model.language_model.layers'


class _Rows:
    def __init__(self, count):
        self.count = count
        self.values = {}

    def record(self, layer, component, rows):
        key = (layer, component)
        if key in self.values or rows.ndim < 2 or rows.shape[0] < self.count:
            raise RuntimeError(f'invalid position trace tap: {key}')
        self.values[key] = rows[:self.count].detach().flatten(1).to(device='cpu', copy=True)

    def compare(self, baseline, layer_count):
        order = ((None, 'embedding'), (None, 'embedding_norm'),
                 *((i, component) for i in range(layer_count) for component in LAYER_COMPONENTS),
                 (None, 'final_norm'))
        expected = set(order)
        for tape in (self, baseline):
            if self.count != tape.count or tape.values.keys() != expected:
                raise RuntimeError('incomplete or incompatible position trace coverage')
        summaries = []
        for pos in range(self.count):
            rows = [{'layer_index_0_based': layer, 'component': component,
                     **compare_vectors(self.values[layer, component][pos], baseline.values[layer, component][pos])}
                    for layer, component in order]
            finite = [row for row in rows if row.get('finite')]
            summary = summarize_components(rows, MIN_COSINE)
            summaries.append({
                'compared_components': len(rows), 'invalid_components': len(rows) - len(finite),
                'different_components': sum(row['different_values'] != 0 for row in finite),
                'first_different_or_invalid': _details(rows, summary['first_deviation']),
                'first_below_cosine_landmark_or_invalid': _details(
                    rows, summary['first_below_logit_cosine_or_invalid']),
                'max_component_absolute_error': max((row['max_absolute_error'] for row in finite), default=None),
            })
        return summaries


def _details(rows, location):
    if location is not None:
        return next(row for row in rows if all(row[key] == value for key, value in location.items()))
    return None


@contextmanager
def _native_taps(decoder, tape):
    import torch
    from hyperflare_recipes.recipes.muse_glimmer.config import PAGE_TOKENS

    positions = torch.arange(tape.count, device='cuda')
    columns, offsets = positions // PAGE_TOKENS, positions % PAGE_TOKENS
    last_hidden = []

    def layer_taps(stack, layer, index):
        def record(component, values):
            tape.record(index, component, values)

        _capture_layer(stack, layer, record, record)
        attn, mlp = layer.self_attn, layer.mlp
        geometry = attn.geometry
        widths = (attn.heads * geometry.key_dim, attn.kv_heads * geometry.key_dim,
                  attn.kv_heads * geometry.value_dim, attn.heads * geometry.value_dim)

        def grouped(values, names, parts):
            for name, row in zip(names, parts(values), strict=True):
                record(name, row)

        # _wrap replaces the callable, not the prepared kernel's bound KV tensors.
        bound = attn.attention.arguments

        def attention_inputs(query, *, page_table, k_cache, v_cache, **_):
            record('attention_query', query)
            pages = page_table[0, columns].long()
            key = bound['k_cache'] if k_cache is None else k_cache
            value = bound['v_cache'] if v_cache is None else v_cache
            record('attention_key', key[pages, offsets])
            record('attention_value', value[pages, offsets])

        _wrap(stack, attn, 'projection', after=lambda values: grouped(
            values, ('q_projection', 'k_projection', 'v_projection', 'gate_projection'),
            lambda source: source.split(widths, dim=-1)))
        _wrap(stack, attn, 'attention', before=attention_inputs, after=lambda values: record('attention', values))
        _wrap(stack, attn, 'output_projection', before=lambda values: record('gated_attention', values),
              after=lambda values: record('output_projection', values))
        _wrap(stack, mlp, 'gate_up', after=lambda values: grouped(
            values, ('mlp_gate_projection', 'mlp_up_projection'), lambda source: source.chunk(2, dim=-1)))
        _wrap(stack, mlp, 'down_proj', before=lambda values: record('mlp_activation', values),
              after=lambda values: record('mlp_down_projection', values))

    with ExitStack() as stack:
        _wrap(stack, decoder, 'embedding', after=lambda values: tape.record(None, 'embedding', values))
        _after(stack, decoder.embedding_norm, lambda values: tape.record(None, 'embedding_norm', values))
        for index, layer in enumerate(decoder.layers):
            layer_taps(stack, layer, index)
        _after(stack, decoder.layers[-1], lambda values: last_hidden.append(values[:tape.count]))
        yield last_hidden


def _native_geometry(decoder):
    from w4a16_reference import Geometry

    if decoder.weights.shard.world_size != 1:
        raise RuntimeError('position study requires the TP1 Glimmer target')
    owners = {'qkv_gate': 'projection', 'attention_output': 'output_projection',
              'mlp_gate_up': 'gate_up', 'mlp_down': 'down_proj'}
    software = {}
    report = []

    def add(index, group, names, scale, projection):
        state = projection.plan.prepared.state
        query, conf = state.query, state.config
        rows = 1 if index is None else _PREFILL_ROWS
        if (query.recipe != 'nvfp4' or query.global_scale_kind != 'multiplier'
                or query.source_activation != 'identity' or query.num_tokens != rows or projection.bias is not None
                or conf.mode != ('quantized' if scale else 'a16') or conf.fuse_swiglu):
            raise RuntimeError(f'unexpected native position-study projection: {index}/{group}')
        geometry = None if scale else Geometry.from_prepared(state)
        for name in names:
            software[name] = geometry
        report.append({'layer_index_0_based': index, 'group': group,
                       'arithmetic': 'w4a4' if scale else 'w4a16', 'rows': rows,
                       'logical_k': query.in_features, 'padded_k': query.padded_in_features,
                       'n': query.out_features, 'software_w4a16_geometry': None if scale else asdict(geometry)})

    for index, layer in enumerate(decoder.layers):
        for group, owner, members, scaled in _LAYER_GROUPS:
            names = tuple(f'{_PREFIX}.{index}.{owner}.{name}' for name in members)
            add(index, group, names, scaled, getattr(getattr(layer, owner), owners[group]))
    add(None, 'lm_head', ('lm_head',), False, decoder.head.projection)
    return software, report


def _native(snapshot, config, probes):
    import torch
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig, RECIPE, prepare

    params = replace(RECIPE.parameters, speculation=None, max_concurrency=2, prefill_chunk=_PREFILL_ROWS,
                     autotune_effort='off', compiled_forwards=False, compile_workers=2)
    options = PreparationConfig(parameters=params, context=65536, snapshot_budget_bytes=256 << 20,
                                kernel_cache=config.directory('kernel_cache'), headroom_bytes=10 << 30,
                                kv_cache_dtype='bf16')
    start = perf_counter()
    runs = []
    with prepare(snapshot, options) as model:
        prepare_seconds = perf_counter() - start
        forward = next(resource['prefill128'] for resource in model.resources
                       if isinstance(resource, dict) and 'prefill128' in resource)
        if forward.batch.tokens != _PREFILL_ROWS:
            raise RuntimeError('unexpected native prefill row count')
        decoder = forward.decoder
        geometries, plan_report = _native_geometry(decoder)
        layer_count = len(decoder.layers)
        for tokens in probes:
            def run():
                return observe(model, tokens, ('prefill128', 0, len(tokens)), ())[0]

            run()
            samples, warmed = [], []
            for _ in range(_NATIVE_REPEATS):
                start = perf_counter()
                warmed.append(run())
                samples.append(perf_counter() - start)
            start = perf_counter()
            tape = _Rows(len(tokens))
            with _native_taps(decoder, tape) as hidden:
                actual_last = run()
            instrumented_seconds = perf_counter() - start
            (values,) = hidden
            start = perf_counter()
            normalized, logits = [], []
            for row in values.split(1):
                norm = decoder.norm(row).contiguous()
                normalized.append(norm)
                raw = decoder.head(norm)
                logits.append((torch.tanh(raw * decoder.output_multiplier / decoder.softcap)
                               * decoder.softcap)[0].float().cpu())
            tape.record(None, 'final_norm', torch.cat(normalized))
            reprojected_seconds = perf_counter() - start
            last_check = compare_vectors(logits[-1], actual_last)
            warmed_checks = [compare_vectors(item, actual_last) for item in warmed]
            # Use observed, uninstrumented logits wherever the native forward actually emits them.
            runs.append((torch.stack((*logits[:-1], warmed[-1])), tape, {
                'warmed_observe_wall_seconds': {'samples': samples, 'median': median(samples),
                                                'min': min(samples), 'max': max(samples)},
                'instrumented_observe_wall_seconds': instrumented_seconds,
                'native_hidden_reprojection_wall_seconds': reprojected_seconds,
            }, {'all_terminal_observations_exact': all(row.get('different_values') == 0
                                                      for row in (*warmed_checks, last_check)),
                'warmed_last_vs_instrumented_last': warmed_checks,
                'reprojected_last_vs_instrumented_last': last_check}))
        del forward, decoder
    return runs, geometries, plan_report, layer_count, prepare_seconds


@dataclass(frozen=True)
class _Projection:
    name: str
    checkpoint: object


class _Replay:
    """Use only checkpoint activations and materialized launch geometry (no native kernels)."""
    def __init__(self, geometry, read):
        self.geometry = geometry
        self.read = read
        self.seen = set()
        self.head_columns = 0

    def read_projection(self, reader, name):
        if name not in self.geometry or name == 'lm_head' or name in self.seen:
            raise RuntimeError(f'unexpected position-study reference projection: {name}')
        part = self.read(reader, name)
        if (part.input_scale is None) != (self.geometry[name] is not None):
            raise RuntimeError(f'checkpoint calibration and native geometry disagree: {name}')
        self.seen.add(name)
        return _Projection(name, part)

    def linear(self, values, part, *, quant_scale_math='micro'):
        import torch
        from precision_study_math import staged_mlp
        from w4a16_reference import MODEL, projection

        if quant_scale_math != 'micro':
            raise ValueError('software position replay must use the micro reference plan')
        if isinstance(part, _Projection):
            geometry, part = self.geometry[part.name], part.checkpoint
            if geometry is None:
                return staged_mlp(values, part)
        else:
            # numerical.reference constructs vocabulary tiles directly, after all decoder layers.
            geometry = self.geometry['lm_head']
            if values.ndim != 2 or part.input_scale is not None:
                raise RuntimeError('unexpected position replay vocabulary projection')
            self.head_columns += part.packed.shape[0]
        rows = values.reshape(-1, values.shape[-1])
        # Share checkpoint reads and causal attention across all rows. The pinned SIMT emulation
        # models one source row per launch; dispatch each real row with the same K/reduction geometry.
        results = [projection(row, part.packed, part.scales, part.weight_scale_2.reshape(()),
                              geometry, compare=False)[MODEL] for row in rows]
        return torch.stack(results).view(*values.shape[:-1], -1)

    def check_coverage(self):
        if self.seen != self.geometry.keys() - {'lm_head'} or not 0 <= self.geometry['lm_head'].n - self.head_columns < 64:
            raise RuntimeError('incomplete independent position replay projection coverage')


@contextmanager
def _reference_taps_and_norms(tape):
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as implementation

    # numerical.reference imports these classes per invocation. The patches apply only to the
    # software trajectory, not to the already-run native target or the unchanged comparison.
    layer_type = implementation.MuseGlimmerTextDecoderLayer
    rms = implementation.MuseGlimmerRMSNorm
    centered = implementation.MuseGlimmerTextCenteredRMSNorm
    rms_forward, centered_forward = rms.forward, centered.forward
    padding = {}

    def padded_rows(values, forward, module):
        shape = (_PREFILL_ROWS, *values.shape[1:])
        if shape not in padding:
            padding[shape] = values.new_zeros(shape)
        staged = padding[shape]
        staged[:tape.count].copy_(values)
        return forward(module, staged)[:tape.count]

    def padded_centered(module, values):
        return padded_rows(values[0], centered_forward, module)[None]

    def norm(module, values):
        if values.ndim == 3 and not module.with_scale:  # token embeddings
            tape.record(None, 'embedding', values[0])
            result = padded_rows(values[0], rms_forward, module)
            tape.record(None, 'embedding_norm', result)
            return result[None]
        if values.ndim == 4 and not module.with_scale:  # [1, heads, sequence, dim]
            result = padded_rows(values[0].transpose(0, 1), rms_forward, module)
            return result.transpose(0, 1)[None]
        if values.ndim == 2 and module.with_scale:  # one-row prepared head semantics
            result = torch.cat([rms_forward(module, row) for row in values.split(1)])
            tape.record(None, 'final_norm', result)
            return result
        raise RuntimeError('unexpected RMSNorm layout in independent position replay')

    class TracedLayer(layer_type):
        def __call__(self, *args, **kwargs):
            index = self.self_attn.layer_idx

            def record(component, values):
                tape.record(index, component, values[0])

            def record_heads(component, values):
                record(component, values.transpose(1, 2))

            def attention_inputs(_, query, key, value, *args, **kwargs):
                record_heads('attention_query', query)
                record_heads('attention_key', key)
                record_heads('attention_value', value)

            attn, mlp = self.self_attn, self.mlp
            with ExitStack() as stack:
                _capture_layer(stack, self, record, record_heads)
                for module, component in (
                    (attn.q_proj, 'q_projection'), (attn.k_proj, 'k_projection'), (attn.v_proj, 'v_projection'),
                    (attn.gate_proj, 'gate_projection'), (attn.o_proj, 'output_projection'),
                    (mlp.gate_proj, 'mlp_gate_projection'), (mlp.up_proj, 'mlp_up_projection'),
                    (mlp.down_proj, 'mlp_down_projection'),
                ):
                    _after(stack, module, lambda value, key=component: record(key, value))
                _before(stack, attn.o_proj, lambda value: record('gated_attention', value))
                _before(stack, mlp.down_proj, lambda value: record('mlp_activation', value))
                _wrap(stack, implementation, 'eager_attention_forward', before=attention_inputs,
                      after=lambda result: record('attention', result[0]))
                return super().__call__(*args, **kwargs)

    with patch.object(rms, 'forward', norm), patch.object(centered, 'forward', padded_centered), patch.object(
        implementation, 'MuseGlimmerTextDecoderLayer', TracedLayer
    ):
        yield


def _logits(candidate_name, baseline_name, position, candidate, baseline):
    row = compare_logits(f'{candidate_name}/{baseline_name}', position, candidate, baseline)
    row['meets_logit_criteria_at_observed_pair'] = row.pop('passed')
    row['vector_difference'] = compare_vectors(candidate, baseline)
    return row


def collect(snapshot, config):
    """Return a JSON-safe aggregate report; caller owns the offline control GPU wrapper."""
    import torch
    from hyperflare_recipes.reference import qwen38_quant
    from tokenizers import Tokenizer
    from w4a16_reference import MODEL

    device = torch.device('cuda:0')
    tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
    probes = [tokenizer.encode(text, add_special_tokens=False).ids for _, text in _PROMPTS]
    if (len(probes[0]) != 5 or not 2 <= len(probes[1]) <= _PREFILL_ROWS or probes[0][0] == probes[1][0]):
        raise RuntimeError('position study requires the original five-token probe and a distinct short probe')
    start = perf_counter()
    results = []
    with torch.no_grad():
        native, geometry, plans, layer_count, prepare_seconds = _native(snapshot, config, probes)
        torch.cuda.empty_cache()
        for (name, _), tokens, (actual, actual_tape, timing, repeatability) in zip(
            _PROMPTS, probes, native, strict=True
        ):
            positions = tuple(range(1, len(tokens) + 1))
            begin = perf_counter()
            pinned = reference(snapshot, tokens, positions, device)
            timing['unchanged_pinned_reference_wall_seconds'] = perf_counter() - begin
            begin = perf_counter()
            tape = _Rows(len(tokens))
            replay = _Replay(geometry, qwen38_quant.read_nvfp4_projection)
            with _reference_taps_and_norms(tape), patch.object(
                qwen38_quant, 'read_nvfp4_projection', replay.read_projection
            ), patch.object(qwen38_quant, 'nvfp4_linear_reference', replay.linear):
                independent = reference(snapshot, tokens, positions, device)
            replay.check_coverage()
            timing['independent_software_replay_wall_seconds'] = perf_counter() - begin
            begin = perf_counter()
            divergence = tape.compare(actual_tape, layer_count)
            rows = []
            for position, native_row, differences in zip(positions, actual, divergence, strict=True):
                rows.append({'input_position_1_based': position,
                             'native_logits_source': ('observed_uninstrumented_prefill_last' if position == len(tokens)
                                                     else 'real_prefill_hidden_reprojected_with_prepared_one_row_head'),
                             'logits': [_logits('native_prefill', 'unchanged_pinned', position,
                                                native_row, pinned[position]),
                                        _logits('independent_software', 'native_prefill', position,
                                                independent[position], native_row),
                                        _logits('independent_software', 'unchanged_pinned', position,
                                                independent[position], pinned[position])],
                             'independent_vs_instrumented_native_components': differences})
            timing['comparison_wall_seconds'] = perf_counter() - begin
            results.append({'name': name, 'token_ids': tokens, 'positions': rows,
                            'native_last_position_repeatability': repeatability, 'timing': timing})
    return {
        'qualification': 'diagnostic_only_does_not_modify_or_replace_the_strict_gate',
        'execution_mode': EXECUTION_MODE,
        'criteria': {'minimum_logit_cosine': MIN_COSINE, 'require_finite': True, 'require_matching_top1': True,
                     'scope': 'pairwise_diagnostic_only_not_the_strict_prefill_decode_or_long_qualification'},
        'replay': {
            'w4a16': MODEL, 'w4a4': 'checkpoint_only_staged_pack_fp64_dot_fp32_epilogue',
            'normalization_rows': {'embedding': _PREFILL_ROWS, 'qk': _PREFILL_ROWS,
                                   'centered': _PREFILL_ROWS, 'final': 1},
            'inputs': 'checkpoint_and_probe_token_ids_plus_native_projection_geometry_only',
            'attention': 'transformers_eager_causal_full_or_sliding_with_real_positions_and_no_paged_kv',
            'limitations': ('Arithmetic models are hypotheses; layout, reduction, RoPE, eager attention, gating '
                            'and residual arithmetic may differ from the runtime. Only the native terminal '
                            'position is observed directly; intermediate native rows come from the instrumented '
                            'prefill and terminal repeatability does not independently verify them. '
                            'No speculative or compiled graphs are exercised.'),
            'first_divergence_order': 'shared_logical_component_order_not_kernel_execution_order',
            'component_cosine_landmark_not_a_gate': MIN_COSINE,
        },
        'native_projection_geometry': plans,
        'timing': {'native_model_prepare_wall_seconds': prepare_seconds, 'total_wall_seconds': perf_counter() - start,
                   'scope': 'offline_diagnostic_includes_checkpoint_reads_instrumentation_and_transfers_not_latency'},
        'probes': results,
    }
