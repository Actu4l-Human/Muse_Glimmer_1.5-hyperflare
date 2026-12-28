# SPDX-License-Identifier: Apache-2.0
"""Short-prefill attention arithmetic: layer-zero ablation and full-stack replay."""
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, replace
from itertools import pairwise
import json
import math
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from hardware_reference import _PREFILL_ROWS
from numerical import EXECUTION_MODE, MIN_COSINE, reference
from parity_trace import LAYER_COMPONENTS, compare_vectors
from position_study import _PROMPTS, _Replay, _Rows, _logits, _native, _reference_taps_and_norms


_PROBES = (*_PROMPTS, ('held_out', 'Clouds drift.'))
# Every real row fits in the first m16n8k16 PV fragment. No inter-tile MDO, split-KV or past cache.
_FRAGMENT_KEYS = 16
_LOG2_E = math.log2(math.e)
_CANDIDATE = 'exp2_shift_first_bf16_exp'
_STACK = 'k16_qk_and_pv'
_REPEATS = 3
_QKV = ('attention_query', 'attention_key', 'attention_value')
_STAGES = ('qk_dot', 'score_before_max_shift', 'exponent', 'denominator', 'pv_operand', 'pv_accumulator')


@dataclass(frozen=True)
class _Math:
    base2: bool = True
    scale_first: bool = False
    round_qk: bool = False
    round_scaled_score: bool = False
    probability: str = 'bf16_exp'
    reciprocal_multiply: bool = True
    fp64_pv_reduction: bool = False
    k16_qk: bool = False
    k16_pv: bool = False


# Each alternative changes one operation from its named neighbor. The stack
# trial adds the same K16 accumulation model already used in W4A16 projections.
_NATIVE_SHAPED = _Math()
_K16_QK = replace(_NATIVE_SHAPED, k16_qk=True)
_K16_STACK = replace(_K16_QK, k16_pv=True)
_NORMALIZE_FIRST = replace(_NATIVE_SHAPED, probability='bf16_normalized')
_NORMALIZED_SCALED = replace(_NORMALIZE_FIRST, scale_first=True)
_NATURAL_SOFTMAX = replace(_NORMALIZED_SCALED, base2=False)
_ROUND_QK = replace(_NATURAL_SOFTMAX, round_qk=True)
_HYPOTHESES = {
    _CANDIDATE: (_NATIVE_SHAPED, None),
    'k16_qk': (_K16_QK, _CANDIDATE),
    _STACK: (_K16_STACK, 'k16_qk'),
    'natural_exp_shift_first': (replace(_NATIVE_SHAPED, base2=False), _CANDIDATE),
    'exp2_scale_first': (replace(_NATIVE_SHAPED, scale_first=True), _CANDIDATE),
    'exp2_normalize_before_bf16': (_NORMALIZE_FIRST, _CANDIDATE),
    'exp2_scale_first_normalized': (_NORMALIZED_SCALED, 'exp2_normalize_before_bf16'),
    'natural_exp_scale_first_normalized': (_NATURAL_SOFTMAX, 'exp2_scale_first_normalized'),
    'natural_exp_scale_first_normalized_bf16_qk': (_ROUND_QK, 'natural_exp_scale_first_normalized'),
    'natural_exp_scale_first_normalized_bf16_scores': (
        replace(_ROUND_QK, round_scaled_score=True), 'natural_exp_scale_first_normalized_bf16_qk'),
    'fp32_exp_for_pv': (replace(_NATIVE_SHAPED, probability='fp32_exp'), _CANDIDATE),
    'divide_after_pv': (replace(_NATIVE_SHAPED, reciprocal_multiply=False), _CANDIDATE),
    'fp64_pv_reduction': (replace(_NATIVE_SHAPED, fp64_pv_reduction=True), _CANDIDATE),
}


def _visible(rows, window, device):
    import torch

    pos = torch.arange(rows, device=device)
    delta = pos[:, None] - pos[None, :]
    return (delta >= 0) if window is None else ((delta >= 0) & (delta < window))


def _denominator(exponent):
    """One BF16 MMA fragment: adjacent pairs, upper/lower half, then XOR 2 and 1."""
    import torch

    padded = torch.nn.functional.pad(exponent, (0, _FRAGMENT_KEYS - exponent.shape[-1]))
    even, odd = padded.unflatten(-1, (2, 4, 2)).unbind(-1)
    low, high = (even + odd).unbind(-2)
    lane0, lane1, lane2, lane3 = (low + high).unbind(-1)
    return ((lane0 + lane2) + (lane1 + lane3)).unsqueeze(-1)


def _k16_dot(left, right):
    """Broadcast BF16 dot products using the software W4A16 K16 hypothesis.

    Align the products and prior C with 25 fractional bits, truncate signed
    terms, then round the exact sum towards zero to FP32 after each fragment.
    The last fragment can omit zero padding. No matmul or native attention.
    """
    import torch

    def exponent(x):
        return (torch.frexp(x).exponent - 1).clamp_min_(-126)

    carry = None
    for a, b in zip(left.split(16, dim=-1), right.split(16, dim=-1), strict=True):
        product = a.double() * b.double()
        # Use E(a) + E(b), not the exponent of the normalized product.
        common = (exponent(a) + exponent(b)).masked_fill_(product == 0, -133).amax(-1)
        if carry is not None:
            common = torch.maximum(common, exponent(carry).masked_fill_(carry == 0, -133))
        shift = 25 - common
        aligned = torch.ldexp(product, shift.unsqueeze(-1)).trunc_().sum(-1)
        if carry is not None:
            aligned.add_(torch.ldexp(carry.double(), shift).trunc_())
        total = torch.ldexp(aligned, -shift)
        nearest = total.float()
        carry = torch.where(nearest.double().abs() > total.abs(),
                            torch.nextafter(nearest, nearest.new_zeros(())), nearest)
    return carry


def _evaluate(query, key, value, visible, scaling, math_model):
    """Head-major BF16 inputs, [query, key] visibility, BF16 output and local FP32 stages.

    The masked generic b12x extend path keeps FP32 QK through max subtraction, scales
    into base-2, and rounds the operands of PV (not its denominator) to BF16. PyTorch
    reductions and the optional software K16 model are hypotheses, not a hardware
    contract. Explicit products avoid a TF32 matmul policy dependency.
    """
    import torch

    heads, rows, width = query.shape
    kv_heads = key.shape[0]
    if (not 0 < rows <= _FRAGMENT_KEYS or not kv_heads or heads % kv_heads
            or key.shape != (kv_heads, rows, width) or value.shape[:2] != (kv_heads, rows)
            or visible.shape != (rows, rows)):
        raise ValueError('attention hypothesis requires short square grouped-query self-attention')
    q = query.float().unflatten(0, (kv_heads, heads // kv_heads))
    a, b = q.unsqueeze(-2), key.float()[:, None, None, :, :]
    qk = (_k16_dot(a, b) if math_model.k16_qk else (a * b).sum(-1)).flatten(0, 1)
    if math_model.round_qk:
        qk = qk.bfloat16().float()
    multiplier = scaling * _LOG2_E if math_model.base2 else scaling
    scores = qk * multiplier if math_model.scale_first else qk
    if math_model.round_scaled_score:
        scores = scores.bfloat16().float()
    scores = scores.masked_fill(~visible, -torch.inf)
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    if not math_model.scale_first:
        shifted = shifted * multiplier
    exponent = shifted.exp2() if math_model.base2 else shifted.exp()
    if math_model.base2:
        # The pinned instruction is ex2.approx.ftz.f32; use PyTorch's exp2 with
        # output FTZ but do not assume the same rounding as the instruction.
        exponent = exponent.masked_fill(exponent < torch.finfo(torch.float32).tiny, 0)
    exponent = exponent.masked_fill(~visible, 0)
    denominator = _denominator(exponent)
    normalized = math_model.probability == 'bf16_normalized'
    operand = exponent / denominator if normalized else exponent
    if math_model.probability != 'fp32_exp':
        operand = operand.bfloat16().float()
    reduction_type = torch.float64 if math_model.fp64_pv_reduction else torch.float32
    p = operand.to(reduction_type).unflatten(0, (kv_heads, heads // kv_heads))
    # A zero softmax weight must not expose a NaN from a causally invisible V.
    v = value.to(reduction_type)[:, None, None, :, :]
    if math_model.k16_pv:
        v = v.masked_fill(~visible[None, None, :, :, None], 0)
        accum = _k16_dot(p.unsqueeze(-2), v.transpose(-1, -2))
    else:
        weighted = p.unsqueeze(-1) * v
        accum = weighted.masked_fill_(~visible[None, None, :, :, None], 0).sum(-2)
    accum = accum.flatten(0, 1).float()
    if normalized:
        output = accum
    elif math_model.reciprocal_multiply:
        output = accum * denominator.reciprocal()
    else:
        output = accum / denominator
    return output.to(query.dtype), (qk, scores, exponent, denominator, operand, accum)


@contextmanager
def _candidate_attention(model=_NATIVE_SHAPED, *, all_layers=False):
    """Patch only the candidate software call; the native and pinned paths never use this."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as implementation

    eager = implementation.eager_attention_forward

    def attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        if not all_layers and module.layer_idx != 0:
            return eager(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)
        if query.shape[0] != 1 or query.shape[-2] != key.shape[-2] or dropout or attention_mask is None:
            raise RuntimeError('candidate requires one short, masked, dropout-free prefill')
        # numerical.reference builds the stock additive mask (zero on visible keys).
        output, (_, _, _, denominator, operand, _) = _evaluate(
            query[0], key[0], value[0], attention_mask[0, 0] == 0, scaling, model)
        return output.transpose(0, 1)[None].contiguous(), (operand / denominator)[None].to(query.dtype)

    with patch.object(implementation, 'eager_attention_forward', attention):
        yield


def _software(snapshot, tokens, positions, device, geometry, *, attention):
    from hyperflare_recipes.reference import qwen38_quant

    tape = _Rows(len(tokens))
    replay = _Replay(geometry, qwen38_quant.read_nvfp4_projection)
    with (attention, _reference_taps_and_norms(tape),
          patch.object(qwen38_quant, 'read_nvfp4_projection', replay.read_projection),
          patch.object(qwen38_quant, 'nvfp4_linear_reference', replay.linear)):
        logits = reference(snapshot, tokens, positions, device)
    replay.check_coverage()
    return logits, tape


def _delta(candidate, baseline):
    import torch

    return compare_vectors(candidate.flatten(), baseline.flatten()) | {
        'candidate_nonfinite_values': int((~torch.isfinite(candidate)).sum()),
        'baseline_nonfinite_values': int((~torch.isfinite(baseline)).sum()),
    }


def _stage_rows(stages, position, keys):
    qk, scores, exponent, denominator, operand, pv = stages
    return (qk[:, position, keys], scores[:, position, keys], exponent[:, position, keys],
            denominator[:, position], operand[:, position, keys], pv[:, position])


def _stage_deltas(left, right, model, neighbor):
    # A raw dot and a scaled log weight are not comparable, nor are PV
    # intermediates on opposite sides of the softmax normalization.
    same_scores = model.scale_first == neighbor.scale_first and (not model.scale_first or model.base2 == neighbor.base2)
    same_pv = (model.probability == 'bf16_normalized') == (neighbor.probability == 'bf16_normalized')
    result = {}
    for stage, a, b in zip(_STAGES, left, right, strict=True):
        if ((stage == 'score_before_max_shift' and not same_scores) or (stage.startswith('pv_') and not same_pv)):
            result[stage] = {'not_compared': 'different_quantity'}
        else:
            result[stage] = _delta(a, b)
    return result


def _measure(run, device):
    import torch

    run()  # warm allocations and libraries before measuring
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_REPEATS)]
    with torch.cuda.device(device):
        for start, end in events:
            start.record()
            result = run()
            end.record()
    events[-1][1].synchronize()
    samples = [start.elapsed_time(end) for start, end in events]
    return result, {'cuda_ms_samples': samples, 'cuda_ms_median': median(samples),
                    'cuda_ms_min': min(samples), 'cuda_ms_max': max(samples)}


def _native_input_calibration(tape, device, *, heads, kv_heads, width, window):
    """Evaluate on one captured native input; all scores/denominators/PV stages are modeled."""
    import torch
    from transformers.models.muse_glimmer import modeling_muse_glimmer as implementation

    query, key, value = (
        tape.values[0, component].to(device).view(tape.count, count, width).transpose(0, 1)
        for component, count in zip(_QKV, (heads, kv_heads, kv_heads), strict=True)
    )
    visible = _visible(tape.count, window, device)
    mask = torch.zeros_like(visible, dtype=query.dtype).masked_fill(~visible, torch.finfo(query.dtype).min)
    module = SimpleNamespace(training=False, num_key_value_groups=heads // kv_heads)
    scaling = width**-0.5

    def eager():
        output, _ = implementation.eager_attention_forward(
            module, query[None], key[None], value[None], mask[None, None], scaling)
        return output[0].transpose(0, 1)

    timing = {}
    outputs = {}
    stages = {}
    output, timing['transformers_eager'] = _measure(eager, device)
    outputs['transformers_eager'] = output.transpose(0, 1).cpu()
    for name, (model, _) in _HYPOTHESES.items():
        (output, intermediates), timing[name] = _measure(
            lambda: _evaluate(query, key, value, visible, scaling, model), device)
        outputs[name] = output.transpose(0, 1).cpu()
        stages[name] = tuple(item.cpu() for item in intermediates)
    rows = []
    for index in range(tape.count):
        native = tape.values[0, 'attention'][index]
        keys = slice(max(0, index + 1 - window) if window is not None else 0, index + 1)
        methods = {}
        for name, output in outputs.items():
            comparison = {'attention_vs_observed_native': _delta(output[index], native)}
            neighbor = _HYPOTHESES[name][1] if name in _HYPOTHESES else None
            if neighbor is not None:
                left, right = _stage_rows(stages[name], index, keys), _stage_rows(stages[neighbor], index, keys)
                comparison['one_change_neighbor'] = neighbor
                comparison['stages_vs_modeled_neighbor'] = _stage_deltas(
                    left, right, _HYPOTHESES[name][0], _HYPOTHESES[neighbor][0])
                comparison['attention_vs_modeled_neighbor'] = _delta(output[index], outputs[neighbor][index])
            methods[name] = comparison
        rows.append({'input_position_1_based': index + 1, 'modes': methods})
    return {'positions': rows, 'timing': timing}


def collect(snapshot, config):
    """Collect an offline JSON-safe diagnostic; the caller owns the control GPU wrapper."""
    import torch
    from tokenizers import Tokenizer

    start = perf_counter()
    device = torch.device('cuda:0')
    tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
    probes = [tokenizer.encode(text, add_special_tokens=False).ids for _, text in _PROBES]
    if (list(map(len, probes[:2])) != [5, 8] or not 2 <= len(probes[2]) <= _FRAGMENT_KEYS
            or len({tokens[0] for tokens in probes}) != len(probes)):
        raise RuntimeError('attention replay requires the original five and eight-token probes and a distinct holdout')
    text = json.loads((snapshot / 'config.json').read_text())['text_config']
    window = text['sliding_window'] if text['layer_types'][0] == 'sliding_attention' else None
    shape = dict(heads=text['num_attention_heads'], kv_heads=text['num_key_value_heads'],
                 width=text['head_dim'], window=window)
    results = []
    with torch.no_grad():
        native, geometry, plans, layer_count, prepare_seconds = _native(snapshot, config, probes)
        torch.cuda.empty_cache()
        for probe_index, ((name, _), tokens, (target, target_tape, timing, repeatability)) in enumerate(
            zip(_PROBES, probes, native, strict=True)
        ):
            positions = tuple(range(1, len(tokens) + 1))
            begin = perf_counter()
            pinned = reference(snapshot, tokens, positions, device)
            timing['unchanged_pinned_reference_wall_seconds'] = perf_counter() - begin
            paths = (
                ('checkpoint_eager', nullcontext()),
                ('checkpoint_candidate', _candidate_attention()),
                ('checkpoint_softmax', _candidate_attention(all_layers=True)),
                ('checkpoint_stack', _candidate_attention(_K16_STACK, all_layers=True)),
            )
            replays, layer_zero, divergences = {}, {}, {}
            for label, intervention in paths:
                begin = perf_counter()
                replays[label], tape = _software(snapshot, tokens, positions, device, geometry, attention=intervention)
                timing[f'{label}_wall_seconds'] = perf_counter() - begin
                divergences[label] = tape.compare(target_tape, layer_count)
                layer_zero[label] = {c: tape.values[0, c] for c in LAYER_COMPONENTS}
                del tape
            begin = perf_counter()
            calibration = _native_input_calibration(target_tape, device, **shape)
            timing['native_input_calibration_wall_seconds'] = perf_counter() - begin
            begin = perf_counter()
            rows = []
            for index, position in enumerate(positions):
                pairs = [('native_prefill', target[index], 'unchanged_pinned', pinned[position])]
                for label, outputs in replays.items():
                    pairs.append((label, outputs[position], 'native_prefill', target[index]))
                    pairs.append((label, outputs[position], 'unchanged_pinned', pinned[position]))
                # Compare neighboring interventions separately from native and pinned logits.
                for right, left in pairwise(replays):
                    pairs.append((left, replays[left][position], right, replays[right][position]))
                logits = [_logits(a, b, position, x, y) | {
                    'candidate_nonfinite_values': int((~torch.isfinite(x)).sum()),
                    'baseline_nonfinite_values': int((~torch.isfinite(y)).sum()),
                } for a, x, b, y in pairs]
                components = {}
                for component in LAYER_COMPONENTS:
                    observed = target_tape.values[0, component][index]
                    components[component] = {
                        f'{label}_vs_native': _delta(data[component][index], observed)
                        for label, data in layer_zero.items()
                    }
                    components[component]['checkpoint_candidate_vs_checkpoint_eager'] = _delta(
                        layer_zero['checkpoint_candidate'][component][index], layer_zero['checkpoint_eager'][component][index])
                rows.append({
                    'input_position_1_based': position,
                    'native_logits_source': ('observed_uninstrumented_prefill_last' if position == len(tokens)
                                             else 'real_prefill_hidden_reprojected_with_prepared_one_row_head'),
                    'logits': logits, 'layer_zero_components': components,
                    **{f'{label}_vs_native_trace': trace[index] for label, trace in divergences.items()},
                })
            timing['comparison_wall_seconds'] = perf_counter() - begin
            results.append({'name': name, 'held_out': probe_index >= len(_PROMPTS), 'token_ids': tokens,
                            'positions': rows, 'native_input_calibration': calibration, 'timing': timing,
                            'native_last_position_repeatability': repeatability})
    return {
        'qualification': 'diagnostic_only_does_not_modify_or_replace_the_strict_gate',
        'execution_mode': EXECUTION_MODE,
        'criteria': {'minimum_logit_cosine': MIN_COSINE, 'require_finite': True, 'require_matching_top1': True,
                     'scope': 'pairwise_diagnostic_not_strict_prefill_decode_or_long_qualification'},
        'native_projection_geometry': plans,
        'arithmetic': {
            'pinned_sources': {
                'recipe': 'hyperflare_recipes/recipes/muse_glimmer/attention.py::PreparedAttention',
                'dispatch': 'hyperflare_recipes/components/paged_attention.py::PreparedPagedAttention',
                'native': ('flashinfer/experimental/b12x/attention/paged/_forward.py and '
                           'forward_extend_generic.py::_literal_update_mdo_states_fp32_pack_p'),
                'eager': 'transformers/models/muse_glimmer/modeling_muse_glimmer.py::eager_attention_forward',
            },
            'layer_zero_shape': shape,
            'hypotheses': {name: asdict(model) | {'one_change_neighbor': neighbor}
                           for name, (model, neighbor) in _HYPOTHESES.items()},
            'candidate': _CANDIDATE,
            'stack': _STACK,
            'selection': ('Layer-zero candidate from pinned source; K16 stack investigated after the initial '
                          'layer-zero comparison. No parameters fitted to native outputs.'),
            'native_math': ('BF16 grouped Q/K/V; Q already normalized, scaled by qk_scale_factor and rotated. '
                            'FP32 QK accumulator, raw-score causal maximum, exp2.approx.ftz((QK - max) * '
                            'log2(e) / sqrt(head_dim)), unrounded FP32 denominator, BF16 exponents × BF16 V '
                            'with FP32 PV accumulation, then approximate reciprocal multiply and BF16 store.'),
            'transformers_math': ('BF16 QK output and scaled scores; additive causal mask, FP32 softmax, '
                                  'normalized weights rounded to BF16, BF16 PV output.'),
            'checkpoint_replays': ('Separate checkpoint-only trajectories with identical projection geometry and '
                                   f'{_PREFILL_ROWS}-row staged norms inherited from position_study. Candidate changes '
                                   'layer zero only. Softmax applies the same shift-first exp2, unnormalized BF16 '
                                   'PV weights and FP32 denominator at every layer. Stack keeps that order and '
                                   'changes only QK and PV to software K16 dots (25-bit alignment and '
                                   'round-toward-zero FP32 accumulation) throughout.'),
            'native_input_calibration': ('Identical captured layer-zero Q/K/V, never injected into any '
                                         'checkpoint replay. Only the final attention vector is a native '
                                         'observation; stage deltas are between software hypotheses.'),
            'limits': ('One real prefix per probe in the first 16-key fragment; no inter-tile normalization, '
                       'nonempty cache, speculation, or compiled graphs. FP32 reductions and torch exp2/reciprocal '
                       'are hypotheses, not exact SM121 MMA or PTX approximations. Native closeness is not '
                       'numerical accuracy; inspect exact differences, errors and full-vocabulary top-1 as well as '
                       'cosine. Earlier native logits are reprojected from instrumented hidden rows.'),
        },
        'timing': {'native_model_prepare_wall_seconds': prepare_seconds, 'total_wall_seconds': perf_counter() - start,
                   'scope': ('Offline diagnostic wall times include checkpoint I/O and instrumentation; calibration '
                             'events measure small arithmetic graphs on device, not serving latency.')},
        'probes': results,
    }
