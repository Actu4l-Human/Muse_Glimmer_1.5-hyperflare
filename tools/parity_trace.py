"""First-input-row probes for pinned Transformers and uncompiled TP1 Hyperflare."""
from contextlib import ExitStack, contextmanager


LAYER_COMPONENTS = (
    'input_norm', 'q_projection', 'k_projection', 'v_projection', 'q_norm', 'k_norm',
    'attention_query', 'attention_key', 'attention_value', 'attention',
    'gate_projection', 'gated_attention', 'output_projection',
    'post_attention_norm', 'attention_residual', 'pre_feedforward_norm', 'mlp_gate_projection',
    'mlp_up_projection', 'mlp_activation', 'mlp_down_projection', 'post_feedforward_norm', 'layer_residual',
)


def compare_vectors(candidate, baseline):
    """Reduce two floating-point rows to JSON-safe scalars, including zero/nonfinite cases."""
    import torch

    if candidate.ndim != 1 or candidate.shape != baseline.shape or not candidate.numel():
        return {'error': 'unexpected_component_shape'}
    a, b = candidate.double(), baseline.double()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {'finite': False}
    delta = a - b
    a_norm, b_norm, error_norm = (torch.linalg.vector_norm(row).item() for row in (a, b, delta))
    if error_norm == 0:
        cosine = 1.0
    elif a_norm and b_norm:
        cosine = min(1.0, max(-1.0, torch.dot(a, b).item() / (a_norm * b_norm)))
    else:
        cosine = 0.0
    return {'finite': True, 'different_values': int(delta.count_nonzero()), 'cosine': cosine,
            'mean_absolute_error': delta.abs().mean().item(), 'max_absolute_error': delta.abs().max().item(),
            'relative_l2_error': error_norm / b_norm if b_norm else None}


def summarize_components(rows, minimum_cosine):
    """Identify the first exact difference and the first invalid or low-cosine stage."""
    def first(pred):
        return next(({key: row[key] for key in ('layer_index_0_based', 'component') if key in row}
                     for row in rows if pred(row)), None)

    def invalid(row):
        return not row.get('finite', False)

    return {'first_deviation': first(lambda row: invalid(row) or row['different_values'] != 0),
            'first_below_logit_cosine_or_invalid': first(
                lambda row: invalid(row) or row['cosine'] < minimum_cosine),
            'components': rows}


class FirstRow:
    """Copy only one detached row per tap; no tensor is serialized."""

    def __init__(self):
        self.rows = {}

    def record(self, layer, component, row):
        key = layer, component
        if key in self.rows:
            raise RuntimeError(f'duplicate first-row trace tap: {key}')
        self.rows[key] = row.detach().flatten().to(device='cpu', copy=True)

    def checked_rows(self, layer_types):
        order = ((None, 'embedding'), (None, 'embedding_norm'),
                 *((i, component) for i in range(len(layer_types)) for component in LAYER_COMPONENTS),
                 (None, 'final_norm'))
        missing = self.rows.keys() ^ set(order)
        if missing:
            raise RuntimeError(f'unexpected first-row trace tap coverage: {min(missing, key=str)}')
        return self.rows, order


def _after(stack, module, record):
    def capture(_, args, output):
        record(output)

    stack.callback(module.register_forward_hook(capture).remove)


def _before(stack, module, record):
    def capture(_, args):
        record(args[0])

    stack.callback(module.register_forward_pre_hook(capture).remove)


def _wrap(stack, owner, name, *, before=None, after=None):
    """Temporarily instrument a non-Module callable without replacing its computation."""
    original = getattr(owner, name)

    def capture(*args, **kwargs):
        if before is not None:
            before(*args, **kwargs)
        output = original(*args, **kwargs)
        if after is not None:
            after(output)
        return output

    stack.callback(setattr, owner, name, original)
    setattr(owner, name, capture)


def _capture_layer(stack, layer, record, qk_row):
    for attribute, component in (
        ('input_layernorm', 'input_norm'), ('post_attention_layernorm', 'post_attention_norm'),
        ('pre_feedforward_layernorm', 'pre_feedforward_norm'), ('post_feedforward_layernorm', 'post_feedforward_norm'),
    ):
        _after(stack, getattr(layer, attribute), lambda value, key=component: record(key, value))
    _before(stack, layer.pre_feedforward_layernorm, lambda value: record('attention_residual', value))
    _after(stack, layer, lambda value: record('layer_residual', value))
    qk_norm_calls = iter(('q_norm', 'k_norm'))

    def qk_norm(output):
        component = next(qk_norm_calls, None)
        if component is None:
            raise RuntimeError('expected exactly two Glimmer Q/K norm calls per layer')
        qk_row(component, output)

    _after(stack, layer.self_attn.qk_norm, qk_norm)


@contextmanager
def reference_layer(tape, layer, index):
    """Measure the actually executed Transformers eager attention, not a reimplementation."""
    from transformers.models.muse_glimmer import modeling_muse_glimmer as implementation

    def record(component, values):
        tape.record(index, component, values[0, 0])

    with ExitStack() as stack:
        # qk_norm sees [batch, heads, seq, dim], unlike the other Module taps.
        _capture_layer(stack, layer, record, lambda key, value: tape.record(index, key, value[0, :, 0]))
        attn, mlp = layer.self_attn, layer.mlp
        for module, component in (
            (attn.q_proj, 'q_projection'), (attn.k_proj, 'k_projection'), (attn.v_proj, 'v_projection'),
            (attn.gate_proj, 'gate_projection'), (attn.o_proj, 'output_projection'),
            (mlp.gate_proj, 'mlp_gate_projection'), (mlp.up_proj, 'mlp_up_projection'),
            (mlp.down_proj, 'mlp_down_projection'),
        ):
            _after(stack, module, lambda value, key=component: record(key, value))
        _before(stack, attn.o_proj, lambda value: record('gated_attention', value))
        _before(stack, mlp.down_proj, lambda value: record('mlp_activation', value))
        eager = implementation.eager_attention_forward

        def capture(module, query, key, value, *args, **kwargs):
            tape.record(index, 'attention_query', query[0, :, 0])
            tape.record(index, 'attention_key', key[0, :, 0])
            tape.record(index, 'attention_value', value[0, :, 0])
            result = eager(module, query, key, value, *args, **kwargs)
            record('attention', result[0])
            return result

        stack.callback(setattr, implementation, 'eager_attention_forward', eager)
        implementation.eager_attention_forward = capture
        yield


def _runtime_layer(stack, tape, layer, index):
    def record(component, values):
        tape.record(index, component, values[0])

    _capture_layer(stack, layer, record, record)
    attn, mlp = layer.self_attn, layer.mlp
    a = attn.geometry
    qkv_widths = (attn.heads * a.key_dim, attn.kv_heads * a.key_dim, attn.kv_heads * a.value_dim,
                  attn.heads * a.value_dim)

    def qkv(values):
        for name, row in zip(('q_projection', 'k_projection', 'v_projection', 'gate_projection'),
                             values[0].split(qkv_widths), strict=True):
            tape.record(index, name, row)

    def gate_up(values):
        gate, up = values[0].chunk(2)
        tape.record(index, 'mlp_gate_projection', gate)
        tape.record(index, 'mlp_up_projection', up)

    bound = attn.attention.arguments

    def attention_inputs(query, *, page_table, k_cache, v_cache, **_):
        record('attention_query', query)
        # Every traced run starts at position zero in a freshly reset request. Read the
        # actual first key/value provided to the paged kernel (staged or persistent).
        page = page_table[0, :1].long()
        key = bound['k_cache'] if k_cache is None else k_cache
        value = bound['v_cache'] if v_cache is None else v_cache
        tape.record(index, 'attention_key', key[page, 0][0])
        tape.record(index, 'attention_value', value[page, 0][0])

    _wrap(stack, attn, 'projection', after=qkv)
    _wrap(stack, attn, 'attention', before=attention_inputs, after=lambda value: record('attention', value))
    _wrap(stack, attn, 'output_projection', before=lambda value: record('gated_attention', value),
          after=lambda value: record('output_projection', value))
    _wrap(stack, mlp, 'gate_up', after=gate_up)
    _wrap(stack, mlp, 'down_proj', before=lambda value: record('mlp_activation', value),
          after=lambda value: record('mlp_down_projection', value))


@contextmanager
def runtime_forward(tape, decoder, *, keep_first_hidden):
    if decoder.weights.shard.world_size != 1:
        raise RuntimeError('first-row trace requires TP1 Glimmer')
    first_hidden = []
    with ExitStack() as stack:
        _wrap(stack, decoder, 'embedding', after=lambda value: tape.record(None, 'embedding', value[0]))
        _after(stack, decoder.embedding_norm, lambda value: tape.record(None, 'embedding_norm', value[0]))
        for i, layer in enumerate(decoder.layers):
            _runtime_layer(stack, tape, layer, i)
        if keep_first_hidden:
            _after(stack, decoder.layers[-1], lambda value: first_hidden.append(value[:1]))
        yield first_hidden


def single_key_value(value, head_dim, groups):
    """A finite softmax over one key is exactly one; expand V using the GQA mapping."""
    return value.reshape(-1, head_dim).repeat_interleave(groups, dim=0).flatten()


class ParityTrace:
    REFERENCE_FIVE = 'reference_five_micro'
    REFERENCE_ONE = 'reference_one_micro'
    REFERENCE_FLASHINFER = 'reference_one_flashinfer_math'
    REFERENCE_HARDWARE = 'reference_one_sm121_native_projections'
    REFERENCE_PADDED_NORMS = 'reference_one_sm121_native_projections_padded_norms'
    REFERENCE_STABLE_NORMS = 'reference_one_sm121_native_projections_stable_norms'
    PREFILL_ONE = 'padded_prefill_one'
    PREFILL_FIVE = 'padded_prefill_five'
    DECODE_ONE = 'standalone_decode_one'

    def __init__(self):
        self.tapes = {path: FirstRow() for path in (
            self.REFERENCE_FIVE, self.REFERENCE_ONE, self.REFERENCE_FLASHINFER,
            self.PREFILL_ONE, self.PREFILL_FIVE, self.DECODE_ONE)}
        self.quantization = []
        self.logits = {}
        self.forwards = {}
        self.hardware = {}
        self.layer_types = ()
        self.head_dim = self.head_groups = None

    def compare_scaling(self, layer, projection, values, input_scale):
        if input_scale is None:
            return
        from hyperflare_recipes.reference.qwen38_quant import _nvfp4_activation_unscaled

        scale = input_scale.reshape(())
        micro = _nvfp4_activation_unscaled(values, input_scale, scale_math='micro') * scale
        flashinfer = _nvfp4_activation_unscaled(values, input_scale, scale_math='flashinfer') * scale
        self.quantization.append({'layer_index_0_based': layer, 'component': projection,
                                  'checkpoint_input_scale': scale.item(),
                                  **compare_vectors(flashinfer.cpu(), micro.cpu())})

    def summarize(self, compare_logits, minimum_cosine):
        checked = {path: tape.checked_rows(self.layer_types) for path, tape in self.tapes.items()}
        comparisons = {}
        logits = []
        pairs = (
            (self.REFERENCE_FIVE, self.REFERENCE_ONE), (self.REFERENCE_FLASHINFER, self.REFERENCE_ONE),
            (self.PREFILL_FIVE, self.PREFILL_ONE), (self.PREFILL_ONE, self.REFERENCE_ONE),
            (self.PREFILL_FIVE, self.REFERENCE_FIVE), (self.PREFILL_ONE, self.REFERENCE_FLASHINFER),
            (self.DECODE_ONE, self.PREFILL_ONE), (self.DECODE_ONE, self.REFERENCE_ONE),
        )
        if self.REFERENCE_HARDWARE in checked:
            pairs += ((self.REFERENCE_HARDWARE, self.REFERENCE_ONE),
                      (self.REFERENCE_HARDWARE, self.REFERENCE_FLASHINFER),
                      (self.PREFILL_ONE, self.REFERENCE_HARDWARE),
                      (self.DECODE_ONE, self.REFERENCE_HARDWARE),
                      (self.REFERENCE_PADDED_NORMS, self.REFERENCE_HARDWARE),
                      (self.PREFILL_ONE, self.REFERENCE_PADDED_NORMS),
                      (self.REFERENCE_STABLE_NORMS, self.REFERENCE_HARDWARE),
                      (self.REFERENCE_HARDWARE, self.REFERENCE_FIVE),
                      (self.REFERENCE_STABLE_NORMS, self.REFERENCE_FIVE),
                      (self.PREFILL_ONE, self.REFERENCE_STABLE_NORMS))
        for candidate, baseline in pairs:
            name = f'{candidate}/{baseline}'
            logits.append(compare_logits(name, 1, self.logits[candidate], self.logits[baseline]))
            a, order = checked[candidate]
            b, _ = checked[baseline]
            comparisons[name] = summarize_components([
                {'layer_index_0_based': layer, 'component': key, **compare_vectors(a[layer, key], b[layer, key])}
                for layer, key in order
            ], minimum_cosine)
        single_key = {}
        for path, (rows, _) in checked.items():
            components = []
            for layer in range(len(self.layer_types)):
                projected_v = rows[layer, 'v_projection']
                attention_v = rows[layer, 'attention_value']
                repeated_v = single_key_value(attention_v, self.head_dim, self.head_groups)
                for component, candidate, baseline in (
                    ('attention_input_v_vs_projected_v', attention_v, projected_v),
                    ('attention_vs_own_repeated_v', rows[layer, 'attention'], repeated_v),
                ):
                    components.append({'layer_index_0_based': layer, 'component': component,
                                       **compare_vectors(candidate, baseline)})
            single_key[path] = summarize_components(components, minimum_cosine)
        return {'input_position_1_based': 1, 'layer_types': self.layer_types,
                'component_cosine_landmark_not_a_gate': minimum_cosine,
                'hyperflare_forwards': self.forwards,
                'hardware_reference_diagnostic_only': self.hardware,
                'standalone_decode_forced_pending_token': True,
                'first_token_logits_diagnostic_only': logits,
                'first_row_comparisons': comparisons, 'causal_first_row_attention_vs_own_v': single_key,
                'nvfp4_scaling_comparison': 'pinned_reference_math_not_hardware_bitwise',
                'same_input_nvfp4_qdq_flashinfer_math_vs_micro': summarize_components(self.quantization, minimum_cosine)}
