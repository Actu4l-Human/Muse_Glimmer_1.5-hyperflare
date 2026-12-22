"""Matched GB10 stock/stream attention trials with signed-control draft tactics."""
from pathlib import Path

import gb10_w4a16 as gb10
import stream_w4a16 as stream
from single_user import GLIMMER, _replace, build as build_recipe


INPUTS = ('matched_projection.py',)
# Per-layer QKV, attention output, MLP gate/up and down, then the vocabulary
# projection. Signed-control graph grids before _fused_selector_draft_walk.
ASSISTANT_SPLITS = {
    'attention.qkv': (6656, 6144, 2),
    'attention.output': (4096, 6656, 4),
    'mlp.gate_up': (6656, 39936, 1),
    'mlp.down': (19968, 6656, 2),
    'head.projection': (6656, 202048, 1),
}
_STREAM_INVOCATION = {'glimmer_stream_target': True}


def _patch_linear(text):
    text = _replace(text, 'import math\n', 'import math\nimport re\n')
    text = _replace(text, 'class QuantizedProjection:', f'''_MATCHED_DRAFT = re.compile(r"speculative1x(\\d+)-tokens\\d+\\.draft\\.(?:layer\\d+\\.)?(.+)")
_MATCHED_DRAFT_SPLITS = {ASSISTANT_SPLITS!r}


def _matched_draft_config(source, weight, output, name, activation_mode):
    match = _MATCHED_DRAFT.fullmatch(name)
    if match is None:
        return None
    width, role = match.groups()
    if role not in _MATCHED_DRAFT_SPLITS:
        raise ValueError(f"{{name}}: unexpected matched draft projection")
    k, n, split = _MATCHED_DRAFT_SPLITS[role]
    rows = int(width) - 1 if role == "head.projection" else {gb10.ROWS}
    if (activation_mode not in ("auto", "a16") or not source.is_cuda
        or not isinstance(weight, blockscaled.NVFP4LinearWeight)
        or weight.in_features != weight.padded_in_features or weight.in_features != k
        or weight.out_features != n or source.shape != (rows, k) or output.shape != (rows, n)
        or not source.is_contiguous() or source.data_ptr() % 16 != 0):
        raise ValueError(f"{{name}}: unsupported matched draft projection geometry or precision")
    from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled

    device = torch.cuda.get_device_properties(source.device)
    if ((device.major, device.minor, device.multi_processor_count) != (12, 1, 48)
        or sm120_consumer_pdl_enabled(source.device, env_var="B12X_NVFP4_TC_GEMV_PDL")):
        raise ValueError(f"{{name}}: matched draft projection requires GB10 without NVFP4 PDL")
    return blockscaled.BlockscaledConfig(mode="a16", a16_backend="tc_gemv", tile_m={gb10.ROWS},
                                         tile_n=64, tile_k=64, mma_warps=4, split_k=split).to_dict()


class QuantizedProjection:''')
    text = _replace(text, '        strided_a: bool = False,\n    ) -> None:',
                    '        strided_a: bool = False,\n        plan_invocation=None,\n    ) -> None:')
    text = _replace(text, '''        if examples is not None and (not isinstance(example_role, str) or not example_role):''', '''        draft_config = _matched_draft_config(source, weight, output, name, activation_mode)
        if draft_config is not None:
            if plan_override is not None or plan_invocation is not None:
                raise ValueError(f"{name}: matched draft tactic cannot be overridden")
            plan_override = draft_config
        if examples is not None and (not isinstance(example_role, str) or not example_role):''')
    return _replace(text, '''            self.plan = _overridden(blockscaled.plan, query, plan_override)
        values, scales, gain, _ = _weight_parts(weight)''', '''            if plan_invocation is None:
                self.plan = _overridden(blockscaled.plan, query, plan_override)
            else:
                tactic = blockscaled.BlockscaledConfig.from_config(plan_override)
                self.plan = blockscaled.plan(query, invocation=plan_invocation, override=tactic)
        values, scales, gain, _ = _weight_parts(weight)''')


def _patch_target(text, streaming):
    text = gb10._patch_attention(text)
    text = _replace(text, f'''    if mode == "verify" and source.ndim == 2 and source.shape[0] == {gb10.ROWS}:
        options = plans.get((source.shape[1], output.shape[-1]))
        if options is not None and source.is_cuda and source.is_contiguous() and source.data_ptr() % 16 == 0:
''', f'''    if mode == "verify" and source.shape[0] == {gb10.ROWS}:
        if source.ndim != 2 or not source.is_cuda or not source.is_contiguous() or source.data_ptr() % 16 != 0:
            raise ValueError("matched target projection requires aligned contiguous CUDA rows")
        options = plans.get((source.shape[1], output.shape[-1]))
        if options is None:
            raise ValueError("matched target projection requires signed shape")
''')
    invocation = f', plan_invocation={_STREAM_INVOCATION!r}' if streaming else ''
    start = '            from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled\n'
    end = '    return prepare_projection(source, weight, output, **kwargs)'
    return gb10._replace_section(text, start, end, f'''        from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
        from b12x.gemm.blockscaled import BlockscaledConfig, NVFP4LinearWeight
        from hyperflare_recipes.components.linear import QuantizedProjection

        device = torch.cuda.get_device_properties(source.device)
        if ((device.major, device.minor, device.multi_processor_count) != (12, 1, 48)
            or not isinstance(weight, NVFP4LinearWeight)
            or weight.in_features != weight.padded_in_features or weight.in_features != source.shape[1]
            or weight.out_features != output.shape[-1]
            or sm120_consumer_pdl_enabled(source.device, env_var="B12X_NVFP4_TC_GEMV_PDL")):
            raise ValueError("matched target projection requires unpadded GB10 NVFP4 without PDL")
        plan = BlockscaledConfig(**options)
        return QuantizedProjection(source, weight, output, plan_override=plan.to_dict(){invocation}, **kwargs)
''')


def _patch_dispatch(text):
    # The draft output has the same M/K/N and split-K as the target output.
    # Keep their plans distinct without altering the stock query or tactic.
    text = _replace(text, '    capability,\n):\n    del (', '    capability,\n    *, glimmer_stream_target=False,\n):\n    del (')
    text = _replace(text, '    capability,\n):\n    import cutlass',
                    '    capability,\n    *, glimmer_stream_target=False,\n):\n    import cutlass')
    text = _replace(text, '''    config = BlockscaledConfig.from_config(FrozenMapping(config_payload))
    fp4 =''', '''    config = BlockscaledConfig.from_config(FrozenMapping(config_payload))
    if glimmer_stream_target and (
        not _use_glimmer_gb10_w4a16(query, config, sm_count, capability)
        or sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
    ):
        raise ValueError("unsupported matched stream target projection")
    fp4 =''')
    text = _replace(text, '''                    if (
                        _use_glimmer_gb10_w4a16(query, config, sm_count, capability)
                        and not sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
                    ):''', '''                    if glimmer_stream_target:''')
    text = _replace(text, '''    if invocation:
        raise ValueError("packed invocation semantics belong in BlockscaledQuery")''', f'''    if invocation and (set(invocation) != {{"glimmer_stream_target"}}
        or invocation["glimmer_stream_target"] is not True or override is None):
        raise ValueError("matched stream target requires an explicitly pinned tactic")''')
    for indent in (16, 12):
        spaces = ' ' * indent
        tail = (f'{spaces}device.identity.sm_count,\n'
                f'{spaces}device.identity.compute_capability,\n')
        text = _replace(text, '\n' + tail, '\n' + tail + f'{spaces}**invocation,\n')
    return text


def build(kind: str, site: Path, stage: Path):
    """Stage a private comparison with the same target and assistant tactics."""
    recipes = site / 'hyperflare_recipes'
    destination = stage / 'hyperflare_recipes'
    if kind == 'matched-stream':
        stream.build(site, stage)
        preparation = stage / 'b12x' / gb10.BLOCKSCALED / '_preparation.py'
        preparation.write_text(_patch_dispatch(preparation.read_text()))
    elif kind == 'matched':
        build_recipe('solo', recipes, destination)
    else:
        raise ValueError(f'unknown matched projection profile {kind!r}')
    relative = GLIMMER / 'attention.py'
    (destination / relative).write_text(_patch_target((recipes / relative).read_text(), kind == 'matched-stream'))
    relative = Path('components/linear.py')
    (destination / relative).write_text(_patch_linear((recipes / relative).read_text()))
