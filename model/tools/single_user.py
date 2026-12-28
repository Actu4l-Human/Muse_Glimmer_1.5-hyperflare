"""Build minimal Glimmer overlays in a private export directory, never in site-packages."""
import hashlib
import json
from pathlib import Path
import shutil

from glimmer_checkpoint import ASSISTANT, TARGET


TOOLS = Path(__file__).resolve().parent
GLIMMER = Path('recipes/muse_glimmer')
# Each experiment is compared separately to control. Only the kernel bundle combines changes.
VARIANTS = {
    'solo': (),
    'swiglu': ('swiglu',),
    'window': ('window',),
    'norm-rope': ('norm-rope',),
    'fused': ('swiglu', 'window', 'norm-rope'),
    'calibrated': ('calibrated',),
    'selector': ('selector',),
}
INPUTS = {
    'swiglu': (),
    'window': ('live_window.py', 'live_window_kernel.py'),
    'norm-rope': ('norm_rope.py', 'norm_rope_kernel.py'),
    'calibrated': ('selector.json',),
    'selector': ('selector.json',),
}


def identity(kind):
    files = {'single_user.py'}
    for variant in VARIANTS[kind]:
        files.update(INPUTS[variant])
    return {name: hashlib.sha256((TOOLS / name).read_bytes()).hexdigest() for name in sorted(files)}


def _replace(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f'Glimmer patch does not uniquely match the pinned recipe: {old!r}')
    return text.replace(old, new, 1)


def _swiglu(text):
    # b12x rounds both SiLU and the product to BF16 before NVFP4 packing. Both
    # projections keep their checkpoint activation scales, including on prefill.
    # source_activation alone still materializes the activation when tuning is
    # off. Select the packing kernel explicitly without changing the GEMM plan.
    text = _replace(text, 'from hyperflare_recipes.components.linear import prepare_projection',
                    'from b12x.gemm.blockscaled import BlockscaledConfig\n'
                    'from hyperflare_recipes.components.linear import QuantizedProjection, prepare_projection')
    text = _replace(text, '        self.down_proj = prepare_projection(\n            scratch.mlp_act,',
                    '        self.down_proj = QuantizedProjection(\n            scratch.mlp_gate_up,')
    text = _replace(text, '            name=name + ".down_proj",',
                    '            name=name + ".down_proj",\n            source_activation="swiglu_bf16",\n'
                    '            plan_override=BlockscaledConfig(mode="quantized", fuse_swiglu=True).to_dict(),')
    text = _replace(text, '''        gate, up = projected.chunk(2, dim=-1)
        act = (F.silu(gate) * up).contiguous()
        out = self.down_proj(act)''', '        out = self.down_proj(projected)')
    # This is scratch, not a learned weight. Remove the now unused intermediate.
    for line in ('import torch.nn.functional as F', '    mlp_act: torch.Tensor',
                 '        mlp_act = feedforward_cursor.zeros((tokens, local_inter), torch.bfloat16)',
                 '            mlp_act=mlp_act,', '            mlp_act=self.mlp_act[:tokens],'):
        text = _replace(text, line + '\n', '')
    return text


def adapter(path):
    values = json.loads(path.read_text())
    if (not isinstance(values, dict) or values.get('target') != TARGET.revision
            or values.get('assistant') != ASSISTANT.revision):
        raise ValueError('selector adapter is not for the pinned checkpoint pair')
    temperature = values.get('temperature')
    gains = values.get('successor_gain')
    if (type(temperature) is not float or not .75 <= temperature <= 1.25
            or not isinstance(gains, list) or len(gains) != 256
            or not all(type(g) is float and .75 <= g <= 1.25 for g in gains)):
        raise ValueError('invalid proposal temperature or selector channel gains')
    return temperature, gains


def build(kind, source, destination):
    """Stage patched modules only. Python resolves unchanged siblings in the managed package."""
    changes = VARIANTS[kind]
    for package in (Path('.'), Path('components'), Path('recipes'), GLIMMER):
        target = destination / package
        target.mkdir()
        original = source / package
        (target / '__init__.py').write_text((original / '__init__.py').read_text()
                                            + f'\n__path__.append({str(original)!r})\n')
    glimmer = destination / GLIMMER
    if 'swiglu' in changes:
        (glimmer / 'decoder.py').write_text(_swiglu((source / GLIMMER / 'decoder.py').read_text()))
    if 'window' in changes or 'norm-rope' in changes:
        text = (source / GLIMMER / 'attention.py').read_text()
        if 'window' in changes:
            import live_window
            text = live_window.patch(text)
            shutil.copyfile(TOOLS / 'live_window_kernel.py', glimmer / 'live_window_kernel.py')
        if 'norm-rope' in changes:
            import norm_rope
            text = norm_rope.patch(text)
            (glimmer / 'model.py').write_text(norm_rope.patch_model((source / GLIMMER / 'model.py').read_text()))
            shutil.copyfile(TOOLS / 'norm_rope_kernel.py', glimmer / 'norm_rope_kernel.py')
        (glimmer / 'attention.py').write_text(text)
    if 'calibrated' in changes or 'selector' in changes:
        temperature, gains = adapter(TOOLS / 'selector.json')
        if 'calibrated' in changes:
            if temperature == 1.:
                raise ValueError('fitted temperature is the control; no separate export')
            # Apply before filtering and drawing: the verifier sees the exact q that was sampled.
            path = Path('components/draft_sampling.py')
            prefix, walk = (source / path).read_text().split('def _fused_selector_draft_walk(')
            walk, suffix = walk.split('def _tensor_ok(')
            walk = _replace(walk, 'score = tl.math.div_rn(score, temp_divisor)',
                            f'score = tl.math.div_rn(score, temp_divisor * {temperature!r})')
            (destination / path).write_text(prefix + 'def _fused_selector_draft_walk(' + walk + 'def _tensor_ok(' + suffix)
        if 'selector' in changes:
            # The derived table is a persistent numeric buffer, not an unchanged
            # checkpoint view. Only the unadjusted input can be transient.
            path = GLIMMER / 'draft_weights.py'
            old = '''            "candidate_selector.successor_codebook",
        ))'''
            new = f'''        ))
        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        table = loader.load_tensor("candidate_selector.successor_codebook", temporary=True)
        gain = torch.tensor({gains!r}, dtype=torch.float32, device=table.device)
        successor = persistent_empty(table.shape, dtype=table.dtype, device=table.device)
        torch.mul(table, gain, out=successor)
        record_numeric_tensor(successor)
        values = (*values, successor)'''
            (destination / path).write_text(_replace((source / path).read_text(), old, new))
