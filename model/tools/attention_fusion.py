"""Pinned Glimmer overlay for fused single-lane target verification."""

from pathlib import Path
from shutil import copyfile

import single_user


INPUTS = ('attention_fusion.py', 'attention_fusion_kernel.py')

_FUSED_VERIFY = '''    def _fused_verify(self, q, k, v, m, a):
        if a.window == 2048 and a.rotary_dim == 128 and supports_sliding(
            q, k, v, self.key_cache, self.value_cache, self.staged_shape, self.kv_dtype, m, self.inverse,
        ):
            q, k, v, key, value, lengths = verify_sliding(
                q, k, v, self.key_cache, self.value_cache, m, self.inverse,
                self.qk_norm.eps, self.query_factor,
            )
            pages = self.staged_pages
            if self._active_records is not None:
                self._active_records.append((k, v))
        elif a.window == -1 and a.rotary_dim == 0 and supports_global(
            q, k, v, *self._verify_paged_caches, m,
        ):
            key, value = self._verify_paged_caches
            q, lengths = verify_global(q, k, v, key, value, m, self.qk_norm.eps, self.query_factor)
            pages = m.page_table
        else:
            return None
        return self.attention(
            q, k_cache=key, v_cache=value, cache_seqlens=lengths,
            page_table=pages, cu_seqlens_q=m.query_start_loc,
        )

'''


def patch(attention: str) -> str:
    """Retain the exact stock graph for other modes, dtypes and geometries."""
    imports = 'from .model import norm\n'
    bindings = '''        key_cache = pool.cache(layer, "key")
        value_cache = pool.cache(layer, "value")
'''
    method = '    def _attend_from_qkvg(\n'
    before_norm = '''        v = v.view(tokens, self.kv_heads, a.value_dim).contiguous()
        q = self.qk_norm(q3) * self.query_factor
'''
    for old, new in (
        (imports, imports + 'from .attention_fusion_kernel import supports_global, supports_sliding, verify_global, verify_sliding\n'),
        (bindings, bindings + '''        self._verify_paged_caches = (
            (key_cache, value_cache) if mode == "verify" and geometry.window == -1 and geometry.rotary_dim == 0 else None
        )
'''),
        (method, _FUSED_VERIFY + method),
        (before_norm, '''        v = v.view(tokens, self.kv_heads, a.value_dim)
        if self.mode == "verify":
            fused = self._fused_verify(q3, k3, v, m, a)
            if fused is not None:
                return fused, gate
        v = v.contiguous()
        q = self.qk_norm(q3) * self.query_factor
'''),
    ):
        if attention.count(old) != 1:
            raise RuntimeError(f'expected one pinned attention anchor: {old.splitlines()[0].strip()}')
        attention = attention.replace(old, new, 1)
    return attention


def build(site: Path, stage: Path):
    source = site / 'hyperflare_recipes'
    destination = stage / 'hyperflare_recipes'
    path = single_user.GLIMMER / 'attention.py'
    text = patch((source / path).read_text())
    single_user.build('solo', source, destination)
    (destination / path).write_text(text)
    kernel = Path(__file__).with_name('attention_fusion_kernel.py')
    copyfile(kernel, destination / single_user.GLIMMER / kernel.name)
