"""Source-only overlay for the pinned Muse-Glimmer target verifier."""


_IMPORT = 'from .pool import resolve_kv_dtype\n'
_CACHES = '''        if mode in ("prefill", "verify") and geometry.window > 0:
            self.key_cache = key_cache
            self.value_cache = value_cache
'''
_ROTARY = '''        if a.rotary_dim:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
'''
_STOCK = '''        k_cache = v_cache = None
        if a.window < 0:
'''
_COMMIT = '''    def commit(self, counts: torch.Tensor, record, metadata=None) -> None:
        if self.commit_writer is not None and record is not None:
'''


def patch(text: str) -> str:
    """Keep ordinary prefill/decode/verify on the pinned attention path."""
    replacements = (
        ('import', _IMPORT, _IMPORT + 'from .tree_attention_kernel import attend_tree\n'),
        ('cache bindings', _CACHES, _CACHES.replace(
            'mode in ("prefill", "verify") and geometry.window > 0',
            'mode == "verify" or (mode == "prefill" and geometry.window > 0)',
        )),
        ('rotary positions', _ROTARY, '''        if a.rotary_dim:
            positions = m.positions
            if getattr(m, 'tree_mask', None) is not None:
                positions = m.starts + m.tree_depth
            frequencies = positions.clamp_min(0).float()[:, None] * self.inverse[None]
'''),
        ('forward dispatch', _STOCK, '''        if getattr(m, 'tree_mask', None) is not None:
            if self.mode != "verify" or m.max_query_tokens != 16:
                raise ValueError("Glimmer tree attention requires width-16 verify metadata")
            attended = attend_tree(q, k, v, self.key_cache, self.value_cache, m, a.window)
            if self._active_records is not None:
                self._active_records.append((k, v))
            return attended, gate

''' + _STOCK),
        ('commit dispatch', _COMMIT, '''    def commit(self, counts: torch.Tensor, record, metadata=None) -> None:
        m = metadata
        if getattr(m, 'tree_mask', None) is not None:
            if record is None:
                return
            if self.geometry.window < 0:
                k, v = record
                # Records already follow the accepted path; map its dense offsets to
                # ordinary physical slots, never the original candidate-row slots.
                columns = m.positions.clamp_min(0) // PAGE_TOKENS
                page_row = m.page_table[0]
                pages = page_row[columns.clamp_max(page_row.numel() - 1)]
                offset = m.positions - m.starts[0]
                slots = torch.where(
                    (m.positions >= 0) & (offset >= 0) & (offset < counts[0])
                    & (columns < page_row.numel()) & (pages >= 0),
                    pages.long() * PAGE_TOKENS + m.positions.remainder(PAGE_TOKENS),
                    -1,
                )
                self.writer(k, v, slots)
                return
        if self.commit_writer is not None and record is not None:
'''),
    )
    for name, old, _ in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f'expected exactly one pinned Glimmer attention {name} anchor')
    for _, old, new in replacements:
        text = text.replace(old, new, 1)
    return text
