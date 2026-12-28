"""Opt-in fused sliding-window staging for pinned Glimmer target verification."""


_WINDOW_IMPORT = 'from .pool import resolve_kv_dtype\n'
_VERIFY_STAGE = '''        else:
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            stage_windows(self.key_cache, k, k_cache, m)
            stage_windows(self.value_cache, v, v_cache, m)
            lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
            if self._active_records is not None:
'''
_FUSED_VERIFY_STAGE = '''        else:
            k_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            v_cache = torch.empty(self.staged_shape, dtype=self.kv_dtype, device=device)
            if self.mode == "verify" and supports_live_window(self.key_cache, self.value_cache, k, v, k_cache, v_cache, m):
                lengths = stage_live_window(self.key_cache, self.value_cache, k, v, k_cache, v_cache, m)
            else:
                stage_windows(self.key_cache, k, k_cache, m)
                stage_windows(self.value_cache, v, v_cache, m)
                lengths = torch.where(m.lengths > 0, m.starts.clamp(max=a.window) + m.lengths, 0).int()
            pages = self.staged_pages
            if self._active_records is not None:
'''


def patch(attention: str) -> str:
    """Substitute only the single-request-capable verify staging branch."""
    for name, needle in (('window import', _WINDOW_IMPORT), ('verify stage', _VERIFY_STAGE)):
        if attention.count(needle) != 1:
            raise RuntimeError(f'expected exactly one pinned Glimmer attention {name} anchor')
    return attention.replace(
        _WINDOW_IMPORT,
        _WINDOW_IMPORT + 'from .live_window_kernel import stage_live_window, supports_live_window\n',
    ).replace(_VERIFY_STAGE, _FUSED_VERIFY_STAGE)
