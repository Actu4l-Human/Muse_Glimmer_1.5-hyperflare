"""Source-only patcher for the pinned Muse-Glimmer normalization experiment."""


def _replace(text: str, old: str, new: str, file: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"unexpected pinned Muse-Glimmer {file}: {old.splitlines()[0].strip()!r}")
    return text.replace(old, new, 1)


def patch(attention: str) -> str:
    """Fuse the normalization and rotary stage without changing KV staging."""
    def replace(text, old, new):
        return _replace(text, old, new, "attention.py")

    attention = replace(attention, "from .model import norm\n", "from .norm_rope_kernel import qk_norm_rope\n")
    attention = replace(attention, '''            if geometry.rotary_dim
            else torch.empty(0, dtype=torch.float32, device=source.device)
        )
''', '''        ) if geometry.rotary_dim else None
''')
    attention = replace(
        attention,
        '        self.qk_norm = norm("rms", dimension=geometry.key_dim, eps=config.text["rms_norm_eps"], with_scale=False)\n',
        '        self.qk_eps = float(config.text["rms_norm_eps"])\n',
    )
    attention = replace(attention, '''    def _rotary(self, values: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rotary, tail = values.split(
            (self.geometry.rotary_dim, values.shape[-1] - self.geometry.rotary_dim), -1
        )
        left, right = rotary.chunk(2, -1)
        rotated = torch.cat((-right, left), -1)
        return torch.cat((rotary * cos[:, None] + rotated * sin[:, None], tail), -1)

''', "")
    return replace(attention, '''        q = self.qk_norm(q3) * self.query_factor
        k = self.qk_norm(k3)
        if a.rotary_dim:
            frequencies = m.positions.clamp_min(0).float()[:, None] * self.inverse[None]
            angles = torch.cat((frequencies, frequencies), -1)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            q, k = self._rotary(q, cos, sin), self._rotary(k, cos, sin)
        q = q.contiguous()
        k = k.contiguous()
''', '''        q, k = qk_norm_rope(
            q3, k3, m.positions if a.rotary_dim else None, self.inverse,
            self.qk_eps, self.query_factor, a.rotary_dim,
        )
''')


def patch_model(model: str) -> str:
    """Fuse each centered post-sublayer norm with its following BF16 residual addition."""
    model = _replace(model, "import torch\n\n", """import torch

from .norm_rope_kernel import centered_norm_residual


class _PreparedDecoderLayer(torch.nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        attended, _ = self.self_attn(hidden_states=self.input_layernorm(hidden_states))
        post_attn = self.post_attention_layernorm
        hidden_states = centered_norm_residual(attended, hidden_states, post_attn.weight, post_attn.eps)
        fed = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        post_ffn = self.post_feedforward_layernorm
        return centered_norm_residual(fed, hidden_states, post_ffn.weight, post_ffn.eps)
""", "model.py")
    model = _replace(model, '''    """Assemble one canonical Muse-Glimmer 4-norm centered sandwich decoder layer (no residual gates)."""
''', '''    """Assemble a 4-norm centered sandwich layer with fused post-norm residual adds."""
''', "model.py")
    return _replace(model, '''    _, _, layer_type = canonical_types()
    c = MuseGlimmerTextConfig.from_dict(config.text)
    layer = layer_type.__new__(layer_type)
    torch.nn.Module.__init__(layer)
''', '''    c = MuseGlimmerTextConfig.from_dict(config.text)
    layer = _PreparedDecoderLayer()
''', "model.py")
