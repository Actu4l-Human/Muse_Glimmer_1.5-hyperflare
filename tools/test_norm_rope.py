"""Focused GPU checks for the pinned Glimmer norm fusion (no model weights needed)."""

import unittest


@unittest.skipUnless(__name__ == "__main__", "run directly with the managed CUDA Python")
class NormRopeGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the Glimmer Triton kernels")

        import norm_rope_kernel
        from transformers.models.muse_glimmer.modeling_muse_glimmer import (
            MuseGlimmerRMSNorm,
            MuseGlimmerTextCenteredRMSNorm,
        )

        cls.t = torch
        cls.qk_norm_rope = staticmethod(norm_rope_kernel.qk_norm_rope)
        cls.centered_norm_residual = staticmethod(norm_rope_kernel.centered_norm_residual)
        cls.rms = MuseGlimmerRMSNorm(128, eps=1e-5, with_scale=False).eval()
        cls.centered = MuseGlimmerTextCenteredRMSNorm(6656, eps=1e-8).eval()

    def _inputs(self, tokens):
        t = self.t
        generator = t.Generator(device="cuda").manual_seed(386)
        # Use the real split-QKVG layout; K starts at a nonzero offset and both
        # input row strides differ from the corresponding contiguous output.
        packed = t.randn((tokens, 8704), device="cuda", dtype=t.bfloat16, generator=generator)
        q, k, _, _ = packed.split((4096, 256, 256, 4096), dim=-1)
        if tokens:
            k[0].zero_()
        if tokens > 1:
            q[1].mul_(0.0001)  # makes the epsilon term dominate the first Q norm
        cases = t.tensor([-1, 0, 1, 63, 2047, 2048, 2049, 65535, 131071], device="cuda", dtype=t.int32)
        # Exercise metadata stride as well as nonzero and negative pad positions.
        positions = t.empty((tokens, 2), device="cuda", dtype=t.int32)[:, 1]
        positions.copy_(cases.repeat((tokens + len(cases) - 1) // len(cases))[:tokens])
        inv = 1.0 / (500000.0 ** (t.arange(0, 128, 2, device="cuda", dtype=t.float32) / 128))
        return packed, (q.view(tokens, 32, 128), k.view(tokens, 2, 128), positions, inv)

    def _qk_reference(self, q, k, positions, inverse, rotary_dim):
        t = self.t
        q, k = self.rms(q) * 3.87, self.rms(k)
        if rotary_dim:
            phase = positions.clamp_min(0).float()[:, None] * inverse[None]
            angle = t.cat((phase, phase), -1)
            cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()

            def rotate(x):
                left, right = x.chunk(2, -1)
                return x * cos[:, None] + t.cat((-right, left), -1) * sin[:, None]

            q, k = rotate(q), rotate(k)
        return q.contiguous(), k.contiguous()

    def _check_qk(self, actual, expected):
        t = self.t
        for out, ref in zip(actual, expected, strict=True):
            self.assertTrue(out.is_contiguous())
            t.testing.assert_close(out, ref, rtol=0, atol=0)

    def test_split_projection_sliding_and_global(self):
        t = self.t
        for tokens in (0, 1, 9, 19):
            _, (q, k, positions, inverse) = self._inputs(tokens)
            for rotary_dim in (0, 128):
                with self.subTest(tokens=tokens, rotary_dim=rotary_dim):
                    args = (q, k, positions, inverse) if rotary_dim else (q, k, None, None)
                    out = self.qk_norm_rope(*args, 1e-5, 3.87, rotary_dim)
                    self._check_qk(out, self._qk_reference(*args, rotary_dim))
                    if tokens:
                        t.testing.assert_close(out[1][0], t.zeros_like(out[1][0]), rtol=0, atol=0)

    def _residual_inputs(self):
        t = self.t
        generator = t.Generator(device="cuda").manual_seed(387)
        shape = (5, 6656)
        branch = t.randn(shape, device="cuda", dtype=t.bfloat16, generator=generator)
        residual = t.randn(shape, device="cuda", dtype=t.bfloat16, generator=generator)
        weight = t.randn(shape[-1], device="cuda", dtype=t.bfloat16, generator=generator) * 0.125
        # 1 + 2^-8 is exactly halfway between two BF16 numbers. The norm must
        # round to 1 *before* adding -1, leaving zero rather than 2^-8.
        branch[0].fill_(0.5)
        residual[0].fill_(-1)
        weight[::2] = 2**-8
        branch[1].zero_()
        self.centered.weight = t.nn.Parameter(weight, requires_grad=False)
        return branch, residual, weight

    def _check_residual(self, out, branch, residual):
        t = self.t
        normed = self.centered(branch)
        expected = residual + normed
        self.assertTrue(out.is_contiguous())
        t.testing.assert_close(out[:2], expected[:2], rtol=0, atol=0)
        t.testing.assert_close(out[0, ::2], t.zeros_like(out[0, ::2]), rtol=0, atol=0)
        # The full-width Triton sum is not the ATen FP32 reduction tree. A
        # BF16 tie may move by one rounding step of the branch or the sum.
        different = (out != expected).to(t.float32).mean().item()
        self.assertLess(different, 0.001)
        magnitude = t.maximum(normed.abs().float(), expected.abs().float())
        ulp = t.ldexp(t.ones_like(magnitude), t.frexp(magnitude)[1] - 8)
        self.assertTrue(((out.float() - expected.float()).abs() <= ulp).all().item())

    def test_centered_sandwich_residual_rounds_before_adding(self):
        branch, residual, weight = self._residual_inputs()
        before = branch.clone(), residual.clone()
        out = self.centered_norm_residual(branch, residual, weight, 1e-8)
        self._check_residual(out, branch, residual)
        for actual, original in zip((branch, residual), before, strict=True):
            self.t.testing.assert_close(actual, original, rtol=0, atol=0)

    def test_fullgraph_and_cuda_graph_replay_read_current_inputs(self):
        t = self.t
        packed, args = self._inputs(19)
        branch, residual, weight = self._residual_inputs()
        qk_norm_rope, centered_norm_residual = self.qk_norm_rope, self.centered_norm_residual

        def f(q, k, positions, inverse, branch, residual, weight):
            q, k = qk_norm_rope(q, k, positions, inverse, 1e-5, 3.87, 128)
            return q, k, centered_norm_residual(branch, residual, weight, 1e-8)

        inputs = (*args, branch, residual, weight)
        compiled = t.compile(f, fullgraph=True, dynamic=False)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            q, k, out = compiled(*inputs)
        t.cuda.current_stream().wait_stream(stream)
        self._check_qk((q, k), self._qk_reference(*args, 128))
        self._check_residual(out, branch, residual)

        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, stream=stream):
            q, k, out = compiled(*inputs)
        packed[1:].neg_()
        args[2].add_(267)
        residual[2:].mul_(0.25)
        graph.replay()
        self._check_qk((q, k), self._qk_reference(*args, 128))
        self._check_residual(out, branch, residual)


if __name__ == "__main__":
    unittest.main()
