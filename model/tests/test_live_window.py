"""Exact staging and CUDA replay comparisons; run in the managed Ignition venv."""

from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple
import unittest

from live_window import patch


class Metadata(NamedTuple):
    starts: object
    lengths: object
    state_rows: object
    query_start_loc: object


class PatchTests(unittest.TestCase):
    def test_pinned_verify_anchors_and_reapplication(self):
        recipe = find_spec('hyperflare_recipes')
        if recipe is None:
            self.skipTest('requires the managed Hyperflare recipe')
        source = (Path(recipe.origin).parent / 'recipes/muse_glimmer/attention.py').read_text()
        overlay = patch(source)
        compile(overlay, 'attention.py', 'exec')
        with self.assertRaisesRegex(RuntimeError, 'verify stage anchor'):
            patch(overlay)
        with self.assertRaisesRegex(RuntimeError, 'window import anchor'):
            patch(source + '\nfrom .pool import resolve_kv_dtype\n')


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class LiveWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec('torch') is None or find_spec('triton') is None:
            raise unittest.SkipTest('requires managed Torch and Triton')
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a CUDA GPU')
        from hyperflare_recipes.components.window_attention import stage_windows
        from live_window_kernel import stage_live_window, supports_live_window

        cls.torch = torch
        cls.baseline = staticmethod(stage_windows)
        cls.stage = staticmethod(stage_live_window)
        cls.supported = staticmethod(supports_live_window)

    def fixture(self, dtype, *, strided_output=False):
        t = self.torch
        rng = t.Generator(device='cuda').manual_seed(2026)

        def rand(shape):
            return t.randn(shape, device='cuda', generator=rng).bfloat16()

        # Distinct outer/ring/head strides and nonzero storage offsets, as in
        # the pooled continuation views. The extra lanes are not part of K/V.
        history_k = rand((3, 2049, 2, 144)).to(dtype)[:, 1:, :, 8:136]
        history_v = rand((3, 2051, 2, 152)).to(dtype)[:, :2048, :, 16:144]
        key, value = rand((32, 2, 136))[::2, :, 8:], rand((16, 2, 264))[:, :, 8::2]
        # Exercise the FP8 clamp and subnormal/negative-zero conversion edges.
        key[:, 0, :8] = t.tensor([-1024, 1024, -448, 448, 2**-10, -2**-10, 0., -0.], device='cuda')
        value[:, 1, :8] = -key[:, 0, :8]
        key_width, value_width = (144, 152) if strided_output else (128, 128)
        staged_k = t.empty((17, 128, 2, key_width), dtype=dtype, device='cuda')[..., -128:]
        staged_v = t.empty((17, 128, 2, value_width), dtype=dtype, device='cuda')[..., :128]
        return (history_k, history_v, key, value, staged_k, staged_v)

    def storage_bits(self, tensor):
        t = self.torch
        return tensor.view(t.uint8 if tensor.dtype == t.float8_e4m3fn else t.int16)

    def poison(self, *outputs):
        for output in outputs:
            bits = self.storage_bits(output)
            bits.fill_(0x7f if bits.dtype == self.torch.uint8 else 0x7fc0)

    def metadata(self, start, count, state, begin):
        t = self.torch
        return Metadata(
            starts=t.tensor([start], dtype=t.int64, device='cuda'),
            lengths=t.tensor([count], dtype=t.int32, device='cuda'),
            state_rows=t.tensor([state], dtype=t.int64, device='cuda'),
            # Query-start storage is also physically strided.
            query_start_loc=t.tensor([begin, -777, begin + count], dtype=t.int32, device='cuda')[::2],
        )

    def assert_staged(self, args, m, live, length):
        t = self.torch
        self.assertEqual(length.tolist(), [live])
        page_end = ((live + 127) // 128) * 128
        for history, candidates, staged in ((args[0], args[2], args[4]), (args[1], args[3], args[5])):
            if live:
                reference = t.empty(staged.shape, dtype=staged.dtype, device=staged.device)
                # Baseline converts gathered history to BF16 before selecting
                # live tokens. Preconvert to avoid relying on eager FP8 indexing.
                self.baseline(history.to(candidates.dtype), candidates, reference, m)
                expected = self.storage_bits(reference[:page_end // 128])
                actual = self.storage_bits(staged[:page_end // 128])
                t.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(t.isnan(staged[page_end // 128:].float()).all().item())

    def test_exact_live_bytes_for_short_full_wrap_and_invalid(self):
        t = self.torch
        for dtype in (t.bfloat16, t.float8_e4m3fn):
            args = self.fixture(dtype, strided_output=True)
            for start, count, state, begin, live in (
                (0, 1, 1, 0, 1),
                (15, 3, 2, 4, 18),
                (120, 8, 2, 0, 128),
                (127, 2, 1, 1, 129),
                (2048, 16, 1, 0, 2064),
                ((1 << 35) + 2047, 3, 2, 2, 2051),
                (4096, 0, 0, 0, 0),
                (51, 1, 0, 0, 0),
                (51, 1, -1, 0, 0),
                (51, 1, 3, 0, 0),
                (-1, 1, 2, 0, 0),
                (51, 1, 2, -1, 0),
                (51, 1, 2, 16, 0),
            ):
                with self.subTest(dtype=dtype, start=start, count=count, state=state, begin=begin):
                    m = self.metadata(start, count, state, begin)
                    self.assertTrue(self.supported(*args, m))
                    self.poison(*args[-2:])
                    self.assert_staged(args, m, live, self.stage(*args, m))

    def test_fullgraph_replay_reads_current_metadata(self):
        t = self.torch
        args = self.fixture(t.bfloat16)
        m = self.metadata(2049, 16, 2, 0)
        baseline = self.baseline
        stages = self.stage
        supported = self.supported

        def forward(hk, hv, k, v, starts, counts, states, query_starts):
            m = Metadata(starts, counts, states, query_starts)
            sk = t.empty((17, 128, 2, 128), device=k.device, dtype=hk.dtype)
            sv = t.empty_like(sk)
            if supported(hk, hv, k, v, sk, sv, m):
                length = stages(hk, hv, k, v, sk, sv, m)
            else:
                baseline(hk, k, sk, m)
                baseline(hv, v, sv, m)
                length = t.where(counts > 0, starts.clamp(max=2048) + counts, 0).int()
            return sk, sv, length

        compiled = t.compile(forward, fullgraph=True, dynamic=False)
        operands = (*args[:4], m.starts, m.lengths, m.state_rows, m.query_start_loc)
        sk, sv, length = compiled(*operands)
        self.assert_staged((*args[:4], sk, sv), m, 2064, length)
        t.cuda.synchronize()
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            sk, sv, length = compiled(*operands)

        # The same captured buffers now hold a shorter request and fewer
        # candidate rows. Poison prior staging to catch stale final-page data
        # and accidental writes to any unreferenced page.
        m.starts.fill_(39)
        m.lengths.fill_(3)
        m.state_rows.fill_(1)
        m.query_start_loc[1].fill_(3)
        self.poison(sk, sv)
        graph.replay()
        self.assert_staged((*args[:4], sk, sv), m, 42, length)


if __name__ == '__main__':
    unittest.main()
