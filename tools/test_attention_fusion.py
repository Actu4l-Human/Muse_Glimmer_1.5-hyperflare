"""Pinned reference comparisons without model weights; run directly for CUDA tests."""

from dataclasses import replace
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest

import attention_fusion


_RECIPE = Path('recipes/muse_glimmer')


class OverlayTests(unittest.TestCase):
    def test_build_uses_fresh_overlay_and_guards_pinned_anchors(self):
        spec = find_spec('hyperflare_recipes')
        if spec is None:
            self.skipTest('requires the managed recipe')
        source = Path(spec.origin).parent
        original = source / _RECIPE / 'attention.py'
        text = original.read_text()
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as temporary:
            stage = Path(temporary)
            attention_fusion.build(source.parent, stage)
            overlay = stage / 'hyperflare_recipes' / _RECIPE
            patched = (overlay / original.name).read_text()
            compile(patched, original.name, 'exec')
            self.assertEqual(original.read_text(), text)
            self.assertFalse((overlay / 'model.py').exists())
        with self.assertRaisesRegex(RuntimeError, 'expected one pinned attention anchor'):
            attention_fusion.patch(patched)
        with self.assertRaisesRegex(RuntimeError, 'expected one pinned attention anchor'):
            attention_fusion.patch(text.replace('    def _attend_from_qkvg(', '    def renamed('))

    def test_metadata_layout_and_geometry_guards_without_allocating_gpu_storage(self):
        if find_spec('torch') is None or find_spec('triton') is None:
            self.skipTest('requires managed Torch and Triton')
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from attention_fusion_kernel import supports_global, supports_sliding, verify_global, verify_sliding

        with FakeTensorMode():
            b = torch.bfloat16

            def empty(shape, dtype=b, device='cuda:0'):
                return torch.empty(shape, dtype=dtype, device=device)

            packed = empty((16, 8704))
            q, k, v, _ = (part.view(16, -1, 128) for part in packed.split((4096, 256, 256, 4096), -1))
            pages = empty((1, 128), torch.int32)
            m = SimpleNamespace(
                max_query_tokens=16, starts=empty((1,), torch.int64), lengths=empty((1,), torch.int32),
                state_rows=empty((1,), torch.int64), query_start_loc=empty((2,), torch.int32),
                positions=empty((16,), torch.int64), page_table=pages, token_page_table=pages.expand(16, -1),
            )
            source = (q, k, v)
            hk = empty((3, 2100, 2, 128))[:, :2048]
            hv = empty((3, 2112, 2, 128))[:, 1:2049]
            staged = (17, 128, 2, 128)
            inv = empty((64,), torch.float32)
            ck, cv = (empty((32, 128, 2, 128)) for _ in range(2))
            self.assertTrue(supports_sliding(*source, hk, hv, staged, b, m, inv))
            self.assertTrue(supports_global(*source, ck, cv, m))
            for field, bad in (
                ('starts', empty((2,), torch.int64)), ('lengths', m.lengths.long()),
                ('query_start_loc', m.query_start_loc[:1]), ('max_query_tokens', 17),
                ('positions', m.positions.int()), ('positions', empty((16,), torch.int64, 'cpu')),
            ):
                altered = SimpleNamespace(**{**vars(m), field: bad})
                self.assertFalse(supports_sliding(*source, hk, hv, staged, b, altered, inv), field)
                self.assertFalse(supports_global(*source, ck, cv, altered), field)
            for other_q in (q[:, :16], q.float(), q[:0], q[..., ::2], q[0, 0, 0]):
                self.assertFalse(supports_sliding(other_q, k, v, hk, hv, staged, b, m, inv))
                self.assertFalse(supports_global(other_q, k, v, ck, cv, m))
            self.assertFalse(supports_sliding(*source, hk[:, :, :, ::2], hv, staged, b, m, inv))
            self.assertFalse(supports_sliding(*source, hk, hv, (34, *staged[1:]), b, m, inv))
            self.assertFalse(supports_sliding(*source, hk, hv, staged, torch.float8_e4m3fn, m, inv))
            strided_cache = empty((32, 128, 128, 2)).transpose(2, 3)
            self.assertFalse(supports_global(*source, strided_cache, cv, m))
            # Fake CUDA dispatch validates schemas without launching either kernel.
            qo, ko, vo, sk, sv, lengths = verify_sliding(*source, hk, hv, m, inv, 1.e-5, 3.87)
            self.assertEqual((qo.shape, ko.shape, vo.shape), (q.shape, k.shape, v.shape))
            self.assertEqual(sk.shape, sv.shape)
            self.assertEqual(lengths.shape, m.lengths.shape)
            qo, lengths = verify_global(*source, ck, cv, m, 1.e-5, 3.87)
            self.assertEqual(qo.shape, q.shape)
            self.assertEqual(lengths.shape, m.lengths.shape)


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class VerifiedGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a CUDA GPU')

        import attention_fusion_kernel as kernels
        from b12x.preparation import PreparationSession
        from hyperflare_recipes.components.paged_attention import PreparedPagedAttention, PreparedPagedKVWriter
        from hyperflare_recipes.components.paged_batch import Metadata
        from hyperflare_recipes.components.window_attention import stage_windows
        from hyperflare_recipes.recipes.muse_glimmer import attention, model
        from ignition.preparation.scratch import ScratchArena

        temporary = cls.enterClassContext(TemporaryDirectory(dir=Path(__file__).resolve().parent))
        stage = Path(temporary)
        source = Path(attention.__file__)
        attention_fusion.build(source.parents[3], stage)
        staged_source = stage / 'hyperflare_recipes' / _RECIPE / source.name
        # Load the staged class beside the stock class for an in-process A/B.
        # Reuse the same op registration as the low-level and fake-CUDA tests.
        kernel_name = attention.__package__ + '.attention_fusion_kernel'
        sys.modules[kernel_name] = kernels
        cls.addClassCleanup(sys.modules.pop, kernel_name)
        name = attention.__package__ + '._attention_fusion_tests'
        spec = spec_from_file_location(name, staged_source)
        module = sys.modules[name] = module_from_spec(spec)
        cls.addClassCleanup(sys.modules.pop, name)
        spec.loader.exec_module(module)
        cls.t = torch
        cls.kernels = kernels
        cls.metadata_type = Metadata
        cls.baseline_stage = staticmethod(stage_windows)
        cls.baseline = attention.PreparedAttention
        cls.overlay = module.PreparedAttention
        cls.norm = model.norm('rms', dimension=128, eps=1.e-5, with_scale=False)
        cls.old_attention, cls.old_writer = PreparedPagedAttention, PreparedPagedKVWriter
        cls.workspace = ScratchArena('cuda:0', overlap=False)
        cls.session = cls.enterClassContext(PreparationSession(device='cuda:0', autotune=False, compile_workers=0, prime=False))

    def rand(self, shape):
        return self.t.randn(shape, dtype=self.t.bfloat16, device='cuda', generator=self.rng)

    def setUp(self):
        self.rng = self.t.Generator(device='cuda').manual_seed(671)

    def fixture(self, start, count, *, state=1, tokens=16, rotary=True, begin=0):
        t = self.t
        x = self.rand((tokens, 8704))
        q, k, v, gate = (part.view(tokens, -1, 128) for part in x.split((4096, 256, 256, 4096), -1))
        k[0].zero_()
        q[-1].mul_(0.0001)
        pages = t.tensor([[2, 0, 3]], dtype=t.int32, device='cuda')
        m = self.metadata_type.pack(
            t.tensor([start], dtype=t.int64, device='cuda'),
            t.tensor([count], dtype=t.int32, device='cuda'),
            t.tensor([state], dtype=t.int64, device='cuda'), pages,
            t.zeros((1, tokens), dtype=t.int64, device='cuda'), t.ones(1, dtype=t.int32, device='cuda'),
            token_capacity=tokens, max_query_tokens=16,
        )
        if begin:
            m = replace(m, positions=m.positions.roll(begin), query_start_loc=m.query_start_loc + begin)
        inverse = 1.0 / (500000.0 ** (t.arange(0, 128, 2, device='cuda', dtype=t.float32) / 128)) if rotary else None
        return (q, k, v, gate), m, inverse

    def stock_qk(self, q, k, m, inverse):
        t = self.t
        qk = self.norm(q) * 3.87, self.norm(k)
        if inverse is not None:
            phase = m.positions.clamp_min(0).float()[:, None] * inverse[None]
            phase = t.cat((phase, phase), -1)
            c, s = phase.cos().bfloat16(), phase.sin().bfloat16()
            stock = self.baseline.__new__(self.baseline)
            stock.geometry = SimpleNamespace(rotary_dim=128)
            qk = tuple(stock._rotary(a, c, s) for a in qk)
        return tuple(a.contiguous() for a in qk)

    def assert_exact(self, actual, expected):
        self.t.testing.assert_close(actual, expected, atol=0, rtol=0)

    def assert_sliding(self, actual, args, m, inverse, hk, hv, length):
        t = self.t
        q, k, v, sk, sv, lengths = actual
        qr, kr = self.stock_qk(*args[:2], m, inverse)
        self.assert_exact(q, qr)
        self.assert_exact(k, kr)
        self.assert_exact(v, args[2])
        self.assertEqual(lengths.tolist(), [length])
        pages = (length + 127) // 128
        for hist, candidate, stage in ((hk, kr, sk), (hv, args[2], sv)):
            if length:
                reference = t.empty_like(stage)
                self.baseline_stage(hist, candidate, reference, m)
                self.assert_exact(stage[:pages], reference[:pages])

    def test_sliding_metadata_wrap_and_padding_against_stock_stage(self):
        t = self.t
        sliding = self.kernels.verify_sliding
        hk = self.rand((3, 2049, 2, 128))[:, 1:]
        hv = self.rand((3, 2051, 2, 128))[:, :2048]
        for tokens, start, count, state, begin, length in (
            (1, 0, 1, 1, 0, 1), (4, 124, 4, 2, 0, 128), (8, 127, 2, 2, 1, 129),
            (16, 2048, 16, 1, 0, 2064), (16, (1 << 35) + 2047, 3, 2, 3, 2051),
            (16, 2049, 0, 0, 0, 0), (16, 125, 2, 3, 0, 0),
        ):
            with self.subTest(tokens=tokens, start=start, count=count, state=state, begin=begin):
                args, m, inv = self.fixture(start, count, state=state, tokens=tokens, begin=begin)
                self.assertTrue(self.kernels.supports_sliding(*args[:3], hk, hv, (17, 128, 2, 128), t.bfloat16, m, inv))
                actual = sliding(*args[:3], hk, hv, m, inv, 1.e-5, 3.87)
                self.assert_sliding(actual, args, m, inv, hk, hv, length)
        args, m, inv = self.fixture(125, 2)
        m.query_start_loc[1].fill_(17)
        self.assertEqual(sliding(*args[:3], hk, hv, m, inv, 1.e-5, 3.87)[-1].tolist(), [0])

    def prepared_pair(self, q, k, v, m, inverse):
        t = self.t
        sliding = inverse is not None
        shape = (3, 2048, 2, 128) if sliding else (4, 128, 2, 128)
        stock_k, stock_v = self.rand(shape), self.rand(shape)
        fused_k, fused_v = stock_k.clone(), stock_v.clone()
        stage_k, stage_v = (t.zeros((17, 128, 2, 128), device='cuda', dtype=t.bfloat16) for _ in range(2))
        pages = t.arange(17, dtype=t.int32, device='cuda')[None] if sliding else m.page_table
        name = 'attn_kv.sliding' if sliding else 'attn_kv.global'
        q0, k0, v0 = (x.contiguous() for x in (q, k, v))
        slots = t.full_like(m.positions, -1)
        writer = self.old_writer(k0, v0, stock_k, stock_v, slots, session=self.session, name=name + '.write').functional(
            k_cache=None, v_cache=None,
        )
        attention = self.old_attention(
            q0, stage_k if sliding else stock_k, stage_v if sliding else stock_v,
            pages, m.lengths, m.query_start_loc, t.empty_like(q0), mode='verify', width=16,
            window=2047 if sliding else -1, session=self.session, workspace=self.workspace, name=name,
        ).functional(session=self.session, k_cache=None, v_cache=None, cache_seqlens=None,
                     page_table=None, cu_seqlens_q=None)

        def make(cls, ck, cv):
            def write(k, v, slots):
                writer(k, v, slots, k_cache=ck, v_cache=cv)

            layer = cls.__new__(cls)
            t.nn.Module.__init__(layer)
            layer.geometry = SimpleNamespace(key_dim=128, value_dim=128, rotary_dim=128 if sliding else 0,
                                             window=2048 if sliding else -1)
            layer.mode = 'verify'
            layer.heads, layer.kv_heads = 32, 2
            layer.attention = attention
            if not sliding and cls is self.baseline:
                # The stock global path uses the same prepared caches implicitly.
                def bound_attention(q, **kwargs):
                    kwargs.update(k_cache=ck, v_cache=cv)
                    return attention(q, **kwargs)

                layer.attention = bound_attention
            layer.qk_norm, layer.query_factor, layer.inverse = self.norm, 3.87, inverse
            layer.projection = t.nn.Identity()  # Test the real gated path starting at the split projection.
            layer.key_cache, layer.value_cache = ck, cv
            layer._verify_paged_caches = (ck, cv) if not sliding else None
            layer.kv_dtype = t.bfloat16
            layer.staged_pages, layer.staged_shape = pages, tuple(stage_k.shape)
            layer.writer = write if not sliding else None
            layer.commit_writer = write if sliding else None
            layer._active_metadata, layer._active_records = m, []
            return layer

        return make(self.baseline, stock_k, stock_v), make(self.overlay, fused_k, fused_v)

    def test_patched_layers_match_real_gated_attention_and_cache_commit(self):
        t = self.t
        for sliding in (True, False):
            with self.subTest(sliding=sliding):
                # Both variants cross a page boundary and have a packed pad suffix.
                args, m, inv = self.fixture(2047 if sliding else 127, 7, state=2, rotary=sliding)
                baseline, overlay = self.prepared_pair(*args[:3], m, inv)
                packed = t.cat(tuple(a.flatten(1) for a in args), -1)
                before = overlay.key_cache.clone(), overlay.value_cache.clone()
                expect = baseline._forward_gated(packed)
                with t.profiler.profile(activities=[t.profiler.ProfilerActivity.CPU]) as trace:
                    actual = overlay._forward_gated(packed)
                dispatch = 'verify_norm_rope_stage' if sliding else 'verify_norm_paged_write'
                self.assertIn('glimmer_experiment::' + dispatch, {event.name for event in trace.events()})
                self.assert_exact(actual[:7], expect[:7])
                if sliding:
                    for untouched, original in zip((overlay.key_cache, overlay.value_cache), before, strict=True):
                        self.assert_exact(untouched, original)
                    accepted = t.tensor([2], dtype=t.int32, device='cuda')
                    for layer in (baseline, overlay):
                        record, = layer._active_records
                        layer.commit(accepted, record, metadata=m)
                    for updated, original in zip((overlay.key_cache, overlay.value_cache), before, strict=True):
                        self.assert_exact(updated[2, 1:-1], original[2, 1:-1])
                        self.assert_exact(updated[:2], original[:2])
                        self.assertFalse(t.equal(updated[2, [2047, 0]], original[2, [2047, 0]]))
                else:
                    self.assertEqual(overlay._active_records, [])
                    # Padding and absent pages must not write any slots.
                    self.assert_exact(overlay.value_cache[3], before[1][3])
                    self.assert_exact(overlay.value_cache[0, 6:], before[1][0, 6:])
                self.assert_exact(overlay.key_cache, baseline.key_cache)
                self.assert_exact(overlay.value_cache, baseline.value_cache)

    def test_fullgraph_replay_refreshes_positions_starts_and_page_mapping(self):
        t = self.t
        args, m, inverse = self.fixture(2049, 16, state=2)
        global_args, g, _ = self.fixture(127, 16, rotary=False)
        hk, hv = self.rand((3, 2048, 2, 128)), self.rand((3, 2048, 2, 128))
        ck, cv = self.rand((4, 128, 2, 128)), self.rand((4, 128, 2, 128))
        old_ck, old_cv = ck.clone(), cv.clone()
        baseline, _ = self.prepared_pair(*global_args[:3], g, None)
        baseline.key_cache.copy_(old_ck)
        baseline.value_cache.copy_(old_cv)
        sliding, global_write = self.kernels.verify_sliding, self.kernels.verify_global
        supports_sliding, supports_global = self.kernels.supports_sliding, self.kernels.supports_global

        def forward(q, k, v, gq, gk, gv, hk, hv, ck, cv, m, g, inverse):
            if supports_sliding(q, k, v, hk, hv, (17, 128, 2, 128), t.bfloat16, m, inverse) and supports_global(
                gq, gk, gv, ck, cv, g,
            ):
                return (sliding(q, k, v, hk, hv, m, inverse, 1.e-5, 3.87),
                        global_write(gq, gk, gv, ck, cv, g, 1.e-5, 3.87))
            raise AssertionError('expected the one-lane verify geometry')

        def check(outputs, live):
            self.assert_sliding(outputs[0], args, m, inverse, hk, hv, live)
            q, lengths = outputs[1]
            ref, _ = self.stock_qk(*global_args[:2], g, None)
            self.assert_exact(q, ref)
            self.assert_exact(lengths, (g.starts + g.lengths).int())
            flattened = (a.flatten(1) for a in global_args)
            baseline._attend_from_qkvg(*flattened, g.positions.numel(), ck.device)
            self.assert_exact(ck, baseline.key_cache)
            self.assert_exact(cv, baseline.value_cache)

        inputs = (*args[:3], *global_args[:3], hk, hv, ck, cv, m, g, inverse)
        compiled = t.compile(forward, fullgraph=True, dynamic=False)
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            out = compiled(*inputs)
        t.cuda.current_stream().wait_stream(stream)
        check(out, 2064)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, stream=stream):
            out = compiled(*inputs)

        # Change all metadata in place; the captured address of each operand is unchanged.
        m.starts.fill_(123)
        m.lengths.fill_(3)
        m.state_rows.fill_(1)
        m.query_start_loc[1].fill_(3)
        m.positions.fill_(-1)
        m.positions[:3] = t.arange(123, 126, device='cuda')
        g.starts.fill_(128)
        g.lengths.fill_(3)
        g.query_start_loc[1].fill_(3)
        g.positions.fill_(-1)
        g.positions[:3] = t.arange(128, 131, device='cuda')
        g.page_table[0, 1].fill_(3)
        args[0].neg_()
        global_args[1].mul_(0.5)
        out[0][3].fill_(float('nan'))
        out[0][4].fill_(float('nan'))
        ck.copy_(old_ck)
        cv.copy_(old_cv)
        baseline.key_cache.copy_(old_ck)
        baseline.value_cache.copy_(old_cv)
        graph.replay()
        check(out, 126)
        self.assertTrue(t.isnan(out[0][3][1:]).all().item())
        self.assertTrue(t.isnan(out[0][4][1:]).all().item())


if __name__ == '__main__':
    unittest.main()
