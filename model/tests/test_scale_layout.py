"""CPU tests for scope and byte/mode boundaries of the M16 scale cache."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import gb10_projection as gb10
import scale_layout as layout


class DispatchTests(unittest.TestCase):
    def test_only_exact_identity_gate_and_fused_down_select_the_cache(self):
        scope = {}
        exec(layout._packed_guard_source(), scope)
        select = scope['_use_glimmer_scale_layout']
        for (k, n), activation, fuse in ((gb10.GATE, 'identity', False), (gb10.DOWN, 'swiglu_bf16', True)):
            query = dict(recipe='nvfp4', in_features=k, padded_in_features=k, out_features=n,
                         num_tokens=16, expected_m=16, source_activation=activation)
            config = dict(mode='quantized', fuse_swiglu=fuse)

            def eligible(q=query, c=config, sms=48, capability=(12, 1)):
                return select(SimpleNamespace(**q), SimpleNamespace(**c), sms, capability)

            self.assertTrue(eligible())
            for change in (dict(num_tokens=15), dict(num_tokens=17), dict(expected_m=None),
                           dict(num_tokens=512, expected_m=512), dict(padded_in_features=k + 128),
                           dict(recipe='mxfp4'), dict(out_features=n + 64),
                           dict(source_activation='identity' if fuse else 'swiglu_bf16')):
                self.assertFalse(eligible(query | change), change)
            self.assertFalse(eligible(c=config | dict(fuse_swiglu=not fuse)))
            self.assertFalse(eligible(c=config | dict(mode='a16')))
            self.assertFalse(eligible(sms=47))
            self.assertFalse(eligible(capability=(12, 0)))


class ScaleCacheTests(unittest.TestCase):
    def test_cooperative_copy_fills_exact_cache_and_preserves_all_scale_bytes(self):
        class Pointer:
            def __init__(self, data, writable):
                self.data = data
                self.writable = writable
                self.writes = set()

            def __getitem__(self, offset):
                return self.data[offset]

            def __setitem__(self, offset, word):
                if not self.writable or offset in self.writes:
                    raise AssertionError('overlapping shared destination or changed global source')
                self.writes.add(offset)
                self.data[offset] = word

        cute = SimpleNamespace(jit=lambda fn: fn, make_layout=lambda shape, stride=None: (shape, stride),
                               recast_ptr=lambda pointer, dtype: pointer, make_tensor=lambda pointer, shape: pointer)
        scope = dict(cute=cute, cutlass=SimpleNamespace(Constexpr=int), Uint32=int)
        exec(layout._gather_source(), scope)
        exec(layout._compact_layout_source(), scope)
        gather = scope['_load_glimmer_sfa_cache']
        layouts = scope['_compact_scale_layouts'].__func__

        def offset(coord, shape, stride):
            if isinstance(stride, tuple):
                return sum(offset(c, s, d) for c, s, d in zip(coord, shape, stride, strict=True))
            self.assertTrue(0 <= coord < shape)
            return coord * stride

        for (k, _), ab_stages in ((gb10.GATE, 4), (gb10.DOWN, 3)):
            # Use the independent (K64, row-in-32, row-block, K16) global atom
            # geometry with a unique word for each row and group, including padding.
            groups = k // 64
            source = Pointer(list(range(groups * 128)), writable=False)
            cache = Pointer([-1] * (k // 4), writable=True)
            for thread in range(160):
                gather(SimpleNamespace(iterator=source), SimpleNamespace(iterator=cache), thread, 160, groups)
            self.assertEqual(len(cache.writes), k // 4)  # 100% writes, including the partial cooperative round
            (shape, stride), _ = layouts(ab_stages, 64, 8, k // 512)
            for k_tile in range(k // 512):
                for group in range(8):
                    for row in range(16):
                        packed_global_word = 128 * (k_tile * 8 + group) + 4 * row
                        for slot in range(4):
                            dest = offset(((row, 0), ((15, slot), 0, group), k_tile), shape, stride)
                            self.assertEqual((cache.data[dest // 4], dest % 4), (packed_global_word, slot))

    @unittest.skipUnless(os.getenv('GB10_SCALE_LAYOUT_TEST_SITE'), 'requires the pinned site-packages path')
    def test_pinned_overlay_stages_without_a_cuda_import(self):
        site = Path(os.environ['GB10_SCALE_LAYOUT_TEST_SITE'])
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            stage = Path(temporary)
            layout.build(site, stage)
            for source in stage.rglob('*.py'):
                compile(source.read_text(), str(source), 'exec')


if __name__ == '__main__':
    unittest.main()
