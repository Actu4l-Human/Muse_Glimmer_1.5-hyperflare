"""CPU checks for the GB10 W4A16 dispatch and K256 activation tile."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import gb10_w4a16 as gb10


class DispatchTests(unittest.TestCase):
    def test_only_signed_contiguous_verify_shapes_and_tactics_are_specialized(self):
        namespace = {}
        exec(gb10._dispatch_source(), namespace)
        eligible = namespace['_use_glimmer_gb10_w4a16']
        for k, n, split in ((6656, 8704, 1), (4096, 6656, 4)):
            query = dict(recipe='nvfp4', activation_mode='a16', source_activation='identity',
                         source_contiguous=True, source_aligned=True, num_tokens=16,
                         expected_m=16, in_features=k, padded_in_features=k, out_features=n)
            tactic = gb10.config((k, n))
            self.assertEqual(tactic['split_k'], split)

            def check(q, c, sms=48, capability=(12, 1)):
                return eligible(SimpleNamespace(**q), SimpleNamespace(**c), sms, capability)

            self.assertTrue(check(query, tactic))
            for excluded in (dict(num_tokens=15, expected_m=15), dict(num_tokens=17, expected_m=17),
                             dict(expected_m=None), dict(in_features=k - 8), dict(out_features=n - 64),
                             dict(source_aligned=False), dict(source_contiguous=False),
                             dict(activation_mode='auto'), dict(recipe='mxfp8'),
                             dict(source_activation='swiglu_bf16')):
                with self.subTest(shape=(k, n), excluded=excluded):
                    self.assertFalse(check(query | excluded, tactic))
            for excluded in (dict(mode='quantized'), dict(a16_backend='auto'), dict(tile_n=32),
                             dict(mma_warps=8), dict(split_k=2)):
                with self.subTest(shape=(k, n), excluded=excluded):
                    self.assertFalse(check(query, tactic | excluded))
            self.assertFalse(check(query, tactic, sms=120, capability=(12, 0)))
            self.assertFalse(check(query, tactic, sms=64))


class ActivationTileTests(unittest.TestCase):
    def test_staged_activation_transactions_and_mma_lanes_are_bijective(self):
        # Execute the same producer and destination arithmetic as the CuTe
        # source with integer coordinates, a deliberately padded row stride and
        # nonzero starting K. All input rows/columns must land in the MMA lane
        # slots, independently for both shared stages.
        copies = []
        arch = SimpleNamespace(cp_async_commit_group=lambda: None)
        namespace = dict(cute=SimpleNamespace(jit=lambda f: f, arch=arch),
                         cutlass=SimpleNamespace(range_constexpr=range),
                         Int32=int, Int64=int, Uint32=int,
                         _cp_async_cg_l2_256b=lambda dst, src: copies.append((dst, src)))
        exec(gb10._activation_stage(), namespace)
        produce = namespace['_gb10_copy_activation']
        offset = namespace['_gb10_activation_offset']
        stride, x_base = 2 * (4096 + 8), 40000
        for stage, k_base in ((0, 256), (8192, 3840)):
            copies.clear()
            for thread in range(128):
                produce(stage, x_base, stride, thread, k_base)
            self.assertEqual(sorted(dst for dst, _ in copies), list(range(stage, stage + 8192, 16)))
            for thread in range(0, 128, 8):
                for batch in range(4):
                    destinations = [copies[4 * tid + batch][0] for tid in range(thread, thread + 8)]
                    self.assertEqual({(dst // 16) % 8 for dst in destinations}, set(range(8)))
            storage = dict(copies)
            for row_pair in range(0, 16, 2):
                for q in range(8):
                    destinations = []
                    for row in (row_pair, row_pair + 1):
                        for quad in range(4):
                            dst = stage + offset(row, quad, q)
                            src = x_base + row * stride + 2 * (k_base + quad * 64 + q * 8)
                            self.assertEqual(storage[dst], src)
                            destinations.append(dst)
                    self.assertEqual({(dst // 16) % 8 for dst in destinations}, set(range(8)))


class PinnedOverlayTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('GB10_W4A16_TEST_SITE'), 'requires the pinned site-packages path')
    def test_pinned_sources_stage_without_importing_cuda(self):
        site = Path(os.environ['GB10_W4A16_TEST_SITE'])
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            stage = Path(temporary)
            gb10.build(site, stage)
            for source in stage.rglob('*.py'):
                compile(source.read_text(), str(source), 'exec')


if __name__ == '__main__':
    unittest.main()
