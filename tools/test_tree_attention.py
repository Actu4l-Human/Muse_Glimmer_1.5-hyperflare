"""Run directly with the managed Python for the CUDA comparisons."""

from importlib.util import find_spec
from pathlib import Path
from typing import NamedTuple
import unittest

from tree_attention import patch


class Metadata(NamedTuple):
    starts: object
    lengths: object
    page_table: object
    state_rows: object
    tree_mask: object
    tree_depth: object


# Multiple siblings at depths 1, 2, 3, and 6; rows are not logical positions.
_PARENTS = (-1, 0, 0, 1, 2, 1, 3, 4, 5, 6, 9, 10, 10, 11, 12, 13)


class PatchTests(unittest.TestCase):
    def test_pinned_attention_anchors(self):
        recipe = find_spec('hyperflare_recipes')
        if recipe is None:
            self.skipTest('requires the managed Hyperflare recipe')
        source = (Path(recipe.origin).parent / 'recipes/muse_glimmer/attention.py').read_text()
        overlay = patch(source)
        compile(overlay, 'attention.py', 'exec')
        with self.assertRaisesRegex(RuntimeError, 'cache bindings anchor'):
            patch(overlay)
        with self.assertRaisesRegex(RuntimeError, 'import anchor'):
            patch(source + '\nfrom .pool import resolve_kv_dtype\n')
        with self.assertRaisesRegex(RuntimeError, 'rotary positions anchor'):
            patch(source.replace('frequencies = m.positions', 'frequencies = other'))


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class TreeAttentionCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec('torch') is None or find_spec('triton') is None:
            raise unittest.SkipTest('requires managed Torch and Triton')
        import torch

        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires a CUDA GPU')
        from tree_attention_kernel import attend_tree

        cls.torch = torch
        cls.attend = staticmethod(attend_tree)

    def fixture(self, window):
        t = self.torch
        rng = t.Generator(device='cuda').manual_seed(2026)

        def rand(*shape):
            return t.randn(shape, device='cuda', generator=rng).bfloat16()

        # Use noticeably different values per head, distinct K/V strides, and
        # a nonzero storage offset. Real ring state rows are also strided.
        outer, tokens = (3, 2048) if window > 0 else (18, 128)
        hk = rand(outer, tokens + 1, 2, 144)[:, 1:, :, 8:136]
        hv = rand(outer, tokens + 2, 2, 160)[:, :tokens, :, 16:144]
        hv[:, :, 1].add_(0.5)
        return (rand(16, 32, 128), rand(16, 2, 128), rand(16, 2, 128), hk, hv)

    def metadata(self, start, count, *, state=2, parents=_PARENTS):
        t = self.torch
        depths, masks = [], []
        for row, parent in enumerate(parents[:count]):
            depths.append(0 if parent < 0 else depths[parent] + 1)
            masks.append((0 if parent < 0 else masks[parent]) | (1 << row))
        depths.extend([0] * (16 - count))
        masks.extend([0] * (16 - count))

        def tensor(values, dtype=t.int32):
            return t.tensor(values, device='cuda', dtype=dtype)

        # Do not map logical pages in physical order; poison unused page-table lanes.
        pages = tensor([13, -1, 3, -1, 15, -1, 1, -1, 11, -1, 4, -1, 9, -1, 8, -1])[None, ::2]
        return Metadata(tensor([start], t.int64), tensor([count]), pages,
                        tensor([state], t.int64), tensor(masks), tensor(depths))

    def reference(self, args, m, window, parents):
        """Walk parents independently of the supplied bitsets/depth tensors."""
        t = self.torch
        q, k, v, hk, hv = args
        start, count, state = m.starts.item(), m.lengths.item(), m.state_rows.item()
        result = t.zeros_like(q)
        if count == 0:
            return result
        if window > 0:
            old_pos = t.arange(max(0, start - window + 1), start, device=q.device)
            old_k, old_v = hk[state, old_pos % window], hv[state, old_pos % window]
        else:
            old_pos = t.arange(start, device=q.device)
            page = m.page_table[0, old_pos // 128].long()
            old_k, old_v = hk[page, old_pos % 128], hv[page, old_pos % 128]
        all_key = t.cat((old_k, k[:count])).float()
        all_value = t.cat((old_v, v[:count])).float()
        history_index = old_pos.numel()
        visible = t.zeros((count, history_index + count), dtype=t.bool, device=q.device)
        for row in range(count):
            path = []
            node = row
            while node >= 0:
                path.append(node)
                node = parents[node]
            oldest = start + len(path) - window
            visible[row, :history_index] = old_pos >= oldest if window > 0 else True
            visible[row, [history_index + node for node in path]] = True
        # Match the pinned native logit scale but use full-precision softmax/PV.
        grouped_query = q[:count].float().reshape(count, 2, 16, 128)
        logits = t.einsum('rghd,tgd->rght', grouped_query, all_key) / 128**0.5
        p = logits.masked_fill(~visible[:, None, None, :], -t.inf).softmax(dim=-1)
        result[:count] = t.einsum('rght,tgd->rghd', p, all_value).reshape(count, 32, 128).bfloat16()
        return result

    def assert_attention(self, actual, args, m, window, parents=_PARENTS):
        t = self.torch
        expected = self.reference(args, m, window, parents)
        t.testing.assert_close(actual, expected, rtol=0.012, atol=0.0035)
        self.assertEqual(t.count_nonzero(actual[m.lengths.item():]).item(), 0)

    def test_global_cross_page_and_ragged_nan_padding(self):
        t = self.torch
        args = self.fixture(-1)
        for start, count in ((0, 1), (128, 16), (129, 9), (513, 5), (127, 0)):
            with self.subTest(start=start, count=count):
                m = self.metadata(start, count)
                padded = tuple(x.clone() for x in args)
                for x in padded[:3]:
                    x[count:].fill_(t.nan)
                pages, remainder = divmod(start, 128)
                for cache in padded[3:]:
                    cache[m.page_table[0, pages].long(), remainder:].fill_(t.nan)
                    cache[m.page_table[0, pages + 1:].long()] = t.nan
                actual = self.attend(*padded, m, -1)
                self.assert_attention(actual, padded, m, -1)

    def test_window_depth_and_wraparound(self):
        args = self.fixture(2048)
        # Also cross the int32 absolute-position boundary; ring math must use a
        # reduced physical base, not an absolute i32 position.
        for start in (2047, 2048, 2051, (1 << 35) + 3):
            with self.subTest(start=start):
                m = self.metadata(start, 16)
                self.assert_attention(self.attend(*args, m, 2048), args, m, 2048)

    def test_window_includes_self_and_counts_logical_not_physical_depth(self):
        t = self.torch
        start, count, state = 2050, 6, 2
        m = self.metadata(start, count, state=state)
        q, k, v, hk, hv = args = self.fixture(2048)
        for x in args:
            x.zero_()
        # With uniform logits, visible old rows contribute exact fractions.
        # The wrapped slot at distance 2048 must be invisible even to the root.
        hv[state, (start - 2048) % 2048, 0].fill_(4096)
        hv[state, (start - 2047) % 2048, 0].fill_(256)
        hv[state, (start - 2046) % 2048, 0].fill_(512)
        out = self.attend(q, k, v, hk, hv, m, 2048)
        self.assert_attention(out, args, m, 2048)
        self.assertEqual(out[:count, 0, 0].tolist(), [0.375, 0.25, 0.25, 0.0, 0.0, 0.0])
        self.assertEqual(t.count_nonzero(out[:, 16:]).item(), 0)

    def test_branch_isolation_and_read_only_history(self):
        t = self.torch
        for window, start in ((-1, 127), (2048, 2048)):
            with self.subTest(window=window):
                q, k, v, hk, hv = args = self.fixture(window)
                before = hk.clone(), hv.clone()
                m = self.metadata(start, 16)
                normal = self.attend(*args, m, window)
                changed_k, changed_v = k.clone(), v.clone()
                changed_k[2] = q[2, ::16] * 8.0
                changed_v[2].add_(64.0)
                changed_args = q, changed_k, changed_v, hk, hv
                changed = self.attend(*changed_args, m, window)
                self.assert_attention(changed, changed_args, m, window)
                # Candidate 2 belongs only to its subtree (2, 4, 7).
                outsiders = [row for row in range(16) if row not in (2, 4, 7)]
                t.testing.assert_close(changed[outsiders], normal[outsiders], rtol=0, atol=0)
                self.assertGreater((changed[2] - normal[2]).abs().max().item(), 0.25)
                for new, old in zip((hk, hv), before, strict=True):
                    t.testing.assert_close(new, old, rtol=0, atol=0)

    def test_compiled_cuda_graph_replay_reads_dynamic_metadata(self):
        t = self.torch
        attend = self.attend
        for window, start in ((-1, 513), (2048, 2049)):
            with self.subTest(window=window):
                args = self.fixture(window)
                m = self.metadata(start, 16)

                def run(q, k, v, hk, hv, starts, lengths, pages, state, masks, depths):
                    return attend(q, k, v, hk, hv, Metadata(starts, lengths, pages, state, masks, depths), window)

                compiled = t.compile(run, fullgraph=True, dynamic=False)
                operands = (*args, *m)
                self.assert_attention(compiled(*operands), args, m, window)
                t.cuda.synchronize()
                graph = t.cuda.CUDAGraph()
                with t.cuda.graph(graph):
                    captured = compiled(*operands)
                for start, count in ((start + 5, 6), (17, 3), (5, 0), (129, 16)):
                    # Exercise the same captured storage, split changes, a
                    # remapped page/ring state, and neutral linear ancestry.
                    parents = tuple(range(-1, 15))
                    new = self.metadata(start, count, state=1, parents=parents)
                    if window < 0:
                        new.page_table.copy_(new.page_table.roll(1, dims=1))
                    for dest, source in zip(m, new, strict=True):
                        dest.copy_(source)
                    captured.fill_(t.nan)
                    graph.replay()
                    self.assert_attention(captured, args, m, window, parents)


if __name__ == '__main__':
    unittest.main()
