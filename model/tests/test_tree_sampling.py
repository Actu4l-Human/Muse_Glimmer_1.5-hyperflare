"""Run with the managed CUDA Python. No checkpoint or running server required."""
from dataclasses import dataclass
from importlib.util import find_spec
from types import SimpleNamespace
import unittest


@dataclass(frozen=True)
class Metadata:
    token_ids: object
    lengths: object
    tree_depth: object = None
    tree_mask: object = None


@dataclass(frozen=True)
class Acceptance:
    token_ids: object
    valid: object
    proposed_count: object
    accepted_drafts: object
    offered_drafts: object
    survival: object


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class TreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_spec('torch') is None or find_spec('triton') is None:
            raise unittest.SkipTest('requires the managed GPU environment')
        import torch
        import tree_sampling
        if not torch.cuda.is_available():
            raise unittest.SkipTest('requires CUDA')
        cls.t, cls.tree = torch, tree_sampling

    def setUp(self):
        t = self.t
        self.m = Metadata(t.arange(1, 17, device='cuda'), t.tensor([16], device='cuda', dtype=t.int32))
        self.slots = t.tensor([1], device='cuda')
        self.req = SimpleNamespace(capacity=2, parameters=t.tensor([[1., .95, 0., 1., 0., 0.]] * 2, device='cuda'),
                                   grammar_enabled=t.zeros(2, device='cuda', dtype=t.bool), grammar_delivery=None,
                                   seed=t.tensor([456, 9187], device='cuda'))
        q = t.zeros((1, 15, 16), device='cuda')
        ids = t.zeros_like(q, dtype=t.int64)
        ids[0, :, 0] = self.m.token_ids[1:]
        q[:, :, 0] = 1
        for parent in (0, 2, 4, 6, 7):
            q[0, parent, :2] = .5
            ids[0, parent, 1] = parent + 100
        self.proposal = SimpleNamespace(support_ids=ids, support_probabilities=q,
                                        base_offset=t.tensor([60], device='cuda'))
        self.pids = t.arange(16, device='cuda').view(1, 16, 1).expand(1, 16, 64).contiguous() + 100
        self.p = t.zeros((1, 16, 64), device='cuda')
        self.p[:, :, 0] = 1
        self.valid = t.ones((1, 16), device='cuda', dtype=t.bool)
        self.a = Acceptance(t.full((1, 16), -1, dtype=t.int64, device='cuda'), self.valid[:, 0].clone(),
                            t.tensor([3], dtype=t.int32, device='cuda'), t.tensor([2], dtype=t.int32, device='cuda'),
                            t.tensor([11], dtype=t.int32, device='cuda'), t.full((1, 15), .25, device='cuda'))
        self.a.token_ids[0, :3] = t.tensor([2, 3, 102], device='cuda')

    def plan(self):
        return self.tree.plan_tree(self.m, self.proposal, self.req, self.slots)

    def route(self):
        m, limit, seed = self.plan()
        return self.tree.finish_tree(m, self.proposal, self.a, limit, seed, self.pids, self.p, self.valid)

    def test_leaf_masks_exclude_siblings_and_preserve_main_prefix(self):
        m, limit, _ = self.plan()
        self.assertEqual(limit.item(), 12)
        self.assertEqual(m.token_ids.tolist(), list(range(1, 13)) + [106, 104, 102, 100])
        for row, depth in enumerate([*range(12), 7, 5, 3, 1]):
            self.assertEqual(int(m.tree_depth[row]), depth)
            visible = {i for i in range(16) if int(m.tree_mask[row]) & 1 << i}
            self.assertEqual(visible, set(range(depth)) | {row})

    def test_path_uses_bonus_logits_and_all_state_from_matched_leaf(self):
        t = self.t
        m, _, _ = self.plan()
        a, path = self.route()
        self.assertEqual(a.token_ids[0, :5].tolist(), [2, 3, 102, 114, -1])
        self.assertEqual((a.proposed_count.item(), a.accepted_drafts.item()), (4, 3))
        self.assertEqual(a.survival[0].tolist(), [1.] * 3 + [0.] * 8 + [-1.] * 4)
        row = t.arange(16, device='cuda').view(16, 1)
        inputs, h, logits, aux, records = self.tree.compact_path(
            path, m.token_ids, row, row + 20, row + 40, [(row + 60, row + 80), (row + 100, row + 120)])
        self.assertEqual(inputs[0, :4].tolist(), [1, 2, 3, 102])
        for i, tensor in enumerate((h, logits, aux, *records[0], *records[1])):
            self.assertEqual((tensor[:4, 0] - i * 20).tolist(), [0, 1, 2, 14])

    def test_partial_lengths_and_prefix_penalties_never_create_branches(self):
        for count in (0, 1, 5, 15, 16):
            self.m.lengths.fill_(count)
            self.req.parameters[1, 3] = 1.1 if count == 16 else 1.
            m, limit, _ = self.plan()
            self.assertEqual(limit.item(), count)
            self.assertEqual(m.tree_mask.tolist(), [(1 << (i + 1)) - 1 if i < count else 0 for i in range(16)])
            self.assertEqual(m.tree_depth.tolist(), list(range(count)) + [0] * (16 - count))
        self.req.parameters[1, 3] = 1.
        self.req.grammar_enabled[1] = True
        self.assertEqual(self.plan()[1].item(), 16)
        a, _ = self.route()
        self.assertEqual(a.survival.tolist(), self.a.survival.tolist())

    def test_async_grammar_is_unsafe_even_when_the_primary_mask_allows_all(self):
        self.req.grammar_delivery = SimpleNamespace(row_mask_index=self.t.full((16,), -1, device='cuda'))
        with self.assertRaisesRegex(ValueError, 'synchronous grammar'):
            self.plan()

    def test_invalid_leaf_and_unmatched_residual_do_not_extend(self):
        for mode in ('invalid', 'miss', 'transition'):
            self.valid.fill_(True)
            if mode == 'invalid':
                self.valid[0, 14] = False
            elif mode == 'miss':
                self.pids[0, 2, 0] = 57
            else:
                self.proposal.support_ids[0, 2, 1] = self.pids[0, 2, 0] = 200023
            a, path = self.route()
            self.assertEqual(a.proposed_count.item(), 3)
            self.assertEqual(a.token_ids[0, 2].item(), {'miss': 57, 'transition': 200023}.get(mode, 102))
            self.assertEqual(path.tolist(), list(range(16)))

    def test_shared_noise_couples_by_token_not_support_order_on_replay(self):
        t = self.t
        # q=(.5,.125,.375), p=(0,.25,.75). Conditional on rejection of
        # the first token, the residual equals the normalized alternatives.
        self.proposal.support_ids[0, 2, 2] = 0
        self.proposal.support_probabilities[0, 2, :3] = t.tensor([.5, .125, .375], device='cuda')
        self.pids[0, 2, :2] = t.tensor([0, 102], device='cuda')
        self.p[0, 2, :2] = t.tensor([.75, .25], device='cuda')
        stream = t.cuda.Stream()
        stream.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(stream):
            self.route()
        t.cuda.current_stream().wait_stream(stream)
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph, stream=stream):
            a, path = self.route()
        observed = t.empty((512, 2), device='cuda', dtype=t.int64)
        for i in range(len(observed)):
            self.proposal.base_offset.fill_(60 * i)
            graph.replay()
            observed[i, 0] = a.token_ids[0, 2]
            observed[i, 1] = path[3]
        self.assertTrue((observed[:, 1] == 14).all().item())
        self.assertEqual(set(observed[:, 0].tolist()), {0, 102})
        self.assertAlmostEqual((observed[:, 0] == 102).float().mean().item(), .25, delta=.07)


if __name__ == '__main__':
    unittest.main()
