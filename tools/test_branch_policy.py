"""Run directly with the managed CUDA Python. No checkpoint or worker required."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import branches
from test_tree_sampling import Metadata


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class BranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from ignition.components.sampling import DeviceRequestState, RequestAdmission

        directory = cls.enterClassContext(TemporaryDirectory())
        branches.build('tree-async', Path(sys.prefix) / 'lib/python3.12/site-packages', Path(directory))
        sys.path.insert(0, directory)
        cls.addClassCleanup(sys.path.remove, directory)
        from hyperflare_recipes.components import branch_policy, tree_sampling

        cls.t, cls.tree = torch, tree_sampling
        cls.requests = DeviceRequestState.allocate(torch.device('cuda:0'), vocab_size=256, capacity=1)
        cls.requests.admit(0, RequestAdmission(generation=1, seed=9187, top_k=64), [1])
        config = SimpleNamespace(speculative_round_shapes=((1, 16, 16),))
        cls.delivery = branch_policy.attach_tree_grammar(cls.requests, config, SimpleNamespace(token_capacity=16),
                                                         frame=None, shard=None)
        cls.addClassCleanup(cls.delivery.close)

    def setUp(self):
        t = self.t
        self.delivery.row_mask_index.fill_(-1)
        self.requests.grammar_enabled.zero_()
        self.requests.parameters[0, 3] = 1.
        self.slots = t.zeros(1, dtype=t.int32, device='cuda')
        self.m = Metadata(t.arange(1, 17, device='cuda'), t.tensor([16], dtype=t.int32, device='cuda'))
        ids = t.stack((self.m.token_ids[1:], t.arange(100, 115, device='cuda')), dim=-1)[None]
        self.q = t.full(ids.shape, .5, dtype=t.float32, device='cuda')
        self.proposal = SimpleNamespace(support_ids=ids, support_probabilities=self.q,
                                        base_offset=t.tensor([60], device='cuda'))

    def plan(self):
        return self.tree.plan_tree(self.m, self.proposal, self.requests, self.slots)

    def test_tail_value_and_reach_change_the_allocation(self):
        # Every alternative clears the old .02 cutoff, but the projected tail
        # is worth more than even the strongest leaf on a confident sequence.
        self.q[:, :, 0], self.q[:, :, 1] = .95, .05
        m, limit, _ = self.plan()
        self.assertEqual(limit.item(), 16)
        self.assertEqual(m.token_ids.tolist(), self.m.token_ids.tolist())
        # A late ambiguous step now outranks the earlier, less useful options.
        self.q[0, 6] = .5
        m, limit, _ = self.plan()
        self.assertEqual(limit.item(), 15)
        self.assertEqual((m.token_ids[15].item(), m.tree_depth[15].item()), (106, 7))
        self.assertEqual(m.tree_mask[15].item(), (1 << 15) | 127)
        self.q.fill_(.5)
        m, limit, _ = self.plan()
        self.assertEqual(limit.item(), 12)
        self.assertEqual(m.token_ids[12:].tolist(), [103, 102, 101, 100])
        # Changing any discarded sample must not change the branching choice.
        self.q[:, 11:, 0], self.q[:, 11:, 1] = 1., 0.
        self.assertEqual(self.plan()[0].token_ids.tolist(), m.token_ids.tolist())

    def test_no_leaf_on_tail_penalties_or_synchronous_mask(self):
        for length, penalty, sync in ((0, 1., 0), (15, 1., 0), (16, 1.1, 0), (16, 1., 1)):
            self.m.lengths.fill_(length)
            self.requests.parameters[0, 3] = penalty
            self.requests.grammar_enabled[0] = sync
            m, limit, _ = self.plan()
            self.assertEqual(limit.item(), length)
            self.assertEqual(m.token_ids.tolist(), self.m.token_ids.tolist())

    def test_native_verifier_replay_never_uses_a_siblings_grammar(self):
        from hyperflare_recipes.components.vocabulary_topk import (
            PreparedSparseChainVerification, PreparedVocabularyTopKDistributions,
        )
        t, gd = self.t, self.delivery
        # Row zero allows every real token; row one permits only token 101.
        # Both must stay distinguishable from no grammar, including mask index 0.
        gd.masks.zero_()
        gd.masks[0, :8] = -1
        gd.masks[1, 3] = 1 << 5
        logits = t.zeros((1, 16, 256), dtype=t.bfloat16, device='cuda')
        logits[..., 100] = 100
        drafts = self.m.token_ids[1:][None]
        metadata = self.requests, self.slots, self.requests.generation, t.ones_like(self.slots)
        target = PreparedVocabularyTopKDistributions(logits, *metadata, drafts, start=0, runtime=None,
                                                      session=None, coordinator=None, name='tree.mask', max_top_k=64)
        target.prepare()
        m, limit, seed = self.plan()
        rng = SimpleNamespace(generation=self.requests.generation, target_offset=t.zeros_like(self.requests.generation))
        verify = PreparedSparseChainVerification(self.proposal.support_ids, self.q, drafts, target.ids,
                                                  target.probabilities, *metadata, rng=rng, token_limits=limit,
                                                  target_valid=target.valid)
        verify.prepare()

        def propose():
            ids, p, valid = target()
            primary = verify()
            return self.tree.finish_tree(m, self.proposal, primary, limit, seed, ids, p, valid, gd)

        propose()
        graph = t.cuda.CUDAGraph()
        with t.cuda.graph(graph):
            accepted, path = propose()
        # A constraint that first appears after a rejection cannot authorize
        # the bonus either, even while the root has no mask.
        for start, index, tokens in ((0, -1, [100, 100]), (0, 0, [100]), (0, 1, [101]),
                                     (15, 1, [100]), (0, -1, [100, 100])):
            gd.row_mask_index.fill_(-1)
            gd.row_mask_index[start:].fill_(index)
            # Match the external ready event without requiring a live Helios process.
            gd.ready.record(t.cuda.current_stream())
            graph.replay()
            self.assertTrue(accepted.valid.item())
            self.assertEqual(accepted.proposed_count.item(), len(tokens))
            self.assertEqual(accepted.token_ids[0, :len(tokens)].tolist(), tokens)
            self.assertEqual(path[1].item(), 15 if index == -1 else 1)


if __name__ == '__main__':
    unittest.main()
