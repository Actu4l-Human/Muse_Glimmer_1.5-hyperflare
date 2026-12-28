"""Offline checks for fixed candidate replay and the contextual tree gate."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from context_tree import use_tree
from native_switch import _covered, route
import draft_study
from trajectory import digest, prompts, validate


class TrajectoryTests(unittest.TestCase):
    def test_corpus_change_prevents_reusing_old_traces_but_preserves_comparable_subset(self):
        workload = draft_study.benchmark.options(['--seed', '9187', '--receipt', 'unused'])
        original = list(prompts(workload, 'original'))
        extended = list(prompts(workload, 'extended'))
        self.assertEqual(extended[:4], original)
        self.assertNotEqual(digest(original), digest(extended))
        self.assertEqual({domain for domain, _, _ in extended[4:]}, {'code', 'prose', 'reasoning', 'extraction'})
        self.assertEqual(len({seed for _, _, seed in extended}), len(extended))

    def test_full_round_can_overshoot_budget_but_cannot_start_after_it(self):
        row = dict(commit=16, candidates=list(range(16)), top1=[0] * 16, logits_sha256='a' * 64)
        validate([row, row], 18, 16)
        for rows, budget in (([row, row], 17), ([row], 18), ([], 16)):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                validate(rows, budget, 16)

    def test_invalid_embedding_indices_and_unsafe_commit_lengths_fail_before_launch(self):
        row = dict(commit=16, candidates=list(range(16)), top1=[0] * 16, logits_sha256='a' * 64)
        for changes in (dict(candidates=[0] * 15), dict(candidates=[-1] * 16), dict(candidates=[16] * 16),
                        dict(candidates=[True] * 16), dict(commit=0), dict(commit=True), dict(commit=17),
                        dict(logits_sha256=None), dict(logits_sha256='z' * 64), dict(top1=[16] * 16)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate([row | changes], 16, 16)

    def test_chain_cannot_certify_a_missing_or_inexact_contextual_reroute(self):
        row = dict(emitted=3, hit=False, eligible=False, leaves=0)
        check = dict(rerouted=False, committed_kv_mismatches=0, uncommitted_kv_changes=0,
                     logits=dict(min_cosine=1., top1_disagreements=0, unequal_values=0),
                     hidden=dict(unequal_values=0), auxiliary=dict(unequal_values=0))

        def report(tokens, reroute=None):
            args = SimpleNamespace(profile='tree-context', reps=1, tokens=tokens)
            rows, checks = [row], [check]
            if reroute is not None:
                rows.append(dict(emitted=2, hit=True, eligible=True, leaves=1))
                checks.append(check | dict(rerouted=True) | reroute)
            with patch('draft_study.benchmark.decode_jobs', return_value=[('code', [], {'seed': 9187})]), \
                 patch('draft_study.encode', return_value=[1]), \
                 patch('draft_study.observe_tree', return_value=(rows, checks)):
                return draft_study.tree_report(None, None, None, None, args)

        short = report(175)
        self.assertTrue(short['passed'])
        self.assertTrue(short['path_coverage']['chain_only'])
        self.assertFalse(report(176)['passed'])
        self.assertTrue(report(208, {})['passed'])
        self.assertFalse(report(208, {'auxiliary': {'unequal_values': 1}})['passed'])
        self.assertFalse(report(208, {'uncommitted_kv_changes': 1})['passed'])

    def test_mixed_coverage_requires_resuming_the_native_graph_in_the_same_request(self):
        chain = dict(routes=['native', 'native'], reroutes=0)
        outbound = dict(routes=['native', 'tree'], reroutes=1)
        back = dict(routes=['native', 'tree', 'native'], reroutes=0)
        self.assertTrue(_covered([chain], True))
        self.assertFalse(_covered([outbound], True))
        self.assertFalse(_covered([outbound, chain], False))
        self.assertFalse(_covered([back], False))
        self.assertTrue(_covered([outbound, back], False))

    def test_only_a_complete_chain_can_enter_native_attention(self):
        self.assertEqual(route(16, True), 'native')
        self.assertEqual(route(16, False), 'tree')
        for primary in range(12, 16):
            self.assertEqual(route(primary, True), 'tree')
        for primary in (0, 11, 17):
            with self.assertRaises(ValueError):
                route(primary, True)

    def test_context_uses_only_completed_rounds_and_excludes_the_prefill_token(self):
        self.assertFalse(use_tree(128, 12, 60 * 8))
        self.assertFalse(use_tree(320, 12, 60 * 7))
        self.assertTrue(use_tree(192, 32, 60 * 8))
        self.assertFalse(use_tree(320, 33, 60 * 8))
        self.assertTrue(use_tree(320, 35, 60 * 9))
        self.assertFalse(use_tree(320, 53, 60 * 10))
        self.assertFalse(use_tree(320, 1, 0))


@unittest.skipUnless(__name__ == '__main__', 'run directly with the managed CUDA Python')
class ContextGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import context_tree

        stage = cls.enterClassContext(TemporaryDirectory())
        context_tree.build(Path(sys.prefix) / 'lib/python3.12/site-packages', Path(stage))
        sys.path.insert(0, stage)
        cls.addClassCleanup(sys.path.remove, stage)

    def test_leaf_matches_the_same_path_in_linear_order(self):
        import torch
        from hyperflare_recipes.recipes.muse_glimmer.tree_attention_kernel import attend_tree
        from test_tree_attention import TreeAttentionCudaTests

        fixtures = TreeAttentionCudaTests()
        fixtures.torch = torch
        chain = tuple(range(-1, 15))
        for window, start in ((-1, 0), (2048, 0), (2048, 31), (-1, 250), (2048, 2050)):
            q, k, v, hk, hv = fixtures.fixture(window)
            linear = fixtures.metadata(start, 16, parents=chain)
            for leaf in range(12, 16):
                for depth in range(1, 9):
                    with self.subTest(window=window, start=start, leaf=leaf, depth=depth):
                        parents = list(chain)
                        parents[leaf] = depth - 1
                        tree = fixtures.metadata(start, 16, parents=parents)
                        actual = attend_tree(q, k, v, hk, hv, tree, window)
                        path = torch.arange(16, device='cuda')
                        path[depth] = leaf
                        compact = [x.index_select(0, path) for x in (q, k, v)]
                        expected = attend_tree(*compact, hk, hv, linear, window)
                        torch.testing.assert_close(actual[leaf], expected[depth], rtol=0, atol=0)

    def test_captured_planner_changes_with_history_and_still_respects_constraints(self):
        import torch
        from test_tree_sampling import Metadata
        from hyperflare_recipes.components.tree_sampling import plan_tree

        def vector(value):
            return torch.tensor([value], device='cuda')

        req = SimpleNamespace(capacity=1, seed=vector(9187), parameters=torch.tensor([[1., .95, 0., 1., 0., 0.]],
                              device='cuda'), grammar_enabled=vector(0), max_new_tokens=vector(128),
                              generated_tokens=vector(12), vocab_size=256, grammar_delivery=SimpleNamespace(mask_words=9))
        m = Metadata(torch.arange(1, 17, device='cuda'), vector(16))
        ids = torch.stack((m.token_ids[1:], torch.arange(100, 115, device='cuda')), dim=-1)[None]
        proposal = SimpleNamespace(support_ids=ids, support_probabilities=torch.full_like(ids, .5, dtype=torch.float32),
                                   base_offset=vector(0))
        slot = vector(0)
        plan_tree(m, proposal, req, slot)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            nodes, limit, _ = plan_tree(m, proposal, req, slot)
        for budget, generated, offset, grammar, expected in (
                (128, 12, 480, 0, 16), (320, 12, 420, 0, 16), (320, 12, 480, 0, 12),
                (320, 12, 480, 1, 16), (320, 33, 480, 0, 16), (320, 35, 540, 0, 12), (320, 1, 0, 0, 16)):
            req.max_new_tokens.fill_(budget)
            req.generated_tokens.fill_(generated)
            proposal.base_offset.fill_(offset)
            req.grammar_enabled.fill_(grammar)
            graph.replay()
            self.assertEqual(limit.item(), expected)
            self.assertEqual(nodes.token_ids[:expected].tolist(), m.token_ids[:expected].tolist())


if __name__ == '__main__':
    unittest.main()
