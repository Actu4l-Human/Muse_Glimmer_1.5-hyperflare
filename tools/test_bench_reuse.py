"""Tests for lookup and encoder reuse diagnostics, without a server."""
from importlib.util import find_spec
import unittest

import bench_reuse as bench


class ReuseTest(unittest.TestCase):
    def test_common_branch_has_no_message_boundary_and_never_repeats_a_question(self):
        rows = list(bench.branches(7001, 10))
        anchor = [r for r in rows if r.role not in ('pressure', 'isolated')]
        self.assertEqual(len({r.salt for r in anchor}), 1)
        self.assertEqual(len({r.messages[0]['content'] for r in anchor}), len(anchor))
        for r in anchor:
            self.assertEqual([m['role'] for m in r.messages], ['user'])
            self.assertIn(r.want, r.messages[0]['content'])
        self.assertNotEqual(rows[-1].salt, anchor[0].salt)
        self.assertEqual(rows[-1].messages, anchor[0].messages)
        self.assertEqual(bench.bp.digest(rows[-1].messages), bench.bp.digest(next(bench.branches(7001, 10)).messages))

    @unittest.skipUnless(find_spec('PIL'), 'needs the media environment')
    def test_same_image_moves_after_different_text_and_an_identical_query_gets_an_isolated_control(self):
        rows = list(bench.images(99))
        fill, shifted = rows[:2]
        a = fill.messages[0]['content']
        b = shifted.messages[0]['content']
        self.assertNotEqual(a[0], b[0])
        self.assertNotEqual(a[-1], b[-1])
        self.assertEqual(a[1], b[1])
        self.assertEqual(fill.salt, shifted.salt)
        isolated = next(row for row in rows if row.role == 'isolated')
        self.assertNotEqual(shifted.salt, isolated.salt)
        self.assertEqual(shifted.messages, isolated.messages)
        other = next(row for row in rows if row.role == 'replacement')
        self.assertNotEqual(other.messages[0]['content'][1], b[1])
        self.assertEqual(other.salt, fill.salt)

    def test_never_credit_warm_kv_unknown_counters_or_cross_tenant_reuse(self):
        stats = dict(vision_embedding_cache_hits=1, vision_embedding_cache_misses=0)
        row = dict(role='shifted', counters=stats, cached_tokens=12, prompt_tokens=603, image_tokens=576)
        self.assertTrue(bench.confirmed('images', row))
        for change in (dict(counters={}), dict(counters={'vision_embedding_cache_hits': None}),
                       dict(cached_tokens=590), dict(role='isolated'), dict(role='unsalted')):
            self.assertFalse(bench.confirmed('images', {**row, **change}))
        self.assertFalse(bench.confirmed('branches', dict(row, role='fork',
                         counters={'checkpoint_shared_prefix_restores': 1})))
        self.assertTrue(bench.confirmed('branches', dict(row, role='fork', cached_tokens=580,
                        counters={'checkpoint_shared_prefix_restores': 1})))
