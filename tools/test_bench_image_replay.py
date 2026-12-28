import unittest

import bench_image_replay as bench


class ImageReplay(unittest.TestCase):
    def test_counter_proof_cannot_be_replaced_by_latency(self):
        counts = dict(hits=1, misses=1, encodes=1, pairs=0)
        self.assertTrue(bench.confirmed('packed', 'duplicate', counts))
        self.assertFalse(bench.confirmed('packed', 'duplicate', dict(counts, encodes=2)))
        self.assertFalse(bench.confirmed('packed', 'duplicate', dict(counts, misses=None)))
        self.assertFalse(bench.confirmed('packed', 'isolated', counts))
        self.assertFalse(bench.confirmed('packed', 'unscoped', counts))
        self.assertFalse(bench.confirmed('packed', 'cold', dict(hits=0, misses=2, pairs=0, encodes=2)))
        self.assertTrue(bench.confirmed('cache', 'cold', dict(hits=0, misses=2, pairs=0, encodes=2)))
        self.assertTrue(bench.confirmed('baseline', 'cold', {}))
        self.assertFalse(bench.confirmed('baseline', 'cold', counts))

    def test_cross_scope_control_is_identical_and_replay_moves_the_same_bytes(self):
        cases = dict(bench.cases(23))
        cold, _, salt = cases['cold'][0]
        isolated, _, other = cases['isolated'][0]
        self.assertEqual(cold, isolated)
        self.assertNotEqual(salt, other)
        self.assertIsNone(cases['unscoped'][0][2])

        def images(messages):
            return [p for p in messages[0]['content'] if p['type'] == 'image_url']

        a, b = images(cold)
        self.assertNotEqual(a, b)
        reversed_messages, _, reversed_salt = cases['reversed'][0]
        self.assertEqual(images(reversed_messages), [b, a])
        self.assertEqual(salt, reversed_salt)
        shifted = cases['shifted'][0][0]
        self.assertEqual(images(shifted), [a, b])
        self.assertGreater(len(shifted[0]['content'][0]['text']), len(cold[0]['content'][0]['text']))
        for role in ('duplicate', 'parallel_isolated'):
            (first, _, left), (second, _, right) = cases[role]
            self.assertEqual(images(first), images(second))
            self.assertNotEqual(first, second)
            self.assertEqual(left == right, role == 'duplicate')

    def test_pair_cannot_trade_exact_replay_for_a_larger_encoder(self):
        for role in ('different_buckets', 'capacity_overflow'):
            two = dict(hits=0, misses=2, encodes=2, pairs=0)
            self.assertTrue(bench.confirmed('packed', role, two))
            self.assertFalse(bench.confirmed('packed', role, dict(two, encodes=1, pairs=1)))
        self.assertTrue(bench.confirmed('packed', 'separate_replay', dict(hits=2, misses=0, encodes=0, pairs=0)))

    def test_order_matters_and_both_images_are_required(self):
        self.assertTrue(bench.correct('Blue, red.', ('blue', 'red')))
        self.assertFalse(bench.correct('Red blue', ('blue', 'red')))
        self.assertFalse(bench.correct('Red', ('red', 'red')))
        self.assertFalse(bench.correct('Blue, red, red', ('blue', 'red')))

    def test_new_suffix_requires_old_prefix_and_space_for_the_new_image(self):
        history = dict(prompt_tokens=9424, image_tokens=100)
        reply = dict(prompt_tokens=9614, cached_tokens=9425, image_tokens=244)
        self.assertTrue(bench.resumed(history, reply))
        self.assertFalse(bench.resumed(history, dict(reply, cached_tokens=24)))
        self.assertFalse(bench.resumed(history, dict(reply, cached_tokens=9480)))
        self.assertFalse(bench.resumed(history, dict(reply, image_tokens=100)))

    def test_partial_prefix_reuse_never_counts_the_first_image_as_an_embedding_hit(self):
        first = dict(hits=0, misses=1, encodes=1, pairs=0)
        self.assertTrue(bench.confirmed('packed', 'new_suffix', first))
        self.assertFalse(bench.confirmed('packed', 'new_suffix', dict(first, hits=1)))
        self.assertTrue(bench.confirmed('cache', 'known_suffix', dict(hits=1, misses=0, encodes=0, pairs=0)))
        reload = dict(hits=0, misses=2, encodes=1, pairs=1, evictions=2)
        self.assertTrue(bench.confirmed('packed', 'post_eviction', reload))
        self.assertFalse(bench.confirmed('packed', 'post_eviction', dict(reload, evictions=0)))

    def test_p95_uses_high_tail(self):
        self.assertEqual(bench.p95([9, 1, 4]), 9)
        self.assertEqual(bench.p95(range(20, 0, -1)), 19)
