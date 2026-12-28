import unittest

import bench_restore_load as load
import client


class RestoreEvidenceTests(unittest.TestCase):
    def test_histogram_uses_burst_not_lifetime_and_never_invents_infinite_tail(self):
        before = {'0.01': 20000, '0.2': 20002, '+Inf': 20002}
        after = {'0.01': 20094, '0.2': 20100, '+Inf': 20102}
        result = load.native_gaps(before, after)
        self.assertEqual(result['n'], 100)
        self.assertEqual(result['p95_upper_s'], 0.2)
        self.assertIsNone(result['p99_upper_s'])
        with self.assertRaises(client.ApiError):
            load.native_gaps(before, {**after, '0.2': 20080})

    def test_legacy_histogram_absence_is_not_a_zero_gap(self):
        self.assertIsNone(load.native_gaps({}, {}))
        with self.assertRaises(client.ApiError):
            load.native_gaps({}, {'+Inf': 10})

    def test_disk_restore_does_not_substitute_for_visual_reuse_or_isolation(self):
        stats = dict(vision_embedding_cache_hits=2, vision_embedding_cache_misses=0)
        self.assertTrue(load.visual_evidence('restore', True, stats))
        self.assertFalse(load.visual_evidence('restore', True, dict(stats, vision_embedding_cache_hits=1)))
        self.assertFalse(load.visual_evidence('restore', True, {}))
        self.assertFalse(load.visual_evidence('isolated', True, stats))
        self.assertTrue(load.visual_evidence('isolated', True,
                        dict(vision_embedding_cache_hits=0, vision_embedding_cache_misses=2)))
        self.assertTrue(load.visual_evidence('control', False, {}))
        self.assertFalse(load.visual_evidence('control', False, stats))

    def test_preheat_does_not_prime_the_measured_image_prefix(self):
        warm = load.visual_prompt(11, False)
        live = load.visual_prompt(11, True)
        self.assertNotEqual(warm[0]['content'][0], live[0]['content'][0])
        self.assertEqual(warm[0]['content'][1:3], live[0]['content'][2:0:-1])

    def test_gap_crossing_restore_dispatch_is_not_lost(self):
        result = load.window_gaps([0, 1, 4, 4.5, 5, 12], 2, 4.25)
        self.assertEqual(result['n'], 2)
        self.assertEqual(result['max'], 3)
        self.assertEqual(result['p99'], 3)
        self.assertIsNone(load.window_gaps([0, 1], 2, 4))

    def test_partial_restore_or_ram_only_reuse_cannot_pass(self):
        counters = dict(host_cache_hits=2, host_reused_tokens=1900, host_cache_bytes_in=200,
                        host_cache_fetched=2, host_cache_fetch_failed=0, host_cache_store_failed=0)
        self.assertTrue(load.confirm('restore', [950, 950], 1000, counters))
        self.assertFalse(load.confirm('restore', [850, 1000], 1000, counters))
        for key in ('host_cache_hits', 'host_cache_fetched', 'host_reused_tokens', 'host_cache_bytes_in'):
            self.assertFalse(load.confirm('restore', [950, 950], 1000, {**counters, key: 0}))
        self.assertFalse(load.confirm('isolated', [0, 0], 1000, counters))
