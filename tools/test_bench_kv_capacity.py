import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import client

import bench_kv_capacity as kv


def tokens(path, body, timeout):
    # One token per four characters: enough to exercise sizing without a server.
    text = body['messages'][0]['content']
    return {'count': len(text) // 4, 'tokens': list(range(len(text) // 4))}


class KvCapacityTests(unittest.TestCase):
    def test_inventory_asks_for_values_at_three_depths_in_the_stated_order(self):
        with patch.object(client, 'post_json', side_effect=tokens):
            body, ids, expected = kv.inventory('m', 16, 86291)
        text = body['messages'][0]['content']
        self.assertLess(abs(len(ids) - (16 * 1024 - 512)), 32)
        lines = text.splitlines()[1:-2]
        shelves = [line.rsplit(' ', 1)[1] for line in lines]
        depth = sorted(shelves.index(value) / len(shelves) for value in expected)
        for found, wanted in zip(depth, (.05, .5, .95)):
            self.assertAlmostEqual(found, wanted, delta=.01)
        parcels = text.rsplit('Which shelves hold parcels ', 1)[1].split(', in that order')[0].split(', ')
        self.assertEqual([shelves[[line.split()[1] for line in lines].index(p)] for p in parcels], expected)

    def test_seed_hundreds_alternate_wave_and_budget_order(self):
        first, second = kv.schedule(86200), kv.schedule(86300)
        self.assertEqual([c for c, _ in first[::2]], [1, 2, 4, 8, 9])
        self.assertEqual([c for c, _ in second[::2]], [9, 8, 4, 2, 1])
        self.assertEqual(first[:2], [(1, 0), (1, 64)])
        self.assertEqual(second[:2], [(9, 64), (9, 0)])
        self.assertEqual(sorted(first), sorted(second))

    def test_a_reply_missing_the_ordered_values_fails_the_run(self):
        def wave(prompts, budget):
            ordered = len(prompts) - (budget == 0 and len(prompts) == 8)
            return dict(wall_s=1.0, rows=[], summary=dict(exact=ordered, ordered=ordered, requests=len(prompts),
                        repeated_prefill=0, storage_skips=0))
        for broken, status in ((False, client.PASS), (True, client.FAIL)):
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                    patch.object(sys, 'argv', ['bench', '--receipt', str(Path(tmp) / 'out.json')]), \
                    patch.object(client, 'endpoint', return_value='http://127.0.0.1:1'), \
                    patch.object(client, 'window', return_value=393216), \
                    patch.object(kv.bp, 'preflight', return_value=('m', 8)), \
                    patch.object(kv, 'inventory', return_value=({}, [1], ['1', '2', '3'])), \
                    patch.object(kv, 'wave', side_effect=wave if broken else
                                 lambda prompts, budget: dict(wall_s=1.0, rows=[], summary=dict(
                                     exact=len(prompts), ordered=len(prompts), requests=len(prompts),
                                     repeated_prefill=0, storage_skips=0))):
                self.assertEqual(kv.main(), status)

    def test_a_server_below_one_full_prompt_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(sys, 'argv', ['bench', '--receipt', str(Path(tmp) / 'out.json')]), \
                patch.object(client, 'endpoint', return_value='http://127.0.0.1:1'), \
                patch.object(client, 'window', return_value=131072), \
                patch.object(kv.bp, 'preflight', return_value=('m', 8)):
            with self.assertRaises(client.ApiError):
                kv.main()


if __name__ == '__main__':
    unittest.main()
