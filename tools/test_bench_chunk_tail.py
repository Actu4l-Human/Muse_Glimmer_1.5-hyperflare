import random
import unittest
from unittest.mock import patch

import bench_chunk_tail as bct
import client


class ChunkTailTest(unittest.TestCase):
    def test_prompt_ending_on_a_boundary_has_a_full_chunk_tail(self):
        self.assertEqual(bct.tail(24576), 4096)
        self.assertEqual(bct.tail(12352), 64)
        self.assertEqual(bct.tail(4097), 1)

    def test_reusable_prefix_stops_at_the_last_whole_chunk(self):
        self.assertEqual(bct.reusable(12321), 12288)
        self.assertEqual(bct.reusable(4095), 0)
        self.assertEqual(bct.reusable(8192), 8192)

    def test_build_hits_the_target_and_changes_only_the_final_note(self):
        # One token per word: the target is reachable exactly and the edit touches only the last note.
        def fake(body):
            words = body['messages'][0]['content'].split()
            return {'count': len(words), 'tokens': [hash(w) & 0xFFFF for w in words]}

        with patch.object(bct.bp, '_tokenization', side_effect=fake):
            (prime_text, prime), (edit_text, edit) = bct.build('m', random.Random(5), 5000)
        self.assertLessEqual(abs(len(prime) - 5000), bct.TOLERANCE)
        self.assertEqual(prime_text.rsplit('Final note', 1)[0], edit_text.rsplit('Final note', 1)[0])
        self.assertLess(len(prime) - bct.common_prefix(prime, edit), 64)

    def test_build_refuses_an_edit_that_reaches_far_back(self):
        calls = iter(range(10**6))

        def unstable(body):
            words = body['messages'][0]['content'].split()
            salt = next(calls) if 'Final' in body['messages'][0]['content'][-200:] else 0
            return {'count': len(words), 'tokens': [salt] + [1] * (len(words) - 1)}

        with patch.object(bct.bp, '_tokenization', side_effect=unstable), self.assertRaises(client.ApiError):
            bct.build('m', random.Random(5), 5000)


if __name__ == '__main__':
    unittest.main()
