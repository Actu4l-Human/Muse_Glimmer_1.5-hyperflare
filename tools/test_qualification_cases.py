import os
from pathlib import Path
import unittest

import qualification_cases as cases
import client


class QualificationTest(unittest.TestCase):
    def test_disputes_need_the_final_and_not_the_cancelled_value(self):
        task = cases.sources()[0]
        self.assertIsNone(task.grade('{"bay":19,"pieces":87}', []))
        self.assertIsNotNone(task.grade('{"bay":19,"pieces":140}', []))
        self.assertIsNotNone(task.grade('{"bay":19,"pieces":87,"old":false}', []))
        self.assertIn('87', task.messages[0]['content'])
        self.assertIn('140', task.messages[0]['content'])

    def test_release_oracles_handle_repeated_primes_and_wrapped_permutations(self):
        for n, want in ((1, False), (4, False), (8, True), (12, True), (16, False), (45, True), (97, False)):
            self.assertEqual(cases.is_multiply_prime(n), want)
        self.assertTrue(cases.cycpattern_check('xxcdabyy', 'abcd'))
        self.assertFalse(cases.cycpattern_check('acbd', 'abcd'))
        self.assertEqual(cases.sum_squares([-1, -5, 2, -1, -5]), -126)
        self.assertEqual(cases.find_even_pair([4, 4, 4, 5, 5]), 4)
        self.assertFalse(cases.is_Monotonic([4, 3, 3, 5]))
        self.assertEqual(cases.reverse_vowels('EAse'), 'eAsE')

    def test_media_rejects_unpinned_or_invalid_inputs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / cases.FORM).write_bytes(b'%PDF-1.6\nchanged')
            with self.assertRaises(client.ApiError):
                cases.media(path)

    @unittest.skipUnless(os.environ.get('QUALIFICATION_DATA'), 'requires frozen public and local inputs')
    def test_pinned_fixtures_are_disjoint_and_each_grader_rejects_an_empty_answer(self):
        folder = Path(os.environ['QUALIFICATION_DATA'])
        tasks = cases.academic(folder) + cases.sources() + cases.media(folder)
        for c in tasks:
            with self.subTest(case=c.id):
                self.assertIsNone(c.grade(*c.reference))
                self.assertIsNotNone(c.grade('', []))
        for c, probe in cases.programs(folder, lambda *args: True):
            self.assertTrue(probe.inputs)
            self.assertEqual(len(probe.expected), len(probe.inputs))
            self.assertNotIn('canonical_solution', str(c.messages))
