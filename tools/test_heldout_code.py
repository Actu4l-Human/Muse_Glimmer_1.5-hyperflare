"""Hand-checked oracle cases, release boundaries, and optional executable two-file regressions."""
import functools
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import client
import code_cases as cc
import code_sandbox
import heldout_code as hc


class OracleTest(unittest.TestCase):
    def test_must_be_a_subsequence_not_a_substring(self):
        for n in range(8):
            for seq in itertools.product('[]', repeat=n):
                expected = tuple('[[]]') in itertools.combinations(seq, 4)
                self.assertEqual(hc.is_nested(''.join(seq)), expected, seq)

    def test_minimum_path_is_orthogonal_and_can_revisit(self):
        self.assertEqual(hc.minPath([[2, 7, 4], [3, 1, 5], [6, 8, 9]], 5), [1, 3, 1, 3, 1])
        self.assertEqual(hc.minPath([[2, 4], [1, 3]], 1), [1])

    def test_non_calendar_dates_and_negative_leading_digit(self):
        for text, want in [('02-29-2021', True), ('02-30-2021', False), ('04-31-2000', False),
                           ('12-31-1999', True), ('03-11-2000 ', False), ('3-11-2000', False), ('00-10-2000', False)]:
            self.assertEqual(hc.valid_date(text), want, text)
        self.assertEqual(hc.order_by_points([1, 11, -1, -11, -12]), [-1, -11, 1, -12, 11])

    def test_palindromes_and_bitonic_sequences(self):
        self.assertEqual(hc.next_smallest_palindrome(99), 101)
        self.assertEqual(hc.next_smallest_palindrome(1221), 1331)
        self.assertEqual(hc.lps('TENS FOR TENS'), 5)
        self.assertEqual(hc.lps('abcda'), 3)
        self.assertEqual(hc.max_sum([1, 15, 51, 45, 33, 100, 12, 18, 9]), 194)
        self.assertEqual(hc.max_sum([2, 4, 4, 2]), 8)


class FixtureTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        pins = []
        inputs = {'minPath': [[[1, 2], [3, 4]], 3], 'is_nested': ['[][][]'], 'valid_date': ['01-31-2001'],
                  'order_by_points': [[1, -22]], 'next_smallest_palindrome': [99], 'max_sum': [[1, 3, 2]], 'lps': ['aba']}
        for suite, (name, url, _) in zip(cc.SUITES, cc.RELEASES):
            rows = [{'task_id': task_id, 'entry_point': entry, 'prompt': 'Implement ' + entry,
                     'canonical_solution': 'UNTRUSTED', 'test': 'UNTRUSTED',
                     'base_input': [inputs[entry]], 'plus_input': [['cbbd']] if entry == 'lps' else []}
                    for group, task_id, entry, _ in hc.TASKS if group == suite]
            blob = gzip.compress('\n'.join(map(json.dumps, rows)).encode(), mtime=0)
            (self.data / name).write_bytes(blob)
            pins.append((name, url, hashlib.sha256(blob).hexdigest()))
        self.enterContext(patch.object(cc, 'RELEASES', pins))

    def test_reused_or_changed_release_refused_before_any_submission(self):
        with patch.object(cc, 'TASKS', (hc.TASKS[0],)), self.assertRaisesRegex(client.ApiError, 'already'):
            hc.cases(self.data, self.fail)
        (self.data / cc.RELEASES[1][0]).write_bytes(b'changed')
        with self.assertRaisesRegex(client.ApiError, 'SHA-256'):
            hc.cases(self.data, self.fail)

    def test_extra_inputs_grade_but_no_release_code_or_answer_enters_prompt(self):
        calls = []
        def grade(*args):
            calls.append(args)
            return False
        cases = hc.cases(self.data, grade)
        self.assertEqual(len({case.id for case in cases}), 9)
        for case in cases:
            self.assertNotIn('UNTRUSTED', str(case.messages))
            self.assertNotIn(case.reference[0], str(case.messages))
        case = next(c for c in cases if c.id.endswith('-lps'))
        self.assertEqual(case.grade('def lps(x): return len(x)', []), 'wrong-code')
        self.assertEqual(calls[-1][1:], ('lps', [['aba'], ['cbbd']], [3, 2]))
        for c in cases[-2:]:
            self.assertEqual(c.grade('```python\npass\n```', []), 'bad-format')
            self.assertEqual(c.grade(*c.reference), 'wrong-code')
            self.assertEqual(calls[-1][0].keys(), {'helper.py', 'solution.py'})

    @unittest.skipUnless(os.environ.get('QUALITY_SANDBOX_IMAGE'), 'needs a trusted immutable Python image ID')
    def test_broken_helpers_and_broken_callers_each_fail_executable_checks(self):
        evaluate = functools.partial(code_sandbox.evaluate, os.environ['QUALITY_SANDBOX_IMAGE'])
        guard, redirect = hc.cases(self.data, evaluate)[-2:]
        for case, before, after in ((guard, 'cached > shared', 'False'),
                                    (guard, 'value <= 0', 'value < 0'),
                                    (redirect, 'flat.replace(API_KEY, "[API_KEY]")', 'flat'),
                                    (redirect, 'helper.set_key(key)', 'helper.set_key(None)')):
            with self.subTest(case=case.id, mutation=before):
                self.assertIsNone(case.grade(*case.reference))
                self.assertEqual(case.grade(case.reference[0].replace(before, after), []), 'wrong-code')
