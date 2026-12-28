"""tools/code_cases.py offline: a callback that records what the grader hands it and answers from a fixed list.

No candidate is ever interpreted here. The only code a test runs is this file's own, written for it; the release
records are small stand-ins with the release's keys, so no network, no download and no sandbox is used.
"""
import ast
import gzip
import hashlib
import io
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import client
import code_cases as cc

HUMANEVAL = [
    {'task_id': 'HumanEval/5',
     'prompt': 'from typing import List\n\n\ndef intersperse(numbers: List[int], delimeter: int) -> List[int]:\n'
               '    """ Insert a number.\n    >>> intersperse([], 4)\n    []\n    """\n',
     'base_input': [[[], 4], [[7], 0]], 'plus_input': [[[1, 2, 3], 9], [[5, 5], 5]],
     'canonical_solution': '\n    raise RuntimeError("a release solution must never run")\n', 'test': 'never()'},
    {'task_id': 'HumanEval/3', 'prompt': 'from typing import List\n\n\ndef below_zero(operations: List[int]) -> bool:\n    """ You\'re given a list of deposit and withdrawal operations on a bank account that starts with\n    zero balance. Your task is to detect if at any point the balance of account falls below zero, and\n    at that point function should return True. Otherwise it should return False.\n    >>> below_zero([1, 2, 3])\n    False\n    >>> below_zero([1, 2, -4, 5])\n    True\n    """\n',
     'base_input': [[[]], [[2, -3]]], 'plus_input': [[[1, -1, 4, -9]]], 'canonical_solution': 'never'},
    {'task_id': 'HumanEval/56', 'prompt': '\n\ndef correct_bracketing(brackets: str):\n    """ Angles.\n    """\n',
     'base_input': [['<']], 'plus_input': [['<><>'], ['']], 'canonical_solution': 'never'},
]
MBPP = [
    {'task_id': 'Mbpp/8', 'prompt': '"""\nWrite a function to find squares.\nassert square_nums([3])==[9]\n"""\n',
     'base_input': [[[3]]], 'plus_input': [[[]], [[-2, 0, 5]]], 'canonical_solution': 'never', 'assertion': 'never'},
    {'task_id': 'Mbpp/58', 'prompt': '"""\nOpposite signs.\nassert opposite_Signs(1,-2) == True\n"""\n',
     'base_input': [[1, -2]], 'plus_input': [[3, 4], [-3, -4], [0, -1]], 'canonical_solution': 'never'},
    {'task_id': 'Mbpp/18', 'prompt': '"""\nRemove characters.\nassert remove_dirty_chars("abc", "b") == \'ac\'\n"""\n',
     'base_input': [['abc', 'b']], 'plus_input': [['aba', 'a'], ['abc', '']], 'canonical_solution': 'never'},
]
RECORDS = {'humaneval': HUMANEVAL, 'mbpp': MBPP}
ORDER = ['humaneval-5-intersperse', 'humaneval-5-intersperse-ru', 'humaneval-3-below_zero',
         'humaneval-56-correct_bracketing', 'mbpp-8-square_nums', 'mbpp-8-square_nums-ru',
         'mbpp-58-opposite_Signs', 'mbpp-18-remove_dirty_chars', 'repo-client-one-line', 'repo-bench-fresh']
SWEEP = ('intersperse', 'intersperse', 'below_zero', 'correct_bracketing', 'square_nums', 'square_nums',
         'opposite_Signs', 'remove_dirty_chars', 'one_line', 'prompt_cache_state')


def packed(rows):
    return gzip.compress(''.join(json.dumps(row) + '\n' for row in rows).encode(), mtime=0)


class Callback:
    """Stands in for the operator's sandbox: records every call, answers from `verdicts` (default: accepted)."""

    def __init__(self, verdicts=()):
        self.calls, self.verdicts = [], list(verdicts)

    def __call__(self, source, function_name, args, expected):
        self.calls.append({'source': source, 'name': function_name, 'args': args, 'expected': expected})
        return self.verdicts.pop(0) if self.verdicts else True

    def handed(self, name):
        return [call for call in self.calls if call['name'] == name]


class Base(unittest.TestCase):
    """A stand-in work/ directory holding both release files under cc's names, with cc repinned to their hashes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)                 # stands in for the lab directory (work/ ...)
        self.dir = self.root / 'evaluation'
        lab = patch.object(cc, 'LAB', self.root)
        lab.start()
        self.addCleanup(lab.stop)

    def write(self, change=None):
        pins = []
        self.dir.mkdir(parents=True, exist_ok=True)
        for (name, url, _), suite in zip(cc.RELEASES, cc.SUITES):
            rows = change(suite, RECORDS[suite]) if change else RECORDS[suite]
            data = packed(rows)
            (self.dir / name).write_bytes(data)
            pins.append((name, url, hashlib.sha256(data).hexdigest()))
        return patch.object(cc, 'RELEASES', tuple(pins))

    def build(self, callback=None):
        """{id: case} with the stand-in releases in place for the call only."""
        with self.write():
            return {case.id: case for case in cc.cases(self.dir, callback or Callback())}


class SweepTest(Base):
    def test_ten_cases_two_russian_twins_and_the_two_repairs(self):
        cases = self.build()
        self.assertEqual(list(cases), ORDER)
        self.assertEqual([c.id for c in cases.values() if c.id.endswith('-ru')],
                         ['humaneval-5-intersperse-ru', 'mbpp-8-square_nums-ru'])
        for case in cases.values():
            with self.subTest(case=case.id):
                self.assertEqual(case.category, 'coding')
                self.assertIsNone(case.tools)
                self.assertIsNone(case.response_schema)
                self.assertEqual(case.max_tokens, cc.MAX_TOKENS)
                self.assertEqual(case.reference[1], [])
                self.assertEqual(case.messages[0]['role'], 'user')
                self.assertIsInstance(case.messages[0]['content'], str)

    def test_every_reference_passes_and_no_prompt_holds_a_reference_or_release_code(self):
        for case_id, case in self.build().items():
            with self.subTest(case=case_id):
                self.assertIsNone(case.grade(case.reference[0], []))
                text = case.messages[0]['content']
                self.assertNotIn(case.reference[0], text)
                self.assertNotIn('raise RuntimeError', text)
                self.assertNotIn('never()', text)
                self.assertNotIn('x[API_KEY]y', text)               # an expected value of a repair
                self.assertNotIn('return "reused"', text)           # the repaired code
                self.assertNotIn('text.replace(key', text)
                self.assertNotIn('.replace(', text)

    def test_english_prompts_are_the_release_prompt_plus_the_rule(self):
        cases = self.build()
        for case_id, suite, task_id, name in (('humaneval-3-below_zero', 'humaneval', 'HumanEval/3', 'below_zero'),
                                              ('mbpp-18-remove_dirty_chars', 'mbpp', 'Mbpp/18', 'remove_dirty_chars'),
                                              ('humaneval-5-intersperse', 'humaneval', 'HumanEval/5', 'intersperse'),
                                              ('mbpp-8-square_nums', 'mbpp', 'Mbpp/8', 'square_nums')):
            record = next(r for r in RECORDS[suite] if r['task_id'] == task_id)
            self.assertEqual(cases[case_id].messages[0]['content'],
                             record['prompt'].rstrip() + '\n\n' + cc.RULE.format(name=name), case_id)

    def test_inputs_are_base_then_plus_and_the_expected_values_are_computed_here(self):
        callback = Callback()
        cases = self.build(callback)
        for case in cases.values():
            case.grade(case.reference[0], [])
        self.assertEqual([call['name'] for call in callback.calls], list(SWEEP))
        args = {name: callback.handed(name)[0]['args'] for name in set(SWEEP)}
        self.assertEqual(args['intersperse'], [[[], 4], [[7], 0], [[1, 2, 3], 9], [[5, 5], 5]])
        self.assertEqual(args['below_zero'], [[[]], [[2, -3]], [[1, -1, 4, -9]]])
        self.assertEqual(args['correct_bracketing'], [['<'], ['<><>'], ['']])
        self.assertEqual(args['square_nums'], [[[3]], [[]], [[-2, 0, 5]]])
        self.assertEqual(args['opposite_Signs'], [[1, -2], [3, 4], [-3, -4], [0, -1]])
        self.assertEqual(args['remove_dirty_chars'], [['abc', 'b'], ['aba', 'a'], ['abc', '']])
        got = {name: callback.handed(name)[0]['expected'] for name in set(SWEEP)}
        self.assertEqual(got['intersperse'], [[], [7], [1, 9, 2, 9, 3], [5, 5, 5]])       # two 5s, one delimiter
        self.assertEqual(got['below_zero'], [False, True, True])
        self.assertEqual(got['correct_bracketing'], [False, True, True])
        self.assertEqual(got['square_nums'], [[9], [], [4, 0, 25]])
        self.assertEqual(got['opposite_Signs'], [True, False, False, True])
        self.assertEqual(got['remove_dirty_chars'], ['ac', 'b', 'abc'])      # nothing to remove leaves the string
        self.assertEqual(len(args['one_line']), len(cc.ONE_LINE))
        self.assertEqual(len(args['prompt_cache_state']), len(cc.STATE))
        for name in ('intersperse', 'square_nums'):                 # a Russian twin is the same task
            first, second = callback.handed(name)
            self.assertEqual((first['args'], first['expected']), (second['args'], second['expected']))

    def test_russian_cases_keep_the_release_signature_and_examples(self):
        cases = self.build()

        def task(case_id, rule):
            """The task text: everything before the rule paragraph that ends the prompt."""
            content = cases[case_id].messages[0]['content']
            self.assertTrue(content.endswith('\n\n' + rule), case_id)
            return content[:-len(rule)].rstrip()

        def differ(a, b):
            return [i for i, (x, y) in enumerate(zip(a.splitlines(), b.splitlines())) if x != y]

        rule_en, rule_ru = cc.RULE.format(name='intersperse'), cc.RULE_RU.format(name='intersperse')
        he_en = task('humaneval-5-intersperse', rule_en)
        he_ru = task('humaneval-5-intersperse-ru', rule_ru)
        self.assertEqual(he_en, HUMANEVAL[0]['prompt'].rstrip())                 # the release's own text, in English
        self.assertEqual(len(he_en.splitlines()), len(he_ru.splitlines()))
        self.assertEqual(differ(he_en, he_ru), [4])                              # one line differs: the prose
        self.assertEqual(he_ru.splitlines()[4], '    """ Вставлять число \'delimeter\' между каждыми двумя соседними '
                                                 'элементами входного списка `numbers`.')
        self.assertNotIn('Insert a number', he_ru)                               # no English prose is left
        self.assertEqual(he_ru.splitlines()[:4], ['from typing import List', '', '', 'def intersperse(numbers: List[int], '
                                                                             'delimeter: int) -> List[int]:'])
        self.assertEqual(he_ru.splitlines()[5:], ['    >>> intersperse([], 4)', '    []', '    """'])   # examples kept
        mb_en = task('mbpp-8-square_nums', cc.RULE.format(name='square_nums'))
        mb_ru = task('mbpp-8-square_nums-ru', cc.RULE_RU.format(name='square_nums'))
        self.assertEqual(differ(mb_en, mb_ru), [1])
        self.assertEqual(mb_ru.splitlines(), ['"""', 'Напишите функцию, которая возвращает квадраты отдельных элементов '
                                                     'списка.', 'assert square_nums([3])==[9]', '"""'])
        # Each is the same task: the Russian text is as valid a Python starter as the English one.
        docstrings = [ast.get_docstring(ast.parse(text).body[-1], clean=False) for text in (he_en, he_ru)]
        self.assertEqual(docstrings[0], ' Insert a number.\n    >>> intersperse([], 4)\n    []\n    ')
        self.assertEqual(docstrings[1], ' Вставлять число \'delimeter\' между каждыми двумя соседними элементами входного '
                                       'списка `numbers`.\n    >>> intersperse([], 4)\n    []\n    ')
        for text in (mb_en, mb_ru):
            module = ast.parse(text)
            self.assertEqual(len(module.body), 1)
            self.assertIn('assert square_nums([3])==[9]', ast.get_docstring(module))

    def test_a_multi_line_prose_block_becomes_the_one_russian_sentence(self):
        release = RECORDS['humaneval'][1]                                      # HumanEval/3: prose on three lines
        text = cc._russian(release['prompt'], 'Задача про баланс.')
        en, ru = release['prompt'].rstrip().splitlines(), text.splitlines()
        self.assertEqual(ru, [*en[:4], '    """ Задача про баланс.', *en[7:]])
        self.assertEqual(len(ru), len(en) - 2)
        self.assertNotIn("You're given", text)                                  # all three prose lines are gone
        self.assertEqual(ast.get_docstring(ast.parse(text).body[-1], clean=False),
                         ' Задача про баланс.\n    >>> below_zero([1, 2, 3])\n    False\n'
                         '    >>> below_zero([1, 2, -4, 5])\n    True\n    ')

    def test_repairs_use_hand_written_edge_cases_and_the_trusted_functions(self):
        callback = Callback()
        cases = self.build(callback)
        for case in (cases['repo-client-one-line'], cases['repo-bench-fresh']):
            case.grade(case.reference[0], [])
        one = callback.handed('one_line')[0]
        self.assertEqual(one['args'][:5], [
            ['line one\nline two\ttabbed  end', '', 300],
            ['Bearer s3cret-123 refused', 's3cret-123', 300],
            ['error at token s3cret-123 end', 's3cret-123', 18],       # the token crosses the cut
            ['s3cret-123 and s3cret-123 again', 's3cret-123', 300],
            ['xs3cret-123y', 's3cret-123', 300]])
        self.assertEqual(one['expected'], [
            'line one line two tabbed end',                 # whitespace collapsed
            'Bearer [API_KEY] refused',                     # the token is redacted
            'error at token [AP...',                        # the token crosses the cut: no part of it is left
            '[API_KEY] and [API_KEY] again',                # every occurrence
            'x[API_KEY]y',                                  # replace has no notion of a word boundary
            'nothing to hide',                              # no key set
            'abcdef', 'abcdef...',                          # at and over the limit
            'ab ...',                                       # redacted, then cut
            '404',                                          # not a string
            ''])                                            # whitespace only
        # the fault the task names: cutting first and redacting after leaves the start of the token on screen
        cut_first = ' '.join('error at token s3cret-123 end'.split())[:18].replace('s3cret-123', '[API_KEY]') + '...'
        self.assertEqual(cut_first, 'error at token s3c...')
        self.assertIn('s3c', cut_first)
        self.assertNotIn('s3c', one['expected'][2])
        self.assertEqual(len(one['expected'][2]), 21)                       # 18 characters and the ellipsis
        state = callback.handed('prompt_cache_state')[0]
        self.assertEqual(len(state['args']), len(cc.STATE))
        # rows 0-4 are valid counts: at most 256 reused is fresh, more is reused (1000 of 1000 is a full resume)
        # rows 5-16 are invalid counts, rows 17-20 vary max_shared
        self.assertEqual(state['expected'], ['fresh', 'fresh', 'fresh', 'reused', 'reused'] + ['invalid'] * 12
                         + ['reused', 'fresh', 'fresh', 'reused'])
        self.assertEqual(state['args'][:2], [[{'prompt_tokens': 8000, 'cached': 44}], [{'prompt_tokens': 8000, 'cached': 0}]])
        self.assertEqual(state['args'][5:9], [[{'prompt_tokens': 1000}], [{'prompt_tokens': 1000, 'cached': None}],
                                              [{'prompt_tokens': 0, 'cached': 0}], [{'prompt_tokens': -5, 'cached': 0}]])
        # the original guard (cached == 0) and a bare assert call the 44-token row a hit and skip the checks under -O
        self.assertEqual(cc.prompt_cache_state({'prompt_tokens': 8000, 'cached': 44}), 'fresh')
        self.assertEqual(cc.prompt_cache_state({'prompt_tokens': 1000}), 'invalid')

    def test_repair_prompts_show_the_buggy_code_and_the_rules_not_the_fix(self):
        cases = self.build()
        client_text = cases['repo-client-one-line'].messages[0]['content']
        bench_text = cases['repo-bench-fresh'].messages[0]['content']
        self.assertIn('def _one_line(text: str, limit: int = 300) -> str:', client_text)
        self.assertIn('{_one_line(_error_text(exc.read()))}', client_text)
        self.assertIn("exc.read().decode(errors='replace')[:300]", client_text)
        self.assertIn('`one_line(text, key, limit=300)`', client_text)
        # the one requirement that makes a token crossing the cut safe: redact first, cut afterwards
        self.assertLess(client_text.index('replace every occurrence of `key`'), client_text.index('Only then return the text'))
        self.assertNotIn('def _redact', client_text)                 # the fix the repository chose is not shown
        # the bench task quotes the two guards as they were, and names both faults
        self.assertIn('assert all(r["cached"] == 0 for r in rs), "prompt cache hit: prompts are not fresh"', bench_text)
        self.assertIn('assert r["cached"] == 0, "prompt cache hit"', bench_text)
        self.assertIn('`python -O`', bench_text)
        self.assertIn('44 tokens', bench_text)
        self.assertIn('at most 256 tokens', bench_text)
        self.assertIn('`prompt_cache_state(row, max_shared=256)`', bench_text)
        # nothing the fix added is presented as if it had been there (prefilled/check_fresh came with the fix)
        self.assertNotIn('def prefilled', bench_text)
        self.assertNotIn('check_fresh', bench_text)
        for text in (client_text, bench_text):
            self.assertTrue(text.endswith('\n\n' + cc.RULE.format(name='one_line' if text is client_text else 'prompt_cache_state')))
            self.assertNotIn('def one_line', text)
            self.assertNotIn('def prompt_cache_state', text)


class GradeTest(Base):
    def one(self, case_id, verdicts=()):
        callback = Callback(verdicts)
        return self.build(callback)[case_id], callback

    def test_the_complete_function_reaches_the_sandbox_fenced_or_not(self):
        case, callback = self.one('mbpp-18-remove_dirty_chars')
        source = case.reference[0]
        for content in ('```python\n' + source + '\n```', '```\n' + source + '\n```', '``` \n' + source + '\n```', source):
            with self.subTest(content=content[:24]):
                callback.calls.clear()
                self.assertIsNone(case.grade(content, []))
                self.assertEqual([call['source'] for call in callback.calls], [source])
        self.assertEqual(callback.calls[0]['name'], 'remove_dirty_chars')
        self.assertEqual(callback.calls[0]['args'], [['abc', 'b'], ['aba', 'a'], ['abc', '']])

    def test_two_blocks_an_empty_reply_and_a_tool_call_are_fixed_failures_before_the_sandbox(self):
        case, callback = self.one('mbpp-18-remove_dirty_chars')
        source = case.reference[0]
        for content, reason in (('```python\nx = 1\n```\n```python\ny = 2\n```', 'bad-format'),
                                (source + '\n\nExample:\n```python\nf([3])\n```', 'bad-format'),
                                ('', 'empty'), ('   \n  ', 'empty'), ('```\n```', 'empty'), ('```\n   \n```', 'empty'),
                                ('```python\n```', 'empty')):
            with self.subTest(content=content[:30]):
                callback.calls.clear()
                self.assertEqual(case.grade(content, []), reason)
                self.assertEqual(callback.calls, [])
        callback.calls.clear()
        self.assertEqual(case.grade(case.reference[0], [{'name': 'run_code', 'arguments': '{}'}]), 'unexpected-call')
        self.assertEqual(callback.calls, [])
        for reason in ('unexpected-call', 'empty', 'bad-format', 'wrong-code'):
            self.assertIn(reason, cc.REASONS)

    def test_the_sandbox_alone_decides(self):
        case, callback = self.one('mbpp-58-opposite_Signs', [False, True])
        wrong = 'def opposite_Signs(x, y):\n    return x * y < 0\n'
        self.assertEqual(case.grade(wrong, []), 'wrong-code')
        self.assertEqual(callback.calls[0], {'source': wrong.strip(), 'name': 'opposite_Signs',     # surrounding
                                             'args': [[1, -2], [3, 4], [-3, -4], [0, -1]],            # whitespace is dropped
                                             'expected': [True, False, False, True]})
        self.assertIsNone(case.grade('def opposite_Signs(x, y):\n    return (x < 0) != (y < 0)\n', []))
        self.assertEqual(len(callback.calls), 2)

    def test_fence_markers_inside_the_code_do_not_split_it(self):
        case, callback = self.one('mbpp-18-remove_dirty_chars')
        source = case.reference[0]
        # backticks in a comment or a docstring are part of the code: only a line that starts with them opens a block
        for extra in ('\n\n# ```python\nx = 1\n```\n', '\n\n    """```python\n    x\n    ```"""\n'):
            with self.subTest(extra=extra[:20]):
                callback.calls.clear()
                self.assertIsNone(case.grade(source + extra, []))
                self.assertEqual(callback.calls[0]['source'], (source + extra).strip())
        # but a real second block at the start of a line after the function is code in two places
        callback.calls.clear()
        self.assertEqual(case.grade(source + '\n\nExample:\n```python\nx = 1\n```\n', []), 'bad-format')
        self.assertEqual(callback.calls, [])
        # a language word may hold spaces; the closing fence may be followed by trailing spaces
        for fenced in ('```Python 3\n' + source + '\n```', '```python\n' + source + '\n```   \n', '```python\r\n' + source + '\r\n```'):
            with self.subTest(fenced=fenced[:14]):
                callback.calls.clear()
                self.assertIsNone(case.grade(fenced, []))
                self.assertEqual(callback.calls[0]['source'], source)
        # prose around one block is fine; the function is also accepted bare
        for content in ('Here it is:\n```python\n' + source + '\n```\nDone.', source):
            callback.calls.clear()
            self.assertIsNone(case.grade(content, []))
            self.assertEqual(callback.calls[0]['source'], source)


class StoreTest(Base):
    """download(): one file per release, private, replaced only when its SHA-256 is not the pin."""

    def test_a_pinned_file_is_kept_and_a_changed_one_is_replaced_from_the_asset(self):
        self.dir.mkdir(parents=True)
        kept = self.dir / cc.RELEASES[0][0]
        kept.write_bytes(packed(HUMANEVAL))                                     # as a good earlier fetch left it
        kept.chmod(0o600)
        self.dir.joinpath(cc.RELEASES[1][0]).write_bytes(b'truncated')
        good = packed(MBPP)
        pins = ((cc.RELEASES[0][0], cc.RELEASES[0][1], hashlib.sha256(packed(HUMANEVAL)).hexdigest()),
                (cc.RELEASES[1][0], cc.RELEASES[1][1], hashlib.sha256(good).hexdigest()))
        with patch.object(cc, 'RELEASES', pins), patch.object(cc, '_fetch', return_value=good) as fetch:
            cc.download(self.dir)
        fetch.assert_called_once_with(cc.RELEASES[1][1])
        self.assertEqual(self.dir.joinpath(cc.RELEASES[1][0]).read_bytes(), good)
        with patch.object(cc, 'RELEASES', pins), patch.object(cc, '_fetch') as fetch:
            cc.download(self.dir)
        fetch.assert_not_called()
        self.assertEqual(stat.S_IMODE(self.dir.joinpath(cc.RELEASES[1][0]).stat().st_mode), 0o600)   # stored privately
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), sorted(name for name, _, _ in pins))

    def test_a_wrong_digest_stores_nothing_and_leaves_no_partial_file(self):
        self.dir.mkdir(parents=True)
        pins = ((cc.RELEASES[0][0], cc.RELEASES[0][1], hashlib.sha256(packed(HUMANEVAL)).hexdigest()),
                (cc.RELEASES[1][0], cc.RELEASES[1][1], hashlib.sha256(packed(MBPP)).hexdigest()))
        self.dir.joinpath(cc.RELEASES[0][0]).write_bytes(packed(HUMANEVAL))      # the first file is already good
        with patch.object(cc, 'RELEASES', pins), patch.object(cc, '_fetch', return_value=b'not the release') as fetch:
            with self.assertRaises(client.ApiError) as caught:
                cc.download(self.dir)
        self.assertIn('SHA-256 differs', str(caught.exception))
        fetch.assert_called_once_with(cc.RELEASES[1][1])
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), [cc.RELEASES[0][0]])   # no partial file
        self.assertEqual(self.dir.joinpath(cc.RELEASES[0][0]).read_bytes(), packed(HUMANEVAL))

    def test_nothing_is_stored_outside_the_lab_directory(self):
        outside = Path(self.tmp.name).parent / 'code-cases-outside-test'    # a sibling of the stand-in lab directory
        self.addCleanup(lambda: outside.exists() and os.rmdir(outside))
        self.assertFalse(outside.exists())
        with patch.object(cc, '_fetch') as fetch, self.assertRaises(client.ApiError):
            cc.download(outside)
        fetch.assert_not_called()
        self.assertFalse((self.dir.parent / 'tools' / cc.RELEASES[0][0]).exists())

    def test_cases_refuse_a_file_whose_digest_is_not_the_pin(self):
        self.dir.mkdir(parents=True)
        with self.write():
            path = self.dir / cc.RELEASES[1][0]
            path.write_bytes(path.read_bytes() + b'x')
            with self.assertRaises(client.ApiError) as caught:
                cc.cases(self.dir, Callback())
        self.assertIn('SHA-256 differs', str(caught.exception))

    def test_cases_refuse_a_release_task_whose_inputs_are_not_json(self):
        def poison(suite, rows):
            rows = [dict(row) for row in rows]
            for row in rows:
                if row['task_id'] == 'Mbpp/8':
                    row['plus_input'] = [[[]], [(1, 2)], [[float('nan')]]]     # squares of a tuple, and of NaN
            return rows
        with self.write(poison), self.assertRaises(client.ApiError) as caught:
            cc.cases(self.dir, Callback())
        self.assertIn('mbpp-8-square_nums', str(caught.exception))
        self.assertIn('not JSON-exact', str(caught.exception))

    def test_inputs_that_are_not_json_cannot_become_expected_values(self):
        # what cannot cross a strict JSON boundary: non-finite floats, tuples (an array would come back a list),
        # sets, complex numbers, bytes, a dict with keys that are not strings, and the same things nested
        for value in (float('nan'), float('inf'), float('-inf'), 1e308 * 10, (1, 2), {1, 2}, frozenset(), {(1, 2): 3}, 1j,
                      b'x', {1: 'a'}, [1, [2, (3,)]]):
            with self.subTest(value=repr(value)[:24]):
                self.assertFalse(cc._json_exact(value))
        # what survives it unchanged, types kept apart (True is not 1, 1 is not 1.0)
        for value in ([1, True, None, 'a', 1.5, [], {}], {'a': [False, 'b']}, [[True, False], [0, -1]], [10 ** 400],
                      2 ** 53 + 1, 0.1 + 0.2, '', 'ключ', 'a\x00b', [[[[]]]]):
            with self.subTest(value=repr(value)[:24]):
                self.assertTrue(cc._json_exact(value))
        # a tuple is an array on the way out and a list on the way back, wherever it sits
        self.assertTrue(cc._json_exact([[1, 2]]))
        self.assertFalse(cc._json_exact([[(1, 2)]]))


class FetchTest(unittest.TestCase):
    """_fetch(): the redirect and error rules, against handlers that never touch the network."""

    def test_only_an_https_github_asset_host_without_credentials_is_followed(self):
        import urllib.request
        handler = cc._AssetRedirect()
        request = urllib.request.Request(cc.RELEASES[0][1])
        for code in (301, 302, 303, 307, 308):
            for url in ('https://release-assets.githubusercontent.com/x?sig=1', 'https://objects.githubusercontent.com/y',
                        'https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz',
                        'https://GitHub.COM/x', 'https://github.com:443/x'):
                with self.subTest(code=code, url=url):
                    target = handler.redirect_request(request, None, code, 'Found', {}, url)
                    self.assertIsNotNone(target)
                    self.assertEqual(target.full_url, url)
                    self.assertFalse(target.has_header('Authorization'))       # no credential travels with it
        for url in ('http://github.com/x', 'http://release-assets.githubusercontent.com/x',
                    'https://github.com.evil.example/x', 'https://evil.example/x',
                    'https://release-assets.githubusercontent.com.evil.example/x', 'ftp://github.com/x',
                    'https://user:pw@github.com/x', 'https://user@release-assets.githubusercontent.com/x',
                    'https://github.com@evil.example/x', '//github.com/x', 'https:///x', 'https://[::1]/x'):
            with self.subTest(url=url):
                self.assertIsNone(handler.redirect_request(request, None, 302, 'Found', {}, url))
        self.assertIsNone(handler.redirect_request(request, None, 301, 'Moved', {}, 'https://evil.example/x'))

    def test_errors_name_the_asset_and_status_never_the_server_text(self):
        secret = 'private-server-text'
        import urllib.error
        for raised, text in ((urllib.error.HTTPError('u', 404, secret, {}, io.BytesIO(b'')), 'HTTP 404 from github.com'),
                             (urllib.error.URLError(secret), 'cannot download (URLError)'),
                             (OSError(secret), 'cannot download (OSError)')):
            with self.subTest(text=text), patch.object(cc.OPENER, 'open', side_effect=raised), self.assertRaises(client.ApiError) as caught:
                cc._fetch(cc.RELEASES[0][1])
            self.assertIn(text, str(caught.exception))
            self.assertNotIn(secret, str(caught.exception))
            self.assertIn('HumanEvalPlus.jsonl.gz', str(caught.exception))

    def test_a_redirect_refused_by_the_rule_is_an_http_error_without_a_location(self):
        import urllib.error
        with patch.object(cc.OPENER, 'open', side_effect=urllib.error.HTTPError('u', 302, 'x', {}, io.BytesIO(b''))), \
                self.assertRaises(client.ApiError) as caught:
            cc._fetch(cc.RELEASES[1][1])
        self.assertEqual(str(caught.exception), 'MbppPlus.jsonl.gz: HTTP 302 from github.com')

    def test_oversized_and_unexpected_statuses_are_refused(self):
        class Response:
            def __init__(self, size, status=200):
                self.status, self.size = status, size

            def read(self, limit):
                return b'x' * min(limit, self.size)

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False
        with patch.object(cc.OPENER, 'open', return_value=Response(cc.MAX_BYTES + 1)), self.assertRaises(client.ApiError) as caught:
            cc._fetch(cc.RELEASES[0][1])
        self.assertIn('larger than', str(caught.exception))
        for status in (206, 301):
            with self.subTest(status=status), patch.object(cc.OPENER, 'open', return_value=Response(10, status)), \
                    self.assertRaises(client.ApiError) as caught:
                cc._fetch(cc.RELEASES[0][1])
            self.assertIn(f'HTTP {status}', str(caught.exception))
        with patch.object(cc.OPENER, 'open', return_value=Response(10)) as opened:
            self.assertEqual(cc._fetch(cc.RELEASES[0][1]), b'x' * 10)
        self.assertEqual(opened.call_args.args[0].full_url, cc.RELEASES[0][1])
        self.assertEqual(opened.call_args.kwargs['timeout'], cc.TIMEOUT)
        self.assertFalse(opened.call_args.args[0].has_header('Authorization'))
        self.assertEqual(opened.call_args.args[0].get_header('Accept'), 'application/octet-stream')


class RealFunctionsTest(unittest.TestCase):
    """The trusted oracles on the edge cases their cases carry (and their source is the reference)."""

    def test_oracles(self):
        self.assertEqual(cc.intersperse([], 4), [])
        self.assertEqual(cc.intersperse([5], 4), [5])
        self.assertEqual(cc.intersperse([1, 2, 3], 0), [1, 0, 2, 0, 3])
        self.assertEqual(cc.below_zero([]), False)
        self.assertEqual(cc.below_zero([1, -1]), False)
        self.assertEqual(cc.below_zero([1, -1, -1]), True)
        self.assertEqual(cc.below_zero([-1, 5]), True)
        self.assertEqual(cc.correct_bracketing(''), True)
        self.assertEqual(cc.correct_bracketing('<>'), True)
        self.assertEqual(cc.correct_bracketing('><'), False)
        self.assertEqual(cc.correct_bracketing('<>>'), False)
        self.assertEqual(cc.correct_bracketing('<<>>'), True)
        self.assertEqual(cc.square_nums([]), [])
        self.assertEqual(cc.square_nums([-2, 0, 5]), [4, 0, 25])
        self.assertEqual(cc.square_nums([True, False]), [1, 0])
        self.assertEqual(cc.opposite_Signs(1, -2), True)
        self.assertEqual(cc.opposite_Signs(0, -1), True)
        self.assertEqual(cc.opposite_Signs(0, 1), False)
        self.assertEqual(cc.opposite_Signs(-3, -4), False)
        self.assertEqual(cc.remove_dirty_chars('abc', ''), 'abc')
        self.assertEqual(cc.remove_dirty_chars('aba', 'a'), 'b')
        self.assertEqual(cc.remove_dirty_chars('prob asscurve'.replace(' ', ''), 'pros'), 'bacuve')

    def test_references_are_the_trusted_sources_and_need_no_import(self):
        import inspect
        for oracle in cc.intersperse, cc.below_zero, cc.correct_bracketing, cc.square_nums, cc.opposite_Signs, \
                cc.remove_dirty_chars, cc.one_line, cc.prompt_cache_state:
            source = inspect.getsource(oracle).strip()
            self.assertNotIn('import ', source)
            self.assertTrue(source.startswith('def ' + oracle.__name__ + '('), oracle.__name__)
            compile(source, '<reference>', 'exec')            # syntax only: nothing is executed


if __name__ == '__main__':
    unittest.main()
