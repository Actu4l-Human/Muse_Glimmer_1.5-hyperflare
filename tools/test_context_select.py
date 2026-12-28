import math
import os
from pathlib import Path
import tempfile
import unittest

import client
import context_select as cs


class SelectionTests(unittest.TestCase):
    def test_symbol_definitions_and_named_files_survive_a_distant_join(self):
        files = {'old.py': 'def expiry_ms_old(t):\n    return 0\n' * 30,
                 'time.py': 'def expiry_ms(t):\n    return factor * t\n',
                 'units.py': 'factor = 1000\n'}
        result = cs.select(files, 'What does expiry_ms(2) in time.py return using factor from units.py?', budget=150)
        self.assertFalse(result.fallback)
        self.assertIn('factor = 1000', result.text)
        self.assertIn('return factor * t', result.text)
        self.assertNotIn('expiry_ms_old', result.text)
        cs.verify(result, files)

    def test_conflict_and_whole_number_never_cherry_pick_one_record(self):
        sources = {'old': 'previous AB-300 used port 8080', 'new': 'revised AB-300 uses 8100',
                   'unrelated': 'AB-300A uses 18080\n' * 50}
        result = cs.select(sources, 'For AB-300, is 8080 current?', budget=123)
        self.assertFalse(result.fallback)
        self.assertIn('8080', result.text)
        self.assertIn('8100', result.text)
        self.assertNotIn('18080', result.text)
        all_text = cs.select(sources, 'AB-300', budget=55)
        self.assertTrue(all_text.fallback)
        self.assertIn('18080', all_text.text)
        self.assertNotIn('AB-300', repr(result))

    def test_page_markers_and_symbol_lines_are_cited_from_the_original(self):
        pages = {'book': 'Document page 1 of 2\n'+'unrelated\n'*80+'Document page 2 of 2\nЗаказ ЛТ-733 закрыт.\n'}
        r = cs.select(pages, 'Покажи ЛТ-733.', budget=135)
        cs.verify(r, pages)
        self.assertFalse(r.fallback)
        self.assertIn('закрыт', r.text)
        self.assertNotIn('unrelated', r.text)
        self.assertIn('83', r.citations[0])
        self.assertIn('page 2', r.citations[0])
        with self.assertRaises(client.ApiError):
            cs.verify(r, {'book':pages['book'].replace('закрыт','открыт')})

    def test_missing_evidence_falls_back_and_long_input_does_not_hide_exact_matches(self):
        docs = {'data.txt':'x'*2000 + '\nexact ID-771: Oslo\n' + 'y'*3000}
        r = cs.select(docs, 'Where is ID-771?', budget=66)
        self.assertEqual(r.citations, ('data.txt:2-2',))
        self.assertLessEqual(len(r.text), 66)
        self.assertIn('Oslo', r.text)
        self.assertTrue(cs.select(docs, 'missing', budget=120).fallback)
        unrelated = lambda rows: [[1,0] if s == 'xenon' else [0,1] for s in rows]
        self.assertTrue(cs.select(docs, 'xenon', embed=unrelated, budget=70).fallback)

    def test_semantic_ranking_with_no_word_in_common_and_bad_vectors(self):
        docs = {'page-1':'the last train leaves at 13:40', 'page-2':'buses only\n'*75}
        def embed(rows):
            return [[0,1] if 'buses' in s else [1,0] for s in rows]
        r = cs.select(docs, 'последний поезд', embed=embed, budget=85)
        self.assertIn('13:40', r.text)
        self.assertNotIn('buses', r.text)
        for vectors in ([[1]], [[math.nan]]*3, [[1],[3,2],[2]], [[0]]*3):
            with self.assertRaises(client.ApiError):
                cs.select(docs, 'последний поезд', embed=lambda x: vectors, budget=85)

    def test_explicit_focus_splits_a_single_full_source_and_goes_last(self):
        sources = {'code:current.py': 'before\nreplace this\nafter'}
        result = cs.select(sources, 'Make the edit', focus='code:current.py:2-2')
        self.assertFalse(result.fallback)
        self.assertEqual(result.citations, ('code:current.py:1-1', 'code:current.py:3-3', 'code:current.py:2-2'))
        self.assertEqual(result.text.count('replace this'), 1)
        cs.verify(result, sources)

    def test_focus_touches_multiple_ranked_ranges_without_repeating_lines(self):
        sources = {'m.py': 'def left():\n    return signal_1\n\ndef right():\n    return signal_1\n',
                   'filler': 'irrelevant ' * 40}
        result = cs.select(sources, 'Trace signal_1', budget=150, focus='m.py:2-4')
        self.assertFalse(result.fallback)
        self.assertEqual(result.citations, ('m.py:1-1', 'm.py:5-5', 'm.py:2-4'))
        self.assertTrue(result.text.endswith('    return signal_1\n\ndef right():'))
        self.assertLessEqual(len(result.text), 150)
        cs.verify(result, sources)

    def test_focus_keeps_full_fallback_when_required_conflicts_do_not_fit(self):
        sources = {'old': 'Old AB-300 used 8080\nold unrelated line',
                   'new': 'new unrelated line\nNew AB-300 uses 8100\nnew end'}
        result = cs.select(sources, 'What port does AB-300 use?', budget=30, focus='new:2-2')
        self.assertTrue(result.fallback)
        self.assertEqual(result.citations, ('old:1-2', 'new:1-1', 'new:3-3', 'new:2-2'))
        cs.verify(result, sources)

    def test_focus_reserves_budget_before_optional_evidence(self):
        sources = {'note': 'Background explains the policy for this deployment.',
                   'code.py': 'obsolete ' * 100 + '\nsetting = 3'}
        result = cs.select(sources, 'Explain the policy', budget=70, focus='code.py:2-2')
        self.assertFalse(result.fallback)
        self.assertEqual(result.citations, ('code.py:2-2',))
        cs.verify(result, sources)

    def test_auto_focus_keeps_the_complete_dictionary_nearest_the_question(self):
        sources = {'edit.py': 'previous = 42\n\nREGISTRY = {"alpha": 1,\n    "beta": {"value": 2},\n}\n\nnext_step = 3'}
        result = cs.select(sources, 'Update REGISTRY', focus='auto')
        self.assertEqual(result.citations, ('edit.py:1-2', 'edit.py:6-7', 'edit.py:3-5'))
        self.assertTrue(result.text.endswith('REGISTRY = {"alpha": 1,\n    "beta": {"value": 2},\n}'))
        cs.verify(result, sources)

    def test_auto_dictionary_stops_after_closer_before_indented_notes(self):
        sources = {'edit.py': 'notes before\n\nREGISTRY = {\n    "key": "literal } and #",\n}\n\n'
                              + ' filler' * 2000}
        result = cs.focused_excerpt(sources, 'Change REGISTRY', 'auto')
        self.assertEqual(result.text, '[edit.py:3-5]\nREGISTRY = {\n    "key": "literal } and #",\n}')
        cs.verify(result, sources)

    def test_auto_excerpt_includes_function_body_from_current_source(self):
        current = {'code.py': 'banner = "new header"\n\ndef render(\n    value,\n):\n    result = value + 2\n\n'
                              '    return result\n\nother = 3'}
        old = {'code.py': current['code.py'].replace('value + 2', 'value + 1')}
        result = cs.focused_excerpt(current, 'Change render to return the revised value', 'auto')
        self.assertFalse(result.fallback)
        self.assertEqual(result.citations, ('code.py:3-8',))
        self.assertIn('    result = value + 2\n\n    return result', result.text)
        cs.verify(result, current)
        with self.assertRaises(client.ApiError):
            cs.verify(result, old)

    def test_auto_focus_keeps_next_line_braces_and_matching_end(self):
        for name, definition in (('Entry.cs', 'public class Entry\n{\n    int size;\n}'),
                                 ('Entry.rb', 'def Entry\n  call\nend')):
            with self.subTest(name=name):
                sources = {name: definition + '\nEXTRA = 2'}
                excerpt = cs.focused_excerpt(sources, 'Explain Entry.', 'auto')
                self.assertEqual(excerpt.text.split('\n', 1)[1], definition)
                cs.verify(excerpt, sources)

    def test_unresolved_auto_does_not_promote_a_single_revision(self):
        sources = {'a.py': 'REGISTRY = {"value": 1}', 'b.py': 'REGISTRY = {"value": 2}'}
        for question in ('Change REGISTRY in a.py', 'Change ABSENT'):
            with self.subTest(question=question):
                result = cs.select(sources, question, budget=35, focus='auto')
                self.assertEqual(result.citations, ('a.py:1-1', 'b.py:1-1'))
                self.assertTrue(result.fallback)
                with self.assertRaisesRegex(client.ApiError, 'explicit|NAME:FIRST-LAST'):
                    cs.focused_excerpt(sources, question, 'auto')

    def test_oversized_auto_does_not_send_a_truncated_definition(self):
        sources = {'code.py': 'def process():\n' + '    pass\n' * 160}
        self.assertEqual(cs.select(sources, 'Edit process', focus='auto').citations, ('code.py:1-161',))
        with self.assertRaisesRegex(client.ApiError, 'explicit|NAME:FIRST-LAST'):
            cs.focused_excerpt(sources, 'Edit process', 'auto')

    def test_excerpt_can_cite_a_page_but_not_a_false_single_page_for_spanning_lines(self):
        sources = {'book': 'Document page 1\nFirst page.\nDocument page 2\nSecond page.'}
        for focus, citation in (('book:4-4', 'book:4-4 (page 2)'), ('book:2-4', 'book:2-4')):
            with self.subTest(focus=focus):
                result = cs.focused_excerpt(sources, 'Read the excerpt', focus)
                self.assertEqual(result.citations, (citation,))
                cs.verify(result, sources)

    def test_none_keeps_the_ordinary_complete_source_order(self):
        sources = {'a': 'start\ncenter\nend', 'b': 'second'}
        result = cs.select(sources, 'Edit center', focus=None)
        self.assertFalse(result.fallback)
        self.assertEqual(result.text, '[a:1-3]\nstart\ncenter\nend\n\n[b:1-1]\nsecond')
        cs.verify(result, sources)

    def test_invalid_explicit_focus_fails_closed(self):
        sources = {'src/code.py': 'ordinary\n' * 200 + 'x' * 10000}
        for focus, reason in (('code.py:2-2', 'supplied source name'), ('src/code.py:0-1', 'line range'),
                              ('src/code.py:3-1', 'line range'), ('src/code.py:2-202', 'line range'),
                              ('src/code.py:1-180', 'smaller'), ('src/code.py:201-201', 'smaller'),
                              ('src/code.py:1', 'NAME:FIRST-LAST'), (True, 'NAME:FIRST-LAST'),
                              ('src/code.py:' + '9'*5000 + '-1', 'NAME:FIRST-LAST')):
            for selector in (lambda: cs.select(sources, 'Edit', focus=focus),
                             lambda: cs.focused_excerpt(sources, 'Edit', focus)):
                with self.subTest(reason=reason), self.assertRaisesRegex(client.ApiError, reason):
                    selector()

    def test_only_regular_nonsecret_files_are_opened(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ordinary = root/'module.py'
            ordinary.write_text('def square(x): return x*x')
            self.assertIn(str(ordinary), cs.files([ordinary]))
            (root/'link').symlink_to(ordinary)
            (root/'dir').symlink_to(root)
            (root/'.env').write_text('placeholder')
            (root/'bin').write_bytes(b'x\0')
            os.mkfifo(root/'pipe')
            for path in ('link','dir/module.py','.env','bin','pipe','.'):
                with self.subTest(name=path), self.assertRaises(client.ApiError):
                    cs.files([root/path])
            with self.assertRaises(client.ApiError):
                cs.select({'broken\nlabel':'text'}, 'question')
