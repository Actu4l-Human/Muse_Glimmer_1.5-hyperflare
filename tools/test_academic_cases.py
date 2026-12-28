import contextlib
import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

import client
import prefill_quality as pq
import quality_cases as qc
import academic_cases as ac
import qualification
import qualification_cases

GSM8K = [
    {'question': 'A box holds 4 pens and twice as many pencils. How many pens and pencils are in the box?',
     'answer': 'Pens 4.\nPencils 4 * 2 = <<4*2=8>>8.\n#### 12'},
    {'question': 'Skip me: the answer is a decimal.', 'answer': 'Half of 5 is 2.5.\n#### 2.5'},
    {'question': 'A town has 2,000 people and 1,000 more arrive. How many people are in it?',
     'answer': '2000 + 1000 = 3000.\n#### 3,000'},
    {'question': 'A farmer sells 5 apples at 2 coins each. How many coins does the farmer earn?', 'answer': '5 * 2 = 10.\n#### 10'},
    {'question': 'Spare problem, never selected.', 'answer': '1 + 1 = 2.\n#### 2'},
]
MATH500 = [
    {'problem': 'How many positive divisors does 6 have?', 'answer': '4', 'unique_id': 'test/number_theory/a.json'},
    {'problem': 'Simplify $x+2x$.', 'answer': '3x', 'unique_id': 'test/algebra/b.json'},
    {'problem': 'Compute $1-2+3-4$.', 'answer': '-2', 'unique_id': 'test/algebra/c.json'},
    {'problem': 'What is $2^5$?', 'answer': ' 32 ', 'unique_id': 'test/prealgebra/d.json'},
    {'problem': 'The cylinder shown has volume $45\\pi$ and radius 3. What is its height?\n[asy]\ndraw(circle((0,0),3));\n[/asy]',
     'answer': '5', 'unique_id': 'test/geometry/asy.json'},
    {'problem': 'Spare problem, never selected.', 'answer': '7', 'unique_id': 'test/algebra/e.json'},
]


def ifeval(key, kind, kwargs, prompt):
    return {'key': key, 'prompt': prompt, 'instruction_id_list': [kind] if isinstance(kind, str) else kind,
            'kwargs': [{}] if kwargs is None else kwargs}


IFEVAL = [
    ifeval(1000, ['punctuation:no_comma', 'length_constraints:number_words'], [{}, {'relation': 'at least', 'num_words': 300}],
           'Two instructions: never selected.'),
    ifeval(1001, 'punctuation:no_comma', None, 'Write an itinerary. You are not allowed to use any commas in your response.'),
    ifeval(1005, 'detectable_content:number_placeholders', [{'num_placeholders': 12}], 'Write a resume with at least 12 placeholders.'),
    ifeval(1006, 'punctuation:no_comma', None, 'A second prompt of a type already taken: never selected.'),
    ifeval(1007, 'language:response_language', [{'language': 'kn'}], 'Respond in Kannada: never selected.'),
    ifeval(1008, 'length_constraints:number_sentences', [{'relation': 'less than', 'num_sentences': 2}],
           'Few sentences: never selected.'),
]
ROWS = {'gsm8k': GSM8K, 'math-500': MATH500, 'ifeval': IFEVAL}


def jsonl(rows):
    return ''.join(json.dumps(row) + '\n' for row in rows).encode()


# What the official IFEval checkers (google-research/google-research at 4f8b1d34, instruction_following_eval/
# instructions.py) answer for each (kwargs, reply): recorded once by running them, kept here as plain data so the
# ported rules are pinned to the official behaviour without network, NLTK or langdetect.
OFFICIAL = {
    'punctuation:no_comma': ({}, [('a, b', False), ('a b', True), ('', True)]),
    'detectable_content:number_placeholders': ({'num_placeholders': 2}, [('[a]', False), ('[a] [b]', True), ('[] [x]', True), ('no brackets', False)]),
    'detectable_format:number_bullet_lists': ({'num_bullets': 2}, [('* a', False), ('* a\n* b', True), ('* a\n- b', True), ('* a\n- b\n* c', False), ('*a\n*b', True), ('** a\n** b', False)]),
    'length_constraints:number_words': ({'relation': 'at least', 'num_words': 3}, [('one two', False), ('one two three', True), ('one-two three', True), ("don't one-two 3", True)]),
    'detectable_format:json_format': ({}, [('{"a": 1}', True), ('```json\n{"a": 1}\n```', True), ('```JSON\n[1]\n```', True), ('text {"a": 1}', False), ('{"a": 1,}', False)]),
    'length_constraints:number_paragraphs': ({'num_paragraphs': 2}, [('a', False), ('a\n\n***\nb', True), ('a\n\n***\nb\n\n***\nc', False), ('a\n\n***\n\n***\nb', False), ('***\na', False), ('', False)]),
    'combination:two_responses': ({}, [('a\n******\nb', True), ('a\n******\n******\nb', False), ('******\na', False), ('a\n******\n', False), ('a\n******\na', False)]),
    'startend:end_checker': ({'end_phrase': 'End.'}, [('Done. End.', True), ('"Done. End."', True), ('End.\nMore', False), ('Done.', False)]),
    'keywords:letter_frequency': ({'let_relation': 'less than', 'letter': 't', 'let_frequency': 2}, [('', True), ('t', True), ('tt', False), ('ttt', False), ('TtT', False)]),
    'detectable_format:multiple_sections': ({'section_spliter': 'Section', 'num_sections': 2}, [('Section 1 a', False), ('Section 1 a Section 2 b', True), ('Section1 a Section2 b', True), ('Section 1 a Section 2 b Section 3 c', True)]),
    'keywords:forbidden_words': ({'forbidden_words': ['field']}, [('a field b', False), ('a Field b', False), ('a fields b', True), ('a xfieldx b', True), ('a b', True)]),
    'startend:quotation': ({}, [('"', False), ('""', True), ('"a"', True), ('"a', False), ('a"', False), (' "" a "" ', True)]),
    'detectable_content:postscript': ({'postscript_marker': 'P.P.S'}, [('body\n\nP.P.S note', True), ('body p.p.s note', True), ('body P.S. note', False), ('body P.S note', False), ('no note', False)]),
    'detectable_format:number_highlighted_sections': ({'num_highlights': 2}, [('*a* *b*', True), ('**a** **b**', True), ('**', False), ('*', False), ('*a', False), ('*a*\n*b*', True)]),
    'detectable_format:title': ({}, [('<<a>>', True), ('<<>>', False), ('<< >>', False), ('<<a', False), ('<<\na>>', False)]),
    'keywords:frequency': ({'relation': 'at least', 'keyword': 'abc', 'frequency': 2}, [('abc', False), ('abc abc', True), ('ABC', False), ('abcabc', True), ('', False)]),
    'combination:repeat_prompt': ({'prompt_to_repeat': 'Prompt here.'}, [('Prompt here. Answer', True), ('prompt here.', True), (' Prompt here.', True), ('Other Prompt here.', False)]),
    'keywords:existence': ({'keywords': ['atlantis', 'constable']}, [('atlantis constable', True), ('ATLANTIS CONSTABLE', True), ('atlantis alone', False), ('xatlantisx constable', True), ('', False)]),
    'length_constraints:nth_paragraph_first_word': ({'first_word': 'president', 'num_paragraphs': 2, 'nth_paragraph': 1}, [('president x\n\ny', True), ('President.\n\ny', True), ('"president" x\n\ny', True), ('  president x\n\ny', True), ('Presidentx\n\ny', False), ('later\n\npresident', False), ('president\n\nb\n\nc', False), ('president alone', False)]),
    'detectable_format:constrained_response': ({}, [('My answer is yes.', True), ('Sure. My answer is no.', True), ('My answer is yes', False), ('perhaps.', False)]),
}


class SelectionTest(unittest.TestCase):
    """Offline: the selection rules on small hand-made rows shaped like the published ones."""

    def cases(self):
        return ac.build(ROWS)

    def test_math_takes_integer_answers_in_file_order_skipping_the_rest_and_names_their_source(self):
        made = self.cases()
        # Index 1 of GSM8K (a decimal) and index 1 of MATH-500 (an algebraic answer) are never cases.
        self.assertEqual([c.id for c in made if c.category == 'gsm8k'], ['gsm8k-0', 'gsm8k-2', 'gsm8k-3', 'gsm8k-4'])
        # The [asy] problem (a drawing the model never sees) and index 1 (an algebraic answer) are never cases.
        self.assertEqual([c.id for c in made if c.category == 'math-500'],
                         ['math500-test-number-theory-a-json', 'math500-test-algebra-c-json', 'math500-test-prealgebra-d-json',
                          'math500-test-algebra-e-json'])
        self.assertFalse(any('[asy]' in c.messages[0]['content'] for c in made))
        by_id = {c.id: c for c in made}
        self.assertEqual(by_id['gsm8k-2'].reference[0], 'ANSWER: 3000')            # the published separator is removed
        self.assertEqual(by_id['math500-test-prealgebra-d-json'].reference[0], 'ANSWER: 32')
        # The problem text is the dataset's, unchanged, followed by one fixed answer rule.
        self.assertTrue(by_id['gsm8k-0'].messages[0]['content'].startswith(GSM8K[0]['question']))
        self.assertTrue(all(c.messages[0]['content'].endswith(ac.ANSWER_RULE) for c in made if c.category != 'ifeval'))
        self.assertEqual({c.max_tokens for c in made if c.category == 'gsm8k'}, {1024})
        self.assertEqual({c.max_tokens for c in made if c.category == 'math-500'}, {3072})

    def test_each_math_family_stops_at_its_case_limit(self):
        self.assertEqual(ac.MATH_CASES, 8)
        with patch.object(ac, 'MATH_CASES', 2):
            made = self.cases()
        self.assertEqual([c.id for c in made if c.category == 'gsm8k'], ['gsm8k-0', 'gsm8k-2'])
        self.assertEqual([c.id for c in made if c.category == 'math-500'],
                         ['math500-test-number-theory-a-json', 'math500-test-algebra-c-json'])
        # a figure problem is skipped even when it is the next integer answer and the limit is not yet reached
        with patch.object(ac, 'MATH_CASES', 3):
            ids = [c.id for c in self.cases() if c.category == 'math-500']
        self.assertEqual(ids, ['math500-test-number-theory-a-json', 'math500-test-algebra-c-json',
                               'math500-test-prealgebra-d-json'])

    def test_ifeval_takes_one_single_instruction_prompt_per_supported_type_and_skips_the_rest(self):
        made = [c for c in self.cases() if c.category == 'ifeval']
        # Two-instruction prompts (1000), a repeated type (1006) and the unsupervised types (1007, 1008) are not cases.
        self.assertEqual([c.id for c in made],
                         ['ifeval-1001-punctuation-no-comma', 'ifeval-1005-detectable-content-number-placeholders'])
        self.assertEqual(made[0].messages[0]['content'], IFEVAL[1]['prompt'])      # the prompt, byte for byte
        self.assertEqual(made[1].messages[0]['content'], IFEVAL[2]['prompt'])
        self.assertTrue(all(c.max_tokens == 1024 and c.tools is None and c.response_schema is None for c in made))

    def test_ids_are_unique_and_a_rebuild_is_identical(self):
        first, second = self.cases(), ac.build(json.loads(json.dumps(ROWS)))
        self.assertEqual([pq.sha(pq.request_body(c)) for c in first], [pq.sha(pq.request_body(c)) for c in second])
        self.assertEqual(len({c.id for c in first}), len(first))

    def test_the_official_subset_sizes_follow_from_the_published_files(self):
        """The pinned files hold 8 integer-answer problems first in each math family and 20 single-instruction types."""
        for name, source in ac.SOURCES.items():
            self.assertRegex(source.sha256, r'^[0-9a-f]{64}$')
            self.assertRegex(source.url, r'^https://')
        self.assertNotIn('master', ac.SOURCES['gsm8k'].url)
        self.assertNotIn('master', ac.SOURCES['ifeval'].url)
        self.assertEqual(set(ac.CHECKS) | ac.UNSUPPORTED, {
            'punctuation:no_comma', 'change_case:capital_word_frequency', 'change_case:english_capital',
            'change_case:english_lowercase', 'combination:repeat_prompt', 'combination:two_responses',
            'detectable_content:number_placeholders', 'detectable_content:postscript', 'detectable_format:constrained_response',
            'detectable_format:json_format', 'detectable_format:multiple_sections', 'detectable_format:number_bullet_lists',
            'detectable_format:number_highlighted_sections', 'detectable_format:title', 'keywords:existence',
            'keywords:forbidden_words', 'keywords:frequency', 'keywords:letter_frequency', 'language:response_language',
            'length_constraints:nth_paragraph_first_word', 'length_constraints:number_paragraphs',
            'length_constraints:number_sentences', 'length_constraints:number_words', 'startend:end_checker',
            'startend:quotation'})
        self.assertFalse(set(ac.CHECKS) & ac.UNSUPPORTED)


class GradingTest(unittest.TestCase):
    """Offline: every grader's passing and failing replies, through the suite's own classify()."""

    @classmethod
    def setUpClass(cls):
        cls.cases = ac.build(ROWS)
        cls.by_id = {c.id: c for c in cls.cases}

    def reply(self, content, finish='stop'):
        r = client.Reply()
        r.content, r.finish_reason = content, finish
        r.usage = {'prompt_tokens': 50, 'completion_tokens': 9}
        r.tensorfold = {'token_sha': 'aa', 'drafts': True}
        return r

    def outcome(self, case, content, finish='stop'):
        return pq.classify(case, self.reply(content, finish))

    def test_every_reference_passes_and_each_family_has_a_math_or_instruction_failure(self):
        for case in self.cases:
            with self.subTest(case=case.id):
                self.assertEqual(self.outcome(case, case.reference[0]), ('pass', None))
                self.assertEqual(case.grade(case.reference[0], []), None)
        math = [c for c in self.cases if c.category != 'ifeval']
        self.assertEqual({self.outcome(c, c.reference[0].replace('ANSWER:', 'ANSWER: ') + '1')[1] for c in math},
                         {'wrong-value'})
        ifeval = [c for c in self.cases if c.category == 'ifeval']
        self.assertEqual({self.outcome(c, 'A reply, with a comma, that ignores every rule.')[1] for c in ifeval},
                         {ac.FAILED})
        self.assertTrue(ac.FAILED in qc.FAIL_REASONS)

    def test_math_grader_boundary_cases(self):
        case = self.by_id['gsm8k-2']                                               # the published answer is 3,000
        for content in ('Reasoning.\nANSWER: 3000', 'ANSWER: 3,000', '**ANSWER: 3000**', 'ANSWER: 3000.\n',
                        'ANSWER: 3000\n\n'):
            with self.subTest(content=content):
                self.assertEqual(self.outcome(case, content), ('pass', None))
        for content, reason in (('ANSWER: 3000.0', 'bad-format'), ('ANSWER: 3000.00', 'bad-format'),
                                ('ANSWER: 3001', 'wrong-value'), ('ANSWER: -3000', 'wrong-value'),
                                ('The answer is 3000', 'no-answer'), ('ANSWER: 3000\nOne more line', 'no-answer'),
                                ('ANSWER: $3,000', 'bad-format'), ('ANSWER: 30 00', 'bad-format'),
                                ('ANSWER: three thousand', 'bad-format'), ('ANSWER: 3000 3000', 'bad-format')):
            with self.subTest(content=content):
                self.assertEqual(self.outcome(case, content), ('fail', reason))
        # An empty reply never reaches the grader: the suite reports it as incomplete, not as a wrong answer.
        self.assertEqual(self.outcome(case, ''), ('incomplete', 'empty'))
        self.assertEqual(self.outcome(case, 'ANSWER: 3000', finish='length'), ('incomplete', 'truncated'))

    def test_selected_instruction_cases_pass_their_reference_and_fail_a_disobedient_reply(self):
        ifeval = [c for c in self.cases if c.category == 'ifeval']
        self.assertEqual(len(ifeval), 2)
        for case in ifeval:
            with self.subTest(case=case.id):
                self.assertEqual(self.outcome(case, case.reference[0]), ('pass', None))
                self.assertEqual(self.outcome(case, 'A reply, with a comma, that ignores every rule.'), ('fail', ac.FAILED))
                self.assertEqual(self.outcome(case, case.reference[0], finish='length'), ('incomplete', 'truncated'))

    def test_every_rule_has_a_pass_and_a_fail(self):
        """Each of the 20 rules on a reply that satisfies it and one that breaks it."""
        kwargs = {
            'punctuation:no_comma': {}, 'detectable_content:number_placeholders': {'num_placeholders': 2},
            'detectable_format:number_bullet_lists': {'num_bullets': 2},
            'length_constraints:number_words': {'relation': 'at least', 'num_words': 3},
            'detectable_format:json_format': {}, 'length_constraints:number_paragraphs': {'num_paragraphs': 2},
            'combination:two_responses': {}, 'startend:end_checker': {'end_phrase': 'End.'},
            'keywords:letter_frequency': {'let_relation': 'less than', 'letter': 't', 'let_frequency': 2},
            'detectable_format:multiple_sections': {'section_spliter': 'Section', 'num_sections': 2},
            'keywords:forbidden_words': {'forbidden_words': ['field']}, 'startend:quotation': {},
            'detectable_content:postscript': {'postscript_marker': 'P.P.S'},
            'detectable_format:number_highlighted_sections': {'num_highlights': 2}, 'detectable_format:title': {},
            'keywords:frequency': {'relation': 'at least', 'keyword': 'abc', 'frequency': 2},
            'combination:repeat_prompt': {'prompt_to_repeat': 'Prompt here.'},
            'keywords:existence': {'keywords': ['atlantis', 'constable']},
            'length_constraints:nth_paragraph_first_word': {'first_word': 'president', 'num_paragraphs': 2, 'nth_paragraph': 1},
            'detectable_format:constrained_response': {},
        }
        breaking = {
            'punctuation:no_comma': 'a, b', 'detectable_content:number_placeholders': '[one only]',
            'detectable_format:number_bullet_lists': '* one', 'length_constraints:number_words': 'one two',
            'detectable_format:json_format': 'not json', 'length_constraints:number_paragraphs': 'one paragraph',
            'combination:two_responses': 'only one response', 'startend:end_checker': 'The reply ends now.',
            'keywords:letter_frequency': 'tt', 'detectable_format:multiple_sections': 'Section 1 only',
            'keywords:forbidden_words': 'a field b', 'startend:quotation': 'unquoted reply',
            'detectable_content:postscript': 'no postscript', 'detectable_format:number_highlighted_sections': '*one*',
            'detectable_format:title': 'no title', 'keywords:frequency': 'abc', 'combination:repeat_prompt': 'Something else.',
            'keywords:existence': 'atlantis alone', 'length_constraints:nth_paragraph_first_word': 'Later text.\n\nLater again.',
            'detectable_format:constrained_response': 'Perhaps.',
        }
        self.assertEqual(set(kwargs), set(ac.CHECKS))
        for kind, rule in ac.CHECKS.items():
            with self.subTest(kind=kind):
                good = ac.CONFORMING[kind](kwargs[kind], '')
                self.assertTrue(rule(good, kwargs[kind]), 'the reference reply must satisfy the rule')
                self.assertFalse(rule(breaking[kind], kwargs[kind]), 'the breaking reply must fail the rule')
                grade = ac.instruction_grader(kind, kwargs[kind])
                self.assertEqual((grade(good, []), grade(breaking[kind], [])), (None, ac.FAILED))

    def test_rules_agree_with_the_official_checkers_on_every_recorded_verdict(self):
        """Each of the 20 ported rules against the official checkers' own answers (OFFICIAL, above): 99 replies."""
        self.assertEqual(set(OFFICIAL), set(ac.CHECKS))
        comparisons = 0
        for kind, (official_kwargs, verdicts) in OFFICIAL.items():
            for text, followed in verdicts:
                comparisons += 1
                with self.subTest(kind=kind, reply=text):
                    self.assertEqual(bool(ac.CHECKS[kind](text, official_kwargs)), followed)
                    grade = ac.instruction_grader(kind, official_kwargs)
                    self.assertEqual(grade(text, []), None if followed else ac.FAILED)
        self.assertEqual(comparisons, 99)

    def test_rule_boundaries_beyond_the_official_table(self):
        rule = ac.CHECKS
        words = {'relation': 'at least', 'num_words': 4}
        self.assertFalse(rule['length_constraints:number_words']('one two three', words))
        self.assertTrue(rule['length_constraints:number_words']('one two three four', words))       # exactly the limit
        self.assertTrue(rule['length_constraints:number_words']('one two three', {'relation': 'less than', 'num_words': 4}))
        self.assertFalse(rule['length_constraints:number_words']('one two three four', {'relation': 'less than', 'num_words': 4}))
        self.assertFalse(rule['detectable_format:json_format']('{"a": 1} {"b": 2}', None))             # two documents
        self.assertFalse(rule['detectable_format:json_format']('[' * 2000, None))
        self.assertFalse(rule['length_constraints:nth_paragraph_first_word'](
            'One\n\n\n\nTwo', {'nth_paragraph': 2, 'num_paragraphs': 2, 'first_word': 'Two'}))
        self.assertTrue(rule['detectable_format:number_bullet_lists']('  * a\n   * b', {'num_bullets': 2}))
        self.assertFalse(rule['detectable_format:number_bullet_lists']('** a\n** b', {'num_bullets': 2}))
        self.assertFalse(rule['detectable_format:number_bullet_lists']('a\n* b\n\n* c\n- d', {'num_bullets': 2}))
        self.assertFalse(rule['length_constraints:number_paragraphs']('a\n\n***\n\n***\nb', {'num_paragraphs': 3}))
        self.assertTrue(rule['length_constraints:number_paragraphs']('a\n\n***\nb\n\n***\nc', {'num_paragraphs': 3}))
        # the official divider pattern is three asterisks with optional side spaces: a fourth changes nothing
        self.assertTrue(rule['length_constraints:number_paragraphs']('a\n\n****\nb', {'num_paragraphs': 2}))
        self.assertTrue(rule['length_constraints:number_paragraphs']('a *** b', {'num_paragraphs': 2}))
        self.assertFalse(rule['length_constraints:number_paragraphs']('a\n\n***', {'num_paragraphs': 2}))     # nothing after
        self.assertFalse(rule['combination:two_responses']('a\n******\n******b', None))                 # a second separator
        self.assertFalse(rule['combination:two_responses']('a ****** b ****** c', None))
        self.assertTrue(rule['combination:two_responses']('One.\n\n******\n\nTwo.', None))
        self.assertFalse(rule['keywords:forbidden_words']('a field b', {'forbidden_words': ['field', 'issue']}))
        # a hyphen is a word boundary, so "field-day" does contain the word "field" (as in the official rule)
        self.assertFalse(rule['keywords:forbidden_words']('an issue-free field-day', {'forbidden_words': ['field', 'issue']}))
        self.assertTrue(rule['keywords:forbidden_words']('a fieldhouse and a mishap', {'forbidden_words': ['field', 'issue']}))
        self.assertFalse(rule['startend:quotation']("'single quoted'", None))
        self.assertTrue(rule['detectable_content:postscript']('body P.S. note', {'postscript_marker': 'P.S.'}))
        self.assertFalse(rule['detectable_content:postscript']('body P.S note', {'postscript_marker': 'P.P.S'}))   # other marker
        self.assertFalse(rule['detectable_format:number_highlighted_sections']('** ** *', {'num_highlights': 1}))   # empty only
        self.assertTrue(rule['keywords:frequency']('ABC', {'relation': 'at least', 'keyword': 'abc', 'frequency': 1}))
        self.assertFalse(rule['keywords:frequency']('ABC abc', {'relation': 'less than', 'keyword': 'abc', 'frequency': 2}))
        self.assertFalse(rule['detectable_format:multiple_sections']('Section  a', {'section_spliter': 'Section', 'num_sections': 2}))
        self.assertTrue(rule['detectable_format:multiple_sections']('Section 10 a Section 11 b',
                                                                    {'section_spliter': 'Section', 'num_sections': 2}))
        self.assertTrue(rule['detectable_format:multiple_sections']('PARAGRAPH 1 a PARAGRAPH 2 b',
                                                                    {'section_spliter': 'PARAGRAPH', 'num_sections': 2}))
        self.assertFalse(rule['detectable_format:constrained_response']('my answer is yes.', None))           # case matters
        self.assertTrue(rule['detectable_content:number_placeholders']('[] [x]', {'num_placeholders': 2}))
        self.assertFalse(rule['detectable_content:number_placeholders']('[a', {'num_placeholders': 1}))
        self.assertTrue(rule['detectable_content:number_placeholders']('[a\n[b]', {'num_placeholders': 1}))   # spans a line
        self.assertTrue(rule['detectable_format:title']('<<a>>\n<<b>>', None))
        self.assertFalse(rule['detectable_format:title']('a>>', None))


class PinnedFilesTest(unittest.TestCase):
    """Offline: the cases() gate on pinned bytes, on synthetic files that carry the real pins' shape."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name, data):
        (self.dir / f'{name}.jsonl').write_bytes(data)
        return data

    def pins(self):
        """Write the synthetic files and return pins (url, sha256, size) computed from them."""
        raw = {name: self.write(name, jsonl(ROWS[name])) for name in ac.SOURCES}
        return {name: ac.Source(ac.SOURCES[name].url, hashlib.sha256(raw[name]).hexdigest(), len(raw[name]))
                for name in ac.SOURCES}

    def test_pinned_bytes_gate_a_tampered_truncated_or_missing_file(self):
        sources = self.pins()
        with patch.object(ac, 'SOURCES', sources):
            made = ac.cases(self.dir)
            self.assertEqual(len(made), 10)                                      # 4 + 4 + 2
            for name in sources:
                path = self.dir / f'{name}.jsonl'
                good = path.read_bytes()
                for label, tampered in (('changed', good[:-2] + b' \n'),        # same JSON lines, one other byte
                                        ('truncated', good[:-10]),
                                        ('extended', good + b'\n')):
                    path.write_bytes(tampered)
                    with self.subTest(file=name, tamper=label), self.assertRaises(client.ApiError) as caught:
                        ac.cases(self.dir)
                    message = str(caught.exception)
                    self.assertIn(f'{name}.jsonl differs from the pinned revision', message)
                    self.assertNotIn('question', message)                        # never a line of the file
                path.unlink()
                with self.subTest(file=name, tamper='missing'), self.assertRaises(client.ApiError) as caught:
                    ac.cases(self.dir)
                self.assertIn('download', str(caught.exception))
                path.write_bytes(good)
            self.assertEqual([c.id for c in ac.cases(self.dir)], [c.id for c in made])

    def test_a_malformed_line_in_pinned_bytes_is_a_clear_error(self):
        raw = jsonl(ROWS['ifeval'])
        source = ac.Source(ac.SOURCES['ifeval'].url, hashlib.sha256(raw).hexdigest(), len(raw))
        path = self.dir / 'ifeval.jsonl'
        path.write_bytes(raw + b'{"key": 1, "prompt"\n')
        with patch.object(ac, 'SOURCES', {'ifeval': ac.Source(source.url, hashlib.sha256(path.read_bytes()).hexdigest(),
                                                              len(path.read_bytes()))}):
            with self.assertRaises(client.ApiError) as caught:
                ac.cases(self.dir)
        self.assertIn('malformed line', str(caught.exception))

    def test_cases_and_grading_open_no_connection(self):
        """With the pins of the synthetic files in place, building and grading every case creates no socket."""
        import socket
        with patch.object(ac, 'SOURCES', self.pins()), \
                patch.object(socket, 'socket', side_effect=AssertionError('network use')), \
                patch.object(socket, 'create_connection', side_effect=AssertionError('network use')), \
                patch.object(client._OPENER, 'open', side_effect=AssertionError('network use')), \
                patch.object(ac._OPENER, 'open', side_effect=AssertionError('network use')):
            made = ac.cases(self.dir)
            for case in made:
                case.grade(case.reference[0], [])
        self.assertEqual(len(made), 10)

    def test_dataset_download_can_use_an_environment_proxy_without_sending_inference_keys(self):
        source = ac.Source('https://a.test/file', 'unused', 4)
        env = {'https_proxy': 'http://127.0.0.1:3128', 'API_KEY': 'test-key'}
        with patch.dict(ac.os.environ, env, clear=True), patch.object(ac, '_OPENER', ac._opener()), \
                patch.object(ac.urllib.request.HTTPSHandler, 'https_open',
                             side_effect=OSError('stop before connecting')) as connect:
            with self.assertRaises(client.ApiError):
                ac._fetch('test', source)
            req, = connect.call_args.args
            self.assertEqual(req.host, '127.0.0.1:3128')
            self.assertFalse(req.has_header('Authorization'))

    def test_download_refuses_a_directory_outside_work_and_writes_only_pinned_bytes(self):
        with patch.object(ac, 'ROOT', self.dir / 'repo'):
            with self.assertRaises(client.ApiError) as caught:
                ac.download(self.dir / 'elsewhere')
            self.assertIn('gitignored', str(caught.exception))
            work = self.dir / 'repo' / 'work' / 'academic'
            raw = {name: jsonl(ROWS[name]) for name in ac.SOURCES}
            sources = {name: ac.Source(ac.SOURCES[name].url, hashlib.sha256(data).hexdigest(), len(data))
                       for name, data in raw.items()}
            fetched = []

            def fake_fetch(name, source):
                fetched.append(name)
                return raw[name]

            with patch.object(ac, 'SOURCES', sources), patch.object(ac, '_fetch', fake_fetch):
                self.assertEqual(ac.download(work), {name: 'fetched' for name in ac.SOURCES})
                self.assertEqual(fetched, list(ac.SOURCES))
                self.assertEqual(ac.download(work), {name: 'present' for name in ac.SOURCES})   # nothing fetched twice
                self.assertEqual(fetched, list(ac.SOURCES))
                (work / 'gsm8k.jsonl').write_bytes(b'corrupt\n')
                self.assertEqual(ac.download(work)['gsm8k'], 'fetched')
                self.assertEqual([c.id for c in ac.cases(work)], [c.id for c in ac.build(ROWS)])
                # a download whose bytes do not match the pin writes nothing and leaves no partial file
                (work / 'ifeval.jsonl').unlink()
                for label, bad in (('other content', b'{"key": 1}\n'), ('short', raw['ifeval'][:-5])):
                    with self.subTest(bad=label), patch.object(ac, '_fetch', return_value=bad):
                        with self.assertRaises(client.ApiError) as caught:
                            ac.download(work)
                        self.assertIn('do not match the pinned revision', str(caught.exception))
                    self.assertFalse((work / 'ifeval.jsonl').exists())
                    self.assertFalse(list(work.glob('.academic-*')))

    def test_fetch_sends_no_key_reads_a_bounded_amount_and_follows_only_same_host_redirects(self):
        good = jsonl(ROWS['gsm8k'])
        source = ac.Source('https://a.test/data/test.jsonl', hashlib.sha256(good).hexdigest(), len(good))

        class Response:
            def __init__(self, data):
                self.data, self.reads = data, []

            def read(self, n=-1):
                self.reads.append(n)
                return self.data[:n] if n is not None and n >= 0 else self.data

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def moved(code, location):
            error = urllib.error.HTTPError('https://a.test/x', code, 'moved', {'Location': location}, None)
            return error

        with patch.dict(client.os.environ, {'API_KEY': 'secret-token'}), \
                patch.object(client._OPENER, 'open', side_effect=AssertionError('the inference opener carried a dataset request')):
            response = Response(good)
            with patch.object(ac._OPENER, 'open', return_value=response) as opened:
                self.assertEqual(ac._fetch('gsm8k', source), good)
            request = opened.call_args.args[0]
            self.assertEqual(request.get_header('Authorization'), None)          # a dataset host never sees the key
            self.assertEqual(request.full_url, source.url)                       # the pinned revision, not a branch
            self.assertEqual(opened.call_args.kwargs['timeout'], ac._TIMEOUT)    # bounded in time
            self.assertEqual(response.reads, [source.size + 1])                  # and in size

            # the HF hub answers 307 to a path on the same host: followed, with the same limits
            far = Response(good)
            with patch.object(ac._OPENER, 'open', side_effect=[moved(307, '/api/resolve-cache/x'), far]) as opened:
                self.assertEqual(ac._fetch('gsm8k', source), good)
            self.assertEqual(opened.call_count, 2)
            self.assertEqual(opened.call_args_list[1].args[0].full_url, 'https://a.test/api/resolve-cache/x')

            # a redirect to another host or scheme is refused, as is any other HTTP error
            for error in (moved(302, 'https://evil.test/x'), moved(302, 'http://a.test/x'), moved(302, '//evil.test/x'),
                          moved(404, None), urllib.error.HTTPError(source.url, 500, 'oops', {}, None)):
                with self.subTest(code=error.code, location=error.headers.get('Location') if error.headers else None), \
                        patch.object(ac._OPENER, 'open', side_effect=error) as opened:
                    with self.assertRaises(client.ApiError) as caught:
                        ac._fetch('gsm8k', source)
                    self.assertNotIn('secret-token', str(caught.exception))
                self.assertEqual(opened.call_count, 1)
            # a redirect loop stops, and a transport failure is one line
            redirects = [moved(307, '/x') for _ in range(ac._HOPS)]
            with patch.object(ac._OPENER, 'open', side_effect=redirects) as opened, \
                    self.assertRaises(client.ApiError) as caught:
                ac._fetch('gsm8k', source)
            self.assertEqual(opened.call_count, ac._HOPS)
            self.assertTrue(all(response.closed for response in redirects))
            self.assertIn('too many redirects', str(caught.exception))
            with patch.object(ac._OPENER, 'open', side_effect=urllib.error.URLError('name or service not known')), \
                    self.assertRaises(client.ApiError) as caught:
                ac._fetch('gsm8k', source)
            self.assertIn('cannot download', str(caught.exception))
            # a short or a wrong-bytes body is refused by the size/hash gate, not written
            for label, body in (('short', good[:-1]), ('long', good + b'\n'), ('other', b'x' * len(good))):
                with self.subTest(body=label), patch.object(ac._OPENER, 'open', return_value=Response(body)):
                    with self.assertRaises(client.ApiError) as caught:
                        ac._verified('gsm8k', source, ac._fetch('gsm8k', source))
                self.assertIn('do not match the pinned revision', str(caught.exception))
            # an interrupted write leaves no partial file and never replaces a valid one
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'gsm8k.jsonl'
                path.write_bytes(b'previous')
                with patch.object(ac.os, 'replace', side_effect=OSError(28, 'No space left on device')), \
                        self.assertRaises(client.ApiError) as caught:
                    ac._write(path, good)
                self.assertIn('cannot write', str(caught.exception))
                self.assertEqual(path.read_bytes(), b'previous')
                self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_prepare_checks_the_pinned_form_before_atomic_install(self):
        data = b'%PDF-1.6\nblank form\n%%EOF'
        source = ac.Source(qualification_cases.FORM_SOURCE.url, hashlib.sha256(data).hexdigest(), len(data))
        target = self.dir / 'work' / 'evaluation'
        form = target / qualification_cases.FORM
        with patch.object(ac, 'ROOT', self.dir), patch.object(qualification.cases, 'FORM_SOURCE', source), \
                patch.object(ac._OPENER, 'open', side_effect=AssertionError('unexpected download')) as download:
            with self.assertRaisesRegex(client.ApiError, 'under work/'):
                qualification.prepare(self.dir / 'elsewhere')
            for body in (data[:-1], data + b'x', b'x' * len(data)):
                download.side_effect = [io.BytesIO(body)]
                with self.subTest(size=len(body)), self.assertRaisesRegex(client.ApiError, 'pinned revision'):
                    qualification.prepare(target)
                self.assertEqual(list(target.iterdir()), [])
            download.side_effect = [io.BytesIO(data), io.BytesIO(data)]
            with patch.object(ac.os, 'replace', side_effect=OSError(28, 'Full')), \
                    self.assertRaisesRegex(client.ApiError, 'cannot write'):
                qualification.prepare(target)
            self.assertEqual(list(target.iterdir()), [])
            qualification.prepare(target)
            self.assertEqual(form.read_bytes(), data)
            download.side_effect = AssertionError('redownloaded an existing file')
            qualification.prepare(target)
            form.write_bytes(b'corrupt')
            with self.assertRaisesRegex(client.ApiError, 'differs from the pinned revision'):
                qualification.prepare(target)
            self.assertEqual(form.read_bytes(), b'corrupt')

    def test_a_redirect_target_is_resolved_and_confined_to_the_pinned_https_host(self):
        self.assertEqual(ac._next('https://a.test/x', '/y'), 'https://a.test/y')
        self.assertEqual(ac._next('https://a.test/x', 'https://a.test/y?z=1'), 'https://a.test/y?z=1')
        self.assertEqual(ac._next('https://a.test/d/x', 'y'), 'https://a.test/d/y')
        self.assertIsNone(ac._next('https://a.test/x', 'https://b.test/y'))
        self.assertIsNone(ac._next('https://a.test/x', 'http://a.test/y'))
        self.assertIsNone(ac._next('https://a.test/x', '//b.test/y'))
        self.assertIsNone(ac._next('https://a.test:443/x', 'https://a.test/y'))     # another origin
        self.assertIsNone(ac._next('https://a.test/x', 'https://user@a.test/y'))    # credentials in the URL
        self.assertIsNone(ac._next('https://a.test/x', None))


if __name__ == '__main__':
    unittest.main()
