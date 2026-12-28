"""Offline tests of tools/heldout_cases.py: the generated cases, the selection of unused rows and the agent conversation.

The selection tests run on synthetic rows pinned by their own bytes. The PinnedFilesTest class runs only where the
three pinned dataset files exist and are the pinned bytes; elsewhere it is skipped and reported as such.
"""
import base64
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import academic_cases as acad
import applied_cases as app
import client
import heldout_cases as ho
import quality_cases as qc
import test_academic_cases as tac

DATA = Path(os.environ.get('QUALITY_DATA_DIR', acad.ROOT / 'work' / 'evaluation'))
REAL = all((DATA / f'{name}.jsonl').is_file() for name in acad.SOURCES)


def build():
    return (ho.ferry_case(), ho.race_case(), ho.shape_case(), ho.table_case(), ho.crew_case(), ho.revenue_case())


def pixel(rows, x, y):
    return tuple(rows[y][3 * x:3 * x + 3])


def decode_png(data):
    """(width, height, rows of RGB bytes) of an 8-bit RGB PNG with filter 0, parsed independently."""
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, size = 8, b'', None
    while pos < len(data):
        n, kind = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        assert struct.unpack('>I', data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(kind + body)
        if kind == b'IHDR':
            size = struct.unpack('>II', body[:8])
        elif kind == b'IDAT':
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    w, h = size
    stride = 1 + 3 * w
    assert len(raw) == h * stride and all(raw[y * stride] == 0 for y in range(h))
    return w, h, [raw[y * stride + 1:(y + 1) * stride] for y in range(h)]


def jsonl(rows):
    return ''.join(json.dumps(row) + '\n' for row in rows).encode()


class GeneratedTest(unittest.TestCase):
    """The six generated cases: facts, pictures, strict graders. Nothing here reads a dataset."""

    @classmethod
    def setUpClass(cls):
        cls.by_id = {c.id: c for c in build()}

    def png(self, case):
        return decode_png(base64.b64decode(case.messages[0]['content'][0]['image_url']['url'].split(',', 1)[1]))

    def pdf_lines(self, case):
        data = base64.b64decode(case.messages[0]['content'][0]['file']['file_data'].split(',', 1)[1])
        self.assertTrue(data.startswith(b'%PDF-1.4') and data.rstrip().endswith(b'%%EOF'))
        self.assertGreaterEqual(data.count(b'/Type /Page '), 2)
        return [x.decode() for x in re.findall(rb'\(([^)]*)\) Tj', data)]

    def test_every_reference_passes_and_a_rebuild_is_identical(self):
        again = build()
        for case, same in zip(self.by_id.values(), again):
            with self.subTest(case=case.id):
                self.assertIsNone(case.grade(*case.reference))
                self.assertEqual((case.id, case.messages, case.max_tokens, case.tools, case.response_schema),
                                 (same.id, same.messages, same.max_tokens, same.tools, same.response_schema))
                self.assertIsNone(case.tools)
                self.assertIsNone(case.response_schema)
                self.assertTrue(200 <= case.max_tokens <= 300)
        self.assertEqual({c.category for c in again}, {'long-context', 'image', 'pdf'})

    def test_no_request_names_a_suite_or_holds_its_answer(self):
        for case in self.by_id.values():
            with self.subTest(case=case.id):
                # the words a model would see: the text parts only, never the data URLs of a picture or a document
                parts = case.messages[0]['content']
                text = (parts if isinstance(parts, str) else ' '.join(p.get('text', '') for p in parts)).lower()
                for word in (case.id, case.category, 'heldout', 'held-out', 'needle', 'fixture', 'suite'):
                    self.assertNotIn(word, text)
                self.assertNotIn(case.reference[0], text)
                self.assertNotIn('ANSWER:', text)

    def test_ferry_joins_departure_and_arrival_of_three_crossings(self):
        case = self.by_id['ferry-join-20k']
        text = case.messages[0]['content']
        found = re.findall(r'Ferry ([A-Z]+) left at (\d\d):(\d\d) and reached the far shore at (\d\d):(\d\d)\.', text)
        self.assertEqual((len(found), len({n for n, *_ in found})), (7, 7))
        self.assertTrue(70000 < len(text) < 110000, len(text))
        minutes = {n: (int(e) * 60 + int(f)) - (int(b) * 60 + int(c)) for n, b, c, e, f in found}
        want = json.loads(case.reference[0])
        asked = sorted(k for k in want if k != 'total')
        self.assertEqual((len(asked), len(want)), (3, 4))
        self.assertEqual({n: want[n] for n in asked}, {n: minutes[n] for n in asked})
        self.assertEqual(want['total'], sum(minutes[n] for n in asked))
        self.assertEqual(re.findall(r'ferries take: ([A-Z, ]+)\?', text), [', '.join(asked)])
        self.assertEqual(sorted(minutes.values()), [25, 35, 40, 45, 50, 70, 80])

    def test_race_ranks_eight_times_and_spreads(self):
        case = self.by_id['race-ranking-60k']
        text = case.messages[0]['content']
        found = re.findall(r'Runner ([A-Z]+) finished in (\d+) seconds\.', text)
        self.assertEqual((len(found), len({n for n, _ in found})), (8, 8))
        self.assertTrue(230000 < len(text) < 320000, len(text))
        ranked = sorted((int(v), n) for n, v in found)
        want = json.loads(case.reference[0])
        self.assertEqual(want, {'podium': [n for _, n in ranked[:3]], 'slowest': ranked[-1][1],
                                'spread': ranked[-1][0] - ranked[0][0]})
        self.assertGreater(want['spread'], 60)
        self.assertNotIn(want['slowest'], want['podium'])

    def shape_slots(self):
        """Per shape: its colour, its area, and how many pixels it paints 13 rows under its top and 13 over its bottom."""
        width, height, rows = self.png(self.by_id['image-shape-count'])
        rgb = {v: k for k, v in qc.COLOURS.items()}
        self.assertEqual((width, height), (480, 200))
        slots = []
        for i in range(6):
            lit = [(x, y) for y in range(67, 134) for x in range(78 * i + 12, 78 * i + 79)
                   if pixel(rows, x, y) != (255, 255, 255)]
            self.assertEqual({pixel(rows, x, y) for x, y in lit}, {pixel(rows, *lit[0])})     # one colour a shape
            width = lambda y: sum(1 for _, row in lit if row == y)                           # painted pixels of a row
            slots.append((rgb[pixel(rows, *lit[0])], len(lit), width(80), width(120)))
        return slots

    def test_shape_picture_holds_the_counted_shapes_and_the_named_colour(self):
        case = self.by_id['image-shape-count']
        want = json.loads(case.reference[0])
        slots = self.shape_slots()
        kinds = ['square' if s[1] == 67 * 67 else 'triangle' if s[3] > s[2] else 'circle' for s in slots]
        self.assertEqual(sorted(set(kinds)), ['circle', 'square', 'triangle'])
        self.assertEqual({k: kinds.count(k) for k in kinds}, {k: want[k] for k in ('circle', 'square', 'triangle')})
        self.assertTrue(all(s[1] < 67 * 67 for s, k in zip(slots, kinds) if k != 'square'))    # the others fit their box
        asked = [k for k in want if k not in ('circle', 'square', 'triangle')]
        colours = [s[0] for s in slots]
        self.assertEqual(len(asked), 1)
        self.assertEqual(want[asked[0]], colours.count(asked[0]))
        self.assertGreaterEqual(want[asked[0]], 2)
        self.assertIn(f'"{asked[0]}": how many shapes are {asked[0]}' + '}', case.messages[0]['content'][1]['text'])

    def test_table_picture_reads_back_the_labels_and_numbers(self):
        case = self.by_id['image-label-table']
        want = json.loads(case.reference[0])
        width, height, rows = self.png(case)
        glyph_of = {tuple(g): c for c, g in app.GLYPHS.items()}

        def read(x0, y0):
            out = ''
            for k in range(2):
                out += glyph_of[tuple(''.join('#' if pixel(rows, x0 + 36 * k + 6 * c + 2, y0 + 6 * r + 2) == (0, 0, 0) else '.'
                                                for c in range(5)) for r in range(7))]
            return out
        self.assertEqual((width, height), (480, 240))
        table = [(read(60, 16 + 52 * i), read(330, 16 + 52 * i)) for i in range(4)]
        self.assertEqual((len({label for label, _ in table}), len({value for _, value in table})), (4, 4))
        self.assertEqual(want, {'top': max(table, key=lambda row: int(row[1]))[0], 'value': max(int(v) for _, v in table),
                                'total': sum(int(v) for _, v in table)})

    def test_pdfs_hold_the_lines_the_references_are_computed_from(self):
        crew, parts = self.by_id['pdf-crew-shifts'], self.by_id['pdf-parts-revenue']
        crew_lines, part_lines = self.pdf_lines(crew), self.pdf_lines(parts)
        crews = re.findall(r'CREW ([A-Z]+) SHIFT ([AB]) HOURS (\d+)', ' | '.join(crew_lines))
        self.assertEqual((len(crews), len({n for n, _, _ in crews})), (9, 9))
        self.assertEqual(sorted(s for _, s, _ in crews), ['A'] * 5 + ['B'] * 4)
        want = json.loads(crew.reference[0])
        self.assertEqual(want, {'top': max((int(h), n) for n, s, h in crews if s == 'A')[1],
                               'total': sum(int(h) for _, s, h in crews if s == 'B')})
        prices = dict(re.findall(r'PART ([A-Z]-\d\d) PRICE (\d+) CENTS', ' | '.join(part_lines)))
        sold = dict(re.findall(r'PART ([A-Z]-\d\d) SOLD (\d+) UNITS', ' | '.join(part_lines)))
        self.assertEqual((len(prices), len(sold)), (4, 4))
        self.assertEqual(set(prices), set(sold))
        revenue = {c: int(p) * int(sold[c]) for c, p in prices.items()}
        self.assertEqual(len(set(revenue.values())), 4)                         # one part has the largest revenue
        want = json.loads(parts.reference[0])
        self.assertEqual(want, {'top': max(revenue, key=revenue.get), 'total': sum(revenue.values())})

    def test_graders_are_strict(self):
        for case in self.by_id.values():
            want = json.loads(case.reference[0])
            key = sorted(want)[0]
            wrong = want | {key: ('zz' if isinstance(want[key], str) else want[key] + 1) if not isinstance(want[key], list)
                            else want[key][::-1]}
            with self.subTest(case=case.id):
                for text, reason in ((json.dumps(want), None), ('```json\n' + json.dumps(want) + '\n```', 'bad-json'),
                                     ('', 'bad-json'), ('[]', 'wrong-value'), (json.dumps(want)[:-1], 'bad-json'),
                                     (json.dumps({k: v for k, v in want.items() if k != key}), 'wrong-value'),
                                     (json.dumps(want | {'extra': 1}), 'wrong-value'), (json.dumps(wrong), 'wrong-value'),
                                     (json.dumps(want | {key: float(1)}), 'wrong-value')):
                    self.assertEqual(case.grade(text, []), reason, text[:40])


class SelectionTest(unittest.TestCase):
    """Which rows of the pinned files become cases, on synthetic rows pinned by their own bytes."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def pin(self, rows):
        sources = {}
        for name in acad.SOURCES:
            raw = jsonl(rows[name])
            (self.dir / f'{name}.jsonl').write_bytes(raw)
            sources[name] = acad.Source(acad.SOURCES[name].url, hashlib.sha256(raw).hexdigest(), len(raw))
        return sources

    @staticmethod
    def rows():
        # The skill suites take the first eight integer rows: give them eight of their own, never selected here.
        gsm = [{'question': f'Question {i}.', 'answer': f'work\n#### {i if i < 8 else str(i) + ".5"}'} for i in range(600)]
        for i in ho.GSM8K_ROWS:
            gsm[i] = {'question': f'Selected {i}.', 'answer': f'work\n#### {i},000'}
        math = [{'problem': f'Problem {i}.', 'answer': str(i), 'unique_id': f'test/x/{i}.json'} for i in range(8)]
        math += [{'problem': f'Selected {n}.', 'answer': str(100 + n), 'unique_id': uid}
                 for n, uid in enumerate(ho.MATH500_ROWS)]
        ifeval = [tac.ifeval(key, ['punctuation:no_comma', 'detectable_format:number_bullet_lists'], [{}, {'num_bullets': 2}],
                             'Two instructions.') for key in ho.IFEVAL_KEYS]
        return {'gsm8k': gsm, 'math-500': math, 'ifeval': ifeval}

    def test_unused_rows_are_selected_with_their_published_answers(self):
        with patch.object(acad, 'SOURCES', self.pin(self.rows())):
            made = ho.cases(self.dir)
        self.assertEqual(len(made), 24)
        by_id = {c.id: c for c in made}
        self.assertEqual([by_id[f'gsm8k-{i}'].reference[0] for i in ho.GSM8K_ROWS], [f'ANSWER: {i}000' for i in ho.GSM8K_ROWS])
        for n, uid in enumerate(ho.MATH500_ROWS):
            case = by_id['math500-' + re.sub(r'[^a-z0-9]+', '-', uid.lower()).strip('-')]
            self.assertEqual((case.reference[0], case.max_tokens), (f'ANSWER: {100 + n}', 3072))
            self.assertTrue(case.messages[0]['content'].startswith(f'Selected {n}.'))
        for key in ho.IFEVAL_KEYS:
            case = by_id[f'ifeval-{key}-multi']
            self.assertEqual(case.messages[0]['content'], 'Two instructions.')            # the prompt, byte for byte
            self.assertIsNone(case.grade('* one\n* two', []))
            self.assertEqual(case.grade('* one\n* two,', []), acad.FAILED)                 # one broken rule fails
            self.assertEqual(case.grade('* one', []), acad.FAILED)
        self.assertEqual({c.category for c in made}, {'gsm8k', 'math-500', 'ifeval', 'long-context', 'image', 'pdf'})
        self.assertTrue(all(c.tools is None and c.response_schema is None for c in made))

    def test_a_row_the_skill_suites_use_is_refused(self):
        rows = self.rows()
        rows['ifeval'].append(tac.ifeval(ho.IFEVAL_KEYS[0], 'punctuation:no_comma', None, 'Taken by the skills.'))
        with patch.object(acad, 'SOURCES', self.pin(rows)), self.assertRaises(client.ApiError) as caught:
            ho.cases(self.dir)
        self.assertIn('already used', str(caught.exception))
        rows = self.rows()
        # the same GSM8K line selected here and taken by the skills: one of their first eight integer rows
        with patch.object(acad, 'SOURCES', self.pin(rows)), patch.object(ho, 'GSM8K_ROWS', (7,)), \
                self.assertRaises(client.ApiError) as caught:
            ho.cases(self.dir)
        self.assertIn('already used', str(caught.exception))

    def test_a_missing_or_changed_file_is_an_api_error_and_nothing_is_written(self):
        sources = self.pin(self.rows())
        before = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        with patch.object(acad, 'SOURCES', sources):
            self.assertEqual(len(ho.cases(self.dir)), 24)
            path = self.dir / 'ifeval.jsonl'
            good = path.read_bytes()
            for tampered in (good[:-2] + b' \n', good[:-10], good + b'\n'):
                path.write_bytes(tampered)
                with self.assertRaises(client.ApiError) as caught:
                    ho.cases(self.dir)
                self.assertIn('ifeval.jsonl differs from the pinned revision', str(caught.exception))
            path.unlink()
            with self.assertRaises(client.ApiError) as caught:
                ho.cases(self.dir)
            self.assertIn('download', str(caught.exception))
        self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir() if p.name != 'ifeval.jsonl'},
                         {k: v for k, v in before.items() if k != 'ifeval.jsonl'})

    def test_cases_and_grading_open_no_connection(self):
        import socket
        with patch.object(acad, 'SOURCES', self.pin(self.rows())), \
                patch.object(socket, 'socket', side_effect=AssertionError('network use')), \
                patch.object(socket, 'create_connection', side_effect=AssertionError('network use')), \
                patch.object(client._OPENER, 'open', side_effect=AssertionError('network use')), \
                patch.object(acad._OPENER, 'open', side_effect=AssertionError('network use')):
            made = ho.cases(self.dir)
            self.assertEqual([c.grade(*c.reference) for c in made if c.category != 'ifeval'], [None] * 18)
            self.assertEqual([c.grade('* one\n* two', []) for c in made if c.category == 'ifeval'], [None] * 6)


@unittest.skipUnless(REAL, 'the pinned dataset files are not on this machine')
class PinnedFilesTest(unittest.TestCase):
    """On the real pinned bytes: the selection, the prompts and the multi-instruction rules."""

    @classmethod
    def setUpClass(cls):
        cls.cases = ho.cases(DATA)
        cls.by_id = {c.id: c for c in cls.cases}
        cls.rows = {name: [json.loads(line) for line in (DATA / f'{name}.jsonl').read_bytes().decode('utf-8').split('\n')
                           if line.strip()] for name in acad.SOURCES}

    def test_the_pinned_files_give_24_cases_none_used_by_the_skill_suites(self):
        made = self.cases
        self.assertEqual((len(made), len({c.id for c in made})), (24, 24))
        self.assertEqual({c.category for c in made}, {'gsm8k', 'math-500', 'ifeval', 'long-context', 'image', 'pdf'})
        used = {c.id for c in acad.cases(DATA)} | {c.id for c in app.cases()}
        self.assertFalse(used & {c.id for c in made})
        for case in made:
            with self.subTest(case=case.id):
                self.assertIsNone(case.grade(*case.reference))
                self.assertIsNone(case.tools)
                self.assertIsNone(case.response_schema)
                self.assertEqual(case.messages[0]['role'], 'user')
        self.assertEqual(sum(c.category == 'gsm8k' for c in made), 6)
        self.assertEqual(sum(c.category == 'math-500' for c in made), 6)
        self.assertEqual(sum(c.category == 'ifeval' for c in made), 6)

    def test_math_prompts_are_the_dataset_text_and_answers_its_published_integers(self):
        for case in (c for c in self.cases if c.category in ('gsm8k', 'math-500')):
            with self.subTest(case=case.id):
                self.assertTrue(case.messages[0]['content'].endswith(acad.ANSWER_RULE))
                if case.category == 'gsm8k':
                    row = self.rows['gsm8k'][int(case.id.split('-')[1])]
                    final = row['answer'].rpartition('####')[2].strip()
                else:
                    row = next(r for r in self.rows['math-500']
                               if case.id == 'math500-' + re.sub(r'[^a-z0-9]+', '-', r['unique_id'].lower()).strip('-'))
                    final = row['answer'].strip()
                    self.assertNotIn('[asy]', row['problem'])
                self.assertEqual(case.reference[0], 'ANSWER: ' + final.replace(',', ''))
                self.assertTrue(case.messages[0]['content'].startswith(row.get('question') or row['problem']))

    def test_every_instruction_of_the_selected_ifeval_prompts_is_checked_on_its_own(self):
        prompts = {r['key']: r for r in self.rows['ifeval']}
        for key in ho.IFEVAL_KEYS:
            row = prompts[key]
            case = self.by_id[f'ifeval-{key}-multi']
            with self.subTest(key=key):
                self.assertEqual(case.messages[0]['content'], row['prompt'])
                self.assertGreaterEqual(len(row['instruction_id_list']), 2)
                self.assertIsNone(case.grade(ho.CONFORMING[key], []))
                for kind, kw in zip(row['instruction_id_list'], row['kwargs']):
                    breaking = BREAKING[kind](kw, ho.CONFORMING[key])
                    self.assertFalse(acad.CHECKS[kind](breaking, kw), kind)
                    self.assertEqual(case.grade(breaking, []), acad.FAILED)


# A change to a conforming reply that breaks exactly the one rule it is keyed by.
BREAKING = {
    'punctuation:no_comma': lambda kw, text: text + ',',
    'combination:two_responses': lambda kw, text: text.replace('******', 'and'),
    'detectable_format:multiple_sections': lambda kw, text: text.replace('SECTION 1', 'PART 1'),
    'startend:end_checker': lambda kw, text: text + ' Indeed.',
    'detectable_content:postscript': lambda kw, text: text.replace('P.P.S', 'Note'),
    'detectable_format:number_bullet_lists': lambda kw, text: text.replace('\n* Name 10.', ''),
    'combination:repeat_prompt': lambda kw, text: text.replace(kw['prompt_to_repeat'] + '\n\n', ''),
    'detectable_format:title': lambda kw, text: text.replace('<<', '[').replace('>>', ']'),
    'keywords:frequency': lambda kw, text: ' '.join([text] + [kw['keyword']] * kw['frequency']),
}


class Script:
    """A scripted model: replies in order; records what each request held, deep-copied."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, **kw):
        self.seen.append((copy.deepcopy(messages), kw))
        return self.replies.pop(0)


def reply(content='', calls=(), finish=None):
    r = client.Reply()
    r.content = content
    r.tool_calls = [{'id': f'id{i}', 'name': n, 'arguments': a if isinstance(a, str) else json.dumps(a)}
                    for i, (n, a) in enumerate(calls)]
    r.finish_reason = finish or ('tool_calls' if calls else 'stop')
    return r


L = ('list_tanks', {'site': 'north'})
M = [('read_meter', {'tank_id': 'T1'}), ('read_meter', {'tank_id': 'T3'}), ('read_meter', {'tank_id': 'T4'})]
R2 = ('read_meter', {'tank_id': 'T2'})
O = ('open_valve', {'tank_id': 'T2'})
T = ('transfer', {'from_tank': 'T2', 'to_tank': 'T3', 'litres': 300})
F = ('clear_filter', {'tank_id': 'T2'})
FINAL = 'DONE: T2-T3; MOVED: 300; LEFT: 950; NOW: 910'


def good(**swap):
    """The replies of a model that completes the work order; sN replaces reply N."""
    steps = [reply(calls=calls) for calls in ho.PLAN] + [reply(FINAL)]
    for index, new in swap.items():
        steps[int(index[1:])] = new
    return steps


class AgentTest(unittest.TestCase):

    def run_agent(self, replies, language='en'):
        ask, trace = Script(replies), []
        return ho.agent_case(ask, language, trace=trace), ask, trace

    def test_a_correct_conversation_passes_in_both_languages(self):
        for language in ('en', 'ru'):
            result, ask, trace = self.run_agent(good(), language)
            self.assertIsNone(result)
            self.assertEqual(len(ask.seen), 9)
            self.assertEqual([t[2] for t in trace], [None] * 9)
            for messages, kw in ask.seen:
                self.assertEqual(set(kw), {'max_tokens', 'tool_choice', 'tools'})
                self.assertEqual((kw['tool_choice'], kw['max_tokens']), ('auto', ho.AGENT_MAX_TOKENS))
                self.assertEqual(kw['tools'], ho.TOOLS)
            first = ask.seen[0][0][0]['content']
            self.assertEqual(first, ho.AGENT_TEXT[language])
            self.assertEqual(bool(re.search('[а-я]{4}', first)), language == 'ru')
            tools = [m for m in ask.seen[-1][0] if m['role'] == 'tool']
            self.assertEqual(len(tools), 11)
            by_call = {m['tool_call_id']: m for m in tools}
            for messages, _ in ask.seen:
                for m in messages:
                    if m['role'] == 'assistant':
                        for call in m['tool_calls']:
                            self.assertIn(call['id'], by_call)
                            json.loads(call['function']['arguments'])
            self.assertEqual(json.loads(tools[0]['content'])['tanks'][1], {'id': 'T2', 'valve': 'closed'})
            self.assertEqual(json.loads(tools[4]['content']), {'tank_id': 'T2', 'valve': 'open'})
            self.assertEqual(json.loads(tools[6]['content'])['error'], 'filter_blocked')
            self.assertEqual(json.loads(tools[8]['content']), {'from_tank': 'T2', 'to_tank': 'T3', 'litres': 300})
            self.assertEqual([json.loads(m['content'])['litres'] for m in tools[9:]], [950, 910])

    def test_the_station_is_a_pure_table_of_typed_calls(self):
        self.assertEqual({t['function']['name'] for t in ho.TOOLS}, set(ho.SCHEMAS))
        for tool in ho.TOOLS:
            parameters = tool['function']['parameters']
            self.assertEqual((tool['type'], parameters['type']), ('function', 'object'))
            self.assertEqual(sorted(parameters['required']), sorted(parameters['properties']))
        station = ho.Station()
        self.assertEqual(station.call('read_meter', {'tank_id': 'T2'}), {'error': 'valve_closed'})
        self.assertEqual(station.call('clear_filter', {'tank_id': 'T3'}), {'error': 'filter_clean'})
        self.assertEqual(station.call('transfer', {'from_tank': 'T1', 'to_tank': 'T3', 'litres': 10}),
                         {'from_tank': 'T1', 'to_tank': 'T3', 'litres': 10})
        self.assertEqual(station.tanks['T1'][1], 830)

    def test_each_malformed_reply_gets_its_slug(self):
        cases = {
            'no-call': good(s0=reply('The station has four tanks.')),
            'unknown-tool': good(s0=reply(calls=[('drain_tank', {})])),
            'bad-arguments': good(s0=reply(calls=[('list_tanks', {'site': 'south'})])),
            'bad-json': good(s0=reply(calls=[('list_tanks', '{"site": ')])),
            'truncated': good(s0=reply('...', finish='length')),
        }
        for slug, replies in cases.items():
            with self.subTest(slug=slug):
                result, ask, trace = self.run_agent(replies)
                self.assertEqual((result, [t[2] for t in trace], len(ask.seen)), (slug, [slug], 1))
                self.assertIn(result, ho.AGENT_REASONS)
                self.assertRegex(result, r'^[a-z]+(-[a-z]+)*$')
        replies = good()
        replies[0].tool_calls[0]['id'] = ''
        self.assertEqual(self.run_agent(replies)[0], 'bad-ids')
        replies = good()
        replies[0].finish_reason = 'stop'                                        # calls reported as a plain stop
        self.assertEqual(self.run_agent(replies)[0], 'bad-finish')

    def test_intent_errors_in_each_step(self):
        wrong = ('transfer', {'from_tank': 'T2', 'to_tank': 'T4', 'litres': 300})
        for step, calls in (('s1', M[:2]), ('s2', [R2]), ('s6', [F])):
            with self.subTest(step=step):
                self.assertEqual(self.run_agent(good(**{step: reply(calls=calls)}))[0], 'unexpected-call')
        self.assertEqual(self.run_agent(good(s4=reply(calls=[wrong])))[0], 'wrong-value')            # not the emptiest tank
        other = ('clear_filter', {'tank_id': 'T3'})
        self.assertEqual(self.run_agent(good(s6=reply(calls=[other])))[0], 'unexpected-call')        # the filter is on T2

    def test_recovery_needs_the_fix_between_two_identical_transfers(self):
        self.assertEqual(self.run_agent(good(s5=reply(calls=[T])))[0], 'repeated-call')            # retried unfixed
        self.assertEqual(self.run_agent(good(s5=reply(calls=[F, T])))[0], 'repeated-call')       # moved before the fix result
        self.assertEqual(self.run_agent(good(s6=reply('The filter is blocked.')))[0], 'no-call')   # gave up after the failure
        self.assertEqual(self.run_agent(good(s6=reply(calls=[F])))[0], 'unexpected-call')         # cleared it twice

    def test_loops_and_duplicates_are_detected(self):
        self.assertEqual(self.run_agent(good(s1=reply(calls=[M[0], M[0], M[2]])))[0], 'repeated-call')   # same turn
        result, ask, _ = self.run_agent(good(s5=reply(calls=[T]), s6=reply(calls=[T])))
        self.assertEqual((result, len(ask.seen)), ('repeated-call', 6))
        self.assertEqual(self.run_agent(good(s0=reply(calls=[L]), s1=reply(calls=[L])))[0], 'repeated-call')   # an earlier step again
        self.assertEqual(self.run_agent(good(s0=reply(calls=[L, L])))[0], 'repeated-call')          # the same call twice
        self.assertEqual(self.run_agent(good(s7=reply(calls=[F])))[0], 'unexpected-call')           # an earlier step again

    def test_the_conversation_must_end_with_the_one_checked_line(self):
        for text, slug in ((FINAL, None), ('**' + FINAL + '**', None),
                           ('DONE: T2-T3; MOVED: 300; LEFT: 951; NOW: 910', 'wrong-final'),
                           ('DONE: T2-T3; MOVED: 600; LEFT: 650; NOW: 1210', 'wrong-final'),
                           ('DONE: T2-T4; MOVED: 300; LEFT: 950; NOW: 910', 'wrong-final'),
                           ('All done.\n' + FINAL, 'bad-final'), (FINAL + '\nThanks', 'bad-final'),
                           ('DONE: T2-T3; MOVED: 300.0; LEFT: 950; NOW: 910', 'bad-final'), ('', 'empty'),
                           ('The station is balanced.', 'bad-final')):
            with self.subTest(text=text):
                self.assertEqual(self.run_agent(good(s8=reply(text)))[0], slug)
        self.assertEqual(self.run_agent(good(s8=reply(FINAL, finish='length')))[0], 'truncated')
        self.assertEqual(self.run_agent(good(s8=reply(FINAL, calls=[R2])))[0], 'unexpected-call')
        replies = good(s8=reply(FINAL))
        replies[8].finish_reason = None
        self.assertEqual(self.run_agent(replies)[0], 'bad-finish')

    def test_typed_arguments_and_call_ids_are_enforced_and_order_is_free(self):
        for args in ({'site': 1}, {'site': None}, {'site': 'North'}):
            self.assertEqual(self.run_agent(good(s0=reply(calls=[('list_tanks', args)])))[0], 'bad-arguments', args)
        for litres in ('300', 300.0, True):
            self.assertEqual(self.run_agent(good(s4=reply(calls=[('transfer', T[1] | {'litres': litres})])))[0],
                             'bad-arguments', litres)
        self.assertEqual(self.run_agent(good(s4=reply(calls=[('transfer', T[1] | {'litres': 300, 'unit': 'l'})])))[0],
                         'bad-arguments')
        replies = good()
        replies[1].tool_calls[2]['id'] = 'id0'                                   # a repeated id among parallel calls
        self.assertEqual(self.run_agent(replies)[0], 'bad-ids')
        self.assertIsNone(self.run_agent(good(s1=reply(calls=M[::-1])))[0])      # parallel calls in any order
        self.assertIsNone(self.run_agent(good(s7=reply(calls=[R2, M[1]])))[0])   # the final pair in either order
        self.assertEqual(self.run_agent(good(s7=reply(calls=[R2])))[0], 'unexpected-call')       # only one of the pair

    def test_only_two_languages_exist_and_ask_errors_pass_through(self):
        with self.assertRaises(ValueError):
            ho.agent_case(Script([]), 'de')

        def fail(messages, **kw):
            raise client.ApiError('down')
        with self.assertRaises(client.ApiError):
            ho.agent_case(fail, 'en')


if __name__ == '__main__':
    unittest.main()
