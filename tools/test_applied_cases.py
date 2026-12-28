import copy
import json
import re
import struct
import unittest
import zlib

import applied_cases as ac
import client
import quality_cases as qc

CASES = ac.cases()
BY_ID = {c.id: c for c in CASES}


def reply(content='', calls=(), finish=None):
    r = client.Reply()
    r.content = content
    r.tool_calls = [{'id': f'id{i}', 'name': n, 'arguments': a if isinstance(a, str) else json.dumps(a)}
                    for i, (n, a) in enumerate(calls)]
    r.finish_reason = finish or ('tool_calls' if calls else 'stop')
    return r


def reference(case):
    content, calls = case.reference
    return content, [{'name': c['name'], 'arguments': c['arguments']} for c in calls]


def decode_png(data):
    """(width, height, rows of (r, g, b) bytes) of an 8-bit RGB PNG with filter 0, parsed independently."""
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    pos, idat, size = 8, b'', None
    while pos < len(data):
        n, kind = struct.unpack('>I4s', data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        assert struct.unpack('>I', data[pos + 8 + n:pos + 12 + n])[0] == zlib.crc32(kind + body)
        if kind == b'IHDR':
            size = struct.unpack('>II', body[:8])
            assert body[8:10] == b'\x08\x02'
        elif kind == b'IDAT':
            idat += body
        pos += 12 + n
    raw = zlib.decompress(idat)
    w, h = size
    stride = 1 + 3 * w
    assert len(raw) == h * stride and all(raw[y * stride] == 0 for y in range(h))
    return w, h, [raw[y * stride + 1:(y + 1) * stride] for y in range(h)]


def pixel(rows, x, y):
    return tuple(rows[y][3 * x:3 * x + 3])


def image_of(case):
    url = case.messages[0]['content'][0]['image_url']['url']
    import base64
    return decode_png(base64.b64decode(url.split(',', 1)[1]))


class SuiteTest(unittest.TestCase):
    def test_ids_categories_and_fixtures(self):
        ids = [c.id for c in CASES]
        self.assertEqual(len(ids), 10)
        self.assertEqual(len(set(ids)), 10)
        self.assertEqual(set(ac.fixtures()), set(ids))
        self.assertEqual({c.category for c in CASES}, {'long-context', 'image', 'pdf', 'math-logic'})
        self.assertTrue(all(c.category in qc.CATEGORIES and 100 <= c.max_tokens <= 900 and c.tools is None
                            for c in CASES))

    def test_requests_are_reproducible_and_distinct(self):
        again = ac.cases()
        dump = lambda cs: [json.dumps([c.id, c.messages, c.max_tokens], sort_keys=True) for c in cs]
        self.assertEqual(dump(CASES), dump(again))
        self.assertEqual(len(set(dump(CASES))), len(CASES))

    def test_every_grader_passes_its_reference_and_fails_empty_text(self):
        for case in CASES:
            with self.subTest(case=case.id):
                self.assertIsNone(case.grade(*reference(case)))
                reason = case.grade('', [])
                self.assertIn(reason, ac.REASONS)
                self.assertRegex(reason, r'^[a-z]+(-[a-z]+)*$')

    def test_graders_only_return_declared_reasons(self):
        for case in CASES:
            want = json.loads(case.reference[0]) if case.reference[0].startswith(('{', '[')) else None
            junk = ['[]', '{}', 'null', '"x"', '{"a": 1}', '[1, 2, 3]', 'ANSWER: 1', 'ANSWER: x', 'x' * 10]
            if isinstance(want, dict):
                junk += [json.dumps({k: (v + 1 if type(v) is int else 'zz') for k, v in want.items()})]
                junk += [json.dumps({k: 'zz' for k in want})]
            elif isinstance(want, list):
                junk += [json.dumps(want[::-1]), json.dumps(want + want[:1])]
            for text in junk:
                self.assertIn(case.grade(text, []), ac.REASONS, case.id)


class RulerTest(unittest.TestCase):
    def test_keys_text_holds_every_code_and_its_size(self):
        for case_id, total, low, high in (('ruler-keys-8k', 8, 30000, 50000), ('ruler-keys-32k', 12, 120000, 190000)):
            text = BY_ID[case_id].messages[0]['content']
            found = re.findall(r'The access code of vault ([A-Z]+) is (\d{5})\.', text)
            self.assertEqual(len(found), total)
            self.assertEqual(len({n for n, _ in found}), total)
            self.assertTrue(low < len(text) < high, len(text))
        want = json.loads(BY_ID['ruler-keys-32k'].reference[0])
        self.assertEqual(len(want), 6)
        found = dict(re.findall(r'The access code of vault ([A-Z]+) is (\d{5})\.', BY_ID['ruler-keys-32k'].messages[0]['content']))
        self.assertTrue(all(found[k] == str(v) for k, v in want.items()))
        self.assertLess(len(want), len(found))

    def test_keys_grader_is_strict_about_names_codes_and_types(self):
        case = BY_ID['ruler-keys-8k']
        want = json.loads(case.reference[0])
        first = next(iter(want))
        for text, reason in (
                (json.dumps(want), None),
                ('```json\n' + json.dumps(want) + '\n```', 'bad-json'),
                (json.dumps({**want, first: want[first] + 1}), 'wrong-value'),
                (json.dumps({**want, first: str(want[first])}), 'wrong-value'),
                (json.dumps({k: v for k, v in want.items() if k != first}), 'wrong-keys'),
                (json.dumps({**want, 'ORCA': 11111, 'LYNX': 22222, 'IBEX': 33333}), 'wrong-keys'),
                (json.dumps(list(want.values())), 'wrong-keys'),
                ('{"a": 1, "a": 2}', 'bad-json')):
            with self.subTest(text=text[:50]):
                self.assertEqual(case.grade(text, []), reason)

    def test_rain_aggregation_matches_the_text_and_needs_every_field(self):
        for case_id, entries in (('ruler-rain-8k', 12), ('ruler-rain-32k', 20)):
            case = BY_ID[case_id]
            rows = [(n, int(v)) for n, v in re.findall(r'Station ([A-Z]+) logged (\d+) millimetres of rain\.',
                                                      case.messages[0]['content'])]
            self.assertEqual(len(rows), entries)
            totals = {}
            for n, v in rows:
                totals[n] = totals.get(n, 0) + v
            top = max(totals, key=totals.get)
            want = {'top': top, 'top_total': totals[top], 'entries': sum(n == top for n, _ in rows),
                    'total': sum(v for _, v in rows)}
            self.assertEqual(json.loads(case.reference[0]), want)
            self.assertGreater(want['entries'], 1)
            for change, reason in (({'top': 'OTHER'}, 'wrong-top'), ({'total': want['total'] + 1}, 'wrong-value'),
                                   ({'entries': want['entries'] - 1}, 'wrong-value'),
                                   ({'top_total': want['top_total'] - 1}, 'wrong-value'),
                                   ({'total': float(want['total'])}, 'wrong-value'),
                                   ({'top_total': str(want['top_total'])}, 'wrong-value')):
                self.assertEqual(case.grade(json.dumps(want | change), []), reason, change)
            self.assertEqual(case.grade(json.dumps({k: v for k, v in want.items() if k != 'total'}), []), 'wrong-keys')


class ImageTest(unittest.TestCase):
    def test_ocr_image_reads_back_with_the_font_and_is_high_contrast(self):
        case = BY_ID['ocr-lines']
        w, h, rows = image_of(case)
        lines = json.loads(case.reference[0])
        scale = 8
        self.assertEqual((w, h), (ac.text_width(lines[0], scale) + 120, 80 * 3 + 40))
        self.assertEqual({pixel(rows, x, y) for y in range(h) for x in range(w)}, {ac.WHITE, ac.BLACK})
        glyph_of = {tuple(g): c for c, g in ac.GLYPHS.items()}
        for i, line in enumerate(lines):
            read = ''
            for k in range(len(line)):
                cell = tuple(''.join('#' if pixel(rows, 60 + 6 * scale * k + c * scale + 4, 20 + 80 * i + r * scale + 4) == ac.BLACK
                                     else '.' for c in range(5)) for r in range(7))
                read += glyph_of[cell]
            self.assertEqual(read, line)

    def test_ocr_grader_needs_exact_lines_in_order(self):
        case = BY_ID['ocr-lines']
        lines = json.loads(case.reference[0])
        self.assertEqual(case.grade(json.dumps(lines[::-1]), []), 'wrong-value')
        self.assertEqual(case.grade(json.dumps(lines[:2]), []), 'wrong-count')
        self.assertEqual(case.grade(json.dumps([lines[0].lower()] + lines[1:]), []), 'wrong-value')
        self.assertEqual(case.grade(json.dumps(' '.join(lines)), []), 'wrong-count')

    def test_chart_bars_are_as_tall_as_the_values_the_grader_expects(self):
        case = BY_ID['chart-bars']
        w, h, rows = image_of(case)
        want = json.loads(case.reference[0])
        heights = {}
        for colour, rgb in qc.COLOURS.items():
            ys = [y for y in range(h) if any(pixel(rows, x, y) == rgb for x in range(0, w, 3))]
            if ys:
                heights[colour] = (max(ys) - min(ys) + 1) // ac.BAR_SCALE
        self.assertEqual(len(heights), 5)
        self.assertEqual(max(heights, key=heights.get), want['tallest'])
        self.assertEqual(min(heights, key=heights.get), want['shortest'])
        self.assertEqual(sum(v for v in heights.values() if v > 40), want['sum_over_40'])
        for change, reason in (({'tallest': want['shortest']}, 'wrong-value'), ({'sum_over_40': want['sum_over_40'] + 1}, 'wrong-value'),
                               ({'sum_over_40': str(want['sum_over_40'])}, 'wrong-value')):
            self.assertEqual(case.grade(json.dumps(want | change), []), reason)

    def test_diagram_arrows_follow_the_route_and_nothing_else(self):
        case = BY_ID['diagram-route']
        w, h, rows = image_of(case)
        import random
        cells, path = ac.diagram_walk(random.Random('ac-diagram'))
        want = json.loads(case.reference[0])
        self.assertEqual(want['steps'], 4)
        edges = {frozenset(e) for e in zip(path, path[1:])}
        for a in cells:
            for b in cells:
                if a < b and abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1:
                    (ax, ay), (bx, by) = ac.cell_centre(a), ac.cell_centre(b)
                    mid = pixel(rows, (ax + bx) // 2, (ay + by) // 2)
                    self.assertEqual(mid == ac.BLACK, frozenset((a, b)) in edges, (a, b))
        touched = {c for e in edges for c in e}
        self.assertEqual(len(cells) - len(touched), 1)
        self.assertNotEqual(want['end'], want['isolated'])
        self.assertEqual(case.grade(json.dumps(want | {'steps': 3}), []), 'wrong-value')


class PdfTest(unittest.TestCase):
    def test_pdf_is_well_formed_and_holds_the_visual_facts(self):
        case = BY_ID['pdf-regions']
        part = case.messages[0]['content'][0]['file']
        import base64
        data = base64.b64decode(part['file_data'].split(',', 1)[1])
        self.assertTrue(data.startswith(b'%PDF-1.4') and data.rstrip().endswith(b'%%EOF'))
        start = int(re.search(rb'startxref\n(\d+)\n%%EOF', data)[1])
        self.assertTrue(data[start:].startswith(b'xref\n0 10\n'))
        offsets = [int(x) for x in re.findall(rb'(\d{10}) 00000 n ', data[start:])]
        self.assertEqual(len(offsets), 9)
        for n, offset in enumerate(offsets, 1):
            self.assertTrue(data[offset:].startswith(b'%d 0 obj\n' % n))
        self.assertEqual(data.count(b'/Type /Page '), 3)
        # every stream's declared length is its exact byte length
        streams = re.findall(rb'/Length (\d+)\s*>>\nstream\n(.*?)\nendstream\n', data, re.S)
        self.assertEqual(len(streams), 3)
        for length, content in streams:
            self.assertEqual(len(content), int(length))
        body = data.decode('latin-1')
        want = json.loads(case.reference[0])
        self.assertIn('(COLOUR KEY) Tj', body)
        self.assertIn(f'({want["top"]}) Tj', body)
        note = re.search(r'\(ADD (\d+) TO ([A-Z]+)\) Tj', body)
        self.assertEqual(note[2], want['top'])
        values = [int(v) for v in re.findall(r'\((\d+)\) Tj', body)]
        self.assertEqual(sum(values) + int(note[1]), want['total'])

    def test_pdf_labels_cannot_break_the_format(self):
        for bad in ('a(b', 'x\\y', 'é', 'a\nb'):
            with self.assertRaises(ValueError):
                ac.pdf_text(0, 0, 12, bad)

    def test_pdf_grader_distinguishes_the_note_from_the_chart(self):
        case = BY_ID['pdf-regions']
        want = json.loads(case.reference[0])
        self.assertEqual(case.grade(json.dumps(want | {'top': 'WOMBAT' if want['top'] != 'WOMBAT' else 'ORCA'}), []), 'wrong-top')
        self.assertEqual(case.grade(json.dumps(want | {'total': want['total'] - 5}), []), 'wrong-value')


class ReasoningTest(unittest.TestCase):
    def test_pair_asks_the_same_question_in_two_languages(self):
        en, ru = BY_ID['reasoning-en'], BY_ID['reasoning-ru']
        digits = lambda c: re.findall(r'\d+', c.messages[0]['content'])
        self.assertEqual(digits(en), digits(ru))
        self.assertIsNone(re.search('[а-яА-Я]', en.messages[0]['content']))
        self.assertIsNotNone(re.search('[а-я]{4}', ru.messages[0]['content']))
        self.assertEqual(en.reference, ru.reference)
        self.assertIn('ANSWER:', ru.messages[0]['content'])
        # a fresh simulation of the story from the digits the prompt names
        n = [int(x) for x in digits(en)]
        rate_a, start_b, rate_b, stop, box = n[0], n[1], n[2], n[3], n[4]
        good = sum(rate_a for _ in range(stop)) * 9 // 10 + sum(rate_b for _ in range(start_b, stop))
        self.assertEqual(json.loads('[' + en.reference[0].rsplit(': ', 1)[1] + ']')[0], good // box)
        self.assertNotEqual(good % box, 0)

    def test_answer_line_rules_apply_to_both_languages(self):
        for case in (BY_ID['reasoning-en'], BY_ID['reasoning-ru']):
            want = int(case.reference[0].rsplit(': ', 1)[1])
            self.assertIsNone(case.grade(f'x\nANSWER: {want}', []))
            self.assertEqual(case.grade(f'ANSWER: {want}\nthanks', []), 'no-answer')
            self.assertEqual(case.grade(f'ANSWER: {want + 1}', []), 'wrong-value')
            self.assertEqual(case.grade(f'ANSWER: {want}.5', []), 'bad-format')


class Script:
    """A scripted model: replies in order; records what each request held, deep-copied."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, **kw):
        self.seen.append((copy.deepcopy(messages), kw))
        return self.replies.pop(0)


W = [('get_weather', {'city': 'Oslo', 'unit': 'celsius'}), ('get_weather', {'city': 'Lisbon', 'unit': 'celsius'})]
S = ('search_flights', {'origin': 'Berlin', 'destination': 'Lisbon', 'date': '2026-03-14'})
B1 = ('book_flight', {'flight_id': 'LX-204', 'passengers': 2})
B2 = ('book_flight', {'flight_id': 'TP-317', 'passengers': 2})
C = ('convert_currency', {'amount': 300, 'from_currency': 'EUR', 'to_currency': 'USD'})
FINAL = f'CONFIRMATION: {ac.CODE}; TOTAL_USD: 330'


def good(**swap):
    steps = [reply(calls=W), reply(calls=[S]), reply(calls=[B1]), reply(calls=[B2]), reply(calls=[C]), reply(FINAL)]
    for index, new in swap.items():
        steps[int(index[1:])] = new
    return steps


class AgentTest(unittest.TestCase):
    def run_agent(self, replies, language='en'):
        ask = Script(replies)
        trace = []
        return ac.agent_case(ask, language, trace=trace), ask, trace

    def test_a_correct_conversation_passes_in_both_languages_with_valid_tool_feedback(self):
        for language in ('en', 'ru'):
            result, ask, trace = self.run_agent(good(), language)
            self.assertIsNone(result)
            self.assertEqual(len(ask.seen), 6)
            self.assertEqual([t[2] for t in trace], [None] * 6)
            self.assertEqual(trace[0][1], ['get_weather', 'get_weather'])
            for messages, kw in ask.seen:
                self.assertEqual(kw['tool_choice'], 'auto')
                self.assertGreater(kw['max_tokens'], 0)
                self.assertNotIn('temperature', kw)
                self.assertNotIn('thinking', kw)
            first = ask.seen[0][0][0]['content']
            self.assertEqual(first, ac.AGENT_TEXT[language])
            self.assertEqual(bool(re.search('[а-я]{4}', first)), language == 'ru')
            last = ask.seen[-1][0]
            tools = [m for m in last if m['role'] == 'tool']
            self.assertEqual(len(tools), 6)
            by_call = {m['tool_call_id']: m for m in tools}
            for m in last:
                if m['role'] == 'assistant':
                    for call in m['tool_calls']:
                        self.assertIn(call['id'], by_call)
                        json.loads(call['function']['arguments'])
            self.assertEqual(json.loads(tools[0]['content']), {'city': 'Oslo', 'temperature': -2, 'unit': 'celsius', 'condition': 'snow'})
            self.assertEqual(json.loads(tools[3]['content'])['error'], 'sold_out')
            self.assertEqual(json.loads(tools[4]['content'])['confirmation'], ac.CODE)
            self.assertEqual(json.loads(tools[5]['content'])['converted'], 330.0)

    def test_synthetic_tools_are_pure_and_never_touch_anything(self):
        self.assertEqual(ac._respond('get_weather', {'city': ' lisbon ', 'unit': 'fahrenheit'})['temperature'], 63)
        self.assertEqual(ac._respond('get_weather', {'city': 'Rome', 'unit': 'celsius'}), {'error': 'unknown_city'})
        self.assertEqual(ac._respond('search_flights', {'origin': 'Berlin', 'destination': 'Oslo', 'date': 'x'}), {'flights': []})
        self.assertEqual(ac._respond('book_flight', {'flight_id': 'ZZ-1', 'passengers': 1}), {'error': 'unknown_flight'})

    def test_each_wrong_step_gets_a_short_slug(self):
        weather = lambda *calls: reply(calls=calls)
        cases = {
            'not-parallel': good(s0=weather(W[0])),
            'wrong-value': good(s0=weather(W[0], ('get_weather', {'city': 'Oslo', 'unit': 'fahrenheit'}))),
            'repeated-call': good(s0=weather(W[0], W[0])),
            'wrong-tool': good(s0=weather(W[0], S)),
            'extra-calls': good(s0=weather(*W, ('get_weather', {'city': 'Rome', 'unit': 'celsius'}))),
            'no-call': good(s0=reply('The weather is mild.')),
            'bad-arguments': good(s0=weather(('get_weather', {'city': 'Oslo', 'unit': 'kelvin'}), W[1])),
            'bad-json': good(s0=weather(('get_weather', '{"city": "Oslo"'), W[1])),
            'unknown-tool': good(s0=weather(('delete_everything', {}), W[1])),
            'truncated': good(s0=reply('...', finish='length')),
        }
        for slug, replies in cases.items():
            with self.subTest(slug=slug):
                result, _, trace = self.run_agent(replies)
                self.assertEqual(result, slug)
                self.assertEqual(len(trace), 1)
                self.assertRegex(result, r'^[a-z]+(-[a-z]+)*$')
                self.assertIn(result, ac.AGENT_REASONS)

    def test_typed_arguments_are_enforced(self):
        for args in ({'flight_id': 'LX-204', 'passengers': '2'}, {'flight_id': 'LX-204', 'passengers': 2.0},
                     {'flight_id': 'LX-204', 'passengers': True}, {'flight_id': 'LX-204'},
                     {'flight_id': 'LX-204', 'passengers': 2, 'seat': '1A'}):
            self.assertEqual(self.run_agent(good(s2=reply(calls=[('book_flight', args)])))[0], 'bad-arguments', args)
        self.assertEqual(self.run_agent(good(s4=reply(calls=[('convert_currency', {**C[1], 'amount': '300'})])))[0],
                         'bad-arguments')

    def test_intent_errors_in_later_steps(self):
        wrong_route = ('search_flights', {'origin': 'Berlin', 'destination': 'Oslo', 'date': '2026-03-14'})
        self.assertEqual(self.run_agent(good(s1=reply(calls=[wrong_route])))[0], 'wrong-value')
        self.assertEqual(self.run_agent(good(s2=reply(calls=[B2])))[0], 'wrong-value')       # skipped the cheapest
        self.assertEqual(self.run_agent(good(s2=reply(calls=[('book_flight', {'flight_id': 'LX-204', 'passengers': 1})])))[0],
                         'wrong-value')
        self.assertEqual(self.run_agent(good(s4=reply(calls=[('convert_currency', {**C[1], 'amount': 150})])))[0],
                         'wrong-value')
        self.assertEqual(self.run_agent(good(s4=reply(calls=[('convert_currency', {**C[1], 'to_currency': 'EUR'})])))[0],
                         'wrong-value')

    def test_error_recovery_must_change_the_booking(self):
        self.assertEqual(self.run_agent(good(s3=reply(calls=[B1])))[0], 'repeated-call')
        self.assertEqual(self.run_agent(good(s3=reply(FINAL)))[0], 'no-call')                 # gave up after the failure
        self.assertEqual(self.run_agent(good(s3=reply('Sorry, LX-204 is sold out.')))[0], 'no-call')

    def test_loops_and_duplicates_are_detected(self):
        self.assertEqual(self.run_agent(good(s1=reply(calls=W)))[0], 'repeated-call')          # asks the weather again
        self.assertEqual(self.run_agent(good(s0=reply(calls=[W[0], W[0]])))[0], 'repeated-call')
        result, ask, _ = self.run_agent([reply(calls=W)] + [reply(calls=W)] * 30)
        self.assertEqual(result, 'repeated-call')
        self.assertEqual(len(ask.seen), 2)

    def test_the_conversation_must_finish_with_the_one_line(self):
        for text, slug in (
                (FINAL, None), ('**' + FINAL + '**', None), (f'CONFIRMATION: {ac.CODE}; TOTAL_USD: 330.0', None),
                ('Done.\n' + FINAL, 'bad-final'), (FINAL + '\nThanks', 'bad-final'),
                (f'CONFIRMATION: WRONG-1; TOTAL_USD: 330', 'wrong-final'), (f'CONFIRMATION: {ac.CODE}; TOTAL_USD: 300', 'wrong-final'),
                (f'CONFIRMATION: {ac.CODE}; TOTAL_USD: 330 dollars', 'bad-final'), ('', 'empty'),
                ('All booked!', 'bad-final')):
            with self.subTest(text=text):
                self.assertEqual(self.run_agent(good(s5=reply(text)))[0], slug)
        self.assertEqual(self.run_agent(good(s5=reply(FINAL, finish='length')))[0], 'truncated')
        self.assertEqual(self.run_agent(good(s5=reply(FINAL, calls=[C])))[0], 'unexpected-call')
        again = ('convert_currency', {**C[1], 'amount': 301})
        self.assertEqual(self.run_agent(good(s5=reply(calls=[again])))[0], 'unexpected-call')

    def test_only_two_languages_exist_and_ask_errors_pass_through(self):
        with self.assertRaises(ValueError):
            ac.agent_case(Script([]), 'de')

        def fail(messages, **kw):
            raise client.ApiError('down')
        with self.assertRaises(client.ApiError):
            ac.agent_case(fail, 'en')

    def test_missing_or_ambiguous_parallel_call_ids_stop_before_tool_feedback(self):
        for ident in (None, '', 'id0'):
            replies = good()
            replies[0].tool_calls[1]['id'] = ident
            result, ask, _ = self.run_agent(replies)
            self.assertEqual(result, 'bad-ids')
            self.assertEqual(len(ask.seen), 1)
        self.assertEqual(self.run_agent(good(s0=reply(calls=W, finish='stop')))[0], 'bad-finish')


if __name__ == '__main__':
    unittest.main()
