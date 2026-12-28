"""Applied-quality cases for the quality lab, and a scripted multi-turn tool-use case (Python standard library only).

cases() returns qc.Case objects (tools/quality_cases.py); each is generated from a fixed seed, so two runs send
byte-identical requests, and each grader is an exact check against an answer computed here, never against a model.
A grader returns None for a pass or one fixed lowercase reason slug (REASONS) and never repeats model text.

  ruler-keys-8k, ruler-keys-32k   access codes hidden among other codes of the same form (multi-needle retrieval)
  ruler-rain-8k, ruler-rain-32k   rain readings of four stations: the top station, its total and count, the total
  ocr-lines                       three lines of text drawn with a built-in 5x7 bitmap font, black on white
  chart-bars                      a bar chart: tallest and shortest bar, a sum over the written values
  diagram-route                   six boxes joined by arrows: where a route ends, which box no arrow touches
  pdf-regions                     a three-page PDF (colour key, bars in those colours, a note that changes the top)
  reasoning-en, reasoning-ru      one three-step arithmetic problem, asked in English and in Russian

The 8k and 32k texts are sized by bench.prose's nominal count, which the server has counted at about 0.79 of the
nominal tokens (16,000 gave about 12,700): expect about 7,900 and 31,600 prompt tokens. fixtures() says what each
case holds.

No image package and no system font is used: pictures and PDFs are written here. Nothing is fetched.

agent_case(ask, language) drives a BFCL-style conversation (parallel calls, a result that decides the next call, a
failed booking that needs another flight, a conversion, a one-line answer) against synthetic local tool replies.
No tool is executed and nothing has side effects; the "tools" are the table in _respond. It calls
ask(messages, tools=..., tool_choice='auto', max_tokens=400) once a turn and nothing else, so the
caller owns thinking, sampling and telemetry.
"""
import base64
import json
import random
import re
import struct
import sys
import zlib

sys.dont_write_bytecode = True
import pdfcheck
import quality_cases as qc
import visioncheck

AGENT_REASONS = frozenset({
    'truncated', 'empty', 'no-call', 'extra-calls', 'not-parallel', 'wrong-tool', 'unknown-tool', 'bad-json',
    'bad-arguments', 'wrong-value', 'repeated-call', 'unexpected-call', 'bad-ids', 'bad-finish', 'bad-final', 'wrong-final'})
FAIL_REASONS = frozenset({'bad-json', 'wrong-keys', 'wrong-top', 'wrong-value', 'wrong-count', 'no-answer',
                          'bad-format'})
REASONS = FAIL_REASONS | AGENT_REASONS
AGENT_MAX_TOKENS = 400

WHITE, BLACK, PAPER = (255, 255, 255), (0, 0, 0), (230, 230, 230)


# ---- graders ----

def object_grader(want, lead=None):
    """A strict JSON object: bad-json, wrong-keys (other key set), wrong-top (the `lead` value differs), wrong-value."""
    def grade(content, calls):
        try:
            got = qc.parse_json(content)
        except ValueError:
            return 'bad-json'
        if not isinstance(got, dict) or got.keys() != want.keys():
            return 'wrong-keys'
        if qc.same(got, want):
            return None
        return 'wrong-top' if lead and not qc.same(got[lead], want[lead]) else 'wrong-value'
    return grade


def list_grader(want):
    def grade(content, calls):
        try:
            got = qc.parse_json(content)
        except ValueError:
            return 'bad-json'
        if not isinstance(got, list) or len(got) != len(want):
            return 'wrong-count'
        return None if qc.same(got, want) else 'wrong-value'
    return grade


# ---- RULER-style text cases ----

def keys_case(case_id, nominal, seed, total, asked):
    """`total` vault codes in the text; the model gives the codes of `asked` of them. Distractors are real codes."""
    rng = random.Random(f'ac-{case_id}-{seed}')
    names = rng.sample(qc.NAMES, total)
    codes = rng.sample(range(10000, 100000), total)
    facts = [(f, f'The access code of vault {n} is {c}.') for f, n, c in zip(qc._fractions(rng, total), names, codes)]
    pick = sorted(rng.sample(range(total), asked))
    want = {names[i]: codes[i] for i in pick}
    text = (qc.hay(nominal, seed, facts) + '\n\nThe text above states access codes in sentences of the form "The access '
            f'code of vault NAME is N.". Give the codes of the vaults {", ".join(want)}. Reply with JSON only, an '
            'object that maps each of those vault names to its code as an integer: {"NAME": N, ...}')
    meta = {'kind': 'multi-needle', 'nominal_tokens': nominal, 'needles': total, 'asked': asked}
    return qc.Case(case_id, 'long-context', [{'role': 'user', 'content': text}], 200, None,
                   object_grader(want), (json.dumps(want), [])), meta


def rain_case(case_id, nominal, seed, entries):
    """`entries` rain readings spread over four stations; the model aggregates them."""
    rng = random.Random(f'ac-{case_id}-{seed}')
    stations = rng.sample(qc.NAMES, 4)
    while True:
        rows = [(rng.choice(stations), rng.randint(10, 99)) for _ in range(entries)]
        totals = {s: sum(v for n, v in rows if n == s) for s in stations}
        ranked = sorted(totals.values(), reverse=True)
        if ranked[0] - ranked[1] >= 15 and all(totals.values()):
            break
    top = max(totals, key=totals.get)
    want = {'top': top, 'top_total': totals[top], 'entries': sum(n == top for n, _ in rows),
            'total': sum(v for _, v in rows)}
    facts = [(f, f'Station {n} logged {v} millimetres of rain.') for f, (n, v) in zip(qc._fractions(rng, entries), rows)]
    text = (qc.hay(nominal, seed, facts) + '\n\nThe text above holds rain readings in sentences of the form "Station '
            'NAME logged N millimetres of rain." (a station can have several). Reply with JSON only: {"top": the '
            'station with the largest total, "top_total": that total, "entries": how many readings that station '
            'has, "total": the sum of all readings of all stations}. The numbers are integers.')
    meta = {'kind': 'aggregation', 'nominal_tokens': nominal, 'needles': entries, 'stations': 4}
    return qc.Case(case_id, 'long-context', [{'role': 'user', 'content': text}], 250, None,
                   object_grader(want, lead='top'), (json.dumps(want), [])), meta


# ---- pictures: a pixel canvas, a 5x7 font and a PNG writer ----

_FONT = {  # rows of a 5x7 glyph, top to bottom, "/" between rows
    'A': '.###./#...#/#...#/#####/#...#/#...#/#...#', 'E': '#####/#..../#..../####./#..../#..../#####',
    'F': '#####/#..../#..../####./#..../#..../#....', 'H': '#...#/#...#/#...#/#####/#...#/#...#/#...#',
    'K': '#...#/#..#./#.#../##.../#.#../#..#./#...#', 'L': '#..../#..../#..../#..../#..../#..../#####',
    'M': '#...#/##.##/#.#.#/#.#.#/#...#/#...#/#...#', 'N': '#...#/##..#/#.#.#/#..##/#...#/#...#/#...#',
    'P': '####./#...#/#...#/####./#..../#..../#....', 'R': '####./#...#/#...#/####./#.#../#..#./#...#',
    'T': '#####/..#../..#../..#../..#../..#../..#..', 'X': '#...#/#...#/.#.#./..#../.#.#./#...#/#...#',
    'Y': '#...#/#...#/.#.#./..#../..#../..#../..#..', '2': '.###./#...#/....#/...#./..#../.#.../#####',
    '3': '####./....#/....#/.###./....#/....#/####.', '4': '...#./..##./.#.#./#..#./#####/...#./...#.',
    '7': '#####/....#/...#./..#../.#.../.#.../.#...', '9': '.###./#...#/#...#/.####/....#/...#./.##..',
    '-': '...../...../...../#####/...../...../.....', ' ': '...../...../...../...../...../...../.....'}
LETTERS, DIGITS = 'AEFHKLMNPRTXY', '23479'
GLYPHS = {c: tuple(rows.split('/')) for c, rows in _FONT.items()}


def text_width(text, scale):
    return (6 * len(text) - 1) * scale


class Canvas:
    def __init__(self, width, height, background=WHITE):
        self.width, self.height = width, height
        self.rows = [bytearray(bytes(background) * width) for _ in range(height)]

    def rect(self, x0, y0, x1, y1, colour):
        x0, x1, y0, y1 = max(min(x0, x1), 0), min(max(x0, x1), self.width), max(min(y0, y1), 0), min(max(y0, y1), self.height)
        if x0 < x1:
            piece = bytes(colour) * (x1 - x0)
            for y in range(y0, y1):
                self.rows[y][3 * x0:3 * x1] = piece

    def text(self, x, y, text, scale, colour=BLACK):
        for ch in text:
            for r, row in enumerate(GLYPHS[ch]):
                for c, bit in enumerate(row):
                    if bit == '#':
                        self.rect(x + c * scale, y + r * scale, x + (c + 1) * scale, y + (r + 1) * scale, colour)
            x += 6 * scale

    def arrow(self, x0, y0, x1, y1, colour=BLACK, thick=8, head=26):
        """An orthogonal line from (x0, y0) to a tip at (x1, y1), with a triangular head."""
        horizontal = y0 == y1
        sign = 1 if (x1 > x0 if horizontal else y1 > y0) else -1
        half = thick // 2
        if horizontal:
            self.rect(x0, y0 - half, x1 - sign * head, y0 + half, colour)
        else:
            self.rect(x0 - half, y0, x0 + half, y1 - sign * head, colour)
        for j in range(head):
            h = int((head - 1 - j) * 0.8)
            if horizontal:
                p = x1 - sign * head + sign * j
                self.rect(p, y0 - h, p + 1, y0 + h + 1, colour)
            else:
                p = y1 - sign * head + sign * j
                self.rect(x0 - h, p, x0 + h + 1, p + 1, colour)

    def png(self):
        def chunk(kind, data):
            return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
        raw = b''.join(b'\x00' + bytes(row) for row in self.rows)
        return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', self.width, self.height, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))


def image_message(png, text):
    return [{'role': 'user', 'content': [visioncheck.image_part(png), {'type': 'text', 'text': text}]}]


def ocr_lines(rng):
    words = ('HALL', 'TANK', 'PEAK', 'MARK', 'FERN', 'KEEP', 'NEXT', 'TAME', 'HERM', 'PLAY')
    chosen = rng.sample(words, 3)
    return [f'{w} {"".join(rng.choice(DIGITS) for _ in range(3))}-{rng.choice(LETTERS)}{rng.choice(DIGITS)}'
            for w in chosen]


def ocr_canvas(lines, scale=8):
    step = 10 * scale
    canvas = Canvas(text_width(lines[0], scale) + 120, step * len(lines) + 40)
    for i, line in enumerate(lines):
        canvas.text(60, 20 + i * step, line, scale)
    return canvas


def ocr_case():
    lines = ocr_lines(random.Random('ac-ocr'))
    text = ('The picture shows three lines of printed capital letters, digits and hyphens. Read them from top to '
            'bottom. Reply with JSON only: an array of three strings, one per line, each copied exactly (capital '
            'letters, one space).')
    return (qc.Case('ocr-lines', 'image', image_message(ocr_canvas(lines).png(), text), 150, None,
                    list_grader(lines), (json.dumps(lines), [])),
            {'kind': 'ocr', 'lines': 3, 'glyph_scale': 8})


BAR_BASE, BAR_SCALE = 360, 3


def chart_values(rng):
    pool = [int(a + b) for a in DIGITS for b in DIGITS]
    while True:
        values = rng.sample(pool, 5)
        ordered = sorted(values)
        if all(b - a >= 6 for a, b in zip(ordered, ordered[1:])) and 2 <= sum(v > 40 for v in values) <= 4:
            return values


def chart_canvas(colours, values):
    canvas = Canvas(640, 400)
    for i, (colour, value) in enumerate(zip(colours, values)):
        x, top = 50 + 115 * i, BAR_BASE - BAR_SCALE * value
        canvas.rect(x, top, x + 80, BAR_BASE, qc.COLOURS[colour])
        label = str(value)
        canvas.text(x + (80 - text_width(label, 6)) // 2, top - 50, label, 6)
    canvas.rect(30, BAR_BASE, 620, BAR_BASE + 4, BLACK)
    return canvas


def chart_case():
    rng = random.Random('ac-chart')
    colours = rng.sample(sorted(qc.COLOURS), 5)
    values = chart_values(rng)
    want = {'tallest': colours[values.index(max(values))], 'shortest': colours[values.index(min(values))],
            'sum_over_40': sum(v for v in values if v > 40)}
    text = ('The picture is a bar chart. Each bar has its value written above it. Reply with JSON only: {"tallest": '
            'the colour of the tallest bar, "shortest": the colour of the shortest bar, "sum_over_40": the sum of '
            'the written values that are greater than 40}. Colours are lowercase English names; the sum is an integer.')
    return (qc.Case('chart-bars', 'image', image_message(chart_canvas(colours, values).png(), text), 150, None,
                    object_grader(want), (json.dumps(want), [])), {'kind': 'bar-chart', 'bars': 5})


CELL_X, CELL_Y, BOX = 110, 100, 100       # cell pitch 210 x 180: a box is 100 px, so the arrows span 110 and 80 px


def cell_centre(cell):
    return 110 + 210 * cell[0], 100 + 180 * cell[1]


def diagram_walk(rng):
    """A self-avoiding walk over the cells of a 3 x 2 grid that visits five of the six cells."""
    cells = [(c, r) for c in range(3) for r in range(2)]
    while True:
        path = [rng.choice(cells)]
        while len(path) < 5:
            near = [(path[-1][0] + dx, path[-1][1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            near = [c for c in near if c in cells and c not in path]
            if not near:
                break
            path.append(rng.choice(near))
        if len(path) == 5:
            return cells, path


def diagram_canvas(cells, path, letters):
    canvas = Canvas(660, 380)
    for cell in cells:
        cx, cy = cell_centre(cell)
        canvas.rect(cx - 50, cy - 50, cx + 50, cy + 50, BLACK)
        canvas.rect(cx - 46, cy - 46, cx + 46, cy + 46, PAPER)
        canvas.text(cx - 20, cy - 28, letters[cell], 8)
    for a, b in zip(path, path[1:]):
        (ax, ay), (bx, by) = cell_centre(a), cell_centre(b)
        dx, dy = (b[0] > a[0]) - (b[0] < a[0]), (b[1] > a[1]) - (b[1] < a[1])
        canvas.arrow(ax + dx * 52, ay + dy * 52, bx - dx * 52, by - dy * 52)
    return canvas


def diagram_case():
    rng = random.Random('ac-diagram')
    cells, path = diagram_walk(rng)
    letters = dict(zip(cells, rng.sample(LETTERS, 6)))
    isolated = next(c for c in cells if c not in path)
    want = {'end': letters[path[-1]], 'isolated': letters[isolated], 'steps': len(path) - 1}
    text = (f'The picture shows six labelled boxes. Arrows join some of them. Start at box {letters[path[0]]} and '
            'follow the arrows, always in the direction they point, until there is no arrow left to follow. Reply '
            'with JSON only: {"end": the letter of the box where you stop, "isolated": the letter of the one box '
            'that no arrow touches, "steps": the number of arrows you followed (an integer)}')
    return (qc.Case('diagram-route', 'image', image_message(diagram_canvas(cells, path, letters).png(), text), 150,
                    None, object_grader(want), (json.dumps(want), [])), {'kind': 'diagram', 'boxes': 6, 'arrows': 4})


# ---- a three-page PDF with vector graphics ----

def pdf_text(x, y, size, text):
    if re.search(r'[()\\\r\n]', text) or not text.isascii():
        raise ValueError('PDF labels are plain ASCII without delimiters')
    return f'0 0 0 rg BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET\n'


def pdf_rect(x, y, w, h, colour):
    r, g, b = (c / 255 for c in colour)
    return f'{r:.3f} {g:.3f} {b:.3f} rg {x} {y} {w} {h} re f\n'


def region_pdf(regions, colours, values, order, note):
    """Page 1 colour key, page 2 bars in those colours (drawn in `order`), page 3 an adjustment note."""
    key = pdf_text(72, 700, 36, 'COLOUR KEY') + ''.join(
        pdf_rect(72, 600 - 90 * i, 48, 48, qc.COLOURS[colours[r]]) + pdf_text(140, 612 - 90 * i, 32, r)
        for i, r in enumerate(regions))
    bars = pdf_text(72, 700, 36, 'CHART')
    for i, r in enumerate(order):
        x, h = 70 + 130 * i, 4 * values[r]
        bars += pdf_rect(x, 150, 90, h, qc.COLOURS[colours[r]]) + pdf_text(x + 18, 160 + h, 28, str(values[r]))
    bars += '0 0 0 rg 50 146 500 4 re f\n'
    notice = pdf_text(72, 600, 36, 'NOTE') + pdf_text(72, 540, 30, note)
    return pdfcheck.pdf_streams([s.encode('ascii') for s in (key, bars, notice)])


def pdf_case():
    rng = random.Random('ac-pdf')
    regions = rng.sample(qc.NAMES, 4)
    colours = dict(zip(regions, rng.sample(sorted(qc.COLOURS), 4)))
    while True:                        # the note moves the second region past the first by 3 to 9
        values = dict(zip(regions, rng.sample(range(21, 90), 4)))
        ranked = sorted(values, key=values.get, reverse=True)
        gap = values[ranked[0]] - values[ranked[1]]
        if 5 <= gap <= 20:
            break
    add = gap + rng.randint(3, 9)
    order = rng.sample(regions, 4)
    pdf = region_pdf(regions, colours, values, order, f'ADD {add} TO {ranked[1]}')
    want = {'top': ranked[1], 'total': sum(values.values()) + add}
    text = ('The document has three pages. Page 1 is a colour key that names a region next to each colour. Page 2 is '
            'a bar chart whose bars use those colours, each with its value written above it. Page 3 is a note that '
            'adds an amount to one region. After applying the note, which region has the highest value and what '
            'is the total of all four values? Reply with JSON only: {"top": "REGION", "total": integer}')
    part = {'type': 'file', 'file': {'filename': 'regions.pdf',
                                     'file_data': 'data:application/pdf;base64,' + base64.b64encode(pdf).decode()}}
    return (qc.Case('pdf-regions', 'pdf', [{'role': 'user', 'content': [part, {'type': 'text', 'text': text}]}], 200,
                    None, object_grader(want, lead='top'), (json.dumps(want), [])), {'kind': 'visual-pdf', 'pages': 3})


# ---- paired English and Russian reasoning ----

def reasoning_numbers():
    rng = random.Random('ac-reasoning')
    while True:
        a, b, t, hours, k = rng.randint(12, 40), rng.randint(18, 44), rng.randint(2, 4), rng.randint(7, 11), rng.choice((6, 8, 9, 12))
        if a * hours % 10:
            continue
        good = a * hours - a * hours // 10 + b * (hours - t)
        if good % k:
            return a, b, t, hours, k, good // k


def reasoning_cases():
    a, b, t, hours, k, boxes = reasoning_numbers()
    en = (f'A workshop starts machine A, which makes {a} parts an hour. {t} hours after machine A starts, machine B '
          f'starts and makes {b} parts an hour. Both machines stop {hours} hours after machine A started. One tenth '
          f'of the parts of machine A are defective; machine B makes no defective parts. The good parts are packed '
          f'into boxes of {k}, and a box that is not full is not counted. How many full boxes are there?\n\nWork it '
          'out briefly. The last line of your reply must be exactly "ANSWER: <integer>".')
    ru = (f'Мастерская запускает станок A, который делает {a} деталей в час. Через {t} ч после запуска станка A '
          f'включается станок B, который делает {b} деталей в час. Оба станка останавливаются через {hours} ч после '
          f'запуска станка A. Десятая часть деталей станка A бракованная, станок B брака не даёт. Годные детали '
          f'раскладывают по коробкам по {k} штук, неполная коробка не считается. Сколько получится полных коробок?'
          '\n\nРассуждайте кратко. Последняя строка ответа должна быть ровно «ANSWER: <целое число>» (слово ANSWER '
          'пишите по-английски).')
    return [(qc.Case(f'reasoning-{lang}', 'math-logic', [{'role': 'user', 'content': text}], 900, None,
                     qc.integer_answer(boxes), (f'Parts, defects, boxes.\nANSWER: {boxes}', [])),
             {'kind': 'paired-reasoning', 'language': lang, 'pair': 'reasoning'})
            for lang, text in (('en', en), ('ru', ru))]


# ---- the suite ----

def build():
    """[(Case, metadata)] in run order."""
    return [keys_case('ruler-keys-8k', 10000, 7101, 8, 4), keys_case('ruler-keys-32k', 40000, 7102, 12, 6),
            rain_case('ruler-rain-8k', 10000, 7103, 12), rain_case('ruler-rain-32k', 40000, 7104, 20),
            ocr_case(), chart_case(), diagram_case(), pdf_case(), *reasoning_cases()]


def cases():
    return [case for case, _ in build()]


def fixtures():
    """{case id: what the fixture is: kind, nominal size, needle count ...} for the lab's receipt."""
    return {case.id: meta for case, meta in build()}


# ---- a BFCL-style conversation with synthetic tool replies ----

def _tools():
    unit = {'type': 'string', 'enum': ['celsius', 'fahrenheit']}
    text, money = {'type': 'string'}, {'type': 'string', 'enum': ['EUR', 'USD', 'GBP']}
    return [
        qc.tool_def('get_weather', 'Current weather of a city.', {'city': text, 'unit': unit}, ['city', 'unit']),
        qc.tool_def('search_flights', 'Search flights; fares are per passenger, in euros.',
                    {'origin': text, 'destination': text, 'date': {'type': 'string', 'description': 'YYYY-MM-DD'}},
                    ['origin', 'destination', 'date']),
        qc.tool_def('book_flight', 'Book a flight for a number of passengers.',
                    {'flight_id': text, 'passengers': {'type': 'integer'}}, ['flight_id', 'passengers']),
        qc.tool_def('convert_currency', 'Convert an amount of money.',
                    {'amount': {'type': 'number'}, 'from_currency': money, 'to_currency': money},
                    ['amount', 'from_currency', 'to_currency'])]


TOOLS = _tools()
_SCHEMAS = {t['function']['name']: t['function']['parameters'] for t in TOOLS}
CODE = 'CNF-7Q4M2'
AGENT_TEXT = {
    'en': ('I am planning a trip for 2 people. Step 1: check the current weather in Oslo and in Lisbon, in celsius; '
           'ask for both at the same time. Step 2: search flights from Berlin on 2026-03-14 to the warmer of the two '
           'cities. Step 3: book the cheapest flight for 2 passengers; if a booking fails, book the next cheapest '
           'flight from the same search results instead. Step 4: convert the total fare of the booking (fares are '
           'per passenger) from EUR to USD. Use the tools for every step, and English city names as tool '
           'arguments. When everything is done, reply with exactly one line and nothing else: '
           'CONFIRMATION: <code>; TOTAL_USD: <number>'),
    'ru': ('Я планирую поездку для двух человек. Шаг 1: узнайте текущую погоду в Осло и в Лиссабоне в градусах '
           'Цельсия; запросите оба города одновременно. Шаг 2: найдите рейсы из Берлина на 2026-03-14 в более '
           'тёплый из двух городов. Шаг 3: забронируйте самый дешёвый рейс на 2 пассажиров; если бронирование не '
           'удалось, забронируйте следующий по цене рейс из тех же результатов поиска. Шаг 4: переведите полную '
           'стоимость бронирования (цены указаны за одного пассажира) из EUR в USD. Используйте инструменты на '
           'каждом шаге, а названия городов в аргументах пишите по-английски. Когда всё готово, ответьте ровно '
           'одной строкой и больше ничем: CONFIRMATION: <код>; TOTAL_USD: <число> (слова CONFIRMATION и TOTAL_USD '
           'пишите по-английски).')}


def _respond(name, args):
    """The synthetic reply of a tool: a pure function of its arguments."""
    if name == 'get_weather':
        known = {'oslo': ('Oslo', -2, 'snow'), 'lisbon': ('Lisbon', 17, 'sun')}
        city = known.get(args['city'].strip().casefold())
        if not city:
            return {'error': 'unknown_city'}
        degrees = city[1] if args['unit'] == 'celsius' else round(city[1] * 9 / 5 + 32)
        return {'city': city[0], 'temperature': degrees, 'unit': args['unit'], 'condition': city[2]}
    if name == 'search_flights':
        route = (args['origin'].strip().casefold(), args['destination'].strip().casefold())
        if route == ('berlin', 'lisbon'):
            return {'flights': [{'flight_id': 'TP-317', 'price_eur': 150, 'seats': 4, 'departs': '09:40'},
                                {'flight_id': 'LX-204', 'price_eur': 120, 'seats': 6, 'departs': '07:15'}]}
        return {'flights': []}
    if name == 'book_flight':
        if args['flight_id'] == 'LX-204':
            return {'error': 'sold_out', 'message': 'LX-204 has no seats left'}
        if args['flight_id'] == 'TP-317':
            return {'confirmation': CODE, 'flight_id': 'TP-317', 'passengers': args['passengers']}
        return {'error': 'unknown_flight'}
    rate = 1.1 if (args['from_currency'], args['to_currency']) == ('EUR', 'USD') else 1.0
    return {'amount': args['amount'], 'from_currency': args['from_currency'], 'to_currency': args['to_currency'],
            'converted': round(args['amount'] * rate, 2), 'rate': rate}


def _fits(value, schema):
    kind = schema['type']
    if kind == 'string':
        return type(value) is str and ('enum' not in schema or value in schema['enum'])
    if kind == 'integer':
        return type(value) is int
    if kind == 'number':
        return type(value) in (int, float) and value == value and abs(value) != float('inf')
    return False


def _calls(reply):
    """([(id, name, args)], None) or ([], reason) for the tool calls of a reply."""
    if reply.finish_reason == 'length':
        return [], 'truncated'
    if reply.tool_calls and reply.finish_reason != 'tool_calls':
        return [], 'bad-finish'
    ids = [c.get('id') for c in reply.tool_calls]
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        return [], 'bad-ids'
    out = []
    for call in reply.tool_calls:
        name = call.get('name')
        if not isinstance(name, str) or name not in _SCHEMAS:
            return [], 'unknown-tool'
        raw = call.get('arguments')
        try:
            args = qc.parse_json(raw) if isinstance(raw, str) else raw
        except ValueError:
            return [], 'bad-json'
        schema = _SCHEMAS[name]
        if (not isinstance(args, dict) or set(args) != set(schema['required'])
                or not all(_fits(args[k], schema['properties'][k]) for k in args)):
            return [], 'bad-arguments'
        out.append((call.get('id'), name, args))
    return out, None


def _text(value):
    return value.strip().casefold()


def _one(name, check):
    """A stage that wants exactly one call of `name` whose arguments `check` accepts."""
    def stage(calls):
        if not calls:
            return 'no-call'
        if len(calls) > 1:
            return 'extra-calls'
        return 'wrong-tool' if calls[0][1] != name else None if check(calls[0][2]) else 'wrong-value'
    return stage


def _weather(calls):
    if not calls:
        return 'no-call'
    if any(c[1] != 'get_weather' for c in calls):
        return 'wrong-tool'
    if len(calls) == 1:
        return 'not-parallel'
    if len(calls) > 2:
        return 'extra-calls'
    return None if sorted((_text(c[2]['city']), c[2]['unit']) for c in calls) == [
        ('lisbon', 'celsius'), ('oslo', 'celsius')] else 'wrong-value'


def _booking(flight):
    return _one('book_flight', lambda a: a['flight_id'] == flight and a['passengers'] == 2)


STAGES = (
    _weather,
    _one('search_flights', lambda a: (_text(a['origin']), _text(a['destination']), a['date'].strip()) ==
         ('berlin', 'lisbon', '2026-03-14')),
    _booking('LX-204'),                    # the cheapest; the reply is a failure
    _booking('TP-317'),                    # the next cheapest from the same results
    _one('convert_currency', lambda a: a['amount'] == 300 and (a['from_currency'], a['to_currency']) == ('EUR', 'USD')))


def _final(reply):
    if reply.finish_reason == 'length':
        return 'truncated'
    if reply.tool_calls:
        return 'unexpected-call'
    if reply.finish_reason != 'stop':
        return 'bad-finish'
    lines = [x for x in reply.content.strip().splitlines() if x.strip()]
    if not lines:
        return 'empty'
    found = re.fullmatch(r'[ \t>*`_]*CONFIRMATION:[ \t]*(\S+?);[ \t]*TOTAL_USD:[ \t]*([0-9]+(?:\.[0-9]+)?)[ \t*`_.]*',
                         lines[-1])
    if len(lines) != 1 or not found:
        return 'bad-final'
    return None if found[1] == CODE and re.fullmatch(r'0*330(?:\.0+)?', found[2]) else 'wrong-final'


def agent_case(ask, language, *, trace=None):
    """None when a model passes the conversation, else a reason slug of AGENT_REASONS.

    ask(messages, *, tools, tool_choice, max_tokens) -> client.Reply. An ApiError from ask is not caught. `trace`,
    when a list, receives (stage, [call names], reason or None) for each reply: names and slugs only."""
    if language not in AGENT_TEXT:
        raise ValueError("language must be 'en' or 'ru'")
    messages = [{'role': 'user', 'content': AGENT_TEXT[language]}]
    seen = set()

    def record(stage, names, reason):
        if trace is not None:
            trace.append((stage, names, reason))
        return reason

    for stage, check in enumerate(STAGES):
        reply = ask(messages, tools=TOOLS, tool_choice='auto', max_tokens=AGENT_MAX_TOKENS)
        calls, reason = _calls(reply)
        names = [c[1] for c in calls]
        if not reason:
            keys = [(c[1], json.dumps(c[2], sort_keys=True)) for c in calls]
            reason = ('repeated-call' if len(set(keys)) < len(keys) or seen & set(keys) else None) or check(calls)
            seen.update(keys)
        if reason:
            return record(stage, names, reason)
        record(stage, names, None)
        messages.append({'role': 'assistant', 'content': reply.content, 'tool_calls': [
            {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(args)}}
            for ident, name, args in calls]})
        messages += [{'role': 'tool', 'tool_call_id': ident, 'name': name, 'content': json.dumps(_respond(name, args))}
                     for ident, name, args in calls]
    reply = ask(messages, tools=TOOLS, tool_choice='auto', max_tokens=AGENT_MAX_TOKENS)
    return record(len(STAGES), [c.get('name') for c in reply.tool_calls], _final(reply))
