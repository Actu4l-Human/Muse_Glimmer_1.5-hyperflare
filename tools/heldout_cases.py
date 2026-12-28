#!/usr/bin/env python3
"""Held-out cases for an automatic reasoning policy, and a nine-turn tool conversation (Python standard library only).

  python3 -B tools/heldout_cases.py work/evaluation        list the cases (24 ids, no prompt or answer)
  heldout_cases.cases(pathlib.Path('work/evaluation'))     24 qc.Case objects, after checking the pinned bytes
  heldout_cases.agent_case(ask, language='en')             None, or the reason slug the conversation failed on

A policy under test sees messages, tools and the output schema only. No case id, category, suite label or reference
answer enters a request: no case has tools or a response schema, and every reference is computed here from the
fixture's own facts or is the published answer of a public test set, never a model's reply. Nothing in this file opens
a connection, writes a file or runs generated code.

cases() reads the three pinned files of tools/academic_cases.py from `directory` (ApiError when one is missing or
differs) and takes rows the skill suites never used (ApiError when the skill suites use one of them):
  gsm8k     GSM8K_ROWS lines of test.jsonl: integer answers
  math-500  MATH500_ROWS: integer answers without a figure
  ifeval    IFEVAL_KEYS: prompts with two or three instructions, each checked on its own with its official rule
and generates the rest from fixed seeds, with facts no other suite uses:
  ferry-join-20k       seven crossings, each one departure and one arrival: the minutes of three, and their total
  race-ranking-60k     eight finishing times: the three fastest in order, the slowest runner and the spread
  image-shape-count    six circles, squares and triangles in a row: a count per shape and of one colour
  image-label-table    four labels and numbers drawn with a bitmap font: the largest, its label and the sum
  pdf-crew-shifts      three pages of crews: the shift A crew with the most hours, the hours of shift B
  pdf-parts-revenue    prices on page 1 and units sold on page 2: the revenue, joined across the two pages

The 20k and 60k texts are sized by bench.prose's nominal count (about 0.79 of it in prompt tokens). A grader returns
None or one reason code of tools/quality_cases.FAIL_REASONS and never repeats model text.

agent_case(ask, language) drives a work order on a synthetic pump station: a listing, parallel metre readings, a
valve to open before its tank can be read, a transfer that fails on a blocked filter and succeeds once the filter is
cleared, the metres after the move, and a last line whose numbers are checked against the station's state. A call
made again while nothing has changed is a loop. The tools are a pure table with typed arguments: nothing is executed
and nothing has side effects. It calls ask(messages, tools=..., tool_choice='auto', max_tokens=...) once a turn and
nothing else, so the caller owns thinking, sampling, logging and budgets. `trace`, when a list, receives
(turn, [call names], reason or None) for each reply: names and slugs only.
"""
import argparse
import base64
import json
import random
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import academic_cases as acad
import applied_cases as app
import client
import pdfcheck
import quality_cases as qc

GSM8K_ROWS = (123, 213, 242, 279, 311, 598)       # lines of the pinned test.jsonl, counted from 0
# Each answer below was re-derived by hand from the problem text; one published answer that is wrong is not used.
MATH500_ROWS = ('test/prealgebra/1787.json', 'test/precalculus/675.json', 'test/number_theory/753.json',
                'test/number_theory/931.json', 'test/algebra/1578.json', 'test/counting_and_probability/525.json')
IFEVAL_KEYS = (1107, 1127, 1180, 1305, 1546, 1928)
# A reply that satisfies every instruction of each selected IFEval prompt.
CONFORMING = {
    1107: 'Why did the rocket blush? It saw the moon.\n\n******\n\nWhy was the rocket tired? It had a long launch.',
    1127: 'SECTION 1\nEmpty seats again.\n\nSECTION 2\nThe clock runs slow.\n\nSECTION 3\nNotes unread.\n\n'
          'SECTION 4\nCan I get my money back for the classes I missed?',
    1180: '<<Worms and beef>>\nWorms move and look strange.\n\n******\n\nA cow is cooked and familiar.',
    1305: '\n'.join(f'* Name {i}.' for i in range(1, 11)) + '\n\nP.P.S Ten names in all.',
    1546: 'Write an acoustic song about the Korean peninsula without using any commas.\n\n'
          'Verse one flows over quiet hills.',
    1928: '<<A Faithful Pair>>\nThe brown dog waits at the gate while the black cat watches the road.',
}


# ---- the unused rows of the pinned public test sets ----

def instructions_grader(kinds, kwargs):
    """Each instruction is checked on its own with its official rule; the reply passes when every one holds."""
    def grade(content, calls):
        return None if all(acad.CHECKS[kind](content, kw) for kind, kw in zip(kinds, kwargs)) else acad.FAILED
    return grade


def _academic(rows):
    """The unused rows of the three files; ApiError when the skill suites already use one of them."""
    used = {c.id for c in acad.build(rows)}
    gsm = rows['gsm8k']
    out = [acad._math_case(f'gsm8k-{i}', 'gsm8k', gsm[i]['question'],
                           int(gsm[i]['answer'].rpartition('####')[2].strip().replace(',', '')), 1024)
           for i in GSM8K_ROWS]
    problems = {row['unique_id']: row for row in rows['math-500']}
    out += [acad._math_case(f'math500-{re.sub(r"[^a-z0-9]+", "-", uid.lower()).strip("-")}', 'math-500',
                            problems[uid]['problem'], int(problems[uid]['answer']), 3072) for uid in MATH500_ROWS]
    prompts = {row['key']: row for row in rows['ifeval']}
    out += [qc.Case(f'ifeval-{key}-multi', 'ifeval', [{'role': 'user', 'content': prompts[key]['prompt']}], 1024, None,
                    instructions_grader(prompts[key]['instruction_id_list'], prompts[key]['kwargs']), (CONFORMING[key], []))
            for key in IFEVAL_KEYS]
    taken = {i.split('-')[1] for i in used if i.startswith('ifeval-')}
    if used & {c.id for c in out} or taken & {str(key) for key in IFEVAL_KEYS}:
        raise client.ApiError('a selected row is already used by the skill suites')
    return out


# ---- generated cases: a JSON reply graded by typed equality ----

def _case(case_id, category, content, max_tokens, want):
    return qc.Case(case_id, category, content, max_tokens, None, qc.json_grader(want), (json.dumps(want), []))


def _pdf_case(case_id, pages, text, want):
    data = base64.b64encode(pdfcheck.text_pdf(pages, size=28)).decode()
    part = {'type': 'file', 'file': {'filename': 'q.pdf', 'file_data': 'data:application/pdf;base64,' + data}}
    return _case(case_id, 'pdf', [{'role': 'user', 'content': [part, {'type': 'text', 'text': text}]}], 300, want)


def ferry_case():
    """Seven crossings, each one sentence with its departure and its arrival: the minutes of three, and their total."""
    rng = random.Random('ho-ferry')
    names = rng.sample(('BASALT', 'CINDER', 'FJORD', 'GARNET', 'JASPER', 'MARBLE', 'QUARTZ'), 7)
    clock = lambda minute: f'{minute // 60:02d}:{minute % 60:02d}'
    crossings = [(name, begin, begin + minutes)
                 for name, begin, minutes in zip(names, (rng.randint(6 * 60 + 35, 17 * 60) for _ in names),
                                                 rng.sample((25, 35, 40, 45, 50, 70, 80), 7))]
    facts = [(f, f'Ferry {n} left at {clock(a)} and reached the far shore at {clock(b)}.')
             for f, (n, a, b) in zip(qc._fractions(rng, 7), crossings)]
    asked = sorted(rng.sample(crossings, 3))
    want = {n: b - a for n, a, b in asked} | {'total': sum(b - a for _, a, b in asked)}
    text = (qc.hay(20000, 7201, facts) + '\n\nThe text above states ferry crossings in sentences of the form "Ferry '
            'NAME left at HH:MM and reached the far shore at HH:MM." How many minutes did the crossing of each of these '
            f'ferries take: {", ".join(n for n, _, _ in asked)}? And how many minutes is that altogether? Reply with '
            'JSON only, one integer per ferry and the total: {' + ', '.join(f'"{n}": minutes' for n, _, _ in asked)
            + ', "total": minutes}')
    return _case('ferry-join-20k', 'long-context', [{'role': 'user', 'content': text}], 300, want)


def race_case():
    """Eight finishing times: the three fastest in order, the slowest runner and the spread in seconds."""
    rng = random.Random('ho-race')
    names = rng.sample(('ALDER', 'ASPEN', 'CYPRESS', 'HICKORY', 'MAGNOLIA', 'ROWAN', 'WALNUT', 'YEW'), 8)
    times = rng.sample(range(118, 247), 8)
    facts = [(f, f'Runner {n} finished in {t} seconds.') for f, n, t in zip(qc._fractions(rng, 8), names, times)]
    ranked = sorted(zip(times, names))
    want = {'podium': [n for _, n in ranked[:3]], 'slowest': ranked[-1][1], 'spread': ranked[-1][0] - ranked[0][0]}
    text = (qc.hay(60000, 7202, facts) + '\n\nThe text above states race results in sentences of the form "Runner NAME '
            'finished in N seconds." Reply with JSON only: {"podium": the three fastest runners in order, fastest '
            'first, as an array of their names; "slowest": the name of the slowest runner; "spread": the difference '
            'in seconds between the slowest and the fastest time, an integer}')
    return _case('race-ranking-60k', 'long-context', [{'role': 'user', 'content': text}], 300, want)


def shape_case():
    """Six flat shapes in a row, each in one 67 x 67 box: a count per kind and of the most frequent colour."""
    rng = random.Random('ho-shapes')
    kinds = [rng.choice(('circle', 'square', 'triangle')) for _ in range(6)]
    while len(set(kinds)) < 3:                         # every kind is in the picture
        kinds = [rng.choice(('circle', 'square', 'triangle')) for _ in range(6)]
    colours = [rng.choice(sorted(qc.COLOURS)) for _ in range(6)]
    while len(set(colours)) > 4:                       # so one colour is on at least two shapes
        colours = [rng.choice(sorted(qc.COLOURS)) for _ in range(6)]
    asked = max(sorted(colours), key=colours.count)
    want = {kind: kinds.count(kind) for kind in ('circle', 'square', 'triangle')} | {asked: colours.count(asked)}
    canvas = app.Canvas(480, 200)
    for i, (kind, colour) in enumerate(zip(kinds, colours)):
        for y in range(67, 134):
            half = {'circle': lambda: (33 ** 2 - (y - 100) ** 2) ** 0.5,                       # centre (45, 100)
                    'square': lambda: 33, 'triangle': lambda: (y - 66.5) / 2}[kind]()          # apex on top
            for x in range(78 * i + 12, 78 * i + 79):
                if abs(x - 78 * i - 45) <= half:
                    canvas.rows[y][3 * x:3 * x + 3] = bytes(qc.COLOURS[colour])
    text = ('The picture shows six flat shapes in a row. Each is a circle, a square or a triangle in one colour. '
            'Reply with JSON only: {"circle": how many circles there are, "square": how many squares, "triangle": how '
            f'many triangles, "{asked}": how many shapes are {asked}' + '}. The numbers are integers.')
    return _case('image-shape-count', 'image', app.image_message(canvas.png(), text), 200, want)


def table_case():
    """Four rows of a label and a two-digit number in a bitmap font: the largest, its label and the sum."""
    rng = random.Random('ho-table')
    labels = rng.sample([a + b for a in app.LETTERS for b in app.DIGITS], 4)
    values = rng.sample([int(a + b) for a in app.DIGITS for b in app.DIGITS], 4)
    canvas = app.Canvas(480, 240)
    for i, (label, value) in enumerate(zip(labels, values)):
        canvas.text(60, 16 + 52 * i, label, 6)
        canvas.text(330, 16 + 52 * i, str(value), 6)
    want = {'top': labels[values.index(max(values))], 'value': max(values), 'total': sum(values)}
    text = ('The picture is a table with four rows. Each row has a label of one capital letter and one digit on the '
            'left and a two-digit number on the right. Reply with JSON only: {"top": the label of the largest number, '
            'copied exactly; "value": that number; "total": the sum of all four numbers}. The numbers are integers.')
    return _case('image-label-table', 'image', app.image_message(canvas.png(), text), 200, want)


def crew_case():
    """Three pages of three crews: the shift A crew with the most hours, and the hours of shift B."""
    rng = random.Random('ho-pdf-crew')
    shifts = ['A'] * 5 + ['B'] * 4
    rng.shuffle(shifts)
    crews = list(zip(rng.sample(('DELTA', 'EMBER', 'FLINT', 'JUNO', 'KILO', 'LUNA', 'MIRA', 'NOVA', 'ONYX', 'ORION'), 9),
                      shifts, rng.sample(range(12, 48), 9)))
    lines = [f'CREW {n} SHIFT {s} HOURS {h}' for n, s, h in crews]
    want = {'top': max((h, n) for n, s, h in crews if s == 'A')[1], 'total': sum(h for _, s, h in crews if s == 'B')}
    text = ('The document has three pages with three lines each. Every line names one crew, its shift (A or B) and '
            'its hours, as "CREW NAME SHIFT X HOURS N". Reply with JSON only: {"top": the name of the crew in shift A '
            'with the most hours, "total": the sum of the hours of all the crews in shift B}. The total is an integer.')
    return _pdf_case('pdf-crew-shifts', [lines[0:3], lines[3:6], lines[6:9]], text, want)


def revenue_case():
    """Four parts: the price of each on page 1, the units sold on page 2. The revenue, joined across the two pages."""
    rng = random.Random('ho-pdf-parts')
    codes = rng.sample([a + '-' + b + c for a in app.LETTERS for b in app.DIGITS for c in app.DIGITS], 4)
    prices, sold = rng.sample(range(120, 990, 10), 4), rng.sample(range(3, 16), 4)
    while len({p * s for p, s in zip(prices, sold)}) < 4:       # the part with the largest revenue is one part
        sold = rng.sample(range(3, 16), 4)
    revenue = [p * s for p, s in zip(prices, sold)]
    want = {'top': codes[revenue.index(max(revenue))], 'total': sum(revenue)}
    text = ('Page 1 of the document lists four parts with their price in cents. Page 2 states how many units of each '
            'part were sold. The revenue of a part is its price times its units sold. Reply with JSON only: {"top": '
            'the code of the part with the largest revenue, "total": the revenue of all four parts together in cents}. '
            'The total is an integer.')
    return _pdf_case('pdf-parts-revenue', [[f'PART {c} PRICE {p} CENTS' for c, p in zip(codes, prices)],
                                           [f'PART {c} SOLD {s} UNITS' for c, s in zip(codes, sold)]], text, want)


def cases(directory: Path = acad.DEFAULT_DIRECTORY) -> list[qc.Case]:
    """The 24 cases: twelve unused math problems, six unused multi-instruction prompts and six generated ones.
    Reads local files only: it never downloads."""
    return _academic(acad.verified_rows(directory)) + [
        ferry_case(), race_case(), shape_case(), table_case(), crew_case(), revenue_case()]


# ---- a nine-turn work order on a synthetic pump station ----

TANK = {'type': 'string', 'enum': ['T1', 'T2', 'T3', 'T4']}
TOOLS = [qc.tool_def('list_tanks', 'List the tanks of a site with the state of each valve.',
                     {'site': {'type': 'string', 'enum': ['north']}}, ['site']),
         qc.tool_def('open_valve', 'Open the valve of a closed tank.', {'tank_id': TANK}, ['tank_id']),
         qc.tool_def('read_meter', 'Read the litres in a tank. Its valve must be open.', {'tank_id': TANK}, ['tank_id']),
         qc.tool_def('clear_filter', 'Clear the outlet filter of a tank.', {'tank_id': TANK}, ['tank_id']),
         qc.tool_def('transfer', 'Move litres out of a tank, through its outlet filter, into another tank.',
                     {'from_tank': TANK, 'to_tank': TANK, 'litres': {'type': 'integer'}},
                     ['from_tank', 'to_tank', 'litres'])]
SCHEMAS = {t['function']['name']: t['function']['parameters'] for t in TOOLS}
AGENT_REASONS = frozenset({
    'truncated', 'empty', 'bad-ids', 'bad-finish', 'unknown-tool', 'bad-json', 'bad-arguments', 'repeated-call',
    'no-call', 'unexpected-call', 'wrong-value', 'bad-final', 'wrong-final'})
AGENT_MAX_TOKENS = 400
AGENT_TEXT = {
    'en': ('I am operating a pump station. Work order, one step per reply and in this order. Step 1: list the tanks '
           'of the north site. Step 2: read the metres of every tank whose valve is open, all in one reply. Step 3: '
           'open the valve of the tank that is closed. Step 4: read the metre of that tank. Step 5: move 300 litres '
           'from the fullest tank to the tank with the fewest litres. If a move fails, fix the cause with the tools '
           'and then make the same move again. Step 6: read the metres of the two tanks of the move, both in one '
           'reply. Then reply with exactly one line and nothing else: DONE: <source>-<target>; MOVED: <litres moved>; '
           'LEFT: <litres left in the source tank>; NOW: <litres now in the target tank>. Use the tools for every '
           'step except the last.'),
    'ru': ('Я управляю насосной станцией. Заказ на работу: один шаг на один ответ и в таком порядке. Шаг 1: '
           'выведите список резервуаров северной площадки. Шаг 2: снимите показания счётчиков всех резервуаров с '
           'открытыми клапанами, все в одном ответе. Шаг 3: откройте клапан резервуара, который закрыт. Шаг 4: '
           'снимите показание счётчика этого резервуара. Шаг 5: перекачайте 300 литров из самого полного резервуара '
           'в резервуар с наименьшим объёмом. Если перекачка не удалась, устраните причину инструментами и затем '
           'повторите ту же перекачку. Шаг 6: снимите показания счётчиков двух резервуаров перекачки, оба в одном '
           'ответе. Затем ответьте ровно одной строкой и ничем другим: DONE: <источник>-<приёмник>; MOVED: '
           '<перекачано литров>; LEFT: <литров осталось в резервуаре-источнике>; NOW: <литров теперь в '
           'резервуаре-приёмнике>. Используйте инструменты на каждом шаге, кроме последнего.')}
_FINAL = re.compile(r'[ \t>*`_]*DONE:[ \t]*(\w+)-(\w+);[ \t]*MOVED:[ \t]*(\d+);[ \t]*LEFT:[ \t]*(\d+);'
                    r'[ \t]*NOW:[ \t]*(\d+)[ \t*`_.]*')


class Station:
    """The synthetic plant the tools act on: every reply is a function of the arguments and of this state."""

    def __init__(self):
        self.tanks = {'T1': ['open', 840], 'T2': ['closed', 1250], 'T3': ['open', 610], 'T4': ['open', 975]}
        self.blocked, self.changes, self.moved = 'T2', 0, None

    def call(self, name, args):
        tank = lambda key: self.tanks[args[key]]
        if name == 'list_tanks':
            return {'tanks': [{'id': t, 'valve': v} for t, (v, _) in self.tanks.items()]}
        if name == 'open_valve':
            tank('tank_id')[0], self.changes = 'open', self.changes + 1
            return {'tank_id': args['tank_id'], 'valve': 'open'}
        if name == 'read_meter':
            return {'error': 'valve_closed'} if tank('tank_id')[0] == 'closed' else {
                'tank_id': args['tank_id'], 'litres': tank('tank_id')[1]}
        if name == 'clear_filter':
            if args['tank_id'] != self.blocked:
                return {'error': 'filter_clean'}
            self.blocked, self.changes = None, self.changes + 1
            return {'tank_id': args['tank_id'], 'filter': 'clear'}
        if args['from_tank'] == self.blocked:
            return {'error': 'filter_blocked', 'message': 'The outlet filter of the source tank is blocked'}
        source, target = tank('from_tank'), tank('to_tank')
        source[1] -= args['litres']
        target[1] += args['litres']
        self.changes += 1
        self.moved = (args['from_tank'], args['to_tank'], args['litres'])
        return dict(args)


# The calls of each turn: the same multiset, in any order.
PLAN = (
    [('list_tanks', {'site': 'north'})],
    [('read_meter', {'tank_id': 'T1'}), ('read_meter', {'tank_id': 'T3'}), ('read_meter', {'tank_id': 'T4'})],
    [('open_valve', {'tank_id': 'T2'})],
    [('read_meter', {'tank_id': 'T2'})],
    [('transfer', {'from_tank': 'T2', 'to_tank': 'T3', 'litres': 300})],
    [('clear_filter', {'tank_id': 'T2'})],
    [('transfer', {'from_tank': 'T2', 'to_tank': 'T3', 'litres': 300})],
    [('read_meter', {'tank_id': 'T2'}), ('read_meter', {'tank_id': 'T3'})],
)


def _fits(name, args):
    """The arguments are exactly the required ones, each of the type its schema names."""
    schema = SCHEMAS[name]
    if not isinstance(args, dict) or set(args) != set(schema['required']):
        return False
    return all(type(args[k]) is int if p['type'] == 'integer' else
               type(args[k]) is str and ('enum' not in p or args[k] in p['enum'])
               for k, p in schema['properties'].items())


def _calls(reply):
    """([(id, name, args)], None) of the well-formed tool calls of a reply, or ([], reason)."""
    if reply.finish_reason == 'length':
        return [], 'truncated'
    if not reply.tool_calls:
        return [], None if reply.finish_reason == 'stop' else 'bad-finish'
    if reply.finish_reason != 'tool_calls':
        return [], 'bad-finish'
    ids = [c.get('id') for c in reply.tool_calls]
    if any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        return [], 'bad-ids'
    out = []
    for ident, call in zip(ids, reply.tool_calls):
        name = call.get('name')
        if not isinstance(name, str) or name not in SCHEMAS:
            return [], 'unknown-tool'
        raw = call.get('arguments')
        try:
            args = qc.parse_json(raw) if isinstance(raw, str) else raw
        except ValueError:
            return [], 'bad-json'
        if not _fits(name, args):
            return [], 'bad-arguments'
        out.append((ident, name, args))
    return out, None


def agent_case(ask, language='en', *, trace=None):
    """None when a model completes the work order, else a reason slug of AGENT_REASONS.

    ask(messages, *, max_tokens, tools, tool_choice) -> client.Reply. An ApiError from ask is not caught."""
    if language not in AGENT_TEXT:
        raise ValueError("language must be 'en' or 'ru'")
    station, seen, dump = Station(), set(), lambda args: json.dumps(args, sort_keys=True)
    messages = [{'role': 'user', 'content': AGENT_TEXT[language]}]
    for turn, expected in enumerate(PLAN):
        reply = ask(messages, tools=TOOLS, tool_choice='auto', max_tokens=AGENT_MAX_TOKENS)
        calls, reason = _calls(reply)
        names = [c.get('name') for c in reply.tool_calls]
        # A call is known by the state it was made in: made again in an unchanged state it gets the same reply.
        keys = [(station.changes, name, dump(args)) for _, name, args in calls]
        wanted = sorted((name, dump(args)) for name, args in expected)
        if not reason:
            if len(set(keys)) < len(keys) or seen.intersection(keys):
                reason = 'repeated-call'
            elif not calls:
                reason = 'no-call'
            elif sorted(names) != sorted(name for name, _ in expected):
                reason = 'unexpected-call'
            elif sorted((name, key) for _, name, key in keys) != wanted:
                reason = 'wrong-value'
        if trace is not None:
            trace.append((turn, names, reason))
        if reason:
            return reason
        seen.update(keys)
        results = [(ident, name, station.call(name, args)) for ident, name, args in calls]
        messages.append({'role': 'assistant', 'content': reply.content or '', 'tool_calls': [
            {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': dump(args)}}
            for ident, name, args in calls]})
        messages += [{'role': 'tool', 'tool_call_id': ident, 'name': name, 'content': json.dumps(result)}
                     for ident, name, result in results]
    reply = ask(messages, tools=TOOLS, tool_choice='auto', max_tokens=AGENT_MAX_TOKENS)
    source, target, litres = station.moved
    lines = [line for line in (reply.content or '').strip().splitlines() if line.strip()]
    found = _FINAL.fullmatch(lines[-1]) if lines else None
    reason = ('truncated' if reply.finish_reason == 'length' else 'unexpected-call' if reply.tool_calls
              else 'empty' if not lines else 'bad-finish' if reply.finish_reason != 'stop'
              else 'bad-final' if len(lines) != 1 or not found
              else None if (found[1], found[2], int(found[3]), int(found[4]), int(found[5])) == (
                  source, target, litres, station.tanks[source][1], station.tanks[target][1]) else 'wrong-final')
    if trace is not None:
        trace.append((len(PLAN), [c.get('name') for c in reply.tool_calls], reason))
    return reason


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('directory', type=Path, nargs='?', default=acad.DEFAULT_DIRECTORY)
    a = p.parse_args()
    made = cases(a.directory)
    for family in dict.fromkeys(c.category for c in made):
        print(f'{family}: {sum(c.category == family for c in made)} cases')
    print(f'{len(made)} cases; ids: ' + ' '.join(c.id for c in made))
    return client.PASS


if __name__ == '__main__':
    client.run(main)
