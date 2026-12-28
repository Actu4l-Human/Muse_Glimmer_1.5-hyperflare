"""Cases and objective graders for tools/prefill_quality.py (Python standard library only).

Every case is generated from a fixed seed, so two runs send byte-identical requests, and every grader is an exact
check against an answer computed here, never against a model. The two SQL cases run a SELECT statement in a fresh
in-memory database behind an authorizer that
allows reading the fixture tables and a short list of pure functions only, with a step cap, a time cap and a row cap.

A grader returns None for a pass or one fixed reason code (REASONS); it never repeats model text, so a receipt that
holds reason codes holds no generated answers. The comparison refuses receipts whose grader hash (the bytes of this
file) differs: change a grader only together with a new VERSION, and never after seeing a build's output.
"""
import base64
import itertools
import json
import math
import random
import re
import sqlite3
import struct
import time
import zlib
from dataclasses import dataclass, replace
from typing import Callable, Optional

import bench
import pdfcheck
import visioncheck

VERSION = 1
SEED = 4321                              # the request seed; the greedy replies do not depend on it
CATEGORIES = ('coding', 'math-logic', 'typed-output', 'long-context', 'image', 'pdf')
FORMATS = ('prompt', 'schema')
JSON_VALUE_ERRORS = frozenset({'wrong-value', 'wrong-top', 'wrong-total', 'wrong-both'})
FAIL_REASONS = JSON_VALUE_ERRORS | frozenset({'bad-format', 'bad-json', 'no-answer', 'no-tool-call', 'extra-tool-calls',
                          'wrong-tool', 'sql-rejected', 'sql-error', 'sql-limit', 'wrong-rows'})
INCOMPLETE_REASONS = frozenset({'truncated', 'empty', 'degenerate', 'unexpected-finish'})
REASONS = FAIL_REASONS | INCOMPLETE_REASONS


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    messages: list
    max_tokens: int
    tools: Optional[list]
    grade: Callable[[str, list], Optional[str]]   # (content, [{'name', 'arguments'}]) -> None | a FAIL_REASONS code
    reference: tuple                              # (content, calls) of a correct reply: the graders' own test
    response_schema: Optional[dict] = None


# ---- strict JSON ----

def _pairs(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError('duplicate key')
        out[key] = value
    return out


def _constant(name):
    raise ValueError(name)


def parse_json(text):
    """A JSON-only reply must parse directly, without removing Markdown fences or duplicate keys."""
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    except RecursionError:
        raise ValueError('too deep') from None


def same(got, want):
    """Typed equality: what `want` is an integer, `got` is an integer (not 3.0, not true); a boolean matches a boolean
    only; a float matches any finite number within 1e-9; objects have the same keys, arrays the same order."""
    if isinstance(want, bool) or isinstance(got, bool):
        return type(got) is type(want) and got == want
    if want is None:
        return got is None
    if isinstance(want, int):
        return type(got) is int and got == want
    if isinstance(want, float):
        return got == want if type(got) is int else type(got) is float and math.isfinite(got) and abs(got - want) < 1e-9
    if isinstance(want, str):
        return type(got) is str and got == want
    if isinstance(want, list):
        return type(got) is list and len(got) == len(want) and all(same(g, w) for g, w in zip(got, want))
    if isinstance(want, dict):
        return type(got) is dict and got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    return False


def json_grader(want, *, diagnose_ledger=False):
    def grade(content, calls):
        try:
            got = parse_json(content)
        except ValueError:
            return 'bad-json'
        if same(got, want):
            return None
        if diagnose_ledger and isinstance(got, dict) and got.keys() == want.keys():
            if same(got['top'], want['top']):
                return 'wrong-total'
            if same(got['total'], want['total']):
                return 'wrong-top'
            return 'wrong-both'
        return 'wrong-value'
    return grade


def tool_grader(name, want):
    def grade(content, calls):
        if not calls:
            return 'no-tool-call'
        if len(calls) != 1:
            return 'extra-tool-calls'
        if calls[0]['name'] != name:
            return 'wrong-tool'
        args = calls[0]['arguments']
        try:
            got = parse_json(args) if isinstance(args, str) else args
        except ValueError:
            return 'bad-json'
        return None if same(got, want) else 'wrong-value'
    return grade


def tool_def(name, description, properties, required):
    return {'type': 'function', 'function': {'name': name, 'description': description, 'parameters': {
        'type': 'object', 'required': required, 'properties': properties}}}


# ---- final-line answers ----

def final_answer(text):
    """The value of a final non-empty line `ANSWER: value` (light markdown around it is ignored), else None."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    found = re.fullmatch(r'[ \t>*`_]*ANSWER:[ \t*`_]*(.+?)[ \t*`_.]*', lines[-1])
    return found.group(1) if found else None


def integer_answer(want):
    def grade(content, calls):
        value = final_answer(content)
        if value is None:
            return 'no-answer'
        if not re.fullmatch(r'-?\d+|-?\d{1,3}(?:,\d{3})+', value):
            return 'bad-format'
        return None if int(value.replace(',', '')) == want else 'wrong-value'
    return grade


def word_answer(want):
    def grade(content, calls):
        value = final_answer(content)
        if value is None:
            return 'no-answer'
        if not re.fullmatch(r'[A-Za-z]+', value):
            return 'bad-format'
        return None if value.lower() == want.lower() else 'wrong-value'
    return grade


# ---- SELECT statements run in a sandbox ----

_FUNCTIONS = frozenset(('count', 'sum', 'avg', 'min', 'max', 'total', 'round', 'abs', 'coalesce', 'ifnull', 'nullif',
                        'lower', 'upper', 'length', 'substr', 'substring', 'trim', 'ltrim', 'rtrim', 'instr',
                        'replace', 'group_concat', 'iif', 'like', 'glob', 'typeof', 'row_number', 'rank', 'dense_rank'))
_STEP_CALLS, _STEP_OPS = 400, 1000                        # a statement may run 400,000 virtual-machine steps
_SECONDS, _MAX_ROWS, _MAX_SQL = 2.0, 500, 2000


def sandbox_supported():
    return hasattr(sqlite3.Connection, 'setlimit') and hasattr(sqlite3, 'SQLITE_LIMIT_SQL_LENGTH')


def sql_text(content):
    """One SQL statement, optionally enclosed in one code block."""
    fenced = re.fullmatch(r'```(?:sql|sqlite)?[ \t]*\n(.*?)```', content.strip(), re.S | re.I)
    text = (fenced.group(1) if fenced else content).strip()
    return text[:-1].rstrip() if text.endswith(';') else text


def run_select(ddl, rows, sql):
    """The rows of `sql` over the fixture (ddl, {table: [row, ...]}), or the reason code it is not a result.

    The fixture loads first; then the connection is made read-only, bounded (statement length, expression depth,
    compound selects, value size) and given the authorizer, so the statement can read the fixture tables, call the
    allowed functions and nothing else: no write, PRAGMA, ATTACH, extension, schema read or random()."""
    if not sql or len(sql) > _MAX_SQL or not re.match(r'(?:select|with)\b', sql, re.I):
        return 'sql-rejected'
    conn = sqlite3.connect(':memory:')
    try:
        conn.executescript(ddl)
        for table, table_rows in rows.items():
            marks = ','.join('?' * len(table_rows[0]))
            conn.executemany(f'INSERT INTO {table} VALUES ({marks})', table_rows)
        conn.commit()
        conn.execute('PRAGMA temp_store = MEMORY')
        conn.execute('PRAGMA query_only = ON')
        conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, _MAX_SQL)
        conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 30)
        conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 4)
        conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 4096)
        conn.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 16)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 0)
        tables = frozenset(rows)

        def authorize(action, arg1, arg2, dbname, source):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ and arg1 in tables and dbname == 'main':
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION and (arg2 or '').lower() in _FUNCTIONS:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        deadline, calls = time.monotonic() + _SECONDS, 0

        def stop():
            nonlocal calls
            calls += 1
            return calls > _STEP_CALLS or time.monotonic() > deadline

        conn.set_authorizer(authorize)
        conn.set_progress_handler(stop, _STEP_OPS)
        try:
            got = conn.execute(sql).fetchmany(_MAX_ROWS + 1)
        except sqlite3.DatabaseError as exc:
            text = str(exc).lower()
            return 'sql-limit' if 'interrupt' in text else 'sql-rejected' if 'authorized' in text else 'sql-error'
        except (sqlite3.Warning, ValueError, OverflowError):
            return 'sql-error'                                     # more than one statement, or a bad parameter
        return 'sql-limit' if len(got) > _MAX_ROWS else got
    finally:
        conn.close()


def _cell(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return abs(a - b) < 1e-6
    return type(a) is type(b) and a == b


def select_grader(ddl, rows, want):
    def grade(content, calls):
        got = run_select(ddl, rows, sql_text(content))
        if isinstance(got, str):
            return got
        ok = (len(got) == len(want) and all(len(g) == len(w) and all(_cell(x, y) for x, y in zip(g, w))
                                            for g, w in zip(got, want)))
        return None if ok else 'wrong-rows'
    return grade


# ---- sized text with facts hidden in it ----

NAMES = ('ORCA', 'LYNX', 'HERON', 'MARTEN', 'IBEX', 'OSPREY', 'TAPIR', 'WOMBAT', 'CARACAL', 'PUFFIN', 'SKINK', 'DINGO')
PEOPLE = ('Asha', 'Bruno', 'Chen', 'Dara', 'Emil', 'Farah', 'Goran', 'Hana')


def hay(tokens, seed, inserts):
    """bench.prose(tokens, seed) with each (fraction, sentence) added after the sentence at that fraction of the text.
    The prose holds no digits and no capitals, so every number and name in a fact occurs in that fact alone."""
    words = bench.prose(tokens, seed).split(' ')
    ends = [i for i, word in enumerate(words) if word.endswith('.')]
    for fraction, text in sorted(inserts, key=lambda item: -item[0]):
        words.insert(ends[min(len(ends) - 1, int(len(ends) * fraction))] + 1, text)
    return ' '.join(words)


def _fractions(rng, n):
    return [min(0.97, max(0.03, (i + 0.5) / n + rng.uniform(-0.25, 0.25) / n)) for i in range(n)]


def ledger_case(case_id, tokens, seed, n, depth_pct=None):
    """n depot reports hidden in the text; the model names the largest and adds them all up."""
    # Keep the original dispersed fixtures intact. In the sweep, length and location must not change the ledger.
    rng = random.Random(f'pq-{case_id}-{seed}' if depth_pct is None else f'pq-ledger-{seed}-{n}')
    names = rng.sample(NAMES, n)
    counts = rng.sample(range(11, 99), n)
    if depth_pct is None:
        positions = _fractions(rng, n)
    else:
        # Span eight percentage points of the filler's sentence boundaries, centered at the requested depth.
        positions = [(depth_pct - 4 + 8 * i / (n - 1)) / 100 for i in range(n)]
    facts = [(f, f'Depot {name} received {count} pallets.') for f, name, count in zip(positions, names, counts)]
    top = names[counts.index(max(counts))]
    text = (hay(tokens, seed, facts) + '\n\nUsing only the depot reports (sentences of the form "Depot NAME received N '
            'pallets."), which depot received the most pallets, and how many pallets did all depots receive in total? '
            'Reply with JSON only: {"top": "NAME", "total": N}')
    want = {'top': top, 'total': sum(counts)}
    return Case(case_id, 'long-context', [{'role': 'user', 'content': text}], 300, None,
                json_grader(want, diagnose_ledger=depth_pct is not None), (json.dumps(want), []))


def format_case(case_id, tokens, seed, n):
    """A style sheet at the top, n gauge readings hidden below it: exact line format, alphabetical order."""
    rng = random.Random(f'pq-{case_id}-{seed}')
    names = rng.sample(NAMES, n)
    values = rng.sample(range(101, 990), n)
    facts = [(f, f'The gauge of {name} reads {value}.') for f, name, value in zip(_fractions(rng, n), names, values)]
    sheet = (f'STYLE SHEET: reply with exactly {n} lines and nothing else. Each line has the form "NAME = VALUE", '
             'where VALUE is the reading as a whole number. List the names in alphabetical order.\n\n')
    asked = ', '.join(names)
    text = sheet + hay(tokens, seed, facts) + f'\n\nReport the readings of {asked} using the style sheet.'
    reference = '\n'.join(f'{name} = {value}' for name, value in sorted(zip(names, values)))

    def grade(content, calls):
        lines = content.strip().splitlines()
        if len(lines) != n or not all(re.fullmatch(r'[A-Z]+ = \d+', line) for line in lines):
            return 'bad-format'
        got = [(line.split(' = ')[0], int(line.split(' = ')[1])) for line in lines]
        return None if got == sorted(zip(names, values)) else 'wrong-value'
    return Case(case_id, 'long-context', [{'role': 'user', 'content': text}], 200, None, grade, (reference, []))


# ---- math and logic ----

def word_problem():
    rng = random.Random('pq-math-trip')
    while True:
        adults, kids = rng.randint(14, 31), rng.randint(9, 28)
        adult_price, kid_price, meal, percent = rng.randint(20, 48), rng.randint(9, 19), rng.randint(6, 14), 15
        base = adults * adult_price + kids * kid_price
        if adults + kids >= 30 and base * (100 - percent) % 100 == 0:
            break
    total = base * (100 - percent) // 100 + (adults + kids) * meal
    text = (f'A school trip has {adults} adults and {kids} children. An adult ticket costs {adult_price} and a child '
            f'ticket costs {kid_price}. A group of at least 30 people gets {percent} percent off the whole ticket '
            f'total (the discount applies to tickets only). Meals cost {meal} per person for everyone and are never '
            'discounted. What is the total cost?\n\nWork it out briefly. The last line of your reply must be exactly '
            '"ANSWER: <integer>".')
    return Case('math-trip-cost', 'math-logic', [{'role': 'user', 'content': text}], 900, None, integer_answer(total),
                (f'Tickets, discount, meals.\nANSWER: {total}', []))


def count_problem():
    rng = random.Random('pq-math-count')
    p, q = rng.choice(((6, 14), (4, 10), (6, 15), (9, 12)))
    low, high = rng.randint(21, 60), rng.randint(520, 760)
    total = sum(1 for n in range(low, high + 1) if (n % p == 0) != (n % q == 0))
    text = (f'How many integers from {low} to {high}, both included, are divisible by exactly one of {p} and {q} '
            f'(divisible by {p} or by {q}, but not by both)?\n\nWork it out briefly. The last line of your reply '
            'must be exactly "ANSWER: <integer>".')
    return Case('math-count-exactly-one', 'math-logic', [{'role': 'user', 'content': text}], 900, None,
                integer_answer(total), (f'Count by inclusion and exclusion.\nANSWER: {total}', []))


def seating_puzzle():
    """Five people in a row: clues true of one random order are added until exactly one order satisfies them all."""
    rng = random.Random('pq-logic-seats')
    people = rng.sample(PEOPLE, 5)
    order = people[:]
    rng.shuffle(order)
    seat = {person: i for i, person in enumerate(order)}
    kinds = {
        'left': (lambda a, b: f'{a} sits somewhere to the left of {b}.', lambda p, a, b: p[a] < p[b]),
        'next': (lambda a, b: f'{a} sits directly next to {b}.', lambda p, a, b: abs(p[a] - p[b]) == 1),
        'apart': (lambda a, b: f'{a} does not sit directly next to {b}.', lambda p, a, b: abs(p[a] - p[b]) != 1),
        'end': (lambda a, b: f'{a} sits in one of the two end seats.', lambda p, a, b: p[a] in (0, 4)),
        'inner': (lambda a, b: f'{a} does not sit in an end seat.', lambda p, a, b: p[a] not in (0, 4)),
    }
    clues = []
    for _ in range(400):
        a, b = rng.sample(people, 2)
        text, test = kinds[rng.choice(sorted(kinds))]
        if test(seat, a, b) and text(a, b) not in [c[0] for c in clues]:
            clues.append((text(a, b), a, b, test))
            solutions = [perm for perm in itertools.permutations(range(5))
                         if all(t(dict(zip(people, perm)), x, y) for _, x, y, t in clues)]
            if len(solutions) == 1:
                break
    else:
        raise AssertionError('no unique seating found')
    middle = order[2]
    assert [people[i] for i in sorted(range(5), key=lambda i: solutions[0][i])][2] == middle
    text = (f'{", ".join(people[:-1])} and {people[-1]} sit in a row of five seats, numbered 1 (leftmost) to 5. '
            'Each person has one seat.\n' + '\n'.join(f'- {c[0]}' for c in clues) +
            '\n\nWho sits in seat 3? Reason briefly. The last line of your reply must be exactly "ANSWER: <name>".')
    return Case('logic-seating', 'math-logic', [{'role': 'user', 'content': text}], 900, None, word_answer(middle),
                (f'Placing the clues.\nANSWER: {middle}', []))


# ---- SELECT fixtures ----

def sales_case():
    rng = random.Random('pq-sql-sales')
    regions = ('north', 'south', 'east', 'west', 'coast')
    customers = [(i, f'cust{i}', rng.choice(regions)) for i in range(1, 13)]
    orders = [(i, rng.randint(1, 12), rng.randint(5, 90) * 100, rng.choice(('paid', 'paid', 'refunded', 'pending')))
              for i in range(1, 61)]
    region = {c[0]: c[2] for c in customers}
    totals = {}
    for _, customer, cents, status in orders:
        if status == 'paid':
            totals[region[customer]] = totals.get(region[customer], 0) + cents
    ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
    threshold = sorted(totals.values())[len(totals) // 2] - 1
    want = [(r, t) for r, t in ranked if t > threshold]
    assert len({t for _, t in want}) == len(want) >= 2
    ddl = ('CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT);'
           'CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount_cents INTEGER, status TEXT);')
    text = (f'SQLite schema:\n{ddl.replace(";", ";" + chr(10))}\n'
            'Write one SQLite SELECT statement that returns, for every region whose total amount_cents over orders '
            f'with status \'paid\' is greater than {threshold}, two columns: region and total (that sum). Order the '
            'rows by total descending, then region ascending. Reply with the statement only.')
    reference = ('SELECT c.region AS region, SUM(o.amount_cents) AS total FROM orders o JOIN customers c ON '
                 "c.id = o.customer_id WHERE o.status = 'paid' GROUP BY c.region "
                 f'HAVING SUM(o.amount_cents) > {threshold} ORDER BY total DESC, region ASC;')
    return Case('sql-region-totals', 'coding', [{'role': 'user', 'content': text}], 400, None,
                select_grader(ddl, {'customers': customers, 'orders': orders}, want), (reference, []))


def payroll_case():
    rng = random.Random('pq-sql-payroll')
    depts = [(1, 'ops'), (2, 'research'), (3, 'sales'), (4, 'support'), (5, 'legal')]
    staff = [(1, 'boss1', 1, 9000, None), (2, 'boss2', 2, 9500, None), (3, 'boss3', 3, 8800, None),
             (4, 'boss4', 4, 8200, None), (5, 'boss5', 5, 9900, None)]
    for i in range(6, 33):
        boss = rng.randint(1, 5)
        staff.append((i, f'emp{i}', boss, rng.randint(50, 105) * 100, boss))
    salary = {s[0]: s[3] for s in staff}
    counts = {}
    for _, _, dept, pay, boss in staff:
        if boss is not None and pay > salary[boss]:
            counts[dept] = counts.get(dept, 0) + 1
    names = dict(depts)
    want = sorted(((names[d], n) for d, n in counts.items()), key=lambda item: (-item[1], item[0]))
    assert len(want) >= 2
    ddl = ('CREATE TABLE depts (id INTEGER PRIMARY KEY, name TEXT);'
           'CREATE TABLE staff (id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, salary INTEGER, manager_id INTEGER);')
    text = (f'SQLite schema:\n{ddl.replace(";", ";" + chr(10))}\n'
            'manager_id is NULL for people with no manager. Write one SQLite SELECT statement that returns, for each '
            'department that has at least one person earning more than their own manager, two columns: dept (the '
            'department name) and n (how many such people). Order the rows by n descending, then dept ascending. '
            'Reply with the statement only.')
    reference = ('SELECT d.name AS dept, COUNT(*) AS n FROM staff e JOIN staff m ON m.id = e.manager_id '
                 'JOIN depts d ON d.id = e.dept_id WHERE e.salary > m.salary GROUP BY d.name '
                 'ORDER BY n DESC, dept ASC')
    return Case('sql-above-manager', 'coding', [{'role': 'user', 'content': text}], 400, None,
                select_grader(ddl, {'depts': depts, 'staff': staff}, want), ('```sql\n' + reference + '\n```', []))


# ---- typed JSON and tool calls ----

def invoice_case():
    rng = random.Random('pq-json-invoice')
    lines = [(f'{rng.choice("KMRT")}-{rng.randint(10, 99)}', rng.randint(1, 12), rng.randint(150, 4999) / 100)
             for _ in range(3)]
    paid, due = rng.choice((True, False)), None
    want = {'id': f'INV-{rng.randint(1000, 9999)}', 'customer': 'Marta Quill',
            'items': [{'sku': s, 'qty': q, 'unit_price': p} for s, q, p in lines], 'paid': paid, 'due_day': due}
    text = (f'Invoice {want["id"]} was issued to Marta Quill. It lists ' + '; '.join(
        f'{q} x {s} at {p:.2f} each' for s, q, p in lines) + f'. Payment status: {"settled" if paid else "outstanding"}. '
        'No due date was set.\n\nExtract it as JSON of exactly this form and reply with the JSON only: '
        '{"id": string, "customer": string, "items": [{"sku": string, "qty": integer, "unit_price": number}], '
        '"paid": boolean, "due_day": integer or null}')
    return Case('json-invoice', 'typed-output', [{'role': 'user', 'content': text}], 400, None, json_grader(want),
                (json.dumps(want), []))


def schedule_case():
    rng = random.Random('pq-json-schedule')
    titles = rng.sample(('Standup', 'Review', 'Planning', 'Retro', 'Demo', 'Sync'), 3)
    tags = rng.sample(('team', 'qa', 'ops', 'client', 'daily', 'infra'), 4)
    hours = sorted(rng.sample(range(8, 18), 3))
    cancelled = rng.randrange(3)
    events = [{'title': titles[i], 'hour': hours[i], 'tags': tags[i:i + 2] if i < 2 else tags[3:], 'cancelled': i == cancelled}
              for i in range(3)]
    want = {'events': events, 'venue': None}
    parts = [f'{e["hour"]:02d}:00 {e["title"]} [{", ".join(e["tags"])}]' + (' (cancelled)' if e['cancelled'] else '')
             for e in events]
    text = ('Today\'s agenda, in order: ' + '; '.join(parts) + '. No venue was named.\n\nReply with JSON only, of exactly '
            'this form: {"events": [{"title": string, "hour": integer (24-hour clock), "tags": [string], '
            '"cancelled": boolean}], "venue": string or null}')
    return Case('json-agenda', 'typed-output', [{'role': 'user', 'content': text}], 400, None, json_grader(want),
                (json.dumps(want), []))


def event_tool_case():
    tools = [tool_def('create_event', 'Create a calendar event.', {
        'title': {'type': 'string'}, 'day': {'type': 'integer', 'description': 'Day of the month.'},
        'duration_minutes': {'type': 'integer'}, 'attendees': {'type': 'array', 'items': {'type': 'string'}},
        'all_day': {'type': 'boolean'}}, ['title', 'day', 'duration_minutes', 'attendees', 'all_day']),
        tool_def('cancel_event', 'Cancel a calendar event.', {'event_id': {'type': 'integer'}}, ['event_id'])]
    want = {'title': 'Quarterly planning', 'day': 17, 'duration_minutes': 90, 'attendees': ['Maya', 'Ravi', 'Jun'],
            'all_day': False}
    text = ('Put "Quarterly planning" on the calendar for day 17 of the month. It runs 90 minutes, with Maya, Ravi and '
            'Jun attending. It is not an all-day event. Use the tools.')
    return Case('tool-create-event', 'typed-output', [{'role': 'user', 'content': text}], 300, tools,
                tool_grader('create_event', want), ('', [{'name': 'create_event', 'arguments': json.dumps(want)}]))


def convert_tool_case():
    units = ['kilometres', 'miles', 'metres', 'feet']
    tools = [tool_def('lookup_user', 'Look up a user by id.', {'user_id': {'type': 'integer'},
                                                               'include_history': {'type': 'boolean'}}, ['user_id']),
             tool_def('convert_units', 'Convert a length between units.', {
                 'value': {'type': 'number'}, 'from_unit': {'type': 'string', 'enum': units},
                 'to_unit': {'type': 'string', 'enum': units}}, ['value', 'from_unit', 'to_unit'])]
    want = {'value': 12.5, 'from_unit': 'kilometres', 'to_unit': 'miles'}
    text = 'How many miles is 12.5 kilometres? Use the tools.'
    return Case('tool-convert-units', 'typed-output', [{'role': 'user', 'content': text}], 300, tools,
                tool_grader('convert_units', want), ('', [{'name': 'convert_units', 'arguments': json.dumps(want)}]))


# ---- images ----

COLOURS = {'red': (220, 30, 30), 'green': (20, 150, 70), 'blue': (30, 60, 220), 'yellow': (240, 210, 30),
           'purple': (130, 40, 160), 'orange': (245, 125, 20)}


def blocks_png(colours, width=480, height=240):
    """Square blocks of the named colours in a row on white, left to right."""
    size, gap = 80, (width - 80 * len(colours)) // (len(colours) + 1)
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            slot = (x - gap) // (size + gap) if x >= gap else -1
            inside = 0 <= slot < len(colours) and (x - gap) % (size + gap) < size and 80 <= y < 160
            row += bytes(COLOURS[colours[slot]] if inside else (255, 255, 255))
        rows.append(bytes(row))

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(b''.join(rows)))
            + chunk(b'IEND', b''))


def shapes_case():
    want = {'square': 'orange', 'circle': 'green', 'leftmost': 'square'}
    text = ('The picture holds one circle and one square. Reply with JSON only: {"square": its colour, "circle": its '
            'colour, "leftmost": "circle" or "square"}. Colours are lowercase English names.')
    content = [visioncheck.image_part(visioncheck.png(alternate=True)), {'type': 'text', 'text': text}]
    return Case('image-shapes', 'image', [{'role': 'user', 'content': content}], 200, None, json_grader(want),
                (json.dumps(want), []))


def blocks_case():
    rng = random.Random('pq-image-blocks')
    colours = rng.sample(sorted(COLOURS), 4)
    text = (bench.prose(16000, 618) + '\n\nIgnore the unrelated text above. The picture holds four squares in a row. '
            'List their colours from left to right as a JSON array of lowercase English colour names, and reply '
            'with the array only.')
    content = [visioncheck.image_part(blocks_png(colours)), {'type': 'text', 'text': text}]
    return Case('image-blocks-16k', 'image', [{'role': 'user', 'content': content}], 200, None,
                json_grader(colours), (json.dumps(colours), []))


# ---- PDF ----

def pdf_part(pages):
    data = base64.b64encode(pdfcheck.text_pdf(pages, size=30)).decode()
    return {'type': 'file', 'file': {'filename': 'q.pdf', 'file_data': 'data:application/pdf;base64,' + data}}


def stock_case():
    rng = random.Random('pq-pdf-stock')
    items = rng.sample(NAMES, 4)
    units = rng.sample(range(12, 90), 4)
    pages = [[f'STOCK {items[0]}: {units[0]} units', f'STOCK {items[1]}: {units[1]} units'],
             [f'STOCK {items[2]}: {units[2]} units', f'STOCK {items[3]}: {units[3]} units']]
    want = {'total': sum(units)}
    text = 'Add up the units of every STOCK line in the document. Reply with JSON only: {"total": integer}'
    return Case('pdf-stock-total', 'pdf', [{'role': 'user', 'content': [pdf_part(pages), {'type': 'text', 'text': text}]}],
                300, None, json_grader(want), (json.dumps(want), []))


def zones_case():
    rng = random.Random('pq-pdf-zones')
    lots = rng.sample(NAMES, 6)
    zones = ['A', 'B', 'B', 'C', 'B', 'A']
    rng.shuffle(zones)
    pages = [[f'LOT {lots[2 * i]} ZONE {zones[2 * i]}', f'LOT {lots[2 * i + 1]} ZONE {zones[2 * i + 1]}'] for i in range(3)]
    asked = lots[rng.randrange(6)]
    want = {'zone': zones[lots.index(asked)], 'zone_b_lots': zones.count('B')}
    text = (f'Which zone holds lot {asked}, and how many lots in the whole document are in zone B? Reply with JSON '
            'only: {"zone": letter, "zone_b_lots": integer}')
    return Case('pdf-zone-lookup', 'pdf', [{'role': 'user', 'content': [pdf_part(pages), {'type': 'text', 'text': text}]}],
                300, None, json_grader(want), (json.dumps(want), []))


def ledger_cases():
    return ledger_case('ledger-16k', 16000, 8101, 6), ledger_case('ledger-64k', 64000, 8102, 8)


def build_cases():
    """The suite, in the order it runs: two to four cases for each of CATEGORIES."""
    return [
        sales_case(), payroll_case(),
        word_problem(), count_problem(), seating_puzzle(),
        invoice_case(), schedule_case(), event_tool_case(), convert_tool_case(),
        *ledger_cases(),
        format_case('format-16k', 16000, 8103, 3), format_case('format-64k', 64000, 8104, 4),
        shapes_case(), blocks_case(),
        stock_case(), zones_case(),
    ]


def ledger_design():
    """A separate held-out factorial sweep. The seed controls the data, not the greedy decoder."""
    return {f'ledger-s{seed}-n{n}-{tokens // 1000}k-d{depth}':
            {'seed': seed, 'reports': n, 'nominal_tokens': tokens, 'depth_pct': depth}
            for seed, n, tokens, depth in itertools.product((9401, 9402, 9403), (6, 8), (16000, 64000), (10, 50, 90))}


def json_pairs(sweep=None):
    """Repeat each JSON request with only its output shape constrained. Never derive a schema from the answer."""
    def obj(**fields):
        return {'type': 'object', 'properties': fields, 'required': list(fields), 'additionalProperties': False}

    def array(items):
        return {'type': 'array', 'items': items}

    text, integer, flag = {'type': 'string'}, {'type': 'integer'}, {'type': 'boolean'}
    item = obj(sku=text, qty=integer, unit_price={'type': 'number'})
    event = obj(title=text, hour=integer, tags=array(text), cancelled=flag)
    ledger = obj(top=text, total=integer)
    if sweep is not None:
        cases = [(ledger_case(name, d['nominal_tokens'], d['seed'], d['reports'], d['depth_pct']), ledger)
                 for name, d in sweep.items()]
        return paired_formats(cases)
    return paired_formats([
        (invoice_case(), obj(id=text, customer=text, items=array(item), paid=flag, due_day={'type': ['integer', 'null']})),
        (schedule_case(), obj(events=array(event), venue={'type': ['string', 'null']})),
        *((case, ledger) for case in ledger_cases()),
        (shapes_case(), obj(square=text, circle=text, leftmost=text)),
        (blocks_case(), array(text)),
        (stock_case(), obj(total=integer)),
        (zones_case(), obj(zone=text, zone_b_lots=integer)),
    ])


def paired_formats(cases):
    pairs = []
    for i, (case, schema) in enumerate(cases):
        # Counterbalance which version sees the prompt first. Grading and request limits stay identical.
        for mode in (FORMATS[::-1] if i % 2 else FORMATS):
            pairs.append(replace(case, id=f'{case.id}-{mode}', category=mode,
                                 response_schema=schema if mode == 'schema' else None))
    return pairs
