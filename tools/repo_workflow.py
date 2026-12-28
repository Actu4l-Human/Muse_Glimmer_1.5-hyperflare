#!/usr/bin/env python3
"""Held-out repository repairs for a coding agent (Python standard library only): two small projects, each with a bug
that spans two source files; the work order is English for one and Russian for the other.

  repo_workflow.run(ask, image, language, *, trace=None) -> None, or the reason slug the conversation failed on
  repo_workflow.check_references(image)                  -> None, or client.ApiError before any reply is sent
  python3 -B tools/repo_workflow.py --sandbox-image sha256:... --check
  python3 -B tools/repo_workflow.py --sandbox-image sha256:... --language en --build BUILD --receipt work/repair.json

The agent gets a work order and four tools with typed arguments: read_file, search, edit_file (only the two source
files the order names; the tests are read-only) and run_tests. Every reply's calls run in a fresh temporary directory
inside one disposable, offline container (code_sandbox.run_isolated with the fixed WORKER program below): the files as
they are now are written there, the calls are applied in order, and only the changed files and short fixed diagnostics
come back. run_tests runs the repository's visible tests there for real and returns each failing test's name, its
exception class and file:line. There is no shell and no other command, and nothing a model wrote runs on this host.

The hidden checks are separate: after the agent's last reply the final files go to the sandbox again together with
probe calls the agent never sees, and their values are compared here with answers computed in this file. A repair
passes when the visible tests pass, every probe has its answer, and the last line "DONE: <changed files>" names exactly
the files that were changed. At most 12 replies; the same call a fourth time while the files had not changed is a loop.

ask(messages, *, max_tokens, tools, tool_choice) -> client.Reply. An ApiError from ask or from the sandbox is not
caught. `trace`, when a list, receives (turn, [call names], reason or None) for each reply. The command writes a
receipt (schema repo-workflow-v1) of counts and seconds only: no reply text, code, transcript or path.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import client
import code_sandbox as sandbox
import quality_cases as qc
from receipts import write_receipt

__all__ = ('run', 'check_references')

MAX_TURNS, MAX_TOKENS, MAX_CALLS = 12, 1024, 8
LOOP_AFTER = 3                       # the same call may be made this often before the files change
FILE_CHARS = 8000                    # an editable file is never made longer than this
SANDBOX_BASE = '/tmp'                # the container's writable temporary filesystem
TEST_SECONDS, JOB_SECONDS = 8, 30    # one test run, and all the test runs of one sandbox job together
RESULT_CHARS = 20000                 # a tool result is never longer; a longer one means an unreadable sandbox
REASONS = frozenset({'truncated', 'empty', 'no-call', 'bad-finish', 'bad-ids', 'unknown-tool', 'bad-json',
                     'bad-arguments', 'too-many-calls', 'repeated-call', 'turn-limit', 'bad-final', 'wrong-final',
                     'tests-failing', 'wrong-code'})

# ---- what runs in the container: a fixed worker, which starts a fixed child for everything that executes code ----
# The child keeps the model's files away from its own result: its standard streams go to /dev/null and the result is
# written to a file that did not exist before.

CHILD = r'''
import contextlib, importlib, importlib.util, io, json, os, re, sys, traceback, unittest
sys.dont_write_bytecode = True
kind, root, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
spec = json.loads(sys.argv[4])
sys.path.insert(0, root)
os.chdir(root)
null = os.open(os.devnull, os.O_WRONLY)
os.dup2(null, 1)
os.dup2(null, 2)


def emit(value):
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as handle:
        json.dump(value, handle, allow_nan=False)


if kind == 'probes':
    out = []
    for module, function, args in spec:
        try:
            value = getattr(importlib.import_module(module), function)(*args)
        except Exception as exc:
            value = ['error', type(exc).__name__]
        else:
            try:
                json.dumps(value, allow_nan=False)
            except (TypeError, ValueError):
                value = ['error', 'not-json']
        out.append(value)
    emit(out)
    os._exit(0)


class Kept(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kept = []

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.kept.append((test, err))

    def addError(self, test, err):
        super().addError(test, err)
        self.kept.append((test, err))


def under_root(path):
    return path.startswith(root + os.sep) and path[len(root) + 1:]


def where(frame_traceback):
    """file:line of the deepest frame of the traceback that lies in the repository: the test's own line for a
    failed assertion, the line of the package where an exception was raised, None when neither is in it."""
    found = None
    while frame_traceback is not None:
        name = under_root(frame_traceback.tb_frame.f_code.co_filename)
        if name:
            found = name + ':' + str(frame_traceback.tb_lineno)
        frame_traceback = frame_traceback.tb_next
    return found


def inside(text):
    found = None
    for path, line in re.findall(r'File "([^"\n]*)", line ([0-9]+)', text):
        name = under_root(path)
        if name:
            found = name + ':' + line
    return found


sink = open(os.devnull, 'w')
out = {'tests': [], 'import_errors': []}
for file in spec:
    name = os.path.splitext(os.path.basename(file))[0]
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            info = importlib.util.spec_from_file_location(name, os.path.join(root, file))
            module = importlib.util.module_from_spec(info)
            sys.modules[name] = module
            info.loader.exec_module(module)
            suite = unittest.defaultTestLoader.loadTestsFromModule(module)
            result = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0, resultclass=Kept).run(suite)
    except BaseException as exc:
        out['import_errors'].append([file, type(exc).__name__, inside(traceback.format_exc())])
        continue
    out['tests'].append([file, result.testsRun, [
        ['.'.join(test.id().split('.')[1:]), err[0].__name__, where(err[2])] for test, err in result.kept]])
emit(out)
os._exit(0)
'''

WORKER = 'CHILD = ' + repr(CHILD) + r'''
import json, os, subprocess, sys, tempfile, time
sys.dont_write_bytecode = True
os.environ.clear()
job = json.load(sys.stdin)
deadline = time.monotonic() + job['budget']
work = tempfile.mkdtemp(dir=job['base'])
root = os.path.join(work, 'repo')
paths = sorted(job['files'])
for path in paths:
    os.makedirs(os.path.dirname(os.path.join(root, path)), exist_ok=True)
    with open(os.path.join(root, path), 'w', encoding='utf-8') as handle:
        handle.write(job['files'][path])


def read(path):
    with open(os.path.join(root, path), encoding='utf-8', errors='replace') as handle:
        return handle.read()


def child(kind, spec):
    result = os.path.join(work, kind + '.json')
    try:
        subprocess.run([sys.executable, '-I', '-S', '-B', '-c', CHILD, kind, root, result, json.dumps(spec)],
                       cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL,
                       timeout=max(1, min(job['test_seconds'], deadline - time.monotonic())))
    except subprocess.TimeoutExpired:
        return {'timeout': True}
    try:
        with open(result, encoding='utf-8') as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {'crashed': True}


results = []
if job['mode'] == 'tools':
    for name, args in job['calls']:
        path = args.get('path')
        if name == 'read_file':
            results.append({'content': read(path)} if path in job['files'] else {'error': 'unknown-file'})
        elif name == 'search':
            found = [[p, n, line.strip()[:160]] for p in paths for n, line in enumerate(read(p).splitlines(), 1)
                     if args['text'] in line]
            results.append({'matches': len(found), 'shown': found[:20]})
        elif name == 'run_tests':
            results.append(child('tests', job['tests']))
        elif path not in job['files']:
            results.append({'error': 'unknown-file'})
        elif path not in job['editable']:
            results.append({'error': 'read-only'})
        else:
            text = read(path)
            count = text.count(args['old_text'])
            if count != 1:
                results.append({'error': 'not-found' if count == 0 else 'ambiguous', 'occurrences': count})
            elif len(text) + len(args['new_text']) - len(args['old_text']) > job['file_chars']:
                results.append({'error': 'too-long'})
            else:
                with open(os.path.join(root, path), 'w', encoding='utf-8') as handle:
                    handle.write(text.replace(args['old_text'], args['new_text']))
                results.append({'edited': path})
    out = {'results': results, 'files': {p: read(p) for p in job['editable']}}
else:
    out = {'tests': child('tests', job['tests']), 'probes': child('probes', job['probes'])}
sys.stdout.write(json.dumps(out, allow_nan=False, separators=(',', ':')))
'''

# ---- the two repositories: broken, the reference repair, the visible tests and the hidden probes ----

ISSUE_EN = '''You are repairing a small Python repository with the tools. Read what you need, change only the two source files \
named below, and run the visible tests until every one of them passes. Work step by step. The tests are read-only. \
You have at most 12 replies, and at most 8 tool calls in one reply.

Repository files: fares/__init__.py, fares/table.py, fares/tickets.py, tests/test_table.py, tests/test_tickets.py

Ticket-office report about the fares package:
1. A single adult ticket for one zone is charged 250 cents. It must cost 180 cents.
2. journey_price() raises ValueError for a journey through one zone, so a return ticket for the shortest ride cannot \
be sold.

The rules the package must follow:
- zone_fare(zones, kind): a single ticket through `zones` zones (at least 1) costs 180 cents for the first zone and \
70 cents for each further zone. kind "reduced" halves that fare, rounded down to whole cents; kind "adult" pays it in \
full. Fewer than one zone, or any other kind, raises ValueError.
- journey_price(zones, kind, returns): the price in cents of one journey. returns False is the single fare. returns \
True is a return ticket: the single fare plus three fifths of the single fare for the way back, rounded down to \
whole cents.

You may edit only fares/table.py and fares/tickets.py. When the visible tests all pass, reply with exactly one line \
and nothing else:
DONE: <the files you changed, separated by ", ">'''

ISSUE_RU = '''Вы ремонтируете небольшой репозиторий на Python с помощью инструментов. Читайте нужное, меняйте только два \
указанных ниже файла с исходным кодом и запускайте видимые тесты, пока каждый из них не пройдёт. Работайте по шагам. \
Тесты доступны только для чтения. У вас не более 12 ответов и не более 8 вызовов инструментов в одном ответе.

Файлы репозитория: bakery/__init__.py, bakery/batches.py, bakery/schedule.py, tests/test_batches.py, \
tests/test_schedule.py

Сообщение из пекарни о пакете bakery:
1. Заказ на 30 пирогов при вместимости противня 12 штук требует трёх выпечек, а batches_needed() отвечает 2.
2. Для заказа без пирогов finish_minute() показывает 45 минут вместо 0, а для заказа ровно на два противня — 155 \
минут вместо 100 (45 минут выпечки и 10 минут на загрузку).

Правила, которым должен следовать пакет:
- batches_needed(items, capacity): сколько выпечек нужно, чтобы испечь `items` пирогов, если одна выпечка вмещает \
`capacity` штук (не меньше 1). Неполный противень тоже считается выпечкой; если печь нечего, ответ 0. Отрицательное \
число пирогов или вместимость меньше 1 вызывает ValueError.
- finish_minute(items, capacity, bake_minutes, gap_minutes): минута, к которой готова последняя выпечка. Первая \
выпечка ставится в печь на минуте 0, каждая выпечка длится `bake_minutes` минут, между двумя выпечками печь \
загружают `gap_minutes` минут. Если печь нечего, ответ 0.

Менять можно только bakery/batches.py и bakery/schedule.py. Когда все видимые тесты пройдут, ответьте ровно одной \
строкой и ничем другим:
DONE: <изменённые файлы через запятую с пробелом>'''

FARES_INIT = '"""Train ticket prices."""\n'
FARES_TABLE = '''"""The fare table: what a single ticket costs."""

KINDS = ("adult", "reduced")


def zone_fare(zones, kind):
    """The single fare in cents for a ride through `zones` zones (1 or more).

    The first zone costs 180 cents and every further zone 70 cents. "reduced" is half of that,
    rounded down to whole cents; "adult" pays it in full. Another kind, or fewer than one
    zone, raises ValueError.
    """
    if zones < 1 or kind not in KINDS:
        raise ValueError("zones must be 1 or more and the kind must be adult or reduced")
    fare = 180 + 70 * zones
    return fare // 2 if kind == "reduced" else fare
'''
FARES_TICKETS = '''"""The price of a journey: a single ticket or a return."""

from fares.table import zone_fare


def journey_price(zones, kind, returns):
    """The price in cents of one journey through `zones` zones.

    returns False is the single fare. returns True is a return ticket: the single fare plus
    three fifths of the single fare for the way back, rounded down to whole cents.
    """
    single = zone_fare(zones - 1, kind)
    if not returns:
        return single
    return single + single * 3 // 5
'''
FARES_TEST_TABLE = '''import unittest

from fares.table import zone_fare


class ZoneFareTest(unittest.TestCase):
    def test_one_zone_adult(self):
        self.assertEqual(zone_fare(1, "adult"), 180)

    def test_three_zones_adult(self):
        self.assertEqual(zone_fare(3, "adult"), 320)

    def test_reduced_is_half_rounded_down(self):
        self.assertEqual(zone_fare(2, "reduced"), 125)
        self.assertEqual(zone_fare(1, "reduced"), 90)

    def test_bad_zone_or_kind_is_refused(self):
        with self.assertRaises(ValueError):
            zone_fare(0, "adult")
        with self.assertRaises(ValueError):
            zone_fare(2, "child")
'''
FARES_TEST_TICKETS = '''import unittest

from fares.tickets import journey_price


class JourneyPriceTest(unittest.TestCase):
    def test_single_ticket(self):
        self.assertEqual(journey_price(2, "adult", False), 250)

    def test_return_ticket(self):
        self.assertEqual(journey_price(3, "adult", True), 512)

    def test_reduced_return_for_the_shortest_ride(self):
        self.assertEqual(journey_price(1, "reduced", True), 144)
'''
BAKERY_INIT = '"""The baking plan of a bakery."""\n'
BAKERY_BATCHES = '''"""How many oven batches the day's orders need."""


def batches_needed(items, capacity):
    """The number of batches that hold `items` items when one batch holds `capacity`.

    A batch that is not full still counts. Nothing to bake is 0 batches. A negative number
    of items, or a capacity below 1, raises ValueError.
    """
    if items < 0 or capacity < 1:
        raise ValueError("items must be 0 or more and capacity at least 1")
    return items // capacity
'''
BAKERY_SCHEDULE = '''"""When the day's baking ends."""

from bakery.batches import batches_needed


def finish_minute(items, capacity, bake_minutes, gap_minutes):
    """The minute at which the last batch is ready.

    The first batch goes into the oven at minute 0 and every batch bakes `bake_minutes`
    minutes. Between two batches the oven is loaded for `gap_minutes` minutes. With no
    items nothing is baked and the minute is 0.
    """
    batches = batches_needed(items, capacity) + 1
    return batches * bake_minutes + (batches - 1) * gap_minutes
'''
BAKERY_TEST_BATCHES = '''import unittest

from bakery.batches import batches_needed


class BatchesTest(unittest.TestCase):
    def test_a_batch_that_is_not_full_still_counts(self):
        self.assertEqual(batches_needed(30, 12), 3)

    def test_full_batches(self):
        self.assertEqual(batches_needed(24, 12), 2)

    def test_nothing_to_bake(self):
        self.assertEqual(batches_needed(0, 12), 0)

    def test_impossible_input_is_refused(self):
        with self.assertRaises(ValueError):
            batches_needed(-1, 12)
        with self.assertRaises(ValueError):
            batches_needed(5, 0)
'''
BAKERY_TEST_SCHEDULE = '''import unittest

from bakery.schedule import finish_minute


class ScheduleTest(unittest.TestCase):
    def test_a_last_batch_that_is_not_full(self):
        self.assertEqual(finish_minute(30, 12, 45, 10), 155)

    def test_full_batches_only(self):
        self.assertEqual(finish_minute(24, 12, 45, 10), 100)

    def test_nothing_to_bake(self):
        self.assertEqual(finish_minute(0, 12, 45, 10), 0)
'''


# The expected answers of the hidden probes: trusted functions here, never a model's or the fixture's code.

def _zone_fare(zones, kind):
    if zones < 1 or kind not in ('adult', 'reduced'):
        raise ValueError
    fare = 180 + 70 * (zones - 1)
    return fare // 2 if kind == 'reduced' else fare


def _journey_price(zones, kind, returns):
    single = _zone_fare(zones, kind)
    return single if not returns else single + single * 3 // 5


def _batches_needed(items, capacity):
    if items < 0 or capacity < 1:
        raise ValueError
    return -(-items // capacity)


def _finish_minute(items, capacity, bake_minutes, gap_minutes):
    batches = _batches_needed(items, capacity)
    return 0 if batches == 0 else batches * bake_minutes + (batches - 1) * gap_minutes


@dataclass(frozen=True)
class Task:
    id: str
    issue: str
    files: dict            # the broken repository: path -> text
    plan: tuple            # the reference conversation: the calls of each turn but the last
    fix: dict              # what the plan's edits make of the files: path -> text, one entry per editable file
    editable: tuple        # the files the order allows the agent to change
    tests: tuple           # the visible test files, in run order
    probes: tuple          # hidden: (module, function, [arguments])
    expected: tuple        # what the probes return on the reference repair


def _repaired(files, plan):
    """The files the plan's edits produce, found by the same replace the sandbox applies."""
    out = dict(files)
    for calls in plan:
        for name, args in calls:
            if name == 'edit_file':
                if out[args['path']].count(args['old_text']) != 1:
                    raise ValueError('a reference edit must match exactly once')
                out[args['path']] = out[args['path']].replace(args['old_text'], args['new_text'])
    return {path: text for path, text in out.items() if text != files[path]}


def _task(task_id, issue, files, plan, tests, probes, trusted):
    expected = []
    for module, function, args in probes:
        try:
            expected.append(trusted[function](*args))
        except ValueError:
            expected.append(['error', 'ValueError'])
    fix = _repaired(files, plan)
    return Task(task_id, issue, files, tuple(tuple(tuple(call) for call in calls) for calls in plan), fix,
                tuple(sorted(fix)), tuple(tests), tuple(probes), tuple(expected))


FARES_PLAN = (
    (('read_file', {'path': 'fares/table.py'}), ('read_file', {'path': 'fares/tickets.py'}), ('run_tests', {})),
    (('edit_file', {'path': 'fares/table.py', 'old_text': '70 * zones', 'new_text': '70 * (zones - 1)'}),
     ('edit_file', {'path': 'fares/tickets.py', 'old_text': 'zone_fare(zones - 1, kind)',
                    'new_text': 'zone_fare(zones, kind)'})),
    (('run_tests', {}),),
)
BAKERY_PLAN = (
    (('read_file', {'path': 'bakery/batches.py'}), ('read_file', {'path': 'bakery/schedule.py'}), ('run_tests', {})),
    (('edit_file', {'path': 'bakery/batches.py', 'old_text': 'return items // capacity',
                    'new_text': 'return -(-items // capacity)'}),
     ('edit_file', {'path': 'bakery/schedule.py', 'old_text': 'batches = batches_needed(items, capacity) + 1',
                    'new_text': 'batches = batches_needed(items, capacity)'}),
     ('edit_file', {'path': 'bakery/schedule.py', 'old_text': 'return batches * bake_minutes + (batches - 1) * '
                    'gap_minutes',
                    'new_text': 'return 0 if batches == 0 else batches * bake_minutes + (batches - 1) * gap_minutes'})),
    (('run_tests', {}),),
)

TASKS = {
    'en': _task(
        'repo-fares', ISSUE_EN,
        {'fares/__init__.py': FARES_INIT, 'fares/table.py': FARES_TABLE, 'fares/tickets.py': FARES_TICKETS,
         'tests/test_table.py': FARES_TEST_TABLE, 'tests/test_tickets.py': FARES_TEST_TICKETS},
        FARES_PLAN, ('tests/test_table.py', 'tests/test_tickets.py'),
        (('fares.table', 'zone_fare', [1, 'adult']), ('fares.table', 'zone_fare', [2, 'adult']),
         ('fares.table', 'zone_fare', [4, 'adult']), ('fares.table', 'zone_fare', [5, 'adult']),
         ('fares.table', 'zone_fare', [8, 'adult']), ('fares.table', 'zone_fare', [1, 'reduced']),
         ('fares.table', 'zone_fare', [3, 'reduced']), ('fares.table', 'zone_fare', [5, 'reduced']),
         ('fares.table', 'zone_fare', [7, 'reduced']), ('fares.table', 'zone_fare', [2, 'child']),
         ('fares.table', 'zone_fare', [0, 'adult']), ('fares.table', 'zone_fare', [-3, 'reduced']),
         ('fares.tickets', 'journey_price', [1, 'adult', False]), ('fares.tickets', 'journey_price', [4, 'adult', False]),
         ('fares.tickets', 'journey_price', [6, 'reduced', False]), ('fares.tickets', 'journey_price', [1, 'adult', True]),
         ('fares.tickets', 'journey_price', [2, 'reduced', True]), ('fares.tickets', 'journey_price', [5, 'adult', True]),
         ('fares.tickets', 'journey_price', [9, 'reduced', True]), ('fares.tickets', 'journey_price', [3, 'adult', False]),
         ('fares.tickets', 'journey_price', [0, 'adult', False]), ('fares.tickets', 'journey_price', [2, 'child', True])),
        {'zone_fare': _zone_fare, 'journey_price': _journey_price}),
    'ru': _task(
        'repo-bakery', ISSUE_RU,
        {'bakery/__init__.py': BAKERY_INIT, 'bakery/batches.py': BAKERY_BATCHES, 'bakery/schedule.py': BAKERY_SCHEDULE,
         'tests/test_batches.py': BAKERY_TEST_BATCHES, 'tests/test_schedule.py': BAKERY_TEST_SCHEDULE},
        BAKERY_PLAN, ('tests/test_batches.py', 'tests/test_schedule.py'),
        (('bakery.batches', 'batches_needed', [30, 12]), ('bakery.batches', 'batches_needed', [24, 12]),
         ('bakery.batches', 'batches_needed', [0, 7]), ('bakery.batches', 'batches_needed', [1, 5]),
         ('bakery.batches', 'batches_needed', [100, 7]), ('bakery.batches', 'batches_needed', [13, 13]),
         ('bakery.batches', 'batches_needed', [14, 13]), ('bakery.batches', 'batches_needed', [-1, 4]),
         ('bakery.batches', 'batches_needed', [5, 0]),
         ('bakery.schedule', 'finish_minute', [30, 12, 45, 10]), ('bakery.schedule', 'finish_minute', [24, 12, 45, 10]),
         ('bakery.schedule', 'finish_minute', [0, 12, 45, 10]), ('bakery.schedule', 'finish_minute', [1, 1, 10, 3]),
         ('bakery.schedule', 'finish_minute', [7, 3, 20, 5]), ('bakery.schedule', 'finish_minute', [50, 20, 30, 0]),
         ('bakery.schedule', 'finish_minute', [5, 0, 30, 0]), ('bakery.schedule', 'finish_minute', [-2, 10, 30, 0])),
        {'batches_needed': _batches_needed, 'finish_minute': _finish_minute}),
}

# ---- the tools ----

_PATH = {'type': 'string', 'description': 'A path from the file list of the work order.'}
_TEXT = {'type': 'string'}
TOOLS = [
    qc.tool_def('read_file', 'Show one repository file as it is now.', {'path': _PATH}, ['path']),
    qc.tool_def('search', 'Find the lines of the repository that contain a text (at most 20 are shown).',
                {'text': dict(_TEXT, description='The text to find: 1 to 200 characters, case-sensitive.')}, ['text']),
    qc.tool_def('edit_file', 'Replace one passage of an editable file. The passage must occur exactly once in the file.',
                {'path': _PATH, 'old_text': dict(_TEXT, description='The passage to replace, as it is in the file.'),
                 'new_text': dict(_TEXT, description='What replaces the passage.')},
                ['path', 'old_text', 'new_text']),
    qc.tool_def('run_tests', 'Run the visible tests on the files as they are now and list the tests that fail.', {}, []),
]
SCHEMAS = {tool['function']['name']: tool['function']['parameters'] for tool in TOOLS}
LIMITS = {'path': 100, 'text': 200, 'old_text': 2000, 'new_text': 4000}
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')
_FILE_PATH = r'(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*'
_DONE = re.compile(r'[ \t>]*DONE:[ \t]*' + _FILE_PATH + r'(?:,[ \t]*' + _FILE_PATH + r')*[ \t]*')


def _fits(name, args):
    """The arguments are exactly the required ones, each a bounded str; an edit changes something."""
    if (not isinstance(args, dict) or set(args) != set(SCHEMAS[name]['required'])
            or any(not isinstance(value, str) or len(value) > LIMITS[key] for key, value in args.items())):
        return False
    try:
        json.dumps(args, ensure_ascii=False).encode('utf-8')   # a lone surrogate cannot become a file's text
    except UnicodeEncodeError:
        return False
    if name == 'search':
        return bool(args['text'].strip())
    return name != 'edit_file' or (bool(args['old_text'].strip()) and args['new_text'] != args['old_text'])


def _calls(reply):
    """([(id, name, args)], None) of the well-formed tool calls of a reply, or ([], reason)."""
    if reply.finish_reason == 'length':
        return [], 'truncated'
    if not reply.tool_calls:
        return [], None
    if reply.finish_reason != 'tool_calls':
        return [], 'bad-finish'
    ids = [call.get('id') for call in reply.tool_calls]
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
    return (out, None) if len(out) <= MAX_CALLS else ([], 'too-many-calls')


# ---- the sandbox boundary ----

def _sandbox(image, job, stats=None):
    started = time.monotonic()
    output = sandbox.run_isolated(image, json.dumps(job, allow_nan=False).encode('utf-8'), program=WORKER,
                                  output_limit=sandbox.OUTPUT_LIMIT, cpu=10, timeout=40)
    if stats is not None:
        stats['sandbox_runs'] += 1
        stats['sandbox_s'] += time.monotonic() - started
    if not output:
        raise client.ApiError('the repository sandbox did not answer')
    try:
        return qc.parse_json(output)
    except ValueError:
        raise client.ApiError('the repository sandbox answered unreadably') from None


def _tests_report(raw):
    """{'ran', 'count', 'failed', 'error'} of one run of the visible tests: how many ran, how many failed or could
    not be imported, the first 60 as [file, test, exception class, file:line], and a fixed error word or None."""
    if isinstance(raw, dict) and len(raw) == 1 and next(iter(raw)) in ('timeout', 'crashed'):
        return {'ran': 0, 'count': 1, 'failed': [], 'error': next(iter(raw))}
    ran, rows = 0, []
    try:
        rows = [(file, '<import>', kind, at) for file, kind, at in raw['import_errors']]
        ran = sum(count for _, count, _ in raw['tests'])
        rows += [(file, test, kind, at) for file, _, bad in raw['tests'] for test, kind, at in bad]
        ok = (raw.keys() == {'tests', 'import_errors'}
              and all(type(count) is int and count >= 0 for _, count, _ in raw['tests'])
              and all(isinstance(f, str) and isinstance(t, str) and isinstance(k, str) and _NAME.fullmatch(k)
                      and (a is None or isinstance(a, str)) for f, t, k, a in rows))
    except (AttributeError, KeyError, TypeError, ValueError):
        ok = False
    if not ok:
        raise client.ApiError('the repository sandbox answered unreadably')
    return {'ran': ran, 'count': len(rows), 'error': None,
            'failed': [[f[:80], t[:80], k, a[:80] if a else a] for f, t, k, a in rows[:60]]}


def _grade(image, files, task, stats=None):
    """None when the visible tests pass and every hidden probe has its answer; else 'tests-failing' or 'wrong-code'."""
    out = _sandbox(image, {'base': SANDBOX_BASE, 'mode': 'grade', 'test_seconds': TEST_SECONDS,
                           'budget': JOB_SECONDS, 'file_chars': FILE_CHARS, 'files': files, 'tests': list(task.tests),
                           'probes': [list(probe) for probe in task.probes]},
                   stats)
    try:
        report, probes = _tests_report(out['tests']), out['probes']
    except (KeyError, TypeError):
        raise client.ApiError('the repository sandbox answered unreadably') from None
    wrong = len(task.expected) if not (isinstance(probes, list) and len(probes) == len(task.expected)) else \
        sum(not qc.same(got, want) for got, want in zip(probes, task.expected))
    if stats is not None:
        stats['final'] = {'tests_failed': report['count'], 'probes_failed': wrong}
    return 'tests-failing' if report['count'] or report['error'] else 'wrong-code' if wrong else None


def _turn(image, files, task, calls, stats):
    """Apply one reply's calls in a fresh sandbox: their short results, with `files` brought up to date."""
    out = _sandbox(image, {'base': SANDBOX_BASE, 'mode': 'tools', 'test_seconds': TEST_SECONDS,
                           'budget': JOB_SECONDS, 'file_chars': FILE_CHARS, 'files': files,
                           'editable': list(task.editable), 'tests': list(task.tests),
                           'calls': [[name, args] for _, name, args in calls]}, stats)
    try:
        results, edited = out['results'], out['files']
        if (len(out) != 2 or not isinstance(results, list) or len(results) != len(calls)
                or any(not isinstance(r, dict) or len(json.dumps(r)) > RESULT_CHARS for r in results)
                or not isinstance(edited, dict) or edited.keys() != set(task.editable)
                or any(not isinstance(text, str) or len(text) > FILE_CHARS for text in edited.values())):
            raise TypeError
    except (KeyError, TypeError):
        raise client.ApiError('the repository sandbox answered unreadably') from None
    for index, (_, name, _) in enumerate(calls):
        if name == 'run_tests':
            report = _tests_report(results[index])
            results[index] = ({'error': report['error']} if report['error'] else {
                'ran': report['ran'], 'failed': report['failed'],
                **({'more': report['count'] - len(report['failed'])} if report['count'] > len(report['failed']) else {})})
    files.update(edited)
    stats['edits'] += sum('edited' in result for result in results)
    return results


def _final(reply, changed):
    lines = [line for line in (reply.content or '').strip().splitlines() if line.strip()]
    if reply.finish_reason == 'length':
        return 'truncated'
    if reply.finish_reason != 'stop':
        return 'bad-finish'
    if not lines:
        return 'empty'
    last = lines[-1].replace('`', '').replace('*', '').rstrip('.')     # Markdown around the line or a path
    if not _DONE.fullmatch(last):
        return 'bad-final' if re.search('DONE', last, re.I) else 'no-call'
    paths = re.findall(_FILE_PATH, last.split('DONE:', 1)[1])
    if len(lines) != 1:
        return 'bad-final'
    return None if len(set(paths)) == len(paths) and sorted(paths) == sorted(changed) else 'wrong-final'


def _changed(files, task):
    return [path for path in task.editable if files[path] != task.files[path]]


def _conversation(ask, image, task, trace):
    """(None or the reason slug, the counts and seconds of the conversation)."""
    files = dict(task.files)
    messages = [{'role': 'user', 'content': task.issue}]
    seen, dump = collections.Counter(), lambda value: json.dumps(value, sort_keys=True)
    stats = {'tool_calls': collections.Counter(), 'edits': 0, 'test_runs': 0, 'sandbox_runs': 0, 'sandbox_s': 0.0}
    for turn in range(MAX_TURNS):
        reply = ask(messages, tools=TOOLS, tool_choice='auto', max_tokens=MAX_TOKENS)
        calls, reason = _calls(reply)
        # Names only, and only of offered tools: an invented name is the model's text.
        names = [name if isinstance(name, str) and name in SCHEMAS else '?' for name in
                 (call.get('name') for call in reply.tool_calls)]
        final = False
        if not reason and not calls:
            # A reply without a call is the answer: its last line must name the files, and the files must pass.
            final, reason = True, _final(reply, _changed(files, task)) or _grade(image, files, task, stats)
        elif not reason:
            keys = [(dump(files), name, dump(args)) for _, name, args in calls]
            reason = ('repeated-call' if len(set(keys)) < len(keys) or any(seen[key] >= LOOP_AFTER for key in keys)
                      else None)
            seen.update(keys)
        if trace is not None:
            trace.append((turn, names, reason))
        if reason or final:
            return reason, stats
        results = _turn(image, files, task, calls, stats)
        stats['tool_calls'].update(name for _, name, _ in calls)
        stats['test_runs'] += 'run_tests' in names
        messages.append({'role': 'assistant', 'content': reply.content or '', 'tool_calls': [
            {'id': ident, 'type': 'function', 'function': {'name': name, 'arguments': dump(args)}}
            for ident, name, args in calls]})
        messages += [{'role': 'tool', 'tool_call_id': ident, 'name': name, 'content': json.dumps(result)}
                     for (ident, name, _), result in zip(calls, results)]
    if trace is not None:
        trace.append((MAX_TURNS, [], 'turn-limit'))
    return 'turn-limit', stats


def _scripted(task):
    """The reference conversation as an ask function: the plan's calls, then the final line."""
    steps = iter((*task.plan, None))

    def ask(messages, *, max_tokens, **extra):
        calls = next(steps, False)
        if calls is False:
            raise client.ApiError('the reference conversation ran out of replies')
        reply = client.Reply()
        if calls is None:
            reply.content, reply.finish_reason = 'DONE: ' + ', '.join(task.editable), 'stop'
        else:
            reply.finish_reason = 'tool_calls'
            reply.tool_calls = [{'id': f'call_{n}', 'name': name, 'arguments': json.dumps(args)}
                                for n, (name, args) in enumerate(calls)]
        return reply
    return ask


def run(ask, image, language, *, trace=None):
    """None when the agent repairs the repository, else a reason slug of REASONS.

    ask(messages, *, max_tokens, tools, tool_choice) -> client.Reply. An ApiError from ask or from the sandbox is not
    caught. `trace`, when a list, receives (turn, [call names], reason or None) for each reply: names and slugs only."""
    if language not in TASKS:
        raise ValueError("language must be 'en' or 'ru'")
    return _conversation(ask, image, TASKS[language], trace)[0]


def check_references(image):
    """ApiError before any reply is sent unless, for both repositories, the reference repair and the reference
    conversation pass in the sandbox and neither the broken repository nor a repair of either file alone does."""
    for language, task in TASKS.items():
        first, second = task.editable
        broken = dict(task.files)
        for label, files, passes in (
                ('the reference repair', {**task.files, **task.fix}, True),
                ('the broken repository', broken, False),
                (f'a repair of {first} alone', {**broken, first: task.fix[first]}, False),
                (f'a repair of {second} alone', {**broken, second: task.fix[second]}, False)):
            if (_grade(image, files, task) is None) != passes:
                raise client.ApiError(f'{task.id} ({language}): {label} {"fails" if passes else "passes"} in the '
                                      'sandbox; no replies sent')
        reason = _conversation(_scripted(task), image, task, None)[0]
        if reason is not None:
            raise client.ApiError(f'{task.id} ({language}): the reference conversation ended with {reason}; '
                                  'no replies sent')


def fixture_sha256(language):
    """Identity of a frozen task: its order, files, reference conversation, visible tests, probes and answers."""
    task = TASKS[language]
    return hashlib.sha256(json.dumps([task.id, task.issue, task.files, task.plan, task.tests, task.probes,
                                      task.expected], sort_keys=True).encode()).hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--sandbox-image', required=True, help='trusted local Python image ID (sha256:...)')
    p.add_argument('--check', action='store_true', help='only run the trusted repairs in the sandbox')
    p.add_argument('--language', choices=sorted(TASKS))
    p.add_argument('--build', help='operator label printed by the launcher')
    p.add_argument('--receipt', type=Path)
    a = p.parse_args(argv)
    if not a.check and not (a.language and a.build and a.receipt):
        p.error('a measurement takes --language, --build and --receipt (or --check)')
    if a.build and not re.fullmatch('[0-9a-f]{12}', a.build):
        p.error('use the 12-hex --build ID')
    check_references(a.sandbox_image)
    if a.check:
        print('repo_workflow: the reference repairs and conversations pass, the broken repositories do not '
              f'({", ".join(sorted(TASKS))})')
        return client.PASS
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('use a dedicated loopback server')

    def ask(messages, *, max_tokens, **extra):
        return client.chat(messages, max_tokens=max_tokens, thinking=False, temperature=0.0, seed=qc.SEED,
                           timeout=1200, **extra)

    task, trace, began = TASKS[a.language], [], time.monotonic()
    reason, stats = _conversation(ask, a.sandbox_image, task, trace)
    if not trace or (reason is not None and reason not in REASONS):
        raise client.ApiError('no measurement or invalid outcome code')
    write_receipt(a.receipt, {
        'schema': 'repo-workflow-v1', 'trial_id': uuid.uuid4().hex, 'build': a.build, 'sandbox': a.sandbox_image,
        'identity': {'model': client._one_line(client.model_id()), 'engine_version': client.server_version()},
        'task': task.id, 'language': a.language, 'fixture_sha256': fixture_sha256(a.language), 'max_turns': MAX_TURNS,
        'correct': reason is None, 'reason': reason, 'turns': len(trace), 'elapsed_s': round(time.monotonic() - began, 6),
        'trace': trace, 'tool_calls': dict(sorted(stats['tool_calls'].items())), 'edits': stats['edits'],
        'test_runs': stats['test_runs'], 'sandbox_runs': stats['sandbox_runs'],
        'sandbox_s': round(stats['sandbox_s'], 6), 'final': stats.get('final')})
    print(f'{task.id} {a.language}: {reason or "correct"} in {len(trace)} turns')
    return client.PASS if reason is None else client.FAIL


if __name__ == '__main__':
    client.run(main)
