"""Held-out repository repairs: the frozen fixtures, the tool protocol and the grading at the sandbox boundary.

Offline: a local sandbox stands in for the container. It runs the same WORKER program on real temporary directories,
so the calls a model makes are applied and the visible tests really run, but nothing leaves the test's own temp
directory and no generated code runs in this interpreter (the worker's children are separate fixed programs).
"""
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import client
import code_sandbox as sandbox
import quality_cases as qc
import repo_workflow as rw

IMAGE = 'sha256:' + '5' * 64
REAL_RUN_ISOLATED = sandbox.run_isolated        # code_sandbox's own image check, before any container is asked for


def local_sandbox(image, payload, *, program, output_limit, cpu, timeout):
    """What the container does, without a container: the fixed program on the payload, in a private directory."""
    assert image == IMAGE and program == rw.WORKER
    with tempfile.TemporaryDirectory() as base:
        job = json.loads(payload)
        job['base'] = base
        done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', program], input=json.dumps(job).encode(),
                              capture_output=True, timeout=60)
        assert not done.stderr, done.stderr.decode()[-400:]
        return done.stdout if done.returncode == 0 else None


class Script:
    """A scripted model: replies in order; records what each request held, deep-copied."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def __call__(self, messages, **kw):
        self.seen.append((json.loads(json.dumps(messages)), kw))
        if not self.replies:
            raise client.ApiError('no reply left')
        return self.replies.pop(0)


def reply(content='', calls=(), finish=None):
    r = client.Reply()
    r.content = content
    r.tool_calls = [{'id': f'id{i}', 'name': n, 'arguments': a if isinstance(a, str) else json.dumps(a)}
                    for i, (n, a) in enumerate(calls)]
    r.finish_reason = finish or ('tool_calls' if calls else 'stop')
    return r


def read(path):
    return ('read_file', {'path': path})


def edit(path, old, new):
    return ('edit_file', {'path': path, 'old_text': old, 'new_text': new})


TESTS = ('run_tests', {})
FARES = rw.TASKS['en']
BAKERY = rw.TASKS['ru']


def reports(seen):
    """The test-run results of a recorded conversation: one per run_tests call, in the order they were answered.
    The history of the last request holds every earlier tool result, so they are read from there."""
    return [result for result in tool_messages(seen, len(seen) - 1) if {'ran', 'failed'} <= result.keys()]


def tool_messages(seen, turn):
    """The tool results the model saw at its `turn`-th request (0 is the first)."""
    return [json.loads(message['content']) for message in seen[turn][0] if message['role'] == 'tool']


def good(task, **swap):
    """The replies of a model that repairs the repository: the reference plan, then the final line; sN replaces
    reply N."""
    steps = [reply(calls=calls) for calls in task.plan] + [reply('DONE: ' + ', '.join(task.editable))]
    for index, new in swap.items():
        steps[int(index[1:])] = new
    return steps


class FixtureTest(unittest.TestCase):
    def test_two_independent_two_file_tasks_in_english_and_russian(self):
        self.assertEqual(sorted(rw.TASKS), ['en', 'ru'])
        self.assertEqual((FARES.id, BAKERY.id), ('repo-fares', 'repo-bakery'))
        self.assertNotEqual(FARES.fix.keys() & BAKERY.fix.keys(), FARES.fix.keys())
        for task, language, cyrillic in ((FARES, 'en', False), (BAKERY, 'ru', True)):
            with self.subTest(task=task.id):
                self.assertEqual(bool(re.search('[а-я]{4}', task.issue)), cyrillic)
                self.assertEqual(bool(re.search('[а-я]{4}', FARES.issue)), False)
                self.assertEqual(task.editable, tuple(sorted(task.fix)))
                self.assertEqual(len(task.editable), 2)                      # the bug spans two files
                self.assertEqual(task.tests, tuple(p for p in task.files if p.startswith('tests/')))
                # The broken code and the repair differ in every editable file, and the repair differs from the
                # broken text by one passage per edit.
                for path in task.editable:
                    self.assertNotEqual(task.fix[path], task.files[path])
                self.assertEqual(len(task.probes), len(task.expected))
                self.assertGreaterEqual(len(task.probes), 15)
                # Every probe is exercised by its own answer, refusals included.
                self.assertGreaterEqual(sum(want == ['error', 'ValueError'] for want in task.expected), 3)
                self.assertTrue(all(isinstance(want, int) or want == ['error', 'ValueError'] for want in task.expected))
                self.assertIn('DONE', task.issue)
                self.assertNotIn(str(task.probes), task.issue)
        # Unrelated to the repository's own fixtures: no HTTP redaction, no cache, no model fixtures.
        for word in ('API_KEY', 'cache', 'redirect', 'Depot', 'pump', 'tank'):
            self.assertNotIn(word.lower(), (FARES.issue + BAKERY.issue).lower())

    def test_the_expected_answers_are_hand_checked_and_not_derived_from_the_fixture_code(self):
        """Answers written out by hand, one per rule: the first zone and each further one, reduced rounded down,
        the return fraction rounded down, refusals, the partial batch and the loading gaps."""
        self.assertEqual([FARES.expected[i] for i in (0, 1, 4)], [180, 250, 670])              # 1, 2 and 8 zones
        self.assertEqual([FARES.expected[i] for i in (5, 6, 7)], [90, 160, 230])               # half, rounded down
        self.assertEqual(FARES.expected[8], 300)                                               # (180 + 70 * 6) // 2
        self.assertEqual([FARES.expected[i] for i in (9, 10, 11)], [['error', 'ValueError']] * 3)
        self.assertEqual([FARES.expected[i] for i in (12, 13, 14)], [180, 390, 265])           # single tickets
        self.assertEqual([FARES.expected[i] for i in (15, 16, 17, 18)], [288, 200, 736, 592])  # single + 3/5 down
        self.assertEqual([FARES.expected[20], FARES.expected[21]], [['error', 'ValueError']] * 2)
        self.assertEqual([BAKERY.expected[i] for i in (0, 1, 2, 3)], [3, 2, 0, 1])
        self.assertEqual([BAKERY.expected[4], BAKERY.expected[5], BAKERY.expected[6]], [15, 1, 2])   # 100/7, 13/13, 14/13
        self.assertEqual([BAKERY.expected[7], BAKERY.expected[8], BAKERY.expected[15], BAKERY.expected[16]],
                         [['error', 'ValueError']] * 4)
        self.assertEqual([BAKERY.expected[i] for i in (9, 10, 11, 12)], [155, 100, 0, 10])     # 3 batches, 2, none, 1
        self.assertEqual([BAKERY.expected[13], BAKERY.expected[14]], [70, 90])                 # 3*20+2*5, 3*30+2*0
        # Arithmetic written out longhand, independent of the trusted helpers.
        self.assertEqual(FARES.expected[17], (180 + 70 * 4) + (180 + 70 * 4) * 3 // 5)
        self.assertEqual(BAKERY.expected[13], 3 * 20 + 2 * 5)

    def test_visible_tests_fail_on_the_broken_repository_and_pass_on_the_repair(self):
        """The visible tests are real: they are run the way the sandbox runs them, in a child interpreter."""
        def run(files, test):
            with tempfile.TemporaryDirectory() as base:
                root = Path(base, 'repo')
                for path, text in files.items():
                    root.joinpath(path).parent.mkdir(parents=True, exist_ok=True)
                    root.joinpath(path).write_text(text)
                done = subprocess.run([sys.executable, '-I', '-S', '-B', '-c', rw.CHILD, 'tests', str(root),
                                       str(Path(base, 'r.json')), json.dumps([test])], capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                return json.loads(Path(base, 'r.json').read_text())
        for task in (FARES, BAKERY):
            with self.subTest(task=task.id):
                broken = [run(dict(task.files), test) for test in task.tests]
                self.assertEqual(sum(len(rows[2]) for rows in (b['tests'][0] for b in broken)),
                                 {'repo-fares': 4, 'repo-bakery': 3}[task.id], broken)
                self.assertEqual(sum(rows[1] for rows in (b['tests'][0] for b in broken)), 7, broken)
                self.assertTrue(all(b['import_errors'] == [] for b in broken), broken)
                fixed = [run({**task.files, **task.fix}, test) for test in task.tests]
                self.assertEqual([rows[2] for rows in (f['tests'][0] for f in fixed)], [[], []], fixed)
                self.assertTrue(all(f['import_errors'] == [] for f in fixed), fixed)
                # Only the editable files differ between the broken repository and the repair.
                self.assertEqual({p for p in task.files if task.fix.get(p, task.files[p]) != task.files[p]},
                                 set(task.editable))

    def test_the_fixture_is_frozen_by_identity(self):
        self.assertEqual((len(rw.fixture_sha256('en')), len(rw.fixture_sha256('ru'))), (64, 64))
        self.assertNotEqual(rw.fixture_sha256('en'), rw.fixture_sha256('ru'))
        self.assertEqual(rw.fixture_sha256('en'), rw.fixture_sha256('en'))

    def test_tools_are_typed_and_closed(self):
        self.assertEqual([t['function']['name'] for t in rw.TOOLS], ['read_file', 'search', 'edit_file', 'run_tests'])
        self.assertEqual(set(rw.SCHEMAS), {t['function']['name'] for t in rw.TOOLS})
        for tool in rw.TOOLS:
            parameters = tool['function']['parameters']
            self.assertEqual((tool['type'], parameters['type']), ('function', 'object'))
            self.assertEqual(sorted(parameters['required']), sorted(parameters['properties']))
            self.assertTrue(all(p['type'] == 'string' for p in parameters['properties'].values()))
        self.assertNotIn('command', json.dumps(rw.TOOLS))
        self.assertNotIn('shell', json.dumps(rw.TOOLS))


class ConversationTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sandbox, 'run_isolated', local_sandbox))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def run_task(self, replies, language='en'):
        ask, trace = Script(replies), []
        reason = rw.run(ask, IMAGE, language, trace=trace)
        return reason, ask, trace

    def test_reference_conversation_passes_in_both_languages(self):
        for language, task in (('en', FARES), ('ru', BAKERY)):
            with self.subTest(language=language):
                reason, ask, trace = self.run_task(good(task), language)
                self.assertIsNone(reason)
                self.assertEqual([t[2] for t in trace], [None] * 4)
                for messages, kw in ask.seen:
                    self.assertEqual(set(kw), {'max_tokens', 'tool_choice', 'tools'})
                    self.assertEqual((kw['tool_choice'], kw['max_tokens']), ('auto', rw.MAX_TOKENS))
                    self.assertEqual(kw['tools'], rw.TOOLS)
                self.assertEqual(ask.seen[0][0], [{'role': 'user', 'content': task.issue}])
                # The tests really ran: the first run listed the failing tests with their places.
                first, last = reports(ask.seen)
                self.assertEqual(first['ran'], 7)                      # every visible test ran in the broken repository
                # fares: 180 + 70 * zones and the one-zone return that raises. bakery: the +1 batch of schedule.py
                # hides the batches.py bug for one visible case, so three tests fail there.
                wanted = {'repo-fares': ['ZoneFareTest.test_one_zone_adult', 'ZoneFareTest.test_three_zones_adult',
                                         'ZoneFareTest.test_reduced_is_half_rounded_down',
                                         'JourneyPriceTest.test_reduced_return_for_the_shortest_ride'],
                          'repo-bakery': ['BatchesTest.test_a_batch_that_is_not_full_still_counts',
                                          'ScheduleTest.test_full_batches_only', 'ScheduleTest.test_nothing_to_bake']}
                self.assertEqual(sorted(row[1] for row in first['failed']), sorted(wanted[task.id]))
                package = task.id.split('-')[1]
                self.assertTrue(all(row[2] in ('AssertionError', 'ValueError') for row in first['failed']), first)
                # The place is a real file:line of the repository: the test's own line for a failed assertion, and
                # for an exception the line of the package that raised it.
                self.assertTrue(all(re.fullmatch(r'(?:tests|' + package + r')/[a-z_]+\.py:[0-9]+', row[3])
                                    for row in first['failed']), first)
                # The fares bug in the second file shows through the first: a one-zone return raises at the guard.
                if task is FARES:
                    self.assertIn(['tests/test_tickets.py', 'JourneyPriceTest.test_reduced_return_for_the_shortest_ride',
                                   'ValueError', 'fares/table.py:14'], first['failed'])
                    self.assertEqual(sum(row[3].startswith('tests/') for row in first['failed']), 3)
                self.assertEqual(last, {'ran': 7, 'failed': []})
                self.assertNotIn('probes', json.dumps(ask.seen))
                # No hidden answer enters a request, and a report names only the visible test files.
                self.assertEqual({row[0] for row in first['failed']}, set(task.tests))
                # Check only test diagnostics, not the source previously read by the agent.
                self.assertLess(len(json.dumps([first, last])), 1200)
                self.assertNotIn('Traceback', json.dumps(ask.seen))
                for messages, _ in ask.seen:
                    for m in messages:
                        if m['role'] == 'assistant':
                            for call in m['tool_calls']:
                                self.assertIn(call['function']['name'], rw.SCHEMAS)
                                json.loads(call['function']['arguments'])

    def test_the_hidden_probes_and_the_final_line_decide_the_grade(self):
        """A repair that passes the seven visible tests but not the hidden checks is 'wrong-code'."""
        # An overfit repair: the right rule everywhere, except that it special-cases a zone count the visible
        # tests never ask for (five). The visible tests pass; a hidden probe for five zones does not.
        table = edit('fares/table.py', '70 * zones', '70 * (zones - 1)')
        overfit = edit('fares/tickets.py', 'zone_fare(zones - 1, kind)',
                       'zone_fare(zones, kind) if zones != 5 else 461')
        reason, ask, trace = self.run_task([reply(calls=[table, overfit]), reply(calls=[TESTS]),
                                            reply('DONE: fares/table.py, fares/tickets.py')])
        self.assertEqual((reason, trace[-1][2]), ('wrong-code', 'wrong-code'))
        ran = json.loads([m for m in ask.seen[2][0] if m['role'] == 'tool'][-1]['content'])
        self.assertEqual((ran['ran'], ran['failed']), (7, []))              # the visible tests passed
        # The verdict is a slug: no probe, answer or file text is returned to the model.
        self.assertEqual([m['role'] for m in ask.seen[-1][0]],
                         ['user', 'assistant', 'tool', 'tool', 'assistant', 'tool'])
        # Repairing both files but naming only one of them in the last line is refused.
        reason, ask, _ = self.run_task(good(FARES, s3=reply('DONE: fares/table.py')))
        self.assertEqual(reason, 'wrong-final')
        # Both files changed and named, but a wrong edit leaves the visible tests failing.
        bad = edit('fares/table.py', '70 * zones', '70 * (zones + 1)')
        reason, ask, trace = self.run_task([reply(calls=[bad, FARES.plan[1][1]]), reply(calls=[TESTS]),
                                            reply('DONE: fares/table.py, fares/tickets.py')])
        self.assertEqual((reason, trace[-1][2], len(ask.seen)), ('tests-failing', 'tests-failing', 3))
        # A confident last line on the broken repository names files that were not changed; an empty list of files,
        # or a file outside the repair, is not the line the order asks for.
        reason, _, _ = self.run_task([reply('DONE: fares/table.py, fares/tickets.py')])
        self.assertEqual(reason, 'wrong-final')
        self.assertEqual(self.run_task([reply('DONE: ')])[0], 'bad-final')
        for line in ('DONE: fares/__init__.py', 'DONE: fares/table.py, fares/table.py'):
            with self.subTest(line=line):
                self.assertEqual(self.run_task([reply(line)])[0], 'wrong-final')
        self.assertEqual(self.run_task([reply('The files are fixed.')])[0], 'no-call')
        # Either order, Markdown around it and a closing full stop are accepted.
        for line in ('DONE: fares/tickets.py, fares/table.py', '**DONE: fares/table.py, fares/tickets.py**',
                     'DONE: fares/table.py, fares/tickets.py.', '`DONE: fares/table.py, fares/tickets.py`'):
            with self.subTest(line=line):
                self.assertIsNone(self.run_task(good(FARES, s3=reply(line)))[0])

    def test_a_repeated_call_is_a_loop(self):
        # The same call `LOOP_AFTER` times without a change is allowed; the next is a loop.
        loop = [reply(calls=[TESTS])] * (rw.LOOP_AFTER + 1)
        reason, ask, trace = self.run_task(loop)
        self.assertEqual(reason, 'repeated-call')
        self.assertEqual((len(ask.seen), [t[2] for t in trace]),
                         (rw.LOOP_AFTER + 1, [None] * rw.LOOP_AFTER + ['repeated-call']))
        # The same call twice in one reply is a loop too.
        reason, _, _ = self.run_task([reply(calls=[TESTS, TESTS])])
        self.assertEqual(reason, 'repeated-call')
        # Once the files changed, the same call is new: the reference plan runs the tests in three turns.
        self.assertIsNone(self.run_task(good(FARES))[0])

    def test_the_turn_cap_ends_a_conversation_without_a_last_line(self):
        # A different search every turn: never a loop, so only the turn cap ends it.
        reads = [reply(calls=[('search', {'text': f'line {n}'})]) for n in range(rw.MAX_TURNS)]
        reason, ask, trace = self.run_task(reads)
        self.assertEqual((reason, len(ask.seen), trace[-1]),
                         ('turn-limit', rw.MAX_TURNS, (rw.MAX_TURNS, [], 'turn-limit')))
        self.assertEqual([t[2] for t in trace[:-1]], [None] * rw.MAX_TURNS)

    def test_each_malformed_reply_gets_its_slug(self):
        cases = {
            'no-call': good(FARES, s0=reply('I will start by reading the files.')),
            'bad-final': good(FARES, s0=reply('DONE: <the files you changed>')),
            'wrong-final': good(FARES, s3=reply('DONE: fares/table.py')),
            'empty': good(FARES, s0=reply('  \n ')),
            'unknown-tool': good(FARES, s0=reply(calls=[('run_shell', {'command': 'ls'})])),
            'bad-arguments': good(FARES, s0=reply(calls=[('search', {'text': ''})])),
            'bad-json': good(FARES, s0=reply(calls=[('read_file', '{"path": ')])),
            'truncated': good(FARES, s0=reply('...', finish='length')),
            'too-many-calls': good(FARES, s0=reply(calls=[read('fares/__init__.py')] * (rw.MAX_CALLS + 1))),
            'repeated-call': good(FARES, s0=reply(calls=[TESTS, TESTS])),
        }
        for slug, replies in cases.items():
            with self.subTest(slug=slug):
                result, ask, trace = self.run_task(replies)
                self.assertEqual(result, slug)
                self.assertIn(result, rw.REASONS)
                self.assertRegex(result, r'^[a-z]+(-[a-z]+)*$')
        # The test results are not guessed: the final line is graded on the files as they are, after any replies.
        no_run = good(FARES)                                   # never ran the tests before it edited
        no_run[0] = reply(calls=[c for c in FARES.plan[0] if c[0] != 'run_tests'])
        self.assertIsNone(self.run_task(no_run)[0])             # the files are graded as they are, not as reported
        # A reply with no call and no text is not an answer.
        self.assertEqual(self.run_task(good(FARES, s2=reply('')))[0], 'empty')
        replies = good(FARES)
        replies[0].tool_calls[0]['id'] = ''
        self.assertEqual(self.run_task(replies)[0], 'bad-ids')
        replies = good(FARES)
        replies[0].finish_reason = 'stop'
        self.assertEqual(self.run_task(replies)[0], 'bad-finish')

    def test_failed_tools_return_fixed_diagnostics_and_the_conversation_recovers(self):
        """A wrong path, an ambiguous passage and a read-only file are errors the model can read and continue."""
        t, b = 'fares/table.py', 'fares/tickets.py'
        calls = [read('fares/table.py'), read('README.md'),
                 ('edit_file', {'path': b, 'old_text': 'e', 'new_text': 'x'}),
                 ('edit_file', {'path': 'tests/test_table.py', 'old_text': '180', 'new_text': '1'}),
                 ('edit_file', {'path': b, 'old_text': 'nothing here', 'new_text': 'x'}),
                 ('search', {'text': 'zone_fare'})]
        reason, ask, trace = self.run_task(good(FARES, s0=reply(calls=calls)))
        self.assertIsNone(reason)
        self.assertEqual([t[2] for t in trace], [None] * 4)
        results = [json.loads(m['content']) for m in ask.seen[1][0] if m['role'] == 'tool']
        self.assertEqual([sorted(r) for r in results[1:5]], [['error'], ['error', 'occurrences'], ['error'],
                                                             ['error', 'occurrences']])
        self.assertEqual([results[i]['error'] for i in (1, 3, 4)], ['unknown-file', 'read-only', 'not-found'])
        self.assertEqual(results[2]['occurrences'], FARES.files[b].count('e'))
        self.assertEqual(results[4], {'error': 'not-found', 'occurrences': 0})
        self.assertEqual(results[5]['matches'], sum('zone_fare' in line for text in FARES.files.values()
                                                  for line in text.splitlines()))
        self.assertEqual(results[5]['shown'][0][0], 'fares/table.py')
        self.assertEqual(results[0], {'content': FARES.files[t]})                    # the file as it is now
        # The one edit of that turn was ambiguous, so nothing changed: the next turn's edits both match once.
        self.assertEqual([r for r in tool_messages(ask.seen, 2) if 'edited' in r], [{'edited': t}, {'edited': b}])

    def test_only_the_named_files_can_change_and_tests_are_never_edited(self):
        task = FARES
        calls = [edit('tests/test_table.py', '180', '999'), edit('fares/__init__.py', 'Train', 'Ship'),
                 edit('fares/table.py', '180 + 70 * zones', '999')]
        reason, ask, _ = self.run_task(good(task, s0=reply(calls=calls), s1=reply('DONE: <files>')))
        results = [json.loads(m['content']) for m in ask.seen[1][0] if m['role'] == 'tool']
        self.assertEqual([r.get('error') for r in results], ['read-only', 'read-only', None])
        self.assertEqual(results[2], {'edited': 'fares/table.py'})
        # The order says exactly one line: a placeholder is not an answer.
        self.assertEqual(reason, 'bad-final')
        # The tests and the unnamed file are byte for byte what they were: a later read shows the old text, and
        # the editable file the new one.
        reads = reply(calls=[read('tests/test_table.py'), read('fares/__init__.py'), read('fares/table.py')])
        reason, ask, _ = self.run_task(good(task, s0=reply(calls=calls), s1=reads, s2=reply('DONE: <files>')))
        after = [r['content'] for r in tool_messages(ask.seen, 2) if 'content' in r][-3:]
        self.assertEqual(after[:2], [FARES.files['tests/test_table.py'], FARES.files['fares/__init__.py']])
        self.assertEqual(after[2], FARES.files['fares/table.py'].replace('180 + 70 * zones', '999'))

    def test_an_edit_cannot_grow_a_file_past_the_limit(self):
        """Two edits within the argument limit together pass the file limit: the second is refused, the first stands."""
        grow = edit('fares/tickets.py', 'single + single * 3 // 5', 'x = 1\n' * 650 + 'single + single * 3 // 5')
        more = edit('fares/tickets.py', 'if not returns:', 'y = 2\n' * 650 + 'if not returns:')
        replies = [reply(calls=[grow, more]), reply(calls=[read('fares/tickets.py')]),
                   reply(calls=[read('fares/tickets.py')]), reply('DONE: <files>')]
        reason, ask, _ = self.run_task(replies)
        first = tool_messages(ask.seen, 1)
        self.assertEqual([r.get('error', 'edited') for r in first], ['edited', 'too-long'])
        self.assertEqual(first[0], {'edited': 'fares/tickets.py'})
        # The read is answered twice: the same call again is allowed while nothing changed (up to LOOP_AFTER).
        reads = tool_messages(ask.seen, 3)[-2:]
        text = reads[0]['content']
        self.assertEqual(reads[1]['content'], text)
        self.assertEqual((len(text), text.count('y = 2'), text.count('x = 1')),
                         (len(FARES.files['fares/tickets.py']) + len('x = 1\n') * 650, 0, 650))
        self.assertEqual(reason, 'bad-final')
        self.assertLessEqual(len(text), rw.FILE_CHARS)

    def test_call_arguments_are_typed_and_bounded(self):
        for calls in ([read(1)], [read(None)], [read('a' * 101)], [('search', {'text': 'x' * 201})],
                      [('search', {'text': '   '})], [('run_tests', {'path': 'fares/table.py'})],
                      [edit('fares/table.py', 'fare', 'fare')], [('edit_file', {'path': 'fares/table.py', 'old_text': 'x'})],
                      [('edit_file', {'path': 'fares/table.py', 'old_text': '\ud800', 'new_text': 'x'})],
                      [('read_file', ['fares/table.py'])]):
            with self.subTest(calls=calls):
                self.assertEqual(self.run_task(good(FARES, s0=reply(calls=calls)))[0], 'bad-arguments')
        # A lone surrogate cannot become a file's text: it is refused before anything reaches the sandbox.
        lone = {'path': 'fares/table.py', 'old_text': '\ud800', 'new_text': 'x'}
        with patch.object(sandbox, 'run_isolated', side_effect=AssertionError('launched')):
            self.assertEqual(self.run_task(good(FARES, s0=reply(calls=[('edit_file', lone)])))[0], 'bad-arguments')
        # The same search with a new text is a new call, not a loop.
        self.assertEqual(self.run_task([reply(calls=[('search', {'text': f'zone {n}'})])
                                       for n in range(rw.MAX_TURNS)])[0], 'turn-limit')
        self.assertIsNone(self.run_task(good(FARES))[0])

    def test_a_failing_test_run_is_reported_until_it_passes(self):
        """The model sees every failing test's name, class and place after each run, and nothing once they pass."""
        script = [reply(calls=[TESTS]), reply(calls=FARES.plan[1]), reply(calls=[TESTS]), reply(calls=[TESTS]),
                  reply('DONE: fares/table.py, fares/tickets.py')]
        reason, ask, _ = self.run_task(script)
        self.assertIsNone(reason)
        runs = reports(ask.seen)
        self.assertEqual([(r['ran'], len(r['failed'])) for r in runs], [(7, 4), (7, 0), (7, 0)])
        self.assertTrue(all(row[2] == 'AssertionError' for row in runs[0]['failed'] if 'shortest' not in row[1]))
        # A broken edit is a real failure the next run shows, by name and place.
        broke = edit('fares/table.py', '70 * (zones - 1)', '70 * (zones - 2)')
        script = [reply(calls=FARES.plan[0]), reply(calls=FARES.plan[1]), reply(calls=[broke]), reply(calls=[TESTS]),
                  reply('DONE: fares/table.py, fares/tickets.py')]
        reason, ask, trace = self.run_task(script)
        self.assertEqual((reason, trace[-1][2]), ('tests-failing', 'tests-failing'))
        # Every fare now comes out one zone too cheap: the three table tests and all three ticket tests fail.
        report = reports(ask.seen)[-1]
        self.assertEqual((report['ran'], len(report['failed'])), (7, 6))
        self.assertEqual(sorted(row[1] for row in report['failed']),
                         sorted(['ZoneFareTest.test_one_zone_adult', 'ZoneFareTest.test_reduced_is_half_rounded_down',
                                 'ZoneFareTest.test_three_zones_adult', 'JourneyPriceTest.test_return_ticket',
                                 'JourneyPriceTest.test_reduced_return_for_the_shortest_ride',
                                 'JourneyPriceTest.test_single_ticket']))
        self.assertEqual({row[2] for row in report['failed']}, {'AssertionError'})
        self.assertTrue(all(re.fullmatch(r'tests/test_(?:table|tickets)\.py:[0-9]+', row[3]) for row in report['failed']))

    def test_only_two_languages_exist_and_errors_pass_through(self):
        with self.assertRaises(ValueError):
            rw.run(Script([]), IMAGE, 'de')
        with self.assertRaises(client.ApiError):
            rw.run(Script([]), IMAGE, 'en')

    def test_an_unreadable_sandbox_is_a_setup_failure(self):
        """A sandbox that fails is not the model's failure: it is an ApiError, never a reason slug."""
        files = b'{"fares/table.py": "x", "fares/tickets.py": "y"}'
        for output in (None, b'', b'{"results": 5}', b'[]', b'{"results": [], "files": {}}',
                       b'{"results": [{"content": "' + b'x' * (rw.RESULT_CHARS + 1) + b'"}], "files": ' + files + b'}',
                       b'{"results": [{"timeout": "yes"}], "files": ' + files + b'}',
                       b'{"results": [{"ran": 4, "failed": [["t", 5, "AssertionError", "a.py:1"]}], "files": ' + files + b'}',
                       b'{"results": [{"ran": 4, "failed": [["t", "n", "exec", "a.py:1"]}], "files": ' + files + b'}',
                       b'{"results": [], "files": ' + files + b'}',
                       b'{"results": [{"timeout": true}], "files": ' + files + b', "extra": 1}',
                       b'{"results": [{"timeout": true}], "files": {"fares/table.py": "x"}}'):
            with self.subTest(output=(output or b'')[:60]):
                with patch.object(sandbox, 'run_isolated', return_value=output), self.assertRaises(client.ApiError):
                    rw.run(Script([reply(calls=[TESTS])]), IMAGE, 'en')
        # A timed-out or crashed test run is the model's to read, not a broken experiment.
        for word in ('timeout', 'crashed'):
            with self.subTest(word=word):
                script = Script([reply(calls=[TESTS]), reply('DONE: fares/table.py, fares/tickets.py')])
                shaped = b'{"results": [{"' + word.encode() + b'": true}], "files": ' + files + b'}'
                grade = b'{"tests": {"' + word.encode() + b'": true}, "probes": [[1]]}'
                with patch.object(sandbox, 'run_isolated', side_effect=[shaped, grade]):
                    reason = rw.run(script, IMAGE, 'en', trace=[])
                self.assertEqual(json.loads(script.seen[1][0][-1]['content']), {'error': word})
                self.assertEqual(reason, 'tests-failing')

    def test_nothing_of_the_reply_is_in_the_trace(self):
        reason, ask, trace = self.run_task(good(BAKERY, s2=reply(' private words ')), 'ru')
        self.assertEqual(reason, 'no-call')
        self.assertEqual(trace, [(0, ['read_file', 'read_file', 'run_tests'], None),
                                 (1, ['edit_file', 'edit_file', 'edit_file'], None), (2, [], 'no-call')])
        self.assertNotIn('private', json.dumps(trace))
        # The Russian order goes to the model word for word; the Russian task is graded on the bakery rules.
        self.assertEqual(ask.seen[0][0][0]['content'], BAKERY.issue)
        first = reports(ask.seen)[0]
        # In the broken bakery the extra batch in schedule.py hides the batches.py bug for one visible case:
        # three of the seven visible tests fail.
        self.assertEqual((first['ran'], len(first['failed'])), (7, 3))
        self.assertEqual(sorted(row[1] for row in first['failed']),
                         sorted(['BatchesTest.test_a_batch_that_is_not_full_still_counts',
                                 'ScheduleTest.test_full_batches_only', 'ScheduleTest.test_nothing_to_bake']))
        self.assertEqual({row[2] for row in first['failed']}, {'AssertionError'})
        # A failed assertion is placed at the test's own line: the call that gave the wrong value.
        self.assertEqual(sorted(row[3] for row in first['failed']),
                         sorted(['tests/test_batches.py:8', 'tests/test_schedule.py:11', 'tests/test_schedule.py:14']))


class ReferencesTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sandbox, 'run_isolated', side_effect=local_sandbox))

    def test_both_reference_fixes_pass_and_every_broken_fixture_is_rejected(self):
        rw.check_references(IMAGE)                                            # the frozen fixtures are sound
        # Each task is checked by four grades and one reference conversation, every one in the sandbox.
        with patch.object(sandbox, 'run_isolated', side_effect=local_sandbox) as run:
            rw.check_references(IMAGE)
            self.assertEqual(run.call_count, 2 * (4 + 3 + 1))            # 4 grades; 3 tool turns and 1 grade
            jobs = [json.loads(c.args[1]) for c in run.call_args_list]
            self.assertTrue(all(c.kwargs['program'] == rw.WORKER for c in run.call_args_list))
            self.assertEqual(sum('probes' in job for job in jobs), 2 * 5)  # the probes travel with every grade
            # Four grades, then the conversation's one grade: the fares probes first, then the bakery ones.
            self.assertEqual([len(job['probes']) for job in jobs if 'probes' in job], [22] * 5 + [17] * 5)
            self.assertEqual([job['mode'] for job in jobs], (['grade'] * 4 + ['tools'] * 3 + ['grade']) * 2)
            self.assertTrue(all(job['base'] == rw.SANDBOX_BASE and job['budget'] == rw.JOB_SECONDS for job in jobs))
            # No host path, credential or answer is in a payload: a job carries the files, the tests and the probes.
            self.assertEqual({k for job in jobs for k in job},
                             {'base', 'budget', 'file_chars', 'test_seconds', 'files', 'mode', 'tests', 'probes',
                              'calls', 'editable'})
            self.assertNotIn(str(Path.home()), json.dumps(jobs))
            # The expected answers are never in a payload: the sandbox gets the probes, the host keeps the answers.
            self.assertTrue(all('expected' not in job for job in jobs))
            self.assertNotIn(json.dumps(FARES.expected), json.dumps(jobs))
            self.assertNotIn(json.dumps(BAKERY.expected), json.dumps(jobs))

    def test_a_broken_fixture_stops_before_any_reply_is_sent(self):
        task = rw.TASKS['en']
        with patch.object(rw, 'TASKS', {**rw.TASKS, 'en': task.__class__(
                **{**task.__dict__, 'fix': {**task.fix, 'fares/table.py': FARES.files['fares/table.py']}})}):
            with self.assertRaisesRegex(client.ApiError, 'reference repair fails'):
                rw.check_references(IMAGE)

    def test_a_fixture_whose_broken_repository_already_passes_is_refused(self):
        task = rw.TASKS['ru']
        with patch.object(rw, 'TASKS', {**rw.TASKS, 'ru': task.__class__(
                **{**task.__dict__, 'files': {**task.files, **task.fix}})}):
            with self.assertRaisesRegex(client.ApiError, 'broken repository passes'):
                rw.check_references(IMAGE)
        # A repair that leaves a probe wrong while the visible tests pass is not a reference.
        task = rw.TASKS['en']
        with patch.object(rw, 'TASKS', {**rw.TASKS, 'en': task.__class__(
                **{**task.__dict__, 'expected': (*task.expected[:-1], 0)})}):
            with self.assertRaisesRegex(client.ApiError, 'reference repair fails'):
                rw.check_references(IMAGE)

    def test_a_fixture_that_one_file_alone_repairs_is_refused(self):
        """A task whose bug sits in one file only is not a multi-file task: both halves are needed."""
        task = rw.TASKS['en']
        with patch.object(rw, 'TASKS', {**rw.TASKS, 'en': task.__class__(
                **{**task.__dict__, 'files': {**task.files, 'fares/tickets.py': task.fix['fares/tickets.py']}})}):
            with self.assertRaisesRegex(client.ApiError, 'a repair of fares/table.py alone passes'):
                rw.check_references(IMAGE)
        task = rw.TASKS['ru']
        with patch.object(rw, 'TASKS', {**rw.TASKS, 'ru': task.__class__(
                **{**task.__dict__, 'files': {**task.files, 'bakery/batches.py': task.fix['bakery/batches.py']}})}):
            with self.assertRaisesRegex(client.ApiError, 'a repair of bakery/schedule.py alone passes'):
                rw.check_references(IMAGE)

    def test_a_tag_or_an_invalid_image_never_reaches_the_sandbox_program(self):
        """The image check is code_sandbox's own: a tag is refused by the real run_isolated, before Docker is asked."""
        with patch.object(sandbox, 'run_isolated', REAL_RUN_ISOLATED), \
                patch.object(sandbox.subprocess, 'run') as docker, patch.object(sandbox.subprocess, 'Popen') as popen:
            for tag in ('python:3.12', 'sha256:abc', IMAGE[:-1], '', IMAGE.upper()):
                with self.subTest(tag=tag), self.assertRaisesRegex(client.ApiError, 'immutable local sandbox image ID'):
                    rw.check_references(tag)
            docker.assert_not_called()
            popen.assert_not_called()


if __name__ == '__main__':
    unittest.main()
