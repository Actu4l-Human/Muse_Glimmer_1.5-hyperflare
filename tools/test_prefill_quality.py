import contextlib
import copy
import hashlib
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import client
import prefill_quality as pq
import quality_cases as qc

CASES = qc.build_cases()
BY_ID = {c.id: c for c in CASES}


def reply(content='', calls=(), finish='stop', prompt=1000, completion=20, cached=0, drafts=True, sha='aa'):
    r = client.Reply()
    r.content, r.finish_reason = content, finish
    r.tool_calls = [{'id': 'x', 'name': n, 'arguments': a} for n, a in calls]
    r.usage = {'prompt_tokens': prompt, 'completion_tokens': completion,
               'prompt_tokens_details': {'cached_tokens': cached}}
    r.tensorfold = {'token_sha': sha, 'drafts': drafts, 'sampling': 'greedy'}
    return r


def reference_reply(case):
    content, calls = case.reference
    return reply(content, [(c['name'], c['arguments']) for c in calls], finish='tool_calls' if calls else 'stop')


class SuiteTest(unittest.TestCase):
    def test_every_category_has_two_independent_cases_and_requests_are_reproducible(self):
        pq.check_suite(CASES)
        again = qc.build_cases()
        self.assertEqual([pq.sha(pq.request_body(c)) for c in CASES], [pq.sha(pq.request_body(c)) for c in again])
        self.assertEqual(len({pq.sha(pq.request_body(c)) for c in CASES}), len(CASES))

    def test_ledger_sweep_moves_the_same_facts_and_uses_only_a_shape_constraint(self):
        sweep = qc.ledger_design()
        cases = qc.json_pairs(sweep)
        facts = {}
        for (name, dims), first, second in zip(sweep.items(), cases[::2], cases[1::2], strict=True):
            plain, guided = sorted((first, second), key=lambda c: c.category)
            self.assertEqual(plain.id, name + '-prompt')
            self.assertEqual(guided.id, name + '-schema')
            direct, constrained = pq.request_body(plain), pq.request_body(guided)
            schema = constrained.pop('response_format')['json_schema']['schema']
            self.assertEqual(schema['properties'], {'top': {'type': 'string'}, 'total': {'type': 'integer'}})
            self.assertEqual(direct, constrained)
            body = plain.messages[0]['content']
            reports = list(re.finditer(r'Depot ([A-Z]+) received (\d+) pallets\.', body))
            self.assertEqual(len(reports), dims['reports'])
            readings = {m[1]: int(m[2]) for m in reports}
            key = (dims['seed'], dims['reports'])
            self.assertEqual(facts.setdefault(key, readings), readings)
            for report in reports:
                self.assertAlmostEqual(report.start() / len(body), dims['depth_pct'] / 100, delta=.08)
            want = {'top': max(readings, key=readings.get), 'total': sum(readings.values())}
            self.assertEqual(pq.classify(guided, reply(json.dumps(want))), ('pass', None))
            for change, reason in (({'total': True}, 'wrong-total'), ({'top': 'OTHER'}, 'wrong-top'),
                                   ({'top': None, 'total': 0}, 'wrong-both'), ({'extra': True}, 'wrong-value')):
                self.assertEqual(pq.classify(guided, reply(json.dumps(want | change))), ('fail', reason))
        self.assertEqual(len({tuple(v.items()) for v in facts.values()}), len(facts))

    def test_graders_accept_their_correct_reply(self):
        for case in CASES:
            with self.subTest(case=case.id):
                self.assertEqual(pq.classify(case, reference_reply(case)), ('pass', None))

    def test_long_cases_hold_the_sizes_they_claim(self):
        sizes = {c.id: len(c.messages[0]['content']) for c in CASES if c.category == 'long-context'}
        self.assertGreater(sizes['ledger-64k'], 3.5 * sizes['ledger-16k'])
        self.assertGreater(sizes['format-64k'], 3.5 * sizes['format-16k'])

    def test_a_fact_is_found_nowhere_else_in_the_text(self):
        text = BY_ID['ledger-16k'].messages[0]['content']
        self.assertEqual(text.count('Depot '), 6 + 1)               # six reports and the question's own form text


class GraderTest(unittest.TestCase):
    def grade(self, case_id, content='', calls=()):
        r = reply(content, [(n, a) for n, a in calls], finish='tool_calls' if calls else 'stop')
        return pq.classify(BY_ID[case_id], r)

    def test_json_is_typed_and_strict(self):
        good = BY_ID['json-invoice'].reference[0]
        want = json.loads(good)
        for text, expected in (
            (good, ('pass', None)),
            ('```json\n' + good + '\n```', ('fail', 'bad-json')),
            ('Here you go: ' + good, ('fail', 'bad-json')),
            (good.replace('{', '{"id": "x", ', 1), ('fail', 'bad-json')),                 # duplicate key
            (json.dumps(want | {'paid': 1}), ('fail', 'wrong-value')),                    # integer for a boolean
            (json.dumps(want | {'items': [dict(want['items'][0], qty=want['items'][0]['qty'] + 0.5)]
                                + want['items'][1:]}), ('fail', 'wrong-value')),
            (json.dumps(want | {'extra': 1}), ('fail', 'wrong-value')),
            (json.dumps(want | {'due_day': 'none'}), ('fail', 'wrong-value')),
            (good.replace('"paid"', 'NaN, "paid"', 1), ('fail', 'bad-json')),
        ):
            with self.subTest(text=text[:60]):
                self.assertEqual(self.grade('json-invoice', text), expected)

    def test_integers_must_be_integers_and_numbers_may_be_floats(self):
        want = {'value': 12.5, 'from_unit': 'kilometres', 'to_unit': 'miles'}
        for arguments, expected in (
            (json.dumps(want), ('pass', None)),
            (json.dumps(want | {'value': '12.5'}), ('fail', 'wrong-value')),
            ('{"value": 12.5', ('fail', 'bad-json')),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.grade('tool-convert-units', '', [('convert_units', arguments)]), expected)
        event = json.loads(BY_ID['tool-create-event'].reference[1][0]['arguments'])
        self.assertEqual(self.grade('tool-create-event', '', [('create_event', json.dumps(event | {'day': 17.0}))]),
                         ('fail', 'wrong-value'))
        self.assertEqual(self.grade('tool-create-event', '', [('create_event', json.dumps(event | {'all_day': 'false'}))]),
                         ('fail', 'wrong-value'))

    def test_tool_calls_need_exactly_the_right_call(self):
        arguments = BY_ID['tool-create-event'].reference[1][0]['arguments']
        for content, calls, expected in (
            ('text only', [], ('fail', 'no-tool-call')),
            ('', [('cancel_event', '{"event_id": 1}')], ('fail', 'wrong-tool')),
            ('', [('create_event', arguments)] * 2, ('fail', 'extra-tool-calls')),
        ):
            self.assertEqual(self.grade('tool-create-event', content, calls), expected)

    def test_final_answer_line(self):
        case = 'math-trip-cost'
        total = BY_ID[case].reference[0].rsplit(' ', 1)[1]
        for text, expected in (
            (f'work\nANSWER: {total}', ('pass', None)),
            (f'work\n**ANSWER: {total}**', ('pass', None)),
            (f'work\nANSWER: {int(total) + 1}', ('fail', 'wrong-value')),
            (f'ANSWER: {total}\nI am sure.', ('fail', 'no-answer')),
            (f'the total is {total}', ('fail', 'no-answer')),
            ('ANSWER: about ten', ('fail', 'bad-format')),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.grade(case, text), expected)

    def test_long_context_formats(self):
        reference = BY_ID['format-16k'].reference[0]
        lines = reference.splitlines()
        for text, expected in (
            (reference, ('pass', None)),
            ('\n'.join(reversed(lines)), ('fail', 'wrong-value')),
            ('Sure:\n' + reference, ('fail', 'bad-format')),
            ('\n'.join(lines[:-1]), ('fail', 'bad-format')),
            (reference.replace(' = ', ': ', 1), ('fail', 'bad-format')),
        ):
            with self.subTest(text=text[:30]):
                self.assertEqual(self.grade('format-16k', text), expected)

    def test_unfinished_replies_are_incomplete_not_wrong(self):
        case = BY_ID['json-invoice']
        good = case.reference[0]
        for r, expected in (
            (reply(good, finish='length'), ('incomplete', 'truncated')),
            (reply('  ', finish='stop'), ('incomplete', 'empty')),
            (reply('ab' * 20, finish='stop'), ('incomplete', 'degenerate')),
            (reply(good, finish='content_filter'), ('incomplete', 'unexpected-finish')),
        ):
            self.assertEqual(pq.classify(case, r), expected)


class SelectSandboxTest(unittest.TestCase):
    DDL = 'CREATE TABLE t (a INTEGER, b TEXT);'
    ROWS = {'t': [(1, 'x'), (2, 'y'), (3, 'z')]}

    def run_sql(self, sql):
        return qc.run_select(self.DDL, self.ROWS, sql)

    def test_plain_selects_run(self):
        self.assertEqual(self.run_sql('SELECT SUM(a), UPPER(MAX(b)) FROM t'), [(6, 'Z')])
        self.assertEqual(self.run_sql('WITH s AS (SELECT a FROM t WHERE a > 1) SELECT COUNT(*) FROM s'), [(2,)])
        self.assertEqual(self.run_sql('SELECT a, ROW_NUMBER() OVER (ORDER BY a DESC) FROM t')[0], (3, 1))

    def test_nothing_that_writes_reads_files_or_leaks_the_schema_runs(self):
        for sql in (
            'DELETE FROM t', 'DROP TABLE t', "INSERT INTO t VALUES (9, 'q')", 'CREATE TABLE u (a)',
            "ATTACH DATABASE '/tmp/pq-escape.db' AS e", 'PRAGMA table_info(t)', 'PRAGMA query_only = OFF',
            "SELECT load_extension('x')", 'SELECT random()', "SELECT readfile('/etc/passwd')",
            'SELECT name FROM sqlite_master', 'SELECT * FROM pragma_table_info("t")',
            'SELECT sqlite_version()', "SELECT printf('%s', a) FROM t",
            'SELECT 1 FROM t; DELETE FROM t', 'VACUUM', 'ANALYZE', 'REINDEX', 'BEGIN', 'SELECT * FROM u',
        ):
            with self.subTest(sql=sql):
                self.assertIsInstance(self.run_sql(sql), str)
        self.assertEqual(self.run_sql('DELETE FROM t'), 'sql-rejected')

    def test_runaway_statements_are_stopped(self):
        loop = 'WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT MAX(x) FROM c'
        self.assertEqual(self.run_sql(loop), 'sql-limit')
        self.assertEqual(self.run_sql('SELECT x FROM (' + 'SELECT 1 AS x UNION ALL ' * 6 + 'SELECT 2)'), 'sql-error')
        flood = 'WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5000) SELECT x FROM c'
        self.assertEqual(self.run_sql(flood), 'sql-limit')
        self.assertEqual(self.run_sql('SELECT ' + '1+' * 5000 + '1'), 'sql-rejected')

    def test_fences_and_trailing_semicolon_are_the_only_decoration(self):
        self.assertEqual(qc.sql_text('```sql\nSELECT 1;\n```'), 'SELECT 1')
        self.assertEqual(qc.sql_text('SELECT 1 ;'), 'SELECT 1')
        self.assertEqual(self.run_sql(qc.sql_text('preamble\n```sql\nSELECT 1;\n```')), 'sql-rejected')
        case = BY_ID['sql-region-totals']
        self.assertEqual(pq.classify(case, reply('Here: ' + case.reference[0])), ('fail', 'sql-rejected'))

    def test_wrong_result_sets_fail(self):
        case = BY_ID['sql-region-totals']
        self.assertEqual(pq.classify(case, reply(case.reference[0].replace('DESC', 'ASC', 1))), ('fail', 'wrong-rows'))
        self.assertEqual(pq.classify(case, reply('SELECT regionx FROM customers')), ('fail', 'sql-error'))
        self.assertEqual(pq.classify(case, reply('SELECT region, 1 FROM customers')), ('fail', 'wrong-rows'))
        self.assertEqual(pq.classify(case, reply('PRAGMA user_version')), ('fail', 'sql-rejected'))


def fake_server(per_case=None):
    """client.chat answering each case by its request: its reference by default, or per_case[id](case, request)."""
    per_case = per_case or {}
    by_prompt = {json.dumps(c.messages, sort_keys=True): c for c in CASES}

    def chat(messages, **kw):
        case = by_prompt[json.dumps(messages, sort_keys=True)]
        make = per_case.get(case.id)
        if make is None:
            return reference_reply(case)
        if isinstance(make, Exception):
            raise make
        return make(case)
    return chat


def make_receipt(profile='exact', build='b1', answers=None, tokens=None, **identity):
    tokens = tokens or {}
    answers = answers or {}

    def answer(case):
        base = answers.get(case.id)
        r = reference_reply(case) if base is None else (base(case) if callable(base) else base)
        r.tensorfold['token_sha'] = hashlib.sha256(tokens.get(case.id, case.id).encode()).hexdigest()[:12]
        r.usage['prompt_tokens'] = 1000
        return r

    server = {'model': 'model', 'engine_version': '1.4.2', 'lanes': 1, 'window': 262144} | identity
    args = type('Args', (), {'profile': profile, 'build': build})
    with patch.object(pq.client, 'chat', side_effect=lambda messages, **kw: answer(next(
            c for c in CASES if c.messages == messages))), \
            patch.object(pq.client, 'model_id', return_value='model'), \
            contextlib.redirect_stdout(io.StringIO()):
        rows = pq.run_cases(CASES)
    return pq.build_receipt(args, server, CASES, rows)


def wrong(case):
    return reply('wrong', finish='stop')


class CompareTest(unittest.TestCase):
    def test_reference_cannot_claim_a_pass_with_cache_reuse_or_drafts_disabled(self):
        for key, value in [('cached_tokens', 1), ('drafts', False), ('completion_tokens', 0), ('finish_reason', 'length')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                doc = make_receipt()
                doc['cases'][0][key] = value
                pq.compare(doc, make_receipt('fast'))

    def test_raw_server_fields_are_not_saved_as_counts_or_hashes(self):
        r = reference_reply(CASES[0])
        r.tensorfold['token_sha'] = 'not-a-hash'
        r.finish_reason = 'private-text'
        r.usage['prompt_tokens'] = 'private-text'
        row = pq.row_of(CASES[0], 'a' * 64, r)
        self.assertNotIn('private-text', json.dumps(row))
        self.assertIsNone(row['token_sha'])
        self.assertNotEqual(row['status'], 'pass')

    def test_same_outcomes_with_changed_tokens_is_drift_and_no_regression(self):
        ref = make_receipt('exact')
        fast = make_receipt('fast', tokens={'math-trip-cost': 'other', 'sql-above-manager': 'other'})
        status, report = pq.compare(ref, fast)
        self.assertEqual(status, client.PASS)
        self.assertEqual(report['net'], 0)
        self.assertEqual(report['token_drift']['different_tokens'], 2)
        self.assertEqual(report['token_drift']['same_outcome_different_tokens'], 2)
        self.assertEqual(report['categories']['math-logic']['drift'], 1)
        self.assertEqual(report['categories']['coding']['drift'], 1)

    def test_regressions_and_improvements_are_counted_per_category(self):
        ref = make_receipt('exact', answers={'math-count-exactly-one': wrong, 'zone': None})
        fast = make_receipt('fast', answers={'math-trip-cost': wrong, 'pdf-zone-lookup': wrong, 'pdf-stock-total': wrong})
        status, report = pq.compare(ref, fast)
        self.assertEqual(status, client.FAIL)
        self.assertEqual(report['regressions'], ['math-trip-cost', 'pdf-stock-total', 'pdf-zone-lookup'])
        self.assertEqual(report['improvements'], ['math-count-exactly-one'])
        self.assertEqual(report['net'], -2)
        self.assertEqual(report['categories']['math-logic']['net'], 0)
        self.assertEqual(report['categories']['pdf']['net'], -2)
        self.assertEqual(report['categories']['pdf']['exact_pass'], 2)
        self.assertEqual(report['categories']['pdf']['fast_pass'], 0)

    def test_a_case_both_builds_get_wrong_is_comparable_and_not_a_regression(self):
        ref = make_receipt('exact', answers={'logic-seating': wrong})
        fast = make_receipt('fast', answers={'logic-seating': wrong})
        self.assertEqual(pq.compare(ref, fast)[0], client.PASS)
        self.assertEqual(ref['summary']['fail'], 1)

    def test_an_incomplete_or_errored_case_fails_even_without_a_regression(self):
        ref = make_receipt('exact')
        for answers in ({'json-agenda': lambda c: reply(c.reference[0], finish='length')},
                        {'json-agenda': lambda c: reply(c.reference[0], cached=500)},
                        {'json-agenda': lambda c: reply(c.reference[0], drafts=False)}):
            fast = make_receipt('fast', answers=answers)
            with self.subTest(answers=list(answers.values())):
                status, report = pq.compare(ref, fast)
                self.assertEqual(status, client.FAIL)
                self.assertEqual(report['regressions'], ['json-agenda'])
        self.assertEqual(make_receipt('fast', answers={'json-agenda': lambda c: reply(c.reference[0], cached=500)}
                                      )['cases'][6]['reason'], 'cache-reused')

    def test_missing_token_hash_is_unchecked(self):
        ref = make_receipt('exact')
        fast = make_receipt('fast', answers={'json-agenda': lambda c: reply(c.reference[0], sha=None)})
        fast['cases'][6]['token_sha'] = None
        fast['summary'] = pq.summarize(fast['cases'])
        status, report = pq.compare(ref, fast)
        self.assertEqual((status, report['token_drift']['unknown']), (client.UNCHECKED, ['json-agenda']))

    def test_receipts_of_other_work_are_refused(self):
        ref = make_receipt('exact')
        for label, mutate in (
            ('build', lambda d: d.update(build='b2')),
            ('model', lambda d: d.update(model='other')),
            ('engine_version', lambda d: d.update(engine_version='1.5.0')),
            ('measurement', lambda d: d['measurement'].update(prompt_cache='on')),
            ('suite', lambda d: d.update(suite_version=2)),
            ('grader', lambda d: d.update(grader_sha256='0' * 64)),
            ('run', lambda d: d.update(run_id=ref['run_id'])),
            ('cases', lambda d: (d['cases'].pop(), d.update(membership_sha256=pq.membership(d['cases']),
                                                             summary=pq.summarize(d['cases'])))),
            ('request', lambda d: (d['cases'][0].update(request_sha256='f' * 64),
                                   d.update(membership_sha256=pq.membership(d['cases'])))),
            ('summary', lambda d: d['summary'].update(pass_=1) or d['summary'].update(error=1)),
            ('status', lambda d: d['cases'][0].update(status='pass', reason='wrong-rows')),
            ('profile', lambda d: d.update(profile='exact')),
        ):
            fast = make_receipt('fast')
            mutate(fast)
            with self.subTest(label=label), self.assertRaises(ValueError):
                pq.compare(ref, fast)

    def test_resized_prompt_for_the_same_request_is_refused(self):
        ref = make_receipt('exact')
        fast = copy.deepcopy(make_receipt('fast'))
        fast['cases'][0]['prompt_tokens'] += 1
        with self.assertRaises(ValueError):
            pq.compare(ref, fast)

    def test_the_reference_must_be_exact_and_the_candidate_fast(self):
        a, b = make_receipt('fast'), make_receipt('exact')
        with self.assertRaises(ValueError):
            pq.compare(a, b)


class RunTest(unittest.TestCase):
    def run_main(self, argv, chat, folder, version='1.4.2', lanes=1, window=262144):
        with patch.object(pq.sys, 'argv', ['prefill_quality.py', *argv]), \
                patch.object(pq.client, 'chat', side_effect=chat), \
                patch.object(pq.client, 'model_id', return_value='model'), \
                patch.object(pq.client, 'server_version', return_value=version), \
                patch.object(pq.client, 'load_status', return_value={'lanes': lanes}), \
                patch.object(pq.client, 'load_counts', return_value=(0, 0)), \
                patch.object(pq.client, 'window', return_value=window), \
                patch.object(pq.client, 'get_json', return_value={'prompt_cache_plan': {'budget_bytes': 0}}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            return pq.main(), out.getvalue()

    def test_exact_then_fast_round_trip_writes_no_generated_text(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            exact, fast = d / 'exact.json', d / 'fast.json'
            status, _ = self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(exact)], fake_server(), d)
            self.assertEqual(status, client.PASS)
            wrong_pdf = {'pdf-stock-total': lambda c: reply('{"total": 1}')}
            status, out = self.run_main(['--profile', 'fast', '--build', 'b1', '--receipt', str(fast), '--compare',
                                         str(exact)], fake_server(wrong_pdf), d)
            self.assertEqual(status, client.FAIL)
            self.assertIn('REGRESSED: pdf-stock-total', out)
            doc = json.loads(fast.read_text())
            self.assertEqual(doc['comparison']['regressions'], ['pdf-stock-total'])
            self.assertEqual(doc['comparison']['reference_run_id'], json.loads(exact.read_text())['run_id'])
            text = fast.read_text() + exact.read_text()
            for case in CASES:
                self.assertNotIn(case.reference[0][:20], text) if len(case.reference[0]) > 20 else None
            self.assertNotIn('"total": 1', text)

    def test_json_pairs_change_only_the_format_and_grade_the_values_not_the_grammar(self):
        requests = []
        serve = fake_server()

        def measured(**kwargs):
            requests.append(kwargs)
            r = serve(**kwargs)
            r.seconds = 0.5
            r.speculative = {'drafted': 10, 'accepted': 5}
            if kwargs['messages'] == BY_ID['json-invoice'].messages:
                if 'response_format' in kwargs:
                    # Syntactically valid and correctly typed is not the same as the right invoice.
                    r.content = json.dumps(json.loads(r.content) | {'customer': 'NOT-THE-CUSTOMER'})
                    r.speculative = {'drafted': 30, 'accepted': 0}
                else:
                    r.content = '```json\n' + r.content + '\n```'
            return r

        with tempfile.TemporaryDirectory() as d:
            exact, fast = Path(d) / 'exact.json', Path(d) / 'fast.json'
            base = ['--build', 'b1', '--max-tokens', '4096']
            cmd = base + ['--json-pairs', '--profile', 'exact', '--receipt', str(exact)]
            self.assertEqual(self.run_main(cmd, measured, d)[0], client.PASS)
            rows = json.loads(exact.read_text())
            self.assertNotIn('NOT-THE-CUSTOMER', exact.read_text())
            for case in CASES:
                if case.tools or not case.reference[0].startswith(('{', '[')):
                    continue
                pair = [q.copy() for q in requests if q['messages'] == case.messages]
                self.assertEqual(len(pair), 2, case.id)
                direct, guided = sorted(pair, key=lambda q: 'response_format' in q)
                fmt = guided.pop('response_format')
                self.assertEqual(direct, guided)
                self.assertEqual(fmt['type'], 'json_schema')
                self.assertEqual(fmt['json_schema']['schema']['type'],
                                 'array' if case.id == 'image-blocks-16k' else 'object')
                self.assertNotIn('Marta Quill', json.dumps(fmt))
            groups = rows['summary']['formats']
            self.assertEqual(groups['prompt']['valid_json'], 7)
            self.assertEqual(groups['schema']['valid_json'], 8)
            self.assertEqual(groups['schema']['correct'], 7)
            self.assertEqual(groups['schema']['accepted'], 35)
            self.assertEqual(groups['schema']['drafted'], 100)
            self.assertEqual(groups['schema']['wall_s'], 4)
            self.assertEqual(groups['schema']['completion_tokens'], 160)
            compare = base + ['--profile', 'fast', '--receipt', str(fast), '--compare', str(exact)]
            with self.assertRaises(client.ApiError):
                self.run_main(compare, measured, d)  # never silently compare paired and unconstrained suites
            self.assertEqual(self.run_main(compare + ['--json-pairs'], measured, d)[0], client.PASS)
            self.assertEqual(json.loads(fast.read_text())['comparison']['regressions'], [])

    def test_ledger_sweep_distinguishes_parsing_from_sum_errors_and_tracks_regressions(self):
        tiny = dict(list(qc.ledger_design().items())[:2])
        answers = {c.messages[0]['content']: c.reference[0] for c in qc.json_pairs(tiny)}

        def measured(messages, **kw):
            reference = json.loads(answers[messages[0]['content']])
            if 'response_format' not in kw:
                reference['total'] += 1
            r = reply(json.dumps(reference))
            r.seconds = .25
            r.speculative = {'accepted': 2, 'drafted': 4}
            return r

        with tempfile.TemporaryDirectory() as d, patch.object(qc, 'ledger_design', return_value=tiny):
            exact, fast = Path(d) / 'exact.json', Path(d) / 'fast.json'
            opts = ['--ledger-sweep', '--build', 'b1', '--max-tokens', '4096']
            status, _ = self.run_main(opts + ['--profile', 'exact', '--receipt', str(exact)], measured, d)
            self.assertEqual(status, client.PASS)
            doc = json.loads(exact.read_text())
            self.assertEqual(doc['measurement']['ledger_sweep'], tiny)
            self.assertEqual(doc['summary']['formats']['prompt']['valid_json'], 2)
            self.assertEqual(doc['summary']['formats']['prompt']['correct'], 0)

            def regressed(**kw):
                r = measured(**kw)
                r.content = 'not JSON'
                return r

            status, _ = self.run_main(opts + ['--profile', 'fast', '--compare', str(exact), '--receipt', str(fast)],
                                      regressed, d)
            self.assertEqual(status, client.FAIL)
            self.assertEqual(json.loads(fast.read_text())['comparison']['regressions'], [k + '-schema' for k in tiny])

    def test_json_pairs_reject_impossible_counts_and_do_not_guess_missing_evidence(self):
        for counts, status in (({}, client.UNCHECKED), ({'drafted': 1, 'accepted': 2}, client.FAIL)):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as d:
                def answer(case):
                    r = reference_reply(case)
                    r.seconds, r.speculative = 1, counts
                    return r

                cmd = ['--json-pairs', '--build', 'b1', '--profile', 'exact', '--receipt', str(Path(d) / 'r.json')]
                self.assertEqual(self.run_main(cmd, fake_server({c.id: answer for c in CASES}), d)[0], status)

    def test_server_failure_is_an_error_row_and_exits_1(self):
        with tempfile.TemporaryDirectory() as d:
            receipt = Path(d) / 'r.json'
            status, _ = self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(receipt)],
                                      fake_server({'math-trip-cost': client.ApiError('HTTP 500: boom')}), d)
            self.assertEqual(status, client.FAIL)
            rows = {r['id']: r for r in json.loads(receipt.read_text())['cases']}
            self.assertEqual((rows['math-trip-cost']['status'], rows['math-trip-cost']['reason']),
                             ('error', 'request-failed'))
            self.assertEqual(rows['math-count-exactly-one']['status'], 'pass')

    def test_telemetry_missing_is_unchecked(self):
        with tempfile.TemporaryDirectory() as d:
            def no_hash(case):
                r = reference_reply(case)
                r.tensorfold = {}
                return r
            status, _ = self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(Path(d) / 'r.json')],
                                      fake_server({'json-agenda': no_hash}), d)
            self.assertEqual(status, client.UNCHECKED)

    def test_a_server_that_is_not_one_stream_at_256k_cannot_run(self):
        with tempfile.TemporaryDirectory() as d:
            for kw in ({'lanes': 8}, {'window': 65536}):
                with self.subTest(kw=kw), self.assertRaises(client.ApiError):
                    self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(Path(d) / 'r.json')],
                                  fake_server(), d, **kw)

    def test_comparison_refuses_a_reference_from_other_work_before_asking_the_server(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            exact = d / 'exact.json'
            self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(exact)], fake_server(), d)
            doc = json.loads(exact.read_text())
            doc['cases'][0]['request_sha256'] = 'e' * 64
            doc['membership_sha256'] = pq.membership(doc['cases'])
            exact.write_text(json.dumps(doc))
            asked = []
            with self.assertRaises(client.ApiError):
                self.run_main(['--profile', 'fast', '--build', 'b1', '--receipt', str(d / 'f.json'), '--compare',
                               str(exact)], lambda *a, **k: asked.append(1), d)
            self.assertEqual(asked, [])

    def test_uniform_reply_budget_is_sent_and_cannot_be_mixed_with_case_limits(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            limits = []
            answer = fake_server()

            def measured(**kwargs):
                limits.append(kwargs['max_tokens'])
                return answer(**kwargs)

            cmd = ['--profile', 'exact', '--build', 'b1', '--receipt', str(d / 'exact.json'), '--max-tokens', '4096']
            self.assertEqual(self.run_main(cmd, measured, d)[0], client.PASS)
            self.assertEqual(limits, [4096] * len(CASES))
            pair = ['--profile', 'fast', '--build', 'b1', '--compare', str(d / 'exact.json'),
                    '--receipt', str(d / 'fast.json')]
            with self.assertRaises(client.ApiError):
                self.run_main(pair, measured, d)
            self.assertEqual(self.run_main(pair + ['--max-tokens', '4096'], measured, d)[0], client.PASS)
            self.assertEqual(len(limits), 2 * len(CASES))

    def test_a_different_build_label_is_refused_before_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            exact = d / 'exact.json'
            self.run_main(['--profile', 'exact', '--build', 'b1', '--receipt', str(exact)], fake_server(), d)
            with self.assertRaises(client.ApiError):
                self.run_main(['--profile', 'fast', '--build', 'b2', '--receipt', str(d / 'f.json'), '--compare',
                               str(exact)], fake_server(), d)
            self.assertFalse((d / 'f.json').exists())

    def test_cli_pairing_rules(self):
        for argv in (['--profile', 'fast', '--build', 'b', '--receipt', 'x'],
                     ['--profile', 'exact', '--build', 'b', '--receipt', 'x', '--compare', 'y'],
                     ['--profile', 'fast', '--build', 'b', '--receipt', 'x', '--compare', 'x']):
            with self.subTest(argv=argv), patch.object(pq.sys, 'argv', ['p', *argv]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                pq.main()
            self.assertEqual(raised.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
