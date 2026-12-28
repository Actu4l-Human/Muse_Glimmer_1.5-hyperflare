from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import client
import qualification as q
import qualification_cases as cases
import quality_cases as qc
import quality_lab


def answer(text, finish='stop'):
    r = client.Reply()
    r.content, r.finish_reason = text, finish
    return r


def math_case(number):
    return qc.Case(f'answer-{number}', 'math-500', [{'role': 'user', 'content': f'answer {number}'}], 50, None,
                   qc.integer_answer(19), ('ANSWER: 19', []))


class EvidenceTest(unittest.TestCase):
    def test_failures_and_extra_calls_cost_wall_time_not_a_sum_of_parallel_intervals(self):
        call = dict(output=40, cached=0, prompt=100, wall_s=6.0)
        one = dict(correct=True,reason=None,elapsed_s=10.,requests=[call, call])
        two = dict(correct=False,reason='truncated',elapsed_s=20.,requests=[call])
        stats=q.stats([one,two])
        self.assertEqual(stats['correct_per_minute'],2.)
        self.assertEqual(stats['tokens_per_correct'],120)
        self.assertEqual(stats['p95_s'],20.)
        self.assertIsNone(q.stats([two])['tokens_per_correct'])

    def test_public_examples_and_hidden_assertions_have_different_consumers(self):
        def grade(text, calls):
            return 'wrong-code'
        case = qc.Case('fake','coding',[{'role':'user','content':'return a function'}],256,None,grade,('hidden',[]))
        probe = cases.Probe('f', [[1]], [3])
        r = client.Reply();r.content='def f(x): return 3';r.finish_reason='stop'
        sent=[]
        def ask(trial, messages, **kw):
            sent.append(str(messages));trial.requests.append({'prompt':10, 'output':10,'wall_s':.5,'cached':0})
            return r
        with patch.object(quality_lab.Trial,'ask',ask),patch('code_sandbox.diagnostic',return_value=None):
            row=q.measure(case,probe,'assisted',None,'sha256:'+'1'*64,2050)
        self.assertEqual(row['reason'],'wrong-code')
        self.assertFalse(row['correct'])
        self.assertEqual(len(sent),1)
        self.assertNotIn('hidden',str(sent))
        self.assertNotIn('return 3',str(row))

    def test_truncation_is_charged_even_when_another_candidate_passes(self):
        case=qc.Case('answer','coding',[{'role':'user','content':'answer'}],50,None,lambda text,calls: None,('',[]))
        def ask(trial,messages,**opts):
            trial.requests.append({'finish':'length' if trial.seed is None else 'stop'})
            if trial.seed is None:
                raise quality_lab.Truncated
            r=client.Reply();r.content='def f(x): return 5';r.finish_reason='stop';return r
        with patch.object(quality_lab.Trial,'ask',ask),patch('code_sandbox.diagnostic',return_value=None):
            row=q.measure(case,cases.Probe('f',[[4]],[5]),'best-2',None,'sha256:'+'1'*64,2050)
        self.assertTrue(row['correct'])
        self.assertEqual({r['finish'] for r in row['requests']}, {'stop','length'})

    def test_out_of_order_fanout_keeps_every_request_in_proposal_order(self):
        # The first request starts last and the third truncates. All four still cost tokens.
        others = threading.Barrier(4, timeout=5)
        original = quality_lab.Trial.__init__

        def begin(trial, profile, seed, **opts):
            if seed is None:
                others.wait()
            original(trial, profile, seed, **opts)

        def ask(trial, messages, **opts):
            if trial.seed is not None:
                others.wait()
            trial.requests.append({'seed': qc.SEED if trial.seed is None else trial.seed,
                                   'mode': trial.mode, 'output': 10, 'finish': 'length' if trial.seed == 2 else 'stop'})
            if trial.seed == 2:
                raise quality_lab.Truncated
            return answer('ANSWER: 19')

        with patch.object(quality_lab.Trial, '__init__', begin), patch.object(quality_lab.Trial, 'ask', ask):
            row = q.measure(math_case(0), None, 'best-4', None, None, 2050)
        self.assertTrue(row['correct'])
        self.assertEqual(row['strategy'], 'mixed')
        self.assertEqual([(r['ordinal'], r['seed'], r['mode'], r['finish']) for r in row['requests']],
                         [(0, qc.SEED, 'greedy', 'stop'), (1, 1, 'sampled', 'stop'),
                          (2, 2, 'sampled', 'length'), (3, 3, 'sampled', 'stop')])
        self.assertEqual(row['rounds'][0]['selected'], 0)
        self.assertNotIn('ANSWER', json.dumps(row))

    def test_corrective_attempts_share_a_seed_but_keep_distinct_costs(self):
        def ask(trial, messages, **opts):
            trial.requests.append({'seed': trial.seed, 'mode': trial.mode, 'output': 1, 'profile': trial.profile})
            return answer('ANSWER: 19')

        with patch.object(quality_lab.Trial, 'ask', ask), \
                patch('code_sandbox.diagnostic', side_effect=['assertion-1', 'assertion-1', None]):
            row = q.measure(math_case(0), cases.Probe('f', [[1]], [2]), 'assisted', 4321, 'sha256:' + '1' * 64, 2050)
        self.assertTrue(row['correct'])
        self.assertEqual([(r['attempt'], r['ordinal'], r['profile']) for r in row['requests']],
                         [(0, 0, 'instant'), (1, 0, 'balanced'), (2, 0, 'extended')])
        self.assertEqual((row['strategy'], sum(r['output'] for r in row['requests'])), ('sampled', 3))
        self.assertEqual([r['selected'] for r in row['rounds']], [None, None, 0])


class VerdictTest(unittest.TestCase):
    def test_greedy_only_is_refused_for_multi_proposal_methods_before_network(self):
        for method in ('best-2', 'best-4'):
            with patch.object(client, 'settled_load', side_effect=AssertionError('network')), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                q.main(['math', '--build', '1' * 12, '--receipt', 'x.json', '--lanes', '4',
                        '--methods', method, '--greedy-only'])
            self.assertEqual(stopped.exception.code, 2)

    def test_late_ledger_reading_does_not_reach_either_batch(self):
        for fail in (False, True):
            monitor = q.LaneSamples()
            monitor.begin()
            started, release = threading.Event(), threading.Event()

            def load(timeout):
                started.set()
                release.wait(5)
                if fail:
                    raise client.ApiError('late reading')
                return {'running': 2, 'waiting': 0}

            with self.subTest(fail=fail), patch.object(client, 'load_status', side_effect=load), ThreadPoolExecutor(1) as pool:
                worker = pool.submit(monitor.sample)
                try:
                    self.assertTrue(started.wait(5))
                    closed = monitor.close()
                    monitor.begin()
                finally:
                    release.set()
                worker.result(timeout=5)
            for batch in (closed, monitor.close()):
                self.assertEqual((batch['samples'], batch['read_errors']), (0, 0))

    def test_lane_verdict_and_receipt_agree_for_each_batch(self):
        # Trigger samples from the fake task itself instead of racing the periodic timer.
        error = client.ApiError('/v1/load answered HTTP 500: private-marker')
        missing = {'lanes': 4}
        for readings, status, code, sampled, proved, errors in (
                (((2,), (2,)), 'pass', client.PASS, 2, 2, 0),
                (((2,), ()), 'unchecked', client.UNCHECKED, 1, 1, 0),
                (((2,), (1,)), 'unchecked', client.UNCHECKED, 2, 1, 0),
                (((0,), (0,)), 'unchecked', client.UNCHECKED, 2, 0, 0),
                (((2,), (5,)), 'fail', client.FAIL, 2, 1, 0),
                (((error,), (missing,)), 'unchecked', client.UNCHECKED, 0, 0, 2),
                (((2,), (error,)), 'unchecked', client.UNCHECKED, 1, 1, 1),
                (((error, 2), (2, missing)), 'pass', client.PASS, 2, 2, 2),
                (((error,), (5,)), 'fail', client.FAIL, 1, 0, 1)):
            monitor = q.LaneSamples()

            def measure(case, probe, method, seed, image, reserve):
                events = [{'running': n, 'waiting': 0} if type(n) is int else n for n in readings[int(case.id[-1])]]
                with patch.object(client, 'load_status', side_effect=events):
                    for _ in events:
                        monitor.sample()
                call = dict(output=1, prompt=5, cached=0, reasoning=0, wall_s=.1, mode='sampled')
                return dict(method=method, seed=seed, requests=[call], correct=True, reason=None, elapsed_s=.1)

            with self.subTest(readings=readings), tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as out:
                path = Path(folder) / 'trial.json'
                with patch.object(q, 'fixtures', return_value=[(math_case(i), None) for i in range(2)]), \
                        patch.object(q, 'measure', measure), patch.object(q, 'memory', return_value=100.), \
                        patch.object(q, 'LaneSamples', return_value=monitor), patch.object(q, 'LANE_SAMPLE_S', 60), \
                        patch.object(client, 'settled_load', return_value={'lanes': 4, 'running': 0, 'waiting': 0}), \
                        patch.object(client, 'window', return_value=262144), patch.object(client, 'model_id', return_value='m'), \
                        patch.object(client, 'server_version', return_value='v'), patch.object(q.cache_parity, 'funded', return_value=0), \
                        patch.object(q.lab, 'check_reserve'):
                    result = q.main(['math', '--build', '1' * 12, '--lanes', '4', '--methods', 'best-2', '--receipt', str(path)])
                doc = json.loads(path.read_text())
                self.assertEqual((result, doc['status']), (code, status))
                evidence = doc['lanes_evidence']['best-2']
                self.assertEqual(evidence['sampled_rows'], 3 * sampled)
                self.assertEqual(evidence['proved_rows'], 3 * proved)
                self.assertEqual(evidence['read_errors'], 3 * errors)
                self.assertEqual(evidence['verdict'], status)
                self.assertNotIn('private-marker', out.getvalue() + json.dumps(doc))
