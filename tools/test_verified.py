import json
import os
import threading
import unittest

import client
import verified as v


def response(text, finish='stop'):
    r = client.Reply()
    r.content, r.finish_reason = text, finish
    return r


class SolverTest(unittest.TestCase):
    def test_one_bad_public_case_triggers_bounded_escalation_never_the_answer(self):
        sent = []
        def send(messages, profile, seed):
            sent.append((messages, profile, seed))
            return response(str(len(sent)))
        result = v.solve(send, [], profile='instant', verify=lambda r: 'assertion-2' if r.content == '1' else None,
                         corrections=2)
        self.assertEqual(result.reply.content, '2')
        self.assertEqual([s[1] for s in sent], ['instant', 'balanced'])
        self.assertIn('assertion-2', sent[1][0][-1]['content'])
        self.assertEqual(result.rounds[0]['reasons'], ['assertion-2'])

    def test_failed_tool_arguments_never_execute_and_unknown_reason_is_not_sent(self):
        sent = []
        def send(messages, profile, seed):
            sent.append(messages)
            return response('x')
        with self.assertRaises(v.Rejected) as failure:
            v.solve(send, [], profile='balanced', verify=lambda r: 'private-customer-value', corrections=2)
        self.assertNotIn('private-customer-value', str(sent)+str(failure.exception))
        self.assertEqual(len(sent), 3)
        self.assertEqual([a['profile'] for a in failure.exception.rounds], ['balanced', 'extended', 'reasoning'])

    def test_parallel_consensus_not_first_to_finish_and_scope_restored(self):
        gate = threading.Barrier(4)
        def send(messages, profile, seed):
            self.assertEqual(client.current_key(), 'one')
            gate.wait(3)
            return response('ANSWER: ' + ('10' if seed == 100 else '19'))
        with client.using_key('one'):
            result = v.solve(send, [], profile='standard', candidates=4, seed=100, vote=v.integer_vote)
        self.assertEqual(result.reply.content, 'ANSWER: 19')
        self.assertEqual(result.rounds[0]['agreement'], 3)

    def test_ties_and_incomplete_votes_cannot_invent_a_winner(self):
        with self.assertRaises(v.Rejected):
            v.solve(lambda m, p, s: response(f'ANSWER: {s}'), [], profile='light', candidates=2, vote=v.integer_vote)
        with self.assertRaises(v.Rejected):
            v.solve(lambda m, p, s: response('ANSWER: 3', 'length'), [], profile='light', seed=1,
                    candidates=2, vote=v.integer_vote)
        with self.assertRaises(client.ApiError):
            v.solve(lambda *a: self.fail('unverified fanout'), [], profile='instant', candidates=4)

    def test_visible_checker_chooses_a_verified_candidate_and_charges_all(self):
        result = v.solve(lambda m, p, seed: response(str(seed)), [], profile='light', candidates=2,
                         seed=10, verify=lambda r: None if r.content == '11' else 'invalid-value')
        self.assertEqual(result.reply.content, '11')
        self.assertEqual(result.rounds[0]['reasons'], ['invalid-value', None])

    def test_proposals_keep_selection_order_even_when_the_first_finishes_last(self):
        followers = threading.Barrier(4, timeout=5)
        finished = []

        def send(messages, profile, seed):
            if seed is None:
                followers.wait()
                finished.append(seed)
            else:
                finished.append(seed)
                followers.wait()
            return response(str(seed), 'length' if seed == 2 else 'stop')

        result = v.solve(send, [], profile='light', candidates=4,
                         verify=lambda r: 'invalid-value' if r.content == 'None' else None)
        self.assertIsNone(finished[-1])
        row, = result.rounds
        self.assertEqual((result.reply.content, row['strategy'], row['selected']), ('1', 'mixed', 1))
        self.assertEqual([(p['ordinal'], p['seed'], p['mode'], p['reason']) for p in row['proposals']],
                         [(0, None, 'greedy', 'invalid-value'), (1, 1, 'sampled', None),
                          (2, 2, 'sampled', 'truncated'), (3, 3, 'sampled', None)])

    def test_correction_is_one_more_proposal_not_a_second_fanout(self):
        problems = iter(['invalid-value', 'invalid-value', None])
        result = v.solve(lambda m, p, seed: response(str(seed)), [], profile='light',
                         candidates=2, seed=5, verify=lambda r: next(problems), corrections=1)
        self.assertEqual([(r['strategy'], r['selected']) for r in result.rounds],
                         [('sampled', None), ('sampled', 0)])
        self.assertEqual([(p['attempt'], p['ordinal'], p['seed'])
                          for r in result.rounds for p in r['proposals']], [(0, 0, 5), (0, 1, 6), (1, 0, 5)])
        self.assertEqual(result.reply.content, '5')

    def test_transport_failures_are_not_retried(self):
        calls = []
        def send(*a):
            calls.append(True)
            raise client.ApiError('offline')
        with self.assertRaisesRegex(client.ApiError, 'offline'):
            v.solve(send, [], profile='balanced', verify=lambda r: None, corrections=2)
        self.assertEqual(len(calls), 1)

    def test_evidence_membership_and_totals_are_type_sensitive_and_exact(self):
        check = v.record_check({'flag': [True], 'rows': [[1, {'ratio': .5}], None]}, {'n': [2, 3]})
        good = {'flag': True, 'rows': [1, {'ratio': .5}], 'n': 5}
        self.assertIsNone(check(good))
        self.assertIsNone(check(good | {'rows': None}))
        for wrong in ({'flag': 1}, {'rows': [1, {'ratio': .5 + 1e-12}]}, {'rows': [1.0, {'ratio': .5}]}):
            with self.subTest(wrong=wrong):
                self.assertEqual(check(good | wrong), 'source-mismatch')
        for wrong in (5.0, 5 + 1e-10, True, None):
            self.assertEqual(check(good | {'n': wrong}), 'sum-mismatch')
        for bad in (float('nan'), float('inf'), (1, 2), {1: 'x'}, 1 + 2j):
            with self.assertRaises(client.ApiError):
                v.record_check({'n': [bad]}, {})
        for bad in ([], [True], [1.0]):
            with self.assertRaises(client.ApiError):
                v.record_check({}, {'n': bad})

    def test_proposed_tool_arguments_must_match_numeric_constraints_exactly(self):
        schema = {'type': 'object', 'additionalProperties': False, 'required': ['value'],
                  'properties': {'value': {'type': 'number', 'const': 1.0}}}
        check = v.tool_check([{'type': 'function', 'function': {'name': 'convert', 'parameters': schema}}])
        reply = response('', 'tool_calls')
        call = {'id': 'c1', 'name': 'convert', 'arguments': '{"value":1}'}
        reply.tool_calls = [call]
        self.assertIsNone(check(reply))
        for raw in ('{"value":1.0000000005}', '{"value":1.0000000000000001}', '{"value":true}',
                    '{"value":1,"extra":2}', '{}',
                    '{"value":2,"value":1}', '{"value":NaN}', '{"value":'):
            reply.tool_calls = [call, dict(call, id='c2', arguments=raw)]
            with self.subTest(raw=raw):
                self.assertEqual(check(reply), 'invalid-arguments')
        for wrong in (dict(call, id=' '), dict(call, name='unknown'), call):
            reply.tool_calls = [call, wrong]
            self.assertEqual(check(reply), 'invalid-tool')

    @unittest.skipUnless(os.environ.get('QUALITY_SANDBOX_IMAGE'), 'needs trusted sandbox image')
    def test_codes_are_evaluated_only_against_public_checks_and_no_traceback_is_forwarded(self):
        verify = v.python_check(os.environ['QUALITY_SANDBOX_IMAGE'], 'answer', [[1], [4]], [2, 5])
        for code, reason in (('def answer(x): return x+1', None), ('def answer(x): return 2', 'assertion-2'),
                             ('def answer(:', 'syntax'), ('def answer(x): raise ValueError("private detail")', 'value-error'),
                             ('def other(x): return 1', 'missing-entry'), ('def answer(x): return True', 'assertion-1')):
            self.assertEqual(verify(response(code)), reason)
        with self.assertRaises(client.ApiError):
            v.python_check(os.environ['QUALITY_SANDBOX_IMAGE'], 'answer', [[1]], [])
