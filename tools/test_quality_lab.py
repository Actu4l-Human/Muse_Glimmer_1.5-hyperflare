import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import client
import quality_cases as qc
import quality_lab as lab


class ReasoningTest(unittest.TestCase):
    def test_thinking_and_sampling_are_separate_dimensions(self):
        for name, (effort, limit) in lab.PROFILES.items():
            for seed in (None, 107):
                opts = lab.options(name, seed, 512)
                self.assertEqual(opts['max_tokens'], 513 + limit if limit else 512)
                self.assertEqual(opts['thinking'], bool(limit))
                self.assertEqual(opts.get('thinking_token_budget', 0), limit)
                self.assertEqual(opts.get('reasoning_effort'), effort)
                if seed is not None:
                    self.assertEqual([opts[k] for k in ('temperature', 'top_p', 'top_k', 'seed')], [1, .95, 20, seed])
                else:
                    self.assertEqual(opts['temperature'], 0)

    def test_no_rating_without_complete_budget_evidence(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = 'private sample', 'stop'
        reply.tensorfold = {'drafts': True, 'sampling': 'exact', 'token_sha': 'abcd'}
        reply.usage = {'prompt_tokens': 35, 'completion_tokens': 520, 'cached_tokens': 0,
                       'completion_tokens_details': {'reasoning_tokens': 513}}
        with patch.object(client, 'model_id', return_value='m'), patch.object(client, 'chat', return_value=reply):
            call = lab.Trial('balanced', 4321)
            call.ask([{'role': 'user', 'content': 'question'}], max_tokens=32)
            self.assertNotIn('private sample', json.dumps(call.requests))
            for delta in ({'cached_tokens': 1}, {'completion_tokens_details': {'reasoning_tokens': 514}},
                          {'completion_tokens_details': {}}, {'completion_tokens': True}):
                with self.subTest(delta=delta), patch.object(reply, 'usage', reply.usage | delta), self.assertRaises(client.ApiError):
                    call.ask([], max_tokens=32)
            reply.finish_reason = 'length'
            with self.assertRaises(lab.Truncated):
                call.ask([], max_tokens=32)


class RoutingTest(unittest.TestCase):
    def test_policy_uses_request_content_not_dataset_labels(self):
        from request_policy import select_profile
        text = [{'role': 'user', 'content': 'Write a small Python function.'}]
        media = [{'role': 'user', 'content': [{'type': 'image_url'}, {'type': 'text', 'text': 'Describe it'}]}]
        self.assertEqual(select_profile(text), 'instant')
        self.assertEqual(select_profile(text, response_format={'type': 'json_schema'}), 'balanced')
        self.assertEqual(select_profile(media + text), 'balanced')
        self.assertEqual(select_profile([{'role': 'user', 'content': [{'type': 'file'}]}]), 'balanced')
        long = [{'role': 'user', 'content': 'paragraph ' * 1600}]
        self.assertEqual(select_profile(long), 'balanced')
        self.assertEqual(select_profile(long, tools=[{'type': 'function'}]), 'instant')

    def test_separate_answer_ceiling_and_reasoning_evidence(self):
        r = client.Reply()
        r.content, r.finish_reason = 'four', 'stop'
        r.tensorfold = {'drafts': True, 'sampling': 'greedy', 'token_sha': 'ab12'}
        r.usage = {'prompt_tokens': 52, 'completion_tokens': 45, 'cached_tokens': 0,
                   'completion_tokens_details': {'reasoning_tokens': 40}}
        with patch.object(client, 'model_id', return_value='m'), patch.object(client, 'chat', return_value=r):
            trial = lab.Trial('auto', None, reserve=514, answer_tokens=5)
            trial.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)
            self.assertEqual(trial.requests[0]['answer'], 5)
            self.assertEqual(trial.requests[0]['profile'], 'balanced')
            r.usage['completion_tokens'] += 1
            with self.assertRaises(client.ApiError):
                trial.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)

    def test_task_throughput_charges_failures_and_multiturn_cost(self):
        call = {'output': 12, 'reasoning': 3, 'wall_s': 3, 'mode': 'greedy', 'seed': None}
        case = {'method': 'auto', 'correct': True, 'reason': None, 'elapsed_s': 10, 'seed': None, 'requests': [call, call]}
        rows = [case, case | {'elapsed_s': 20, 'correct': False, 'reason': 'wrong-value'}]
        summary = lab.summarize(rows)['auto/greedy']
        self.assertEqual(summary['correct_per_minute'], 2)
        self.assertEqual(summary['model_s'], 12)

    def test_strategy_comes_from_the_modes_of_the_requests_sent_not_from_the_outer_seed(self):
        """A row is greedy only when every request was greedy. A greedy first proposal with sampled followers is
        mixed, and is never added to the greedy or the sampled totals."""
        def call(mode):
            return {'output': 10, 'reasoning': 0, 'wall_s': 1, 'mode': mode, 'seed': None if mode == 'greedy' else 1}
        greedy = {'method': 'best-2', 'seed': None, 'correct': True, 'reason': None, 'elapsed_s': 4,
                  'requests': [call('greedy'), call('greedy')]}
        hybrid = greedy | {'requests': [call('greedy'), call('sampled')]}
        sampled = {'method': 'best-2', 'seed': 4321, 'correct': False, 'reason': 'wrong-value', 'elapsed_s': 6,
                   'requests': [call('sampled'), call('sampled')]}
        corrected = {'method': 'assisted', 'seed': 4321, 'correct': True, 'reason': None, 'elapsed_s': 8,
                     'requests': [call('sampled'), call('sampled')]}       # a correction reuses the seed: still sampled
        summary = lab.summarize([greedy, hybrid, sampled, corrected])
        self.assertEqual(sorted(summary), ['assisted/sampled', 'best-2/greedy', 'best-2/mixed', 'best-2/sampled'])
        self.assertEqual({k: (s['cases'], s['correct'], s['output_tokens']) for k, s in summary.items()},
                         {'best-2/greedy': (1, 1, 20), 'best-2/mixed': (1, 1, 20), 'best-2/sampled': (1, 0, 20),
                          'assisted/sampled': (1, 1, 20)})
        # the hybrid row is in the mixed group only: neither greedy nor sampled totals include it
        self.assertEqual(sum(s['cases'] for s in summary.values()), 4)
        # a row whose requests carry no mode cannot claim greedy from its seed alone
        for requests in ([], [{'output': 1}], [call('greedy'), {'output': 1}], [call('greedy'), call('sampled'), {'output': 1}]):
            with self.subTest(requests=requests):
                self.assertEqual(lab.strategy({'method': 'auto', 'seed': None, 'requests': requests}), 'unknown')
        self.assertEqual(lab.strategy({'method': 'auto', 'seed': None, 'requests': [call('sampled')]}), 'sampled')
        self.assertEqual(lab.strategy({'method': 'auto', 'seed': 4321, 'requests': [call('greedy')]}), 'greedy')
        self.assertEqual(lab.strategy(hybrid), 'mixed')

    def test_each_request_records_the_seed_and_mode_the_server_confirmed(self):
        r = client.Reply()
        r.content, r.finish_reason = 'four', 'stop'
        r.tensorfold = {'drafts': True, 'sampling': 'greedy', 'token_sha': 'ab12'}
        r.usage = {'prompt_tokens': 52, 'completion_tokens': 45, 'cached_tokens': 0,
                   'completion_tokens_details': {'reasoning_tokens': 40}}
        with patch.object(client, 'model_id', return_value='m'), patch.object(client, 'chat', return_value=r):
            greedy, sampled = lab.Trial('auto', None), lab.Trial('auto', 9377)
            greedy.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)
            r.tensorfold['sampling'] = 'exact'
            sampled.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)
        self.assertEqual([(q['seed'], q['mode']) for q in greedy.requests], [(qc.SEED, 'greedy')])
        self.assertEqual([(q['seed'], q['mode']) for q in sampled.requests], [(9377, 'sampled')])
        # the server's observed mode is checked in both directions against the requested one, and a refused
        # request leaves no record: the mode written is the one the server confirmed
        with patch.object(client, 'model_id', return_value='m'), patch.object(client, 'chat', return_value=r):
            for trial in (greedy, sampled):
                r.tensorfold['sampling'] = 'greedy' if trial is sampled else 'exact'
                with self.subTest(requested=trial.seed, observed=r.tensorfold['sampling']), self.assertRaises(client.ApiError):
                    trial.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)
                r.tensorfold['sampling'] = None
                with self.subTest(requested=trial.seed, observed=None), self.assertRaises(client.ApiError):
                    trial.ask([{'role': 'user', 'content': 'Extract JSON'}], max_tokens=300)
        self.assertEqual([len(greedy.requests), len(sampled.requests)], [1, 1])


class BehaviorGraderTest(unittest.TestCase):
    def test_behavior_digest_changes_with_each_grader_source(self):
        modules = ('behavior_cases.py', 'quality_lab.py', 'request_policy.py',
                   'quality_cases.py', 'thinkcheck.py', 'prefill_quality.py')
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in modules:
                (root / name).write_bytes(name.encode())
            with patch.object(lab, '__file__', str(root / 'quality_lab.py')):
                digest = lab.behavior_grader_sha256()
                for name in modules:
                    with self.subTest(module=name):
                        (root / name).write_bytes(name.encode() + b' changed')
                        self.assertNotEqual(lab.behavior_grader_sha256(), digest)
                        (root / name).write_bytes(name.encode())


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.source = 'Depot DOVE received 19 pallets. Depot CROW received 7 pallets.'
        self.rows = [{'depot': 'DOVE', 'pallets': 19}, {'depot': 'CROW', 'pallets': 7}]

    def test_only_exact_source_multiset_can_be_summed(self):
        self.assertEqual(lab.calculate(self.source, {'reports': self.rows[::-1]}), {'top': 'DOVE', 'total': 26})
        for rows in ([], self.rows[:1], self.rows * 2, [self.rows[0], self.rows[0]],
                     [self.rows[0] | {'pallets': True}, self.rows[1]], [self.rows[0], self.rows[1] | {'pallets': 8}],
                     [self.rows[0] | {'extra': 2}, self.rows[1]], ['unexpected'], None):
            with self.subTest(rows=rows):
                self.assertIsNone(lab.calculate(self.source, {'reports': rows}))

    def test_tool_result_is_computed_not_repeated_from_the_model(self):
        case = qc.Case('ledger', 'schema', [{'role': 'user', 'content': self.source}], 80, None,
                       qc.json_grader({'top': 'DOVE', 'total': 26}), ('', []), {'type': 'object'})
        sent = []
        def ask(messages, **settings):
            sent.append(messages)
            r = client.Reply()
            if len(sent) == 1:
                r.finish_reason = 'tool_calls'
                r.tool_calls = [{'id': 'c1', 'name': 'sum_depots', 'arguments': json.dumps({'reports': self.rows})}]
            else:
                r.finish_reason = 'stop'
                r.content = messages[-1]['content']
            return r
        self.assertIsNone(lab.ledger_task(case, 'calculator', ask))
        self.assertEqual(json.loads(sent[1][-1]['content']), {'total': 26, 'top': 'DOVE'})
        self.rows[1]['pallets'] = 10
        sent.clear()
        self.assertIsNotNone(lab.ledger_task(case, 'calculator', ask))
        self.assertEqual(len(sent), 1)
