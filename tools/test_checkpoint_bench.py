"""A served alias, a stale local container or a repeated launch is not checkpoint evidence."""
from collections import Counter
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import behavior_cases
import client
import compare_checkpoints as compare
import receipts
import ratchet_score


class TrialIdentity(unittest.TestCase):
    def setUp(self):
        self.rev = '1' * 40
        self.build = '2' * 12
        self.image = 'sha256:' + '3' * 64
        self.ident = '4' * 64
        self.model = 'A3B'
        self.args = ['/opt/tensorfold/native/bin/tensorfold-native', 'serve',
                     '/models/tensorfold-model/owner-A3B-' + self.rev + '-v2',
                     '--name', self.model, '--host', '127.0.0.1', '--port', '18894', '--no-drafts']

    def observe(self, *, args=None, state='true', url='http://127.0.0.1:18894', mode='0', revision=None, build=None):
        record = [self.ident, state, self.image, build or self.build, 'owner/A3B@' + (revision or self.rev), mode]
        data = ' '.join(record) + ' ' + json.dumps(self.args if args is None else args)
        control = {'container': 'model-qualification', 'view_root': '/models/tensorfold-model'}
        with (patch('stack.get', return_value={'tensorfold_control': control}), patch.object(client, 'API_URL', url),
              patch('subprocess.check_output', return_value=data) as inspect):
            result = receipts.local_trial(self.model, self.build)
            self.assertEqual(inspect.call_args.args[0][-1], 'model-qualification')
            return result

    def test_missing_control_refuses_trial_before_docker_inspection(self):
        with patch('stack.get', return_value={}), patch('subprocess.check_output') as inspect:
            with self.assertRaisesRegex(client.ApiError, 'no TensorFold control is configured'):
                receipts.local_trial(self.model, self.build)
            inspect.assert_not_called()

    def test_match_requires_actual_qualified_model_view_build_and_listener(self):
        self.assertEqual(self.observe(), {'checkpoint': 'owner/A3B', 'revision': self.rev, 'draft_mode': '0',
                                          'image_id': self.image, 'container_id': self.ident})
        for bad in (dict(state='false'), dict(url='http://localhost:8888'), dict(url='https://example.org:18894'),
                    dict(mode='1'), dict(mode='dflash2'), dict(revision='f' * 40), dict(build='a' * 12),
                    dict(args=self.args[:4] + ['alias'] + self.args[5:]), dict(args=self.args[2:])):
            with self.subTest(bad=bad), self.assertRaises(client.ApiError):
                self.observe(**bad)
        self.assertEqual(self.observe(mode='1', args=self.args[:-1])['draft_mode'], '1')
        self.assertEqual(self.observe(mode='dflash2', args=self.args[:-1] + ['--drafter', '/weights'])['draft_mode'],
                         'dflash2')

    def test_ratchet_never_compares_two_revisions_under_one_alias(self):
        base = dict.fromkeys(ratchet_score.WORK, 'same') | self.observe()
        a = {('image', 0): base}
        for other in (base | {'revision': '5' * 40}, {k: base[k] for k in ratchet_score.WORK},
                      base | {'checkpoint': 'other/A3B'}):
            with self.subTest(other=other), self.assertRaises(ValueError):
                ratchet_score.check_work([a, {('image', 0): other}], True)
        ratchet_score.check_work([a, {('image', 0): base | {'container_id': '6' * 64, 'draft_mode': '1'}}], False)


class Comparison(unittest.TestCase):
    def runs(self):
        out = []
        for index, letter in enumerate('abba'):
            run = {}
            for name in ('text', 'code', 'image', 'mixed'):
                for rep in range(2):
                    run[name, rep] = dict(suite='tune', fixture=name, repetition=rep, profile='plain', build='a' * 12,
                                          container_id=str(index) * 64, trial_id=str(index) * 32,
                                          image_id='sha256:' + 'e' * 64, engine_version='1.4.2',
                                          checkpoint='owner/' + letter, revision=letter * 40, model=letter,
                                          draft_mode='0', drafts_enabled=False, drafted=0, accepted=0, rounds=63,
                                          request_sha256=letter + name, workload_sha256='c' * 64,
                                          observed_mode='greedy', temperature=0., seed=4321,
                                          token_sha=letter * 12, answer_sha256=letter * 64, ttft_s=.1, decode_tps=64.,
                                          max_tokens=64, completion_tokens=64, cached_tokens=0, prompt_tokens=123,
                                          finish_reason='length', wall_s=1 if name == 'text' else 3)
            out.append(run)
        return out

    def test_speed_weights_elapsed_time_not_per_request_rates(self):
        report = compare.performance(self.runs())
        self.assertEqual(report['default']['output_tps'], 25.6)
        self.assertIsNone(report['comparison']['acceptance'])
        self.assertEqual(report['comparison']['requests'], 16)

    def test_speed_reports_launch_rates_relative_ranges_and_abba_ratios(self):
        runs = self.runs()
        for run, time_scale in zip(runs, (1, .5, .25, 4)):
            for row in run.values():
                row['wall_s'] *= time_scale
        report = compare.performance(runs)
        self.assertEqual((report['image_id'], report['engine_version'], report['build']),
                         ('sha256:' + 'e' * 64, '1.4.2', 'a' * 12))
        a, b = report['default'], report['comparison']
        self.assertEqual(a['launches'], [
            {'trial_id': '0' * 32, 'container_id': '0' * 64, 'output_tokens': 512, 'elapsed_s': 20, 'output_tps': 25.6},
            {'trial_id': '3' * 32, 'container_id': '3' * 64, 'output_tokens': 512, 'elapsed_s': 80, 'output_tps': 6.4},
        ])
        self.assertEqual([launch['output_tps'] for launch in b['launches']], [51.2, 102.4])
        self.assertAlmostEqual(a['output_tps_relative_range'], 1.2)  # (25.6 - 6.4) / 16
        self.assertAlmostEqual(b['output_tps_relative_range'], 2 / 3)  # (102.4 - 51.2) / 76.8
        self.assertEqual(report['paired_output_tps_ratios'], [2, 16])
        self.assertEqual(a['output_tps'], 10.24)

    def test_speed_names_only_the_fixtures_and_hashes_that_differ_between_arms(self):
        runs = self.runs()
        for run in runs[1:3]:
            for rep in range(2):
                run['image', rep]['answer_sha256'] = 'a' * 64
                run['mixed', rep]['token_sha'] = 'a' * 12
                run['text', rep].update(token_sha='A' * 12, answer_sha256='A' * 64)
        self.assertEqual(compare.performance(runs)['output_mismatches'], [
            {'fixture': 'code', 'token_mismatch': True, 'answer_mismatch': True},
            {'fixture': 'image', 'token_mismatch': True, 'answer_mismatch': False},
            {'fixture': 'mixed', 'token_mismatch': False, 'answer_mismatch': True},
        ])

    def test_changed_inputs_reused_or_mixed_runs_and_unstable_outputs_are_rejected(self):
        for field, value in [('workload_sha256', 'd' * 64), ('revision', 'a' * 40), ('image_id', 'sha256:' + 'c' * 64),
                             ('container_id', '0' * 64), ('trial_id', '1' * 32), ('token_sha', 'eeee'),
                             ('draft_mode', '1'), ('prompt_tokens', 124), ('observed_mode', 'exact')]:
            runs = self.runs()
            runs[2]['image', 0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare.performance(runs)
        for field in ('container_id', 'trial_id'):
            runs = self.runs()
            for row in runs[2].values():
                row[field] = runs[1]['text', 0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare.performance(runs)

    def test_behavior_pairs_first_turn_not_model_dependent_followups(self):
        def doc(i):
            header = self.runs()[i]['text', 0]
            request = dict(workload_sha256='1' * 64, mode='greedy', seed=4321, prompt=80)
            row = dict(id='ambiguity', method='instant', category='agent', seed=None, elapsed_s=2.,
                       requests=[request], correct=i == 0, reason=None if not i else 'premature-call')
            if i:
                row['requests'].append(request | dict(workload_sha256='2' * 64))
            return header | dict(suite='behavior', grader_sha256='e' * 64, results=[row], reserve=0,
                                  trial_id=str(i) * 32, image_id='sha256:' + 'e' * 64, engine_version='1.4.2',
                                  build='a' * 12, draft_mode='dflash2')
        a, b = doc(0), doc(1)
        report = compare.behavior(a, b)
        self.assertEqual(report['categories']['agent']['losses'], 1)
        self.assertEqual(report['comparison']['correct_per_minute'], 0)
        # the label follows the recipe's default only when the receipts say so: each arm is named from its own
        # checkpoint, so a swapped argument order is reported as swapped, not silently relabelled
        self.assertEqual(report['default']['checkpoint'], 'owner/a')
        self.assertEqual(report['comparison']['checkpoint'], 'owner/b')
        for changed in (dict(seed=1), dict(requests=deepcopy(b['results'][0]['requests'][1:])), dict(correct=1)):
            bad = deepcopy(b)
            bad['results'][0].update(changed)
            with self.assertRaises(ValueError):
                compare.behavior(a, bad)
        with self.assertRaises(ValueError):
            compare.behavior(a, b | {'grader_sha256': '0' * 64})

    def behavior_panel(self, cases):
        a, b = (run['text', 0] | dict(suite='behavior', grader_sha256='e' * 64, reserve=0, draft_mode='dflash2', results=[])
                for run in self.runs()[:2])
        for case, category, method, seed, x, y in cases:
            request = dict(workload_sha256='1' * 64, mode='greedy' if seed is None else 'sampled',
                           seed=4321 if seed is None else seed, prompt=80)
            for doc, correct in ((a, x), (b, y)):
                doc['results'].append(dict(id=case, method=method, category=category, seed=seed, elapsed_s=2.,
                                           requests=[request], correct=correct, reason=None if correct else 'wrong-answer'))
        return compare.behavior(a, b)

    def test_behavior_uses_seventeen_scenarios_not_fifty_one_draws_for_the_sign_test(self):
        cases = behavior_cases.cases()
        draws = []
        for i, (case, category, _) in enumerate(cases):
            outcomes = ([(False, True), (True, True), (False, False)] if i < 8 else
                        [(True, True), (True, True), (True, False)] if i < 10 else
                        [(True, False), (False, False), (False, True)])
            draws.extend((case, category, 'instant', seed, x, y)
                         for seed, (x, y) in zip((None, 4321, 9377), outcomes))
        report = self.behavior_panel(draws)
        self.assertEqual((report['image_id'], report['engine_version'], report['build']),
                         ('sha256:' + 'e' * 64, '1.4.2', 'a' * 12))
        self.assertEqual((report['default']['tasks'], report['default']['correct'], report['comparison']['correct']),
                         (51, 21, 27))
        self.assertEqual(sum(group['wins'] for group in report['categories'].values()), 15)
        instant = report['by_method']['instant']
        self.assertCountEqual([(s['id'], s['category']) for s in instant['scenarios']],
                              [(case, category) for case, category, _ in cases])
        self.assertEqual(Counter((s['default_correct'], s['comparison_correct'], s['draws']) for s in instant['scenarios']),
                         {(1, 2, 3): 8, (3, 2, 3): 2, (1, 1, 3): 7})
        self.assertEqual((instant['wins'], instant['losses'], instant['ties']), (8, 2, 7))
        self.assertEqual(instant['sign_test_p_value'], 0.109375)  # 2 * (1 + 10 + 45) / 1024

    def test_behavior_keeps_partial_draw_counts_and_policies_separate(self):
        report = self.behavior_panel([
            ('clarify', 'agent', 'instant', None, True, False),
            ('greeting', 'language', 'instant', 9377, False, True),
            ('clarify', 'agent', 'balanced', None, False, True),
            ('clarify', 'agent', 'balanced', 9377, True, False),
        ])
        self.assertEqual(report['by_method'], {
            'balanced': {'scenarios': [{'category': 'agent', 'id': 'clarify', 'draws': 2,
                                        'default_correct': 1, 'comparison_correct': 1}],
                         'wins': 0, 'losses': 0, 'ties': 1, 'sign_test_p_value': None},
            'instant': {'scenarios': [{'category': 'agent', 'id': 'clarify', 'draws': 1,
                                       'default_correct': 1, 'comparison_correct': 0},
                                      {'category': 'language', 'id': 'greeting', 'draws': 1,
                                       'default_correct': 0, 'comparison_correct': 1}],
                        'wins': 1, 'losses': 1, 'ties': 0, 'sign_test_p_value': 1},
        })
