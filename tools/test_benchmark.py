from concurrent.futures import ThreadPoolExecutor
import subprocess
import unittest
from unittest.mock import mock_open, patch

import benchmark
from client import ClientError


def args(*argv):
    return benchmark.options(['--receipt', 'unused.json', '--reps', '1', *argv])


def fake_reply(prompt=128, cached=0, content='private output', n=4):
    return {'finish': 'stop', 'content': content, 'tool_calls': [{'function': {'arguments': 'secret'}}],
            'n': n, 'prompt': prompt, 'cached': cached, 'reasoning': 2, 'first_s': .3, 'visible_s': .4,
            'last_s': 1.3, 'wall_s': 1.5, 'draft': 8, 'accepted': 3, 'server_prefill_s': .25,
            'server_decode_s': .75}


class BenchmarkTests(unittest.TestCase):
    def test_decode_compares_identical_work_across_serial_and_four_clients(self):
        class LocalClient:
            def chat(self, messages, *, max_tokens, **kwargs):
                return fake_reply(n=max_tokens) | {'finish': 'length'}

        inputs = []
        reports = []
        for clients in (1, 4):
            config = args('--clients', str(clients), '--tokens', '37', '--seed', '97')
            with ThreadPoolExecutor(max_workers=clients) as pool:
                report, grading = benchmark.decode(LocalClient(), config, pool)
            jobs = list(benchmark.decode_jobs(config, 0, config.lanes))
            inputs.append([(domain, messages, params['seed']) for domain, messages, params in jobs])
            self.assertEqual([item['clients'] for item in report['bursts']], [clients] * (4 // clients))
            self.assertEqual(report['summary']['generated_tokens'], 148)
            self.assertEqual(report['domains']['code']['generated_tokens'], 74)
            self.assertEqual(report['summary']['acceptance_rate'], 3 / 8)
            self.assertTrue(grading['full_token_budget'])
            self.assertNotIn('private output', str(report))
            self.assertNotIn('arguments', str(report))
            reports.append(report)
        self.assertEqual(*inputs)
        self.assertEqual([row['domain'] for row in reports[1]['requests']], ['code', 'prose', 'code', 'prose'])
        self.assertEqual(benchmark.options(['--receipt', 'unused.json', '--clients', '8',
                                           '--backend', 'sglang']).lanes, 8)

    def test_exact_prompt_can_recover_a_tokenization_boundary_gap(self):
        class MergeTokenizer:
            def count(self, messages, *, effort):
                text = messages[0]['content']
                if '\n' in text:
                    prefix, padding = text.split('\n')
                    return 2 * len(prefix) + padding.count(' a')
                return 2 * len(text)

        client = MergeTokenizer()
        result = benchmark.exact_messages(client, 11, 'low', benchmark.user, 'bcdefghijk')
        self.assertEqual(result, benchmark.user('bcdef\n a'))
        with self.assertRaisesRegex(ClientError, 'bracket exact 30-token'):
            benchmark.exact_messages(client, 30, 'low', benchmark.user, 'bcdefghijk')

    def test_cache_uses_same_system_prefix_and_keeps_isolation_explicit(self):
        class CharTokenizer:
            backend = 'hyperflare'

            def count(self, messages, *, effort):
                return sum(len(message['content']) for message in messages)

        config = args('--mode', 'cache', '--clients', '4', '--sizes', '8192')
        jobs, pressure = benchmark.cache_case(CharTokenizer(), config, 512, '0' * 32, 'x' * 512)
        phases = {case[0]: case for case in jobs}
        cold, warm, changed, growing = (phases[phase] for phase in ('cold', 'warm', 'changed_question', 'growing'))
        self.assertEqual(cold[1:], warm[1:])
        self.assertEqual(cold[1][0]['role'], 'system')
        self.assertEqual(changed[1][0], warm[1][0])
        self.assertNotEqual(changed[1][1], warm[1][1])
        self.assertNotEqual(changed[3], warm[3])
        self.assertEqual(growing[1][:-2], warm[1])
        self.assertEqual(phases['private_cold'][1], warm[1])
        self.assertNotEqual(phases['private_cold'][2]['cache_salt'], warm[2]['cache_salt'])
        self.assertEqual(len({case[1]['cache_salt'] for case in pressure}), 4)
        self.assertTrue(all(case[0][0] != warm[1][0] for case in pressure))

    def test_pressure_does_not_claim_eviction_without_counters_or_reuse_loss(self):
        class LocalClient:
            backend = 'hyperflare'

            def chat(self, messages, **kwargs):
                return fake_reply(prompt=512, cached=480, content=messages)

        prompt = 'private transcript'
        work = [(512, 1, [('warm', prompt, {}, prompt, 512)],
                 [('lane 1', {}, 'lane 1'), ('lane 2', {}, 'lane 2')])]
        evictions = ('flare_snapshot_evictions_total', ())
        config = args('--mode', 'cache', '--clients', '2')

        def pressure_results(*unused):
            return [(fake_reply(prompt=512, content='lane 1'), 1., 2.),
                    (fake_reply(prompt=512, content='lane 2'), 1., 2.)]

        with patch('benchmark.burst', side_effect=pressure_results), patch('benchmark.scrape', side_effect=[
            {evictions: 4}, {evictions: 4}, {evictions: 4},
        ]):
            performance, grading = benchmark.cache(LocalClient(), config, None, work)
        result = performance['pressure'][0]
        self.assertEqual(result['prompt_tokens_submitted'], 1024)
        self.assertFalse(result['eviction_or_preemption_observed'])
        self.assertFalse(result['victim_reuse_reduced'])
        self.assertTrue(grading['all_cases_pass'])
        self.assertNotIn(prompt, str((performance, grading)))
        with patch('benchmark.burst', side_effect=pressure_results), patch('benchmark.scrape', side_effect=[
            {evictions: 4}, {evictions: 5}, {evictions: 5},
        ]):
            performance, _ = benchmark.cache(LocalClient(), config, None, work)
        self.assertTrue(performance['pressure'][0]['eviction_or_preemption_observed'])
        self.assertFalse(performance['pressure'][0]['victim_reuse_reduced'])

    def test_speculation_counter_deltas_track_new_groups_and_reject_resets(self):
        before = benchmark.parse_counters('''\
flare_speculative_rounds_total{batch="1",width="4"} 3
flare_speculative_gpu_nanoseconds_total{batch="1",width="4"} 500
flare_sampling_parameter_clamped_total{parameter="temperature"} 7
flare_host_cache_restores_total{tier="nvme"} 1
flare_generated_tokens_total 19
''')
        after = benchmark.parse_counters('''\
flare_speculative_rounds_total{width="4",batch="1"} 5
flare_speculative_gpu_nanoseconds_total{batch="1",width="4"} 800
flare_speculative_offered_drafts_total{batch="4",width="2"} 28
flare_speculative_accepted_drafts_total{batch="4",width="2"} 16
flare_speculative_emitted_tokens_total{batch="4",width="2"} 33
flare_speculative_rounds_total{batch="private",width="3"} 2
flare_sampling_parameter_clamped_total{parameter="temperature"} 9
flare_sampling_parameter_clamped_total{parameter="sensitive"} 1
flare_host_cache_restores_total{tier="nvme"} 4
flare_generated_tokens_total 2
''')
        delta = benchmark.counter_delta(before, after)
        self.assertEqual(delta['speculative_by_batch_width'], [
            {'batch': 1, 'width': 4, 'rounds': 2, 'gpu_nanoseconds': 300},
            {'batch': 4, 'width': 2, 'offered_drafts': 28, 'accepted_drafts': 16, 'emitted_tokens': 33},
        ])
        self.assertEqual(delta['sampling_clamps'], {'temperature': 2})
        self.assertEqual(delta['cache_restores'], {'nvme': 3})
        self.assertEqual(delta['reset_or_missing'], ['flare_generated_tokens_total'])

    def test_clamp_delta_invalidates_otherwise_successful_measurement(self):
        class LocalClient:
            backend = 'hyperflare'
            model = 'local-test'

            def check_sampling(self, parameters):
                pass

            def chat(self, messages, *, max_tokens, **kwargs):
                return fake_reply(n=max_tokens) | {'finish': 'length'}

        config = args('--tokens', '8')
        baseline = {(benchmark.CLAMP, (key,)): 4 for key in benchmark.SAMPLING}
        after = baseline | {(benchmark.CLAMP, ('temperature',)): 5}
        with patch('benchmark.Client', return_value=LocalClient()), patch('benchmark.gpu_sample', return_value={}), \
                patch('benchmark.scrape', side_effect=[baseline, after]):
            report = benchmark.run(config)
        self.assertTrue(report['grading']['full_token_budget'])
        self.assertFalse(report['checks']['unclamped_measurement'])
        self.assertFalse(report['passed'])
        self.assertEqual(report['performance']['prometheus_delta']['sampling_clamps']['temperature'], 1)

    def test_gpu_telemetry_recovers_available_fields_and_host_memory(self):
        raw = '53, N/A, 1700, 955, [N/A], [N/A], 82, 73\n'
        with patch('benchmark.open', mock_open(read_data='MemAvailable: 64000 kB\n')), \
                patch('benchmark.subprocess.run', return_value=subprocess.CompletedProcess([], 0, raw, '')):
            values = benchmark.gpu_sample()
        self.assertEqual(values['temperature_c'], 53)
        self.assertEqual(values['sm_clock_mhz'], 1700)
        self.assertEqual(values['utilization_pct'], 82)
        self.assertEqual(values['mem_available_kib'], 64000)
        self.assertIsNone(values['power_w'])
        self.assertIsNone(values['memory_used_mib'])

    def test_prefill_checks_actual_prompt_usage_and_reports_cold_cache_separately(self):
        class LocalClient:
            backend = 'hyperflare'

            def chat(self, messages, **kwargs):
                return fake_reply(prompt=127 if messages == 'first' else 128,
                                  cached=0 if messages == 'first' else 10)

        config = args('--mode', 'prefill', '--clients', '2', '--sizes', '128')
        with ThreadPoolExecutor(max_workers=2) as pool:
            perf, grading = benchmark.prefill(LocalClient(), config, pool, [(128, 1, [('first', {}), ('second', {})])])
        self.assertEqual(grading, {'exact_prompt_counts': False, 'cold_cache_counts': False})
        self.assertEqual([item['uncached_prefill_tps'] for item in perf['requests']], [508., 472.])
        self.assertNotIn('private output', str(perf))

    def test_reasoning_uses_independent_presets_and_does_not_store_answer_text(self):
        calls = []

        class LocalClient:
            def chat(self, messages, *, effort, max_tokens, **kwargs):
                calls.append((effort, max_tokens))
                expected = next(expected for _, question, expected in benchmark.REASONING_TASKS
                                if question == messages[0]['content'])
                # Same outputs except one high-effort case; performance is not a grade.
                return fake_reply(content='wrong' if effort == 'high' and expected == '42' else expected)

        config = args('--mode', 'reasoning')
        with ThreadPoolExecutor(max_workers=1) as pool:
            performance, grading = benchmark.reasoning(LocalClient(), config, pool)
        self.assertEqual(dict(calls), {'low': 2048, 'medium': 4096, 'high': 8192, 'xhigh': 16384})
        self.assertEqual(grading['scores']['high'], {'correct': 3, 'total': 4})
        self.assertEqual(grading['scores']['low'], {'correct': 4, 'total': 4})
        self.assertNotIn('correct', str(performance))
        self.assertNotIn('wrong', str((performance, grading)))
