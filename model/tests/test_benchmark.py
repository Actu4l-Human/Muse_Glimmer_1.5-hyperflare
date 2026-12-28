from concurrent.futures import ThreadPoolExecutor
import subprocess
import unittest
from unittest.mock import mock_open, patch

import benchmark
from glimmer_client import ClientError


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

    def test_sglang_cold_decode_rejects_warm_or_unknown_cache_counts(self):
        class Endpoint:
            backend = 'sglang'
            model = 'local-test'

            def check_sampling(self, parameters):
                pass

            def chat(self, messages, *, max_tokens, **kwargs):
                return fake_reply(n=max_tokens, cached=cached) | {'finish': 'length'}

        config = args('--backend', 'sglang', '--tokens', '8')
        with patch('benchmark.Client', return_value=Endpoint()), patch('benchmark.gpu_sample', return_value={}), \
                patch('benchmark.scrape', return_value={}):
            for cached in (0, 1, None):
                report = benchmark.run(config)
                self.assertTrue(report['checks']['full_token_budget'])
                self.assertEqual(report['passed'], cached == 0)

    def test_schema_pairs_exclude_prime_and_separate_shape_from_exact_value_and_cache_hit(self):
        calls = []
        baseline = {(benchmark.CLAMP, (key,)): 0 for key in benchmark.SAMPLING}

        class Endpoint:
            backend = 'hyperflare'
            model = 'local-test'

            def check_sampling(self, parameters):
                pass

            def chat(self, messages, *, seed, cache_salt, response_format, **kwargs):
                calls.append((seed, cache_salt, response_format['json_schema']['strict']))
                content = '{"station":"Kestrel","count":4,"ready":false}'
                if len(calls) == 3:
                    content = content.replace('Kestrel', 'private value')
                elif len(calls) == 4:
                    content = content.replace('false', '0')
                return fake_reply(cached=80 if len(calls) == 3 else 0, content=content) | {'tool_calls': []}

        with patch('benchmark.Client', return_value=Endpoint()), patch('benchmark.gpu_sample', return_value={}), \
                patch('benchmark.scrape', return_value=baseline):
            report = benchmark.run(args('--mode', 'schema', '--reps', '2', '--seed', '10'))
        self.assertEqual([seed for seed, _, strict in calls if strict], [12, 10, 10, 11, 11])
        self.assertEqual([salt == calls[0][1] for _, salt, _ in calls], [True, False, True, True, False])
        self.assertNotEqual(calls[1][1], calls[4][1])
        grades = report['grading']['cases']
        self.assertEqual([row['schema_valid'] for row in grades], [True, True, False, True])
        self.assertEqual([row['exact'] for row in grades], [True, False, False, True])
        self.assertEqual([row['cache_observed'] for row in grades], [True, True, False, True])
        self.assertFalse(report['passed'])
        self.assertNotIn('private value', str(report))
        self.assertNotIn(calls[0][1], str(report))

    def test_truncated_reasoning_is_not_a_completed_answer(self):
        rows = [benchmark.measurement(fake_reply(content='   ') | {'finish': 'length'}),
                benchmark.measurement(fake_reply(content='partial') | {'finish': 'length'}),
                benchmark.measurement(fake_reply(content='done'))]
        result = benchmark.request_summary(rows)
        self.assertEqual((result['completed_answers'], result['truncated'], result['reasoning_only']), (1, 2, 1))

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

    def test_cache_latency_does_not_blend_warm_and_cold_or_prompt_sizes(self):
        class LocalClient:
            backend = 'hyperflare'

            def chat(self, messages, **kwargs):
                size, cached, elapsed = messages
                return fake_reply(prompt=size, cached=cached, content='OK') | {'token_first_s': elapsed}

        work = [(size, 1, [('cold', (size, 0, delay), {}, 'OK', size),
                           ('warm', (size, size - 1, .04), {}, 'OK', size)], [])
                for size, delay in ((512, 1.), (8192, 4.))]
        result, _ = benchmark.cache(LocalClient(), args('--mode', 'cache'), None, work)
        latencies = {(r['target'], r['phase']): r['summary']['token_first_s']['p50'] for r in result['phases']}
        self.assertEqual(latencies, {(512, 'cold'): 1., (8192, 'cold'): 4.,
                                    (512, 'warm'): .04, (8192, 'warm'): .04})

    def test_pressure_measures_loss_of_the_immediately_warm_private_prefix(self):
        class Endpoint:
            backend = 'hyperflare'
            cached = iter((0, 510, 0))

            def chat(self, messages, **kwargs):
                return fake_reply(prompt=512, cached=next(self.cached), content=messages)

        jobs = [('cold', 'original', {}, 'original', 512), ('private_warm', 'private', {}, 'private', 512)]
        pressure = [('other', {}, 'other')]
        with patch('benchmark.scrape', return_value={}), patch('benchmark.burst', return_value=[
                (fake_reply(prompt=512, content='other'), 1., 2.)]):
            perf, grading = benchmark.cache(Endpoint(), args('--mode', 'cache'), None, [(512, 1, jobs, pressure)])
        self.assertTrue(grading['all_cases_pass'])
        self.assertEqual(perf['pressure'][0]['victim_cached_before'], 510)
        self.assertTrue(perf['pressure'][0]['victim_reuse_reduced'])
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

    def test_scheduler_refresh_not_charged_to_all_bursts_or_warmup(self):
        class LocalClient:
            backend = 'hyperflare'
            model = 'local-test'
            calls = 0

            def check_sampling(self, parameters):
                pass

            def chat(self, messages, **kwargs):
                self.calls += 1
                return fake_reply(n=4) | {'finish': 'length', 'server_prefill_s': .9 if self.calls == 2 else .1}

            def metrics(self):
                refresh = int(self.calls >= 2)
                return (f'flare_scheduler_execution_nanoseconds_total{{reason="timing_refresh"}} {refresh * 800000000}\n'
                        f'flare_scheduler_executions_total{{reason="timing_refresh"}} {refresh}\n'
                        f'flare_scheduler_executions_total{{reason="private"}} {self.calls}\n'
                        f'flare_speculative_rounds_total{{batch="1",width="8"}} {self.calls}\n')

        with patch('benchmark.Client', return_value=LocalClient()), patch('benchmark.gpu_sample', return_value={}):
            perf = benchmark.run(args('--tokens', '4', '--scheduler-detail'))['performance']
        self.assertEqual(perf['excluded_warmup']['requests'][0]['server_prefill_s'], .1)
        self.assertEqual(perf['requests'][0]['server_prefill_s'], .9)
        self.assertEqual(perf['prometheus_delta']['speculative_by_batch_width'][0]['rounds'], 4)
        self.assertEqual([b['prometheus_delta']['scheduler_by_reason']['timing_refresh']['execution_nanoseconds']
                          for b in perf['bursts']], [800000000, 0, 0, 0])
        self.assertNotIn('private', str(perf))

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
            def visible_tokens(self, content):
                return len(content.split())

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
        self.assertEqual(grading['scores']['high']['correct'], 3)
        self.assertEqual(grading['scores']['low']['correct'], 4)
        self.assertEqual(grading['scores']['high']['total'], 4)
        self.assertEqual(performance['efforts']['low']['visible_tokens']['p50'], 1)
        self.assertNotIn('correct', str(performance))
        self.assertNotIn('wrong', str((performance, grading)))
