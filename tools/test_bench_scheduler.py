from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import threading
import unittest
from unittest.mock import patch

import bench_scheduler as bench
from bench_scheduler import histogram_p95
import client


class HistogramTest(unittest.TestCase):
    def test_subtracts_server_history_before_finding_a_cumulative_quantile(self):
        # The historic slow burst is not part of the measured 20 requests.
        before = {0.01: 0, 0.1: 0, 1.0: 100, float('inf'): 100}
        after = {0.01: 12, 0.1: 19, 1.0: 119, float('inf'): 120}
        self.assertEqual(histogram_p95(before, after, 20), 0.1)
        self.assertIsNone(histogram_p95(before, after, 18))

    def test_unavailable_counts_resets_and_unbounded_tail_are_not_finite_measurements(self):
        inf = float('inf')
        for start, end in (({}, {}), ({1: 5, inf: 5}, {1: 2, inf: 8}),
                           ({1: 7, inf: 7}, {1: 9, inf: 10}),
                           ({1: 1, inf: 2}, {1: 5, inf: 5}),
                           ({1: 0, inf: 0}, {2: 3, inf: 3})):
            self.assertIsNone(histogram_p95(start, end, 3))


class InterruptionTest(unittest.TestCase):
    def test_only_successive_visible_deltas_on_one_stream_contribute_to_gaps(self):
        # One gap exactly 250 ms, one 300 ms gap straddling both boundaries.
        samples = bench._gap_samples([0, 250_000_000, 550_000_000, 560_000_000],
                                     280_000_000, 500_000_000)
        all_gaps = bench._gap_stats(samples['all'])
        self.assertEqual((all_gaps['samples'], all_gaps['p99_s'], all_gaps['stalls_gt_250ms']), (3, .3, 1))
        self.assertEqual(bench._gap_stats(samples['before_arrival'])['stalls_gt_250ms'], 0)
        in_window = bench._gap_stats(samples['overlapping_newcomer_ttft'])
        self.assertEqual((in_window['samples'], in_window['p99_s'], in_window['stalls_gt_250ms']), (1, .3, 1))
        self.assertIsNone(bench._gap_stats([])['p99_s'])

    def test_times_nonempty_visible_content_and_uses_terminal_usage(self):
        def event(delta, finish=None):
            return {'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}

        usage = {'prompt_tokens': 4096, 'completion_tokens': 5, 'total_tokens': 4101,
                 'prompt_tokens_details': {'cached_tokens': 0}}
        events = [event({'role': 'assistant'}), event({'reasoning_content': 'not output'}), event({'content': ''}),
                  {'choices': [], 'usage': dict(usage, completion_tokens=0, total_tokens=4096)},
                  event({'content': ' 123'}), event({'content': '456'}), event({}, 'stop'),
                  {'choices': [], 'usage': usage}]
        with patch.object(client, '_open', return_value=nullcontext(wire(events))), patch.object(
            bench.time, 'perf_counter_ns', side_effect=[0, 10, 310_000_010, 320_000_000],
        ):
            run = bench._stream({}, expected='123456')
        self.assertEqual(run.deltas, [10, 310_000_010])
        self.assertEqual(run.usage['completion_tokens'], 5)
        self.assertTrue(run.correct)

    def test_waits_for_every_decoder_before_issuing_cold_arrival(self):
        ready = [threading.Event(), threading.Event()]
        admitted = threading.Event()

        def open_chat(_path, body, _timeout, **_kwargs):
            salt = body['cache_salt']
            lane = int(salt.rsplit('-', 1)[-1]) if salt.startswith('decoder-') else None
            return nullcontext(wire(events(lane)))

        def events(lane):
            def delta(content, finish=None):
                return {'choices': [{'index': 0, 'delta': {'content': content}, 'finish_reason': finish}]}

            if lane is None:
                self.assertTrue(all(gate.is_set() for gate in ready))
                admitted.set()
                yield delta('100123')
                prompt, completion = 4096, 2
            else:
                yield delta('1')
                ready[lane].set()
                yield delta(', 2')
                self.assertTrue(admitted.wait(1), 'newcomer did not open during decoding')
                yield delta(', 3')
                prompt, completion = 43, 128
            yield delta('', 'stop' if lane is None else 'length')
            yield {'choices': [], 'usage': {'prompt_tokens': prompt, 'completion_tokens': completion,
                                           'total_tokens': prompt + completion,
                                           'prompt_tokens_details': {'cached_tokens': 0}}}

        with patch.object(client, '_open', side_effect=open_chat), patch.object(
            bench, 'arrival_prompt', return_value=([{'role': 'user', 'content': 'fixture'}], '100123'),
        ), ThreadPoolExecutor(2) as pool:
            row = bench.probe(pool, 'demo', 123, 4096, 128, decoders=2, arrival_after_deltas=2)
        self.assertTrue(row['correct'])
        self.assertEqual(row['newcomer']['prompt_tokens'], 4096)
        self.assertEqual([stream['visible_deltas'] for stream in row['decoder_streams']], [3, 3])
        self.assertEqual(row['decoder_gaps']['all']['samples'], 4)
        self.assertNotIn('100123', json.dumps(row))

    def test_cli_reports_both_long_lengths_and_late_newcomer_without_failing(self):
        def measure(pool, model, seed, target, tokens, *, decoders, arrival_after_deltas):
            return {'seed': seed, 'correct': True, 'decoder_tps': 17.0,
                    'newcomer': {'prompt_tokens': target, 'ttft_s': target / 4096,
                                 'completion_tokens_per_s': 4096 / target,
                                 'decoder_streams_with_later_visible_output': 0},
                    'decoder_gaps': {window: {'samples': 20, 'p99_s': .3, 'stalls_gt_250ms': 1}
                                     for window in bench.GAP_WINDOWS}}

        argv = ['bench_scheduler', '--prompt-tokens', '4096,16384', '--decoders', '4', '--reps', '1',
                '--receipt', 'unused.json']
        with patch('sys.argv', argv), patch.object(client, 'endpoint', return_value='http://127.0.0.1:1234'), \
                patch.object(bench.bp, 'preflight', return_value=('demo', 8)), patch.object(bench.bp, 'require_idle'), \
                patch.object(bench, 'probe', side_effect=measure), patch.object(bench, 'write_receipt') as write, \
                patch.object(bench, 'histograms', return_value={name: {} for name in bench.HISTOGRAMS}), \
                patch('builtins.print'):
            self.assertEqual(bench.main(), 0)
        summary = write.call_args.args[1]['summary']
        self.assertEqual(summary['by_prompt_tokens'][4096]['newcomer_ttft_s']['p50'], 1.0)
        large = summary['by_prompt_tokens'][16384]
        self.assertEqual(large['newcomer_ttft_s']['p50'], 4.0)
        self.assertEqual(large['newcomer_completion_tokens_per_s']['p50'], .25)
        self.assertEqual(large['decoder_gap_samples']['overlapping_newcomer_ttft'], 20)
        self.assertEqual(summary['first_before_finish'], 0)

    def test_short_decoder_does_not_leave_newcomer_waiting_or_start_it_late(self):
        events = [
            {'choices': [{'index': 0, 'delta': {'content': '1'}, 'finish_reason': 'length'}]},
            {'choices': [], 'usage': {'prompt_tokens': 43, 'completion_tokens': 128, 'total_tokens': 171,
                                     'prompt_tokens_details': {'cached_tokens': 0}}},
        ]

        def open_chat(_path, body, _timeout, **_kwargs):
            self.assertTrue(body['cache_salt'].startswith('decoder-'), 'newcomer was dispatched after the decoder ended')
            return nullcontext(wire(events))

        with patch.object(client, '_open', side_effect=open_chat), patch.object(
            bench, 'arrival_prompt', return_value=([{'role': 'user', 'content': 'fixture'}], '100123'),
        ), ThreadPoolExecutor(1) as pool:
            with self.assertRaisesRegex(client.ApiError, 'before reaching'):
                bench.probe(pool, 'demo', 123, 4096, 128, arrival_after_deltas=2)

    def test_exact_long_fixture_and_bounded_input(self):
        def tokenize(**body):
            return 8 + sum(len(msg['content'].split()) for msg in body['messages'])

        for target in (129, 4096, 16384, 32768):
            with self.subTest(target=target), patch.object(bench.bp, 'tokenize', side_effect=tokenize):
                messages, answer = bench.arrival_prompt('demo', 123, target)
                self.assertEqual(tokenize(messages=messages), target)
                self.assertTrue(messages[-1]['content'].endswith(answer))
                if target >= 4096:
                    self.assertLess(messages[0]['content'].count(' a a a a'), target // 10)
        self.assertEqual(bench._prompt_sizes('4096,16384,32768'), (4096, 16384, 32768))
        for text in ('', '4096,', '4096,4096', '32769', '4096,65536'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                bench._prompt_sizes(text)


def wire(events):
    for event in events:
        yield f'data: {json.dumps(event)}'.encode()
        yield b''
    yield b'data: [DONE]'
    yield b''
