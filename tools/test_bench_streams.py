"""Decode burst accounting, prefill statistics, and the matched sampling CLI."""
import contextlib
import io
import threading
import unittest
from unittest.mock import patch

import bench_streams as streams


class DecodeBurstTest(unittest.TestCase):
    def test_queued_clients_with_different_lengths_share_one_wall_interval(self):
        # One lane, two clients: two seconds of work then three more, whatever the thread order.
        lock = threading.Lock()
        clock = 100
        work = iter(((10, 2), (16, 3)))

        def serve(*_):
            nonlocal clock
            with lock:
                count, duration = next(work)
                clock += duration
                return {'completion_tokens': count, 'decode_tps': 12, 'ttft': 0.25}

        with patch.object(streams.B, 'run', side_effect=serve), patch.object(streams, 'now', side_effect=lambda: clock):
            result = streams.decode('test', 2, 32)
        self.assertEqual(result['output'], 26)
        self.assertEqual(result['wall'], 5)
        self.assertAlmostEqual(result['aggregate_tps'], 26 / 5)
        self.assertEqual(result['decode_tps'], 12)

    def test_current_decode_time_excludes_first_token(self):
        stats = streams.B.normalize({'seconds': 0.5}, {'completion_tokens': 11}, 0.2)
        with patch.object(streams.B, 'run', return_value=stats):
            self.assertEqual(streams.decode('test', 1, 32)['decode_tps'], 20)

    def test_failed_worker_never_yields_partial_throughput(self):
        for error in (SystemExit('HTTP 401: set API_KEY'), ValueError('private response')):
            with self.subTest(error=type(error)), patch.object(streams.B, 'run', side_effect=[
                {'completion_tokens': 10, 'decode_tps': 12, 'ttft': 0.25}, error
            ]), self.assertRaises(SystemExit) as raised:
                streams.decode('test', 2, 32)
            self.assertNotIn('private response', str(raised.exception))
            if isinstance(error, SystemExit):
                self.assertIn('API_KEY', str(raised.exception))

    def test_missing_counts_or_decode_evidence_do_not_become_zero(self):
        for key, value in (('completion_tokens', None), ('completion_tokens', True), ('decode_tps', None)):
            row = {'completion_tokens': 10, 'decode_tps': 12, 'ttft': 0.25, key: value}
            with self.subTest(key=key), patch.object(streams.B, 'run', return_value=row), self.assertRaises(SystemExit):
                streams.decode('test', 1, 32)

    def test_two_bursts_use_their_median_not_the_faster_burst(self):
        def burst(rate):
            return {'output': 30, 'wall': 30 / rate, 'aggregate_tps': rate, 'decode_tps': 42, 'ttft': 0.25}

        bursts = iter([burst(2), burst(10), burst(30)] * 2)
        with patch.object(streams, 'decode', side_effect=lambda *_: next(bursts)), \
                patch.object(streams.sys, 'argv', ['bench_streams.py', streams.client.API_URL, '--streams', '1',
                                                   '--decode-only', '--reps', '2']), \
                patch.object(streams.client, 'model_id', return_value='m'), \
                patch.object(streams.client, 'model_sampling', return_value={}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            streams.main()
        self.assertEqual(out.getvalue().count('20.0 tok/s aggregate'), 2)
        self.assertNotIn('30.0 tok/s aggregate', out.getvalue())

    def test_a_bad_address_or_an_unlisted_model_stops_before_any_burst(self):
        """The URL argument is validated (and the model listed) before a timed request: one line on stderr, exit 1."""
        self.enterContext(patch.object(streams.client, 'API_URL', 'http://127.0.0.1:9'))
        for url, why in (('http://user:secret@127.0.0.1:9', 'API_URL'), ('http://127.0.0.1:9/v1?k=x', 'API_URL')):
            with self.subTest(url=url), patch.object(streams.sys, 'argv', ['bench_streams.py', url, '--decode-only']), \
                    patch.object(streams, 'decode') as burst, self.assertRaises(SystemExit) as stopped:
                streams.main()
            # sys.exit(message): one line, and a process exit status of 1 (the subprocess cases in test_client_transport)
            self.assertEqual(len(str(stopped.exception.code).splitlines()), 1)
            self.assertIn(why, str(stopped.exception.code))
            self.assertNotIn('secret', str(stopped.exception.code))
            burst.assert_not_called()
        with patch.object(streams.sys, 'argv', ['bench_streams.py', streams.client.API_URL, '--decode-only']), \
                patch.object(streams.client, 'model_id', side_effect=streams.client.ApiError('/v1/models lists no model')), \
                patch.object(streams, 'decode') as burst, self.assertRaises(SystemExit) as stopped:
            streams.main()
        self.assertEqual(str(stopped.exception.code), '/v1/models lists no model')
        burst.assert_not_called()


def prefill_sample(prompt, cached, elapsed, ttft):
    return {'prompt_tokens': prompt, 'cached': cached, 'prefill_s': elapsed, 'ttft': ttft,
            'completion_tokens': 16, 'decode_tps': 30, 'decode_s': 0.5}


class PrefillMedianTest(unittest.TestCase):
    def prefill(self, *samples, out=None):
        url = 'http://127.0.0.1:9'
        if out is None:
            out = io.StringIO()
        pending = iter(samples)
        with (patch.object(streams.sys, 'argv', ['bench_streams.py', url, '--prefill-only', '--sizes', '50',
                                                '--reps', str(len(samples))]),
              patch.object(streams.client, 'API_URL', url), patch.object(streams.client, 'model_id', return_value='m'),
              patch.object(streams.client, 'model_sampling', return_value={}),
              patch.object(streams.B, 'run', side_effect=lambda *_: next(pending)), contextlib.redirect_stdout(out)):
            streams.main()
        return out.getvalue()

    def test_even_medians_use_each_samples_rate_not_division_after_aggregation(self):
        out = self.prefill(prefill_sample(1000, 0, 1, 7), prefill_sample(1000, 0, 3, 5))
        self.assertRegex(out, r'prefill\s+1,000 tok:\s+2\.00 s\s+666\.67 tok/s\s+TTFT\s+6\.00 s')
        self.assertIn('medians of 2 requests', out)

    def test_odd_medians_are_independent_including_cached_and_uncached_counts(self):
        out = self.prefill(prefill_sample(1200, 50, 3, 4), prefill_sample(700, 0, 2, 7),
                           prefill_sample(1000, 100, 1, 2))
        self.assertRegex(out, r'prefill\s+1,000 tok:\s+2\.00 s\s+383\.33 tok/s\s+TTFT\s+4\.00 s')
        self.assertIn('(50 cached)', out)
        self.assertIn('900 uncached tok', out)

    def test_even_token_count_medians_keep_half_tokens(self):
        out = self.prefill(prefill_sample(1000, 44, 2, 3), prefill_sample(1001, 45, 2, 3))
        self.assertIn('1,000.5 tok:', out)
        self.assertIn('478 tok/s', out)
        self.assertIn('(44.5 cached)', out)

    def test_invalid_evidence_does_not_produce_a_prefill_rate(self):
        cases = [({'prefill_s': value}, 'server timing')
                 for value in (None, False, '1', 0, -1, float('inf'), float('nan'))]
        cases += [({'ttft': value}, 'TTFT') for value in (None, True, -1, float('inf'), float('nan'))]
        cases += [({'cached': None}, 'invalid prompt/cache counts'),
                  ({'prompt_tokens': True}, 'invalid prompt/cache counts'),
                  ({'cached': 1001}, 'invalid prompt/cache counts'),
                  ({'cached': 257}, 'prompt cache hit'),
                  ({'prompt_tokens': 44, 'cached': 44}, 'no uncached prompt tokens'),
                  ({'prefill_s': 1e-309}, 'invalid uncached rate')]
        for invalid, reason in cases:
            out = io.StringIO()
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(SystemExit, reason):
                    self.prefill(prefill_sample(1000, 44, 2, 3), prefill_sample(1000, 44, 2, 3) | invalid, out=out)
                self.assertNotRegex(out.getvalue(), r'(?m)^prefill\s+\d')


class SamplingCLITest(unittest.TestCase):
    def test_seeded_repetitions_share_a_seed_with_all_clients_in_each_burst(self):
        url = 'http://127.0.0.1:9'
        argv = ['bench_streams.py', url, '--seed', '0', '--streams', '2', '--sizes', '50', '--reps', '2']
        stats = prefill_sample(1000, 44, 2, 3)
        with (patch.object(streams.sys, 'argv', argv), patch.object(streams.client, 'API_URL', url),
              patch.object(streams.client, 'model_id', return_value='m'),
              patch.object(streams.client, 'model_sampling', return_value={}),
              patch.object(streams.B, 'run', return_value=stats) as run, contextlib.redirect_stdout(io.StringIO())):
            streams.main()
        self.assertEqual([(a[0], a[1], a[2:3], kw['seed']) for a, kw in run.call_args_list[:10]],
                         [(prompt, tokens, (0.7,), seed) for prompt in (streams.PROSE, streams.CODE)
                          for tokens, seed in ((16, 0), (256, 0), (256, 0), (256, 1), (256, 1))])
        self.assertEqual([(a[1], a[2:3], kw['seed']) for a, kw in run.call_args_list[10:]],
                         [(16, (1.0,), 0), (16, (1.0,), 1)])

    def test_seeded_prefill_replays_requests_with_distinct_prefixes_for_repeated_sizes(self):
        url = 'http://127.0.0.1:9'
        argv = ['bench_streams.py', url, '--prefill-only', '--seed', '0', '--sizes', '500,500', '--reps', '2']
        stats = prefill_sample(500, 44, 2, 3)

        def requests_at(timestamp):
            with (patch.object(streams.sys, 'argv', argv), patch.object(streams.client, 'API_URL', url),
                  patch.object(streams.client, 'model_id', return_value='m'),
                  patch.object(streams.client, 'model_sampling', return_value={}),
                  patch.object(streams.time, 'time', return_value=timestamp),
                  patch.object(streams.time, 'time_ns', return_value=timestamp * 10**9),
                  patch.object(streams.B, 'run', return_value=stats) as run,
                  contextlib.redirect_stdout(io.StringIO())):
                streams.main()
            return run.call_args_list

        requests = requests_at(100)
        self.assertEqual(requests, requests_at(200))
        self.assertEqual([request.kwargs['seed'] for request in requests], [0, 1, 0, 1])
        self.assertEqual(len({request.args[0].split('.', 1)[0] for request in requests}), 4)

    def test_rejects_negative_seed_and_seed_with_ratchet_before_any_requests(self):
        for options, reason in ((['--seed', '-1'], 'nonnegative'),
                                (['--seed', '0', '--ratchet', 'tune', '--profile', 'plain', '--build', 'test'],
                                 'cannot be used with --ratchet')):
            argv = ['bench_streams.py', 'http://127.0.0.1:9', *options]
            err = io.StringIO()
            with (self.subTest(options=options), patch.object(streams.sys, 'argv', argv),
                  patch.object(streams.client, 'model_id') as model_id, patch.object(streams.client, 'run') as run,
                  contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stopped):
                streams.main()
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn(reason, err.getvalue())
            model_id.assert_not_called()
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
