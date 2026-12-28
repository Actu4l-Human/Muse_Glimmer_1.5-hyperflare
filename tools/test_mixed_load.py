"""Evaluate mixed-load timing and error boundaries without sleeping or relying on a scheduler's speed."""
import io
import json
import unittest
from unittest.mock import patch

import cache_long
import client
import mixed_load as ml


def stream(*chunks, done=True):
    data = b''.join(b'data: ' + json.dumps(c).encode() + b'\n\n' for c in chunks)
    return io.BytesIO(data + (b'data: [DONE]\n\n' if done else b''))


def content(value):
    return {'choices': [{'delta': {'content': value}}]}


def finish(stop='length', count=8):
    return {'choices': [{'delta': {}, 'finish_reason': stop}],
            'usage': {'prompt_tokens': 16000, 'completion_tokens': count, 'prompt_tokens_details': {'cached_tokens': 0}},
            'tensorfold': {'token_sha': 'abc123', 'sampling': 'greedy', 'drafts': True, 'prefill_seconds': .2,
                           'time_to_first_token': .5, 'seconds': .7, 'tokens_per_second': 10},
            'speculative': {'drafted': 14, 'accepted': 7, 'rounds': 7}}


PROGRESS = {'choices': [], 'tensorfold': {'progress': {'done': 8192, 'total': 16000, 'cached': 0}}}


def recorded():
    events = stream(PROGRESS, content('sensitive '), content('result'), content('!'), finish())
    with patch.object(client, '_open', return_value=events), patch.object(ml, 'now', side_effect=[10, 10.2, 10.5, 10.6, 11.2, 11.3, 11.4]):
        return ml.request('steady-1', {'max_tokens': 8, 'messages': []})


class WireTest(unittest.TestCase):
    def test_server_rate_excludes_prefill_and_gaps_exclude_progress_and_usage(self):
        r = recorded()
        self.assertEqual((r['ttft_s'], r['prefill_s'], r['decode_tps']), (.5, .2, 10))
        self.assertAlmostEqual(r['elapsed_s'], 1.4)
        self.assertEqual(r['non_prefill_s'], .3)
        self.assertAlmostEqual(max(r['gaps']), .6)
        self.assertEqual(len(r['gaps']), 2)
        self.assertNotIn('sensitive', json.dumps(r))
        self.assertNotIn('result', json.dumps(r))

    def test_no_timing_for_cut_or_error_streams(self):
        for response in (stream(content('ok'), finish(), done=False), stream(content('ok')),
                         stream(content('ok'), {'error': {'message': 'private answer'}})):
            with patch.object(client, '_open', return_value=response), self.assertRaises(client.ApiError) as caught:
                ml.request('long', {'max_tokens': 8})
            self.assertNotIn('private answer', str(caught.exception))

    def test_cancel_only_after_observed_work_and_close_only_our_response(self):
        for event, expected in ((PROGRESS, 'prefill'), (content('reply'), 'decode')):
            response = stream({'choices': []}, event, done=False)
            with patch.object(client, '_open', return_value=response):
                self.assertEqual(ml.request('cancel', {'max_tokens': 8}, cancel=True)['cancelled_at'], expected)
            self.assertTrue(response.closed)
        with patch.object(client, '_open', return_value=stream(finish())):
            self.assertIsNone(ml.request('cancel', {'max_tokens': 8}, cancel=True).get('cancelled_at'))

    def test_missing_or_inconsistent_measurement_never_passes(self):
        r = recorded()
        for delta, status in (({}, client.PASS), ({'finish': 'stop'}, client.FAIL), ({'cached': 1}, client.FAIL),
                              ({'completion': 7}, client.FAIL), ({'junk': True}, client.FAIL),
                              ({'sampling': 'exact'}, client.FAIL), ({'token_sha': None}, client.UNCHECKED),
                              ({'decode_tps': None}, client.UNCHECKED), ({'prompt': None}, client.UNCHECKED),
                              ({'drafts': False}, client.FAIL), ({'cached': None}, client.UNCHECKED)):
            with self.subTest(delta=delta):
                v = cache_long.Verdict()
                ml.check(r | delta, v)
                self.assertEqual(v.status, status)

    def test_deadline_and_recovery_are_separate_gates(self):
        ref = recorded()
        for finish_reason, elapsed, status in [('deadline', .9, 0), ('length', .3, 3), ('length', 7, 1),
                                                ('deadline', 7, 1), ('stop', .2, 1)]:
            v = cache_long.Verdict()
            ml.check_deadline(ref | {'finish': finish_reason, 'elapsed_s': elapsed, 'completion': 0}, v)
            self.assertEqual(v.status, status, finish_reason)
        for change in ({'text_sha256': 'abc'}, {'token_sha': '123'}, {'finish': 'stop'}):
            v = cache_long.Verdict()
            ml.parity([ref], [ref | change], v)
            self.assertEqual(v.status, client.FAIL)


class MeasurementTest(unittest.TestCase):
    def test_throughput_uses_whole_burst_not_sum_of_individual_rates(self):
        fast = recorded()
        slow = fast | {'name': 'steady-2', 'elapsed_s': 3.0, 'ttft_s': 1.5}
        a = ml.summarize([fast, slow], 4.0)
        self.assertEqual(a['aggregate_tps'], 4)
        self.assertEqual(a['ttft_s']['p50'], 1.0)
        self.assertEqual(a['ttft_s']['p95'], 1.45)
        self.assertAlmostEqual(a['gap_s']['max'], .6)
        self.assertEqual(a['decode_tps']['p50'], 10)
        self.assertAlmostEqual(a['slowest_over_fastest'], 1.4 / 3, places=4)

    def test_priority_changes_do_not_change_work_or_allow_reused_prompts(self):
        with patch.object(client, 'model_id', return_value='m'):
            a = ml.body('long', 1, 1000, 16, 4, 'scope-a')
            b = ml.body('long', 1, 1000, 16, 4, 'scope-b', priority='background')
            off = ml.body('long', 1, 1000, 16, 4, None)
        self.assertNotIn('cache_salt', off)
        self.assertNotIn('priority', a)
        self.assertEqual(b.pop('priority'), 'background')
        self.assertNotEqual(a.pop('cache_salt'), b.pop('cache_salt'))
        self.assertEqual(a, b)
        ref = recorded()
        for change in ({'prompt': 16001}, {'request': 'other'}, {'completion': 9}):
            v = cache_long.Verdict()
            ml.parity([ref], [ref | change], v)
            self.assertEqual(v.status, client.FAIL)

    def test_burst_requires_all_lanes_and_an_actual_queue(self):
        for running, waiting, status in ((4, 2, 0), (3, 2, 1), (4, 0, 3), (None, None, 3)):
            v = cache_long.Verdict()
            ml.check_load(4, running, waiting, True, v)
            self.assertEqual(v.status, status)

    def test_no_probe_on_a_busy_remote_or_incompatible_server(self):
        for host, running, lanes, budget in [('192.0.2.1', 0, 1, 0), ('localhost', 1, 1, 0),
                                             ('localhost', 0, 2, 0), ('localhost', 0, 1, 1 << 30)]:
            with (patch.object(client, 'API_URL', 'http://' + host),
                  patch.object(client, 'load_status', return_value={'lanes': lanes, 'running': running, 'waiting': 0}),
                  patch.object(ml.cache_parity, 'funded', return_value=budget), patch.object(client, '_open') as send,
                  self.assertRaises(client.ApiError)):
                ml.preflight(1, 0)
            send.assert_not_called()

    def test_adaptive_evidence_requires_a_real_cut_and_complete_accounting(self):
        for widths, want in (([2048, 1024, 1536, 392], client.PASS), ([3072, 1928], client.UNCHECKED),
                             ([2048, 1024, 1536], client.FAIL), ([2048, True, 2951], client.FAIL),
                             (None, client.UNCHECKED), ([3976, 1024], client.FAIL)):
            v = cache_long.Verdict()
            ml.check_adaptive({'prompt': 5000, 'cached': 0, 'prefill_widths': widths}, 1, v)
            self.assertEqual(v.status, want, widths)
        v = cache_long.Verdict()
        ml.check_adaptive({'prompt': 5000, 'cached': 0, 'prefill_widths': [2048, 2048, 904]}, 0, v)
        self.assertEqual(v.status, client.UNCHECKED)

    def test_restored_long_prefill_must_reuse_state_and_preserve_tokens(self):
        original = recorded()
        for change, status in (({'cached': 15990}, client.PASS), ({'cached': 12000}, client.FAIL),
                               ({'cached': 15990, 'token_sha': '123'}, client.FAIL),
                               ({'cached': 15990, 'text_sha256': 'wrong'}, client.FAIL),
                               ({'cached': None}, client.UNCHECKED)):
            v = cache_long.Verdict()
            ml.check_replay(original, original | change, v)
            self.assertEqual(v.status, status, change)

    def test_released_lane_is_not_a_drained_request_handler(self):
        busy = {'running': 0, 'waiting': 0, 'http_active': {'chat_completions': 1}}
        drained = busy | {'http_active': {'chat_completions': 0}}
        with patch.object(client, 'load_status', side_effect=[busy, drained]), \
                patch.object(ml, 'now', side_effect=[10, 10.1, 10.4]):
            self.assertAlmostEqual(ml.idle(), .4)

    def test_one_counted_disconnect_required(self):
        for before, after, status in [(0, 1, 0), (1, 1, 1), (2, 1, 1), (None, 2, 3), (0, 2, 3)]:
            v = cache_long.Verdict()
            ml.check_disconnect(before, after, v)
            self.assertEqual(v.status, status)


if __name__ == '__main__':
    unittest.main()
