import unittest

import bench_media
import client


class MeasurementTests(unittest.TestCase):
    def test_client_cost_is_included_without_charging_cached_image_work(self):
        r = client.Reply()
        r.first_token_s, r.seconds = 0.25, 0.75
        r.timings = {'prompt_ms': 200.0}
        r.usage = {'prompt_tokens': 324, 'completion_tokens': 12,
                   'prompt_tokens_details': {'cached_tokens': 10, 'multimodal_tokens': {'image': 256}}}
        measured = bench_media.measurements(r, 0.125, 1)
        self.assertEqual(measured['ttft_s'], 0.375)
        self.assertEqual(measured['elapsed_s'], 0.875)
        self.assertEqual(measured['prefill_s'], 0.2)
        self.assertEqual(measured['image_tokens'], 256)
        r.usage['prompt_tokens_details']['cached_tokens'] = 320
        with self.assertRaises(client.ApiError):
            bench_media.measurements(r, 0.125, 1)

    def test_resumed_visual_total_includes_the_image_in_history_only_on_opt_in(self):
        reply = client.Reply()
        reply.first_token_s, reply.seconds = .25, .75
        reply.timings = {'prompt_ms': 200.}
        reply.usage = {'prompt_tokens': 9614, 'completion_tokens': 4,
                       'prompt_tokens_details': {'cached_tokens': 9425, 'multimodal_tokens': {'image': 244}}}
        with self.assertRaises(client.ApiError):
            bench_media.measurements(reply, 0, 2)
        measured = bench_media.measurements(reply, 0, 2, history=True)
        self.assertEqual((measured['cached_tokens'], measured['image_tokens']), (9425, 244))
        # Inside the cold text allowance, the image accounting itself must
        # still reject visual tokens overlapping that prefix.
        reply.usage['prompt_tokens'] = 300
        reply.usage['prompt_tokens_details']['cached_tokens'] = 60
        with self.assertRaises(client.ApiError):
            bench_media.measurements(reply, 0, 2)
        self.assertEqual(bench_media.measurements(reply, 0, 2, history=True)['image_tokens'], 244)
        reply.usage['prompt_tokens_details']['multimodal_tokens']['image'] = 301
        with self.assertRaises(client.ApiError):
            bench_media.measurements(reply, 0, 2, history=True)

    def test_missing_image_evidence_is_not_scored_as_a_zero_cost_image(self):
        r = client.Reply()
        r.first_token_s, r.seconds = 0.25, 0.75
        r.timings = {'prompt_ms': 200.0}
        r.usage = {'prompt_tokens': 90, 'completion_tokens': 20,
                   'prompt_tokens_details': {'cached_tokens': 0}}
        with self.assertRaises(client.ApiError):
            bench_media.measurements(r, 0.125, 1)
        self.assertEqual(bench_media.measurements(r, 0.125, 0)['image_tokens'], 0)

    def test_burst_throughput_uses_wall_time_not_summed_request_time(self):
        rows = []
        for burst, duration in enumerate((1.0, 2.0, 8.0)):
            for lane in range(2):
                rows.append(dict(kind='image', mode='auto', burst=burst, burst_s=duration,
                                 correct=lane == 0, prepare_s=.1, elapsed_s=duration / (lane + 1),
                                 ttft_s=.2, prefill_s=.08, image_tokens=256, prompt_tokens=315))
        result, = bench_media.summarize(rows)
        self.assertEqual(result['requests_per_second'], 1.0)
        self.assertEqual((result['correct'], result['total']), (3, 6))

    def test_medians_count_incorrect_replies_in_the_denominator(self):
        records = [{'kind': 'image', 'mode': 'auto', 'correct': i == 1,
                    'prepare_s': .1, 'elapsed_s': i, 'ttft_s': .5,
                    'prefill_s': .25, 'image_tokens': 300, 'prompt_tokens': 350} for i in [1, 4]]
        result, = bench_media.summarize(records)
        self.assertEqual((result['correct'], result['total']), (1, 2))
        self.assertEqual(result['elapsed_s'], 2.5)
