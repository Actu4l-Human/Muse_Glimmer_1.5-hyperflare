import unittest
from types import SimpleNamespace

import bench_mixed as mixed
import client


class PreparedPanels(unittest.TestCase):
    def test_publication_schedule_preserves_all_clients_and_gradeable_media(self):
        for panel, n, graded in [('full', 504, 360), ('screen', 128, 80)]:
            media = [(SimpleNamespace(name=k, kind=k, question='What?'), [], k)
                     for k in ['image'] * 4 + ['video'] * 4 + ['pdf'] * 3]
            requests = set()
            grades = 0
            for rep, mode, index, count in mixed.schedule(panel, 9308):
                jobs = list(mixed.inputs(rep, mode, index, count, media, 9308))
                for j, (body, case, _, _) in enumerate(jobs):
                    if mode in ('long', 'mixed'):
                        self.assertEqual(case is None, j % 2 == 0)
                    if case:
                        grades += 1
                        self.assertIn(case.kind, {'stills': ['image'], 'scans': ['pdf'], 'clips': ['video']}.get(
                            mode, ['image', 'video', 'pdf']))
                    requests.add(body[0]['text'] if case else body.splitlines(keepends=True)[0])
            self.assertEqual((len(requests), grades), (n, graded))

    def test_first_token_p95_counts_slow_wrong_answers_and_longest_wall(self):
        group = [dict(task='mixed', n=2, wall_s=4.0, correct=0, graded=1,
                      rows=[dict(ttft_s=.4, output_tokens=20), dict(ttft_s=3.2, output_tokens=2)])]
        row, = mixed.aggregate(group)
        self.assertEqual((row['p95_s'], row['tok_s'], row['req_s'], row['correct']), (3.2, 5.5, .5, 0))

    def test_context_grading_demands_all_fields_in_order_and_a_natural_stop(self):
        want = ['214', '19', '87', 'Aa-7', 'Blue']
        good = '214, 19, 87, AA-7, blue.'
        for text, finish, correct in [(good, 'stop', True), (good + ', more', 'stop', False),
                                      (good, 'length', False), ('19,214,87,aa-7,Blue', 'stop', False)]:
            hits, exact = mixed.grade_context(text, finish, want)
            self.assertEqual(exact, correct)
            self.assertEqual(len(hits), 5)

    def test_replay_does_not_extrapolate_missing_token_usage_or_change_the_prefix(self):
        r = client.Reply()
        r.content, r.finish_reason, r.first_token_s, r.seconds = 'A', 'stop', .1, .2
        r.usage = {'prompt_tokens': 128392, 'completion_tokens': 4, 'prompt_tokens_details': {'cached_tokens': 0}}
        r.timings = {'prompt_ms': 100}
        for cached, previous in [(None, None), (128392, None), (128392, 128393), (128393, 128392)]:
            r.usage['prompt_tokens_details']['cached_tokens'] = cached
            with self.assertRaises(client.ApiError):
                mixed.context_row(r, 128, previous, ['a'])
        r.usage['prompt_tokens_details']['cached_tokens'] = 128392
        r.timings['prompt_ms'] = 0
        self.assertTrue(mixed.context_row(r, 128, 128392, ['a'])['exact'])
