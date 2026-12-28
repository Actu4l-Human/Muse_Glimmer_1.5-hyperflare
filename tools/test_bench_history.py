import json
import os
import unittest
from unittest.mock import patch

import bench_history as bench
import client


class HistoryTests(unittest.TestCase):
    def test_grade_real_answers_without_replacing_a_wrong_one_with_reference_text(self):
        # Both policies must see actual prior replies. Using known values in the history
        # instead would conceal precisely the propagation error this trial checks for.
        seen = []

        def send(path, body, timeout, **options):
            seen.append(json.loads(json.dumps(body)))
            first = len(body['messages']) == 2
            content = '8888888' if first else '2222222'
            return self.stream(content, 0 if first else 18000)

        rows = []
        with (patch.dict(os.environ, MODEL='trial'), patch.object(client, '_open', side_effect=send),
              patch.object(bench, 'ledger', return_value=('Only this warehouse.', [('Bay A?', '1111111'),
                                                                                   ('Bay B?', '2222222')]))):
            bench.collect(rows, reps=1, seed=29)
        self.assertEqual([r['correct'] for r in rows], [False, False, True, True])
        self.assertEqual(len(set(x['cache_salt'] for x in seen)), 2)
        for sent in seen[2:]:
            self.assertEqual(sent['messages'][2], {'role': 'assistant', 'content': '8888888'})
        self.assertNotIn('8888888', json.dumps(rows))
        self.assertNotIn('Only this warehouse.', json.dumps(rows))
        stable = [m for m in seen if m['messages'][0]['content'] == 'Only this warehouse.']
        self.assertEqual(len(stable), 2)
        self.assertEqual(stable[0]['messages'], stable[1]['messages'][:2])
        self.assertIn('10001', stable[1]['messages'][-1]['content'])
        self.assertIn('10000', stable[1]['messages'][1]['content'])

    @staticmethod
    def stream(content, cached):
        from contextlib import nullcontext
        usage = {'prompt_tokens': 18100, 'completion_tokens': 4, 'total_tokens': 18104,
                 'prompt_tokens_details': {'cached_tokens': cached}}
        events = [{'choices': [{'delta': {'content': content}, 'finish_reason': 'stop'}]},
                  {'choices': [], 'usage': usage}]
        lines = [line for ev in events for line in (f'data: {json.dumps(ev)}'.encode(), b'')]
        return nullcontext([*lines, b'data: [DONE]', b''])

    def test_does_not_credit_unrelated_cached_tokens_on_cold_start(self):
        rows = []
        with (patch.dict(os.environ, MODEL='trial'), patch.object(client, '_open', return_value=self.stream('no', 7)),
              self.assertRaises(client.ApiError)):
            bench.collect(rows, reps=1, seed=29)
        self.assertFalse(rows)
