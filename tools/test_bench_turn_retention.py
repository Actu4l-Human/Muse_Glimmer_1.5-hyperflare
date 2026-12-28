from contextlib import nullcontext
import json
import unittest
from unittest.mock import patch

import client

import bench_turn_retention as turns


class TurnRetentionTests(unittest.TestCase):
    def test_stripping_preserves_prior_calls_and_results_only_changes_next_turn(self):
        prompts = list(turns.history('ledger', 2, 2, 42))
        self.assertEqual([(turn, step) for turn, step, _ in prompts],
                         [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
        last = prompts[2][2]
        next_user = prompts[3][2]
        self.assertEqual([m['role'] for m in last], ['system', 'user', 'assistant', 'tool', 'assistant', 'tool'])
        self.assertTrue(last[2]['reasoning_content'])
        self.assertTrue(last[4]['reasoning_content'])
        self.assertFalse(any('reasoning_content' in item for item in next_user))
        for i in (2, 4):
            self.assertEqual(next_user[i]['tool_calls'], last[i]['tool_calls'])
            self.assertEqual(next_user[i + 1]['tool_call_id'], last[i]['tool_calls'][0]['id'])
            self.assertEqual(next_user[i + 1], last[i + 1])
        self.assertNotIn('1234567', str(next_user[1:]))

    def test_native_tokenizer_rejects_sampling_and_streaming_fields(self):
        def tokenize(path, data, timeout):
            unsupported = data.keys() - {'messages', 'model', 'tools', 'max_tokens',
                                         'chat_template_kwargs', 'thinking_token_budget'}
            if unsupported:
                raise client.ApiError('unsupported chat fields')
            return {'count': 3, 'tokens': [2, 3, 4]}

        events = [{'choices': [{'delta': {'reasoning_content': 'looking'}, 'finish_reason': 'length'}]},
                  {'choices': [], 'usage': {'prompt_tokens': 3, 'completion_tokens': 1,
                                            'prompt_tokens_details': {'cached_tokens': 2}}}]
        lines = [line for event in events for line in (f'data: {json.dumps(event)}'.encode(), b'')]
        start = dict(prefill_tokens=10, reused_tokens=4, snapshot_publications=3, snapshot_evictions=0)
        end = dict(prefill_tokens=11, reused_tokens=6, snapshot_publications=5, snapshot_evictions=1)
        with (patch.object(client, 'post_json', side_effect=tokenize),
              patch.object(client, '_open', return_value=nullcontext([*lines, b'data: [DONE]', b''])),
              patch.object(turns.bp, 'require_idle', side_effect=[start, end])):
            row, ids = turns.sample('model', [{'role': 'user', 'content': 'audit'}], 'private', 11,
                                    None, 'tool', 0, 1)
        self.assertEqual(ids, [2, 3, 4])
        self.assertEqual(row['cached_tokens'], 2)
        self.assertEqual(row['counters']['snapshot_evictions'], 1)
        self.assertNotIn('private', json.dumps(row))

    def test_final_follow_up_changes_only_the_last_request_and_its_isolated_replay(self):
        from types import SimpleNamespace
        calls = []
        def sample(model, messages, salt, seed, grade, phase, turn, step, **kwargs):
            calls.append((messages, salt, seed, grade, kwargs))
            return {'cached_tokens': 0}, [1, 2, turn, step]
        args = SimpleNamespace(tokens=8192, seed=7, steps=2, turns=2, pressure=0,
                               final_question=True, thinking_budget=12)
        fixture = [{'role': 'system', 'content': 'ledger'}, {'role': 'user', 'content': 'Which code?'}]
        with patch.object(turns, 'fixture', return_value=(fixture, '1234567')), \
                patch.object(turns, 'sample', side_effect=sample):
            turns.collect(args, 'model')
        base = [prompt for _, _, prompt in turns.history('ledger', 2, 2, 7)]
        self.assertEqual([c[0] for c in calls[:-2]], base[:-1])
        final, isolated = calls[-2:]
        self.assertEqual(final[0], base[-1] + [{'role': 'user', 'content': 'Which code?'}])
        self.assertEqual(final[0], isolated[0])
        self.assertNotEqual(final[1], isolated[1])
        self.assertEqual(final[2:], isolated[2:])
        self.assertNotIn('1234567', str(final[0]))

    def test_exact_answers_cannot_mask_missing_or_excess_reasoning_usage(self):
        import io
        import sys
        import tempfile
        from contextlib import redirect_stdout
        from pathlib import Path
        for used, status in ((None, client.UNCHECKED), (17, client.PASS), (18, client.FAIL)):
            rows = [dict(phase='stripped', cached_tokens=1, missed_shared_tokens=0, shared_with_previous=1,
                         wall_s=1, counters=dict(snapshot_evictions=1, prefill_tokens=1), correct=True,
                         reasoning_tokens=used, completion_tokens=20, has_answer=True) for _ in range(4)]
            with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
                    patch.object(sys, 'argv', ['bench', '--receipt', str(Path(tmp) / 'out.json')]), \
                    patch.object(client, 'endpoint', return_value='http://127.0.0.1:1'), \
                    patch.object(turns.bp, 'preflight', return_value=('m', 8)), \
                    patch.object(turns, 'collect', return_value=rows):
                self.assertEqual(turns.main(), status)

    def test_reachable_tokens_stop_at_first_divergence(self):
        self.assertEqual(turns.reachable([1, 3, 2, 4], [1, 2, 2, 4]), 1)
        self.assertEqual(turns.reachable([1, 2], [1, 2, 3]), 2)
