"""Offline checks for code locality and meaningful edit grading, without running generated code."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench_locality as bench
import client


class LocalityTests(unittest.TestCase):
    def test_arms_move_a_real_edit_without_giving_away_the_output(self):
        far, near, before, change, after = bench.fixture(329)
        self.assertNotIn(change, before)
        self.assertIn(change, after.splitlines())
        self.assertNotEqual(before, after)
        self.assertEqual(sum(a != b for a, b in zip(before.splitlines(), after.splitlines(), strict=True)), 1)
        for text in (far, near):
            self.assertEqual(text.count(before), 1)
            self.assertNotIn(after, text)
        self.assertEqual(far.replace(before, ''), near.replace(before, ''))
        self.assertGreater(len(far.split(before)[1].split()), 8000)
        self.assertLess(len(near.split(before)[1].split()), 100)

    def test_longer_attention_context_changes_only_the_gap_not_the_edit(self):
        far, near, source, change, expected = bench.fixture(813)
        long_far, long_near, *task = bench.fixture(813, extra_notes=32768)
        self.assertEqual(task, [source, change, expected])
        self.assertEqual(long_far.partition(source)[0], far.partition(source)[0])
        self.assertEqual(long_near.partition(source)[2], near.partition(source)[2])
        self.assertEqual(long_far.replace(source, ''), long_near.replace(source, ''))
        self.assertEqual(len(long_far.split()) - len(far.split()), 32768)

    def test_assembled_prompts_keep_all_cold_evidence_but_only_repeat_the_current_block(self):
        # At the largest gap, both cold layouts must still include all notes.
        far, _, source, _, expected = bench.fixture(817, extra_notes=245760)
        before, after = far.split(source)
        from smart_client import Session
        sources = {'prompt.txt': before.strip(), 'registry.py': source, 'notes.txt': after.strip()}
        session = Session(effort='off')
        cold, focused, excerpt = [bench.assembled_prompt(session, sources, 'Change REGISTRY.', focused=focus,
                                                         cached=cached)[0]
                                  for focus, cached in ((False, False), (True, False), (True, True))]
        for text in (cold, focused):
            self.assertIn(before.strip(), text)
            self.assertIn(after.strip(), text)
            self.assertEqual(text.count(source), 1)
            self.assertNotIn(expected, text)
            self.assertTrue(text.endswith('Change REGISTRY.'))
        self.assertLess(cold.index(source), cold.index(after.strip()))
        self.assertLess(focused.index(after.strip()), focused.index(source))
        self.assertIn(source, excerpt)
        self.assertNotIn(after.strip(), excerpt)

    def test_a_repeated_excerpt_keeps_the_entire_earlier_turn(self):
        sent = []

        def chat(messages, **kwargs):
            sent.append((list(messages), kwargs['cache_salt']))
            first = len(messages) == 1
            reply = client.Reply()
            reply.usage = {'prompt_tokens': 9000 if first else 9400, 'completion_tokens': 12,
                           'prompt_tokens_details': {'cached_tokens': 0 if first else 8997}}
            reply.content, reply.finish_reason = ('Ok.' if first else 'Not the requested edit.'), 'stop'
            reply.first_visible_s, reply.seconds = .5, 1.
            return reply

        with patch.object(client, 'chat', side_effect=chat):
            rows = bench.pair(329, cached=True, reverse=True)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sent[0][0], sent[2][0])
        self.assertNotEqual(sent[0][1], sent[2][1])
        for (first, key), (follow, other) in zip(sent[::2], sent[1::2]):
            self.assertEqual(first, follow[:1])
            self.assertEqual(key, other)
        self.assertEqual(sent[1][0][:-1], sent[3][0][:-1])
        self.assertEqual(sent[1][0][1], {'role': 'assistant', 'content': 'OK'})
        self.assertTrue(all(not r['setup_exact'] for r in rows))
        self.assertNotEqual(sent[1][0][-1], sent[3][0][-1])
        self.assertTrue(all(not row['correct'] and row['setup_s'] == 1 for row in rows))
        self.assertNotIn('Not the requested edit', json.dumps(rows))

    def test_partial_failure_keeps_complete_pairs_and_does_not_echo_reply_or_error(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = '  ', 'stop'
        reply.seconds = 1.5
        reply.usage = {'prompt_tokens': 9000, 'completion_tokens': 2, 'prompt_tokens_details': {'cached_tokens': 0}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'receipt.json'
            args = ['bench_locality', '--receipt', str(path), '--reps', '2']
            with (patch('sys.argv', args), patch.object(client, 'API_URL', 'http://127.0.0.1:1'),
                  patch.object(bench.bench_prefill, 'preflight'),
                  patch.object(client, 'chat', side_effect=[reply, reply, reply, client.ApiError('SECRET_OUTPUT')]),
                  redirect_stdout(io.StringIO()) as captured):
                self.assertEqual(bench.main(), client.CANNOT_RUN)
            raw = path.read_text()
        self.assertNotIn('SECRET_OUTPUT', raw + captured.getvalue())
        data = json.loads(raw)
        self.assertFalse(data['complete'])
        self.assertEqual(data['error'], 'request-or-measurement-failed')
        self.assertEqual(data['completed_pairs'], 1)
        self.assertEqual([r['correct'] for r in data['rows']], [False, False])
        self.assertIsNone(data['summary']['baseline']['median_first_visible_s'])

    def test_do_not_discard_an_unchanged_line_or_accept_partial_edits(self):
        _, _, before, _, after = bench.fixture(131)
        reply = client.Reply()
        reply.usage = {'prompt_tokens': 9001, 'completion_tokens': 280,
                       'prompt_tokens_details': {'cached_tokens': 0}}
        reply.first_visible_s, reply.seconds = .5, 2.
        reply.timings = {'draft_n': 134, 'draft_n_accepted': 113}
        for content, reason, ok in [(before, 'stop', False), (after, 'length', False),
                                    (after + '\n# note', 'stop', False), (' ' + after, 'stop', False),
                                    (after + ' ', 'stop', False), (after + '\n\n', 'stop', False),
                                    (after + '\r\n', 'stop', True), (after + '\n', 'stop', True),
                                    (after, 'stop', True)]:
            reply.content, reply.finish_reason = content, reason
            with self.subTest(reason=reason, ok=ok):
                self.assertEqual(bench.measurement(reply, after, False)['correct'], ok)
        reply.timings = {'draft_n': 10}
        with self.assertRaises(client.ApiError):
            bench.measurement(reply, after, False)
        reply.timings = {}
        self.assertIsNone(bench.measurement(reply, after, False)['offered'])
        reply.usage['prompt_tokens_details']['cached_tokens'] = 2
        with self.assertRaises(client.ApiError):
            bench.measurement(reply, after, False)


if __name__ == '__main__':
    unittest.main()
