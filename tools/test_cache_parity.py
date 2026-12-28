"""Short cache parity at the HTTP boundary. All requests stay in-process."""
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cache_long
import cache_parity
import client


class ShortRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cold = Path(tmp.name) / 'cold.json'
        self.warm = Path(tmp.name) / 'warm.json'
        self.fixtures = {'text': ('opening', ('next?', 'third?', 'title?')),
                         'image': ([{'type': 'text', 'text': 'picture'}], ('left?', 'right?', 'both?'))}

    def run_tool(self, record=False, changes=None, budget=None, model='model', version='1.4.2', lanes=1,
                 window=262144, busy=0):
        self.posts = []
        if budget is None:
            budget = 0 if record else 8 << 30

        def post(path, body, timeout):
            self.assertEqual(path, '/v1/chat/completions')
            index = len(self.posts)
            self.posts.append(copy.deepcopy(body))
            turn = (len(body['messages']) - 1) // 2
            row = dict(prompt=3000, cached=0 if record or not turn else 2700, completion=8, finish='stop',
                       text=f'private response {index % 8}', token_sha='52d1', drafts=True, sampling='greedy', tps=50)
            row.update((changes or {}).get(index, {}))
            return {'choices': [{'message': {'content': row['text']}, 'finish_reason': row['finish']}],
                    'usage': {'prompt_tokens': row['prompt'], 'completion_tokens': row['completion'],
                              'prompt_tokens_details': {'cached_tokens': row['cached']}},
                    'tensorfold': {'token_sha': row['token_sha'], 'sampling': row['sampling'], 'drafts': row['drafts'],
                                   'seconds': 7 / row['tps'], 'tokens_per_second': row['tps'], 'prefill_seconds': 1},
                    'speculative': {'rounds': 5, 'drafted': 12 if row['drafts'] else 0,
                                    'accepted': 6 if row['drafts'] else 0}}

        argv = ['cache_parity.py', '--record' if record else '--compare', str(self.cold)]
        if not record:
            argv.extend(['--receipt', str(self.warm)])
        with (patch.object(sys, 'argv', argv), patch.object(client, 'model_id', return_value=model),
              patch.object(client, 'server_version', return_value=version), patch.object(client, 'window', return_value=window),
              patch.object(client, 'load_status', return_value={'lanes': lanes, 'running': busy, 'waiting': 0}),
              patch.object(client, 'get_json', return_value={'prompt_cache_plan': {'budget_bytes': budget}}),
              patch.object(cache_parity, 'conversations', return_value=self.fixtures),
              patch.object(client, 'post_json', side_effect=post),
              contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(out),
              self.assertRaises(SystemExit) as stopped):
            client.run(cache_parity.main)
        self.assertNotIn('private response', out.getvalue())
        return stopped.exception.code

    def record(self):
        self.assertEqual(self.run_tool(record=True), client.PASS)
        self.assertEqual(self.cold.stat().st_mode & 0o777, 0o600)
        return json.loads(self.cold.read_text())

    def test_two_identical_cold_passes_and_a_private_warm_receipt(self):
        doc = self.record()
        self.assertEqual(len(self.posts), 16)
        opening = self.posts[:8]
        self.assertEqual(opening, self.posts[8:])
        self.assertEqual(doc['conversations']['text']['turns'][1]['request'],
                         hashlib.sha256(json.dumps(opening[1]).encode()).hexdigest())
        self.assertEqual(self.run_tool(changes={2: {'tps': 12.5}}), client.PASS)
        self.assertEqual(self.posts, opening)
        self.assertEqual(self.warm.stat().st_mode & 0o777, 0o600)
        self.assertNotIn('private response', self.warm.read_text())
        receipt = json.loads(self.warm.read_text())
        self.assertEqual(receipt['record_sha256'], hashlib.sha256(self.cold.read_bytes()).hexdigest())
        turn = receipt['conversations']['text'][2]
        self.assertEqual((turn['resumed'], turn['decode_tps'], turn['accepted'], turn['drafted']), (.9, 12.5, 6, 12))

    def test_bad_or_unstable_cold_evidence_writes_no_record(self):
        for index, change, code in ((0, {'cached': 1}, client.FAIL), (4, {'finish': 'length'}, client.FAIL),
                                    (1, {'text': ' '}, client.FAIL), (2, {'completion': 0}, client.FAIL),
                                    (3, {'sampling': 'exact'}, client.FAIL), (8, {'token_sha': '1919'}, client.FAIL),
                                    (10, {'text': 'different'}, client.FAIL), (11, {'drafts': False}, client.FAIL),
                                    (12, {'cached': 1}, client.FAIL), (13, {'token_sha': None}, client.UNCHECKED),
                                    (5, {'sampling': None}, client.UNCHECKED), (6, {'drafts': None}, client.UNCHECKED)):
            with self.subTest(index=index, change=change):
                self.assertEqual(self.run_tool(record=True, changes={index: change}), code)
                self.assertFalse(self.cold.exists())

    def test_replay_does_not_propagate_a_changed_answer_into_subsequent_requests(self):
        self.record()
        requests = self.posts[:8]
        self.assertEqual(self.run_tool(changes={0: {'text': 'different'}}), client.FAIL)
        self.assertEqual(self.posts, requests)

    def test_every_followup_requires_reuse_and_reply_evidence(self):
        self.record()
        for changes, expected in (({'cached': 2700}, client.PASS), ({'cached': 2699}, client.FAIL),
                                  ({'cached': 3001}, client.FAIL), ({'prompt': 3001}, client.FAIL),
                                  ({'completion': 7}, client.FAIL), ({'finish': 'length'}, client.FAIL),
                                  ({'token_sha': '917c'}, client.FAIL), ({'drafts': False}, client.FAIL),
                                  ({'token_sha': None}, client.UNCHECKED), ({'cached': None}, client.UNCHECKED),
                                  ({'finish': None}, client.UNCHECKED), ({'drafts': None}, client.UNCHECKED)):
            with self.subTest(changes=changes):
                self.assertEqual(self.run_tool(changes={5: changes}), expected)
        self.assertEqual(self.run_tool(changes={0: {'cached': 3000}}), client.UNCHECKED)

    def test_wrong_server_or_cache_budget_is_refused_before_chat(self):
        self.record()
        for args in ({'model': 'other'}, {'version': 'other'}, {'lanes': 2}, {'window': 65536}, {'budget': 0},
                     {'record': True, 'budget': 1}, {'budget': False}, {'busy': 1}):
            with self.subTest(args=args):
                self.assertNotEqual(self.run_tool(**args), client.PASS)
                self.assertEqual(self.posts, [])

    def test_rejects_legacy_partial_and_mismatched_history_before_any_chat(self):
        original = self.record()
        for mutate in (lambda d: d.pop('schema'), lambda d: d['settings'].update(seed=123),
                       lambda d: d['conversations'].pop('image'),
                       lambda d: d['conversations']['text']['turns'][1].update(text='changed'),
                       lambda d: d['conversations']['text']['repeat'][2].update(token_sha='abc'),
                       lambda d: d['conversations']['text']['repeat'][0].update(cached=False),
                       lambda d: d['conversations']['image']['turns'].pop(),
                       lambda d: d['conversations']['image']['turns'][0].pop('sampling')):
            with self.subTest(mutate=mutate):
                doc = copy.deepcopy(original)
                mutate(doc)
                self.cold.write_text(json.dumps(doc))
                self.assertEqual(self.run_tool(), client.FAIL)
                self.assertEqual(self.posts, [])
        self.cold.write_text(json.dumps(original))
        self.fixtures['image'] = ('changed opening', ('left?', 'right?', 'both?'))
        self.assertEqual(self.run_tool(), client.FAIL)
        self.assertEqual(self.posts, [])

    def test_only_telemetry_that_describes_its_own_reply_is_kept(self):
        """Untrustworthy timing and draft counts must not be recorded as measurements."""
        def keeps(tensorfold, completion=8, **spec):
            r = client.Reply()
            r.usage, r.tensorfold = {'completion_tokens': completion}, tensorfold
            r.speculative = {'drafted': 12, 'accepted': 6, 'rounds': 5} | spec
            return cache_long.telemetry(r)
        good = {'tokens_per_second': 50.0, 'seconds': 0.14, 'drafts': True}
        self.assertEqual(keeps(good), {'decode_tps': 50.0, 'decode_s': 0.14, 'drafts': True, 'drafted': 12,
                                       'accepted': 6, 'rounds': 5, 'acceptance': 0.5})
        for tensorfold, completion, kept, drafts in (
                ({'tokens_per_second': 40.0, 'seconds': 1.0, 'drafts': True}, 8, (None, None), True),
                ({'tokens_per_second': 39.0, 'seconds': 1.0, 'drafts': True}, 40, (39.0, 1.0), True),
                ({'seconds': 0.14, 'drafts': True}, 8, (None, None), True),
                (good | {'tokens_per_second': -1.0}, 8, (None, None), True),
                (good | {'seconds': float('nan')}, 8, (None, None), True),
                ({'tokens_per_second': 1.0, 'seconds': 39.0, 'drafts': True}, 40, (1.0, 39.0), True),
                (good | {'drafts': 1}, 8, (50.0, 0.14), None)):
            with self.subTest(tensorfold=tensorfold, completion=completion):
                m = keeps(tensorfold, completion)
                self.assertEqual((m['decode_tps'], m['decode_s'], m['drafts']), (*kept, drafts))
        for spec in ({'accepted': 13}, {'rounds': 0}, {'drafted': -1}, {'accepted': 1.5}):
            with self.subTest(spec=spec):
                m = keeps(good, **spec)
                self.assertEqual((m['drafts'], m['drafted'], m['accepted'], m['rounds'], m['acceptance']),
                                 (None, None, None, None, None))
                self.assertEqual((m['decode_tps'], m['decode_s']), (50.0, 0.14))
        m = keeps(good | {'drafts': False}, drafted=0, accepted=0)
        self.assertEqual((m['drafts'], m['drafted'], m['rounds'], m['acceptance']), (False, 0, 5, None))
        m = keeps(good | {'drafts': False})
        self.assertEqual((m['drafts'], m['drafted'], m['rounds']), (None, None, None))
