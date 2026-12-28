"""agent_cache.py against a scripted in-process server: the fixed agentic program, cache off then on.

The fake answers the tool's real request path (client.post_json, client.get_json, client._open) with replies shaped
like the engine's: a greedy answer that depends only on the request, a cache that resumes what it kept under the
request's API key, /metrics reason counters and a /v1/memory budget. A wrong reply is FAIL; a missing count, hash or
counter is UNCHECKED; an edit, a swapped or added document, a compaction and the pressure request lose reuse by design.
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_cache
import cache_long
import client

GIB = 1 << 30
KEY, KEY2 = 'first-test-key', 'second-test-key'
SECRET = 'zz-private-answer-zz'
METRICS = ''.join(f'tensorfold:prompt_cache_lookups_total{{reason="{r}"}} 0\n'
                  f'tensorfold:prompt_cache_lost_tokens_total{{reason="{r}"}} 0\n' for r in agent_cache.REASONS)


def rendered(body):
    """The fake's token stream of one request: image placeholders, file parts and text, four characters a token."""
    tools = body.get('tools') or []
    out = ['<tools>'] + [t['function']['name'] for t in tools]
    for m in body['messages']:
        out.append(m['role'])
        c = m.get('content')
        for part in (c if isinstance(c, list) else [{'type': 'text', 'text': c or ''}]):
            if part['type'] == 'image_url':
                digest = hashlib.sha256(part['image_url']['url'].encode()).hexdigest()[:8]
                out += ['<image>'] + [digest + f'-{i}' for i in range(16)] + ['</image>']
            elif part['type'] == 'file':
                out += ['<file>', part['file'].get('file_data', part['file'].get('file_url', '')), '</file>']
            else:
                out += [part['text'][i:i + 4] for i in range(0, len(part['text']), 4)]
        for call in m.get('tool_calls') or []:
            out += ['<call>', call['function']['name'], call['function']['arguments'], '</call>']
    return out


class Server:
    """What the tool talks to. `reused` is the share of the longest kept prefix (under the same key) a request resumes."""

    def __init__(self, lanes=1, budget_gib=0, reused=1.0, shared_keys=False, wrong=None, no_metrics=False,
                 no_hash=False, why=True, fresh=False, lost=0, busy=0, drift=None):
        self.lanes, self.budget_gib, self.reused, self.shared_keys = lanes, budget_gib, reused, shared_keys
        self.wrong, self.no_metrics, self.no_hash, self.why, self.fresh = wrong, no_metrics, no_hash, why, fresh
        self.lost, self.busy, self.drift, self.posts, self.chat = lost, busy, drift, [], 0
        self.kept, self.counts = [], {f: dict.fromkeys(agent_cache.REASONS, 0) for f in ('lookups', 'lost')}

    def load(self, timeout=30):
        return {'lanes': self.lanes, 'running': self.busy, 'waiting': 0}

    def get_json(self, path, timeout=30):
        if path == '/v1/models':
            self.authorized = True
            return {'data': [{'id': 'm', 'capabilities': {'cache_salt': True, 'prompt_cache': True}}]}
        if path == '/stats':
            return {'prompt_cache': dict.fromkeys(cache_long.STATS_FIELDS, 0) | {'budget_bytes': self.budget_gib * GIB}}
        assert path == '/v1/memory', path
        return {'prompt_cache_plan': {'budget_bytes': self.budget_gib * GIB}}

    def metrics(self, path, body, timeout):
        assert (path, body) == ('/metrics', None)
        if self.no_metrics:
            raise client.ApiError('/metrics answered HTTP 404')
        # the engine's two families: lookups_total and lost_tokens_total (docs/api.md, Metrics)
        text = ''.join(f'tensorfold:prompt_cache_{series}_total{{reason="{r}"}} {n}\n'
                       for name, series in (('lookups', 'lookups'), ('lost', 'lost_tokens'))
                       for r, n in self.counts[name].items())
        return io.BytesIO(text.encode())

    def post(self, path, body, timeout):
        assert path == '/v1/chat/completions'
        stream = rendered(body)
        prompt = len(stream)
        key = client._headers(client.endpoint())['Authorization'].removeprefix('Bearer ')
        self.chat += 1
        cached, reason, lost = 0, 'none', 0
        if self.budget_gib:
            best = 0
            # a state is found by a later request of the same key, unless the server salts nothing by key
            others = [tokens for k, tokens in self.kept if self.shared_keys or k == key]
            for tokens in others:
                n = 0
                for a, b in zip(tokens, stream):
                    if a != b:
                        break
                    n += 1
                best = max(best, n)
            # a kept state covers the whole earlier prompt, so a clean follow-up resumes `best` less a few tokens
            if best and body['max_tokens'] == agent_cache.MAX_TOKENS:
                cached = int(best * self.reused)
            lost = self.lost
            reason = 'none' if cached >= agent_cache.MIN_RESUMED * prompt else 'evicted' if best else 'cold'
            if self.fresh and len(self.posts) == 0:
                cached = int(prompt * 0.99)
                reason = 'none'
            self.counts['lookups'][reason] += 1
            self.counts['lost'][reason] += lost
            self.kept.append((key, stream))
        self.posts.append((key, copy.deepcopy(body)))
        token = hashlib.sha256(json.dumps([stream, body['max_tokens']]).encode()).hexdigest()[:12]
        text = f'{SECRET} answer {token}.'
        if self.drift and len(self.posts) in self.drift:
            token, text = '0' * 12, SECRET + ' drifted.'
        elif self.wrong and len(self.posts) == self.wrong:
            token, text = '0' * 12, SECRET + ' wrong.'
        tf = {'token_sha': None if self.no_hash else token, 'sampling': 'greedy', 'drafts': True,
              'prefill_seconds': 0.4, 'time_to_first_token': 0.5}
        if self.why:
            tf['prompt_cache'] = {'reason': reason, 'shared': best if self.budget_gib and best else 0,
                                  'resumed': cached, 'lost': lost}
        return {'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': prompt, 'completion_tokens': 8,
                          'prompt_tokens_details': {'cached_tokens': cached}},
                'tensorfold': tf, 'speculative': {'rounds': 3, 'drafted': 6, 'accepted': 3}}


class AgentCache(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cold, self.warm = self.dir / 'cold.json', self.dir / 'warm.json'
        self.keys = patch.dict(os.environ, {'API_KEY': KEY, 'SECOND_API_KEY': KEY2})
        self.keys.start()
        self.addCleanup(self.keys.stop)

    def run_tool(self, server, argv):
        out = io.StringIO()
        with (patch.object(client, 'model_id', return_value='m'), patch.object(client, 'server_version', return_value='1.4.2'),
              patch.object(client, 'window', return_value=262144),
              patch.object(client, 'count_tokens', side_effect=lambda t: len(t) // 4),
              patch.object(client, 'load_status', side_effect=server.load),
              patch.object(client, 'get_json', side_effect=server.get_json),
              patch.object(client, '_open', side_effect=server.metrics),
              patch.object(client, 'post_json', side_effect=server.post),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(out),
              self.assertRaises(SystemExit) as stopped):
            client.run(lambda: agent_cache.main(argv))
        return stopped.exception.code, out.getvalue()

    def record(self, server=None, *extra):
        server = server or Server()
        argv = ['--record', str(self.cold), '--pressure-tokens', '240000', *extra]
        status, out = self.run_tool(server, argv)
        return status, out, server, (json.loads(self.cold.read_text()) if self.cold.exists() else None)

    def compare(self, server, *extra, pdf=()):
        argv = ['--compare', str(self.cold), '--receipt', str(self.warm), '--cache-gib', '8',
                '--pressure-tokens', '240000', *pdf, *extra]
        status, out = self.run_tool(server, argv)
        return status, out, (json.loads(self.warm.read_text()) if self.warm.exists() else None)

    def test_cold_record_is_private_and_complete(self):
        status, out, server, doc = self.record()
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(len(doc['turns']), 32)
        self.assertGreaterEqual(len(doc['turns']), 24)
        self.assertEqual(self.cold.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(SECRET, out + self.cold.read_text())
        self.assertNotIn(KEY, out + self.cold.read_text())
        self.assertNotIn(KEY2, out + self.cold.read_text())
        keys_sent = [k for k, _ in server.posts]
        self.assertEqual(keys_sent[-3:], [KEY, KEY2, KEY], 'the last three cold turns are the key-salt control: '
                         'API_KEY, SECOND_API_KEY, API_KEY')
        self.assertEqual(set(keys_sent), {KEY, KEY2})
        row = doc['turns'][0]
        self.assertEqual(row['request'], cache_long.body_hash(server.posts[0][1]))
        for field in ('prompt', 'cached', 'completion', 'finish', 'token_sha', 'text_sha256', 'sampling', 'drafts',
                      'prefill', 'ttft', 'e2e_s', 'lookups', 'lost', 'resumed'):
            self.assertIn(field, row)
        self.assertEqual(row['cached'], 0)
        # a cache-off server keeps no states: no finished request is counted under a reason
        self.assertEqual(row['lookups'], {})
        self.assertEqual(row['lost'], {})

    def test_warm_replay_passes_and_the_receipt_holds_no_text_or_key(self):
        self.record()
        status, out, r = self.compare(Server(lanes=1, budget_gib=8))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(r['verdict'], 'PASS')
        self.assertEqual(r['lanes'], 1)
        self.assertEqual((r['cache_gib'], r['budget_bytes']), (8, 8 << 30))
        self.assertEqual(r['record_sha256'], hashlib.sha256(self.cold.read_bytes()).hexdigest())
        self.assertEqual(len(r['turns']), 32)
        self.assertEqual(r['reuse']['reuse']['turns'], 16)
        self.assertGreaterEqual(r['reuse']['reuse']['min'], 0.9)
        self.assertEqual(r['reuse']['loss']['turns'], 4)
        self.assertNotIn(SECRET, out + self.warm.read_text())
        self.assertNotIn(KEY, out + self.warm.read_text())
        self.assertNotIn(KEY2, out + self.warm.read_text())
        self.assertEqual(self.warm.stat().st_mode & 0o777, 0o600)

    def test_lane_count_may_differ_and_each_replay_is_the_recorded_request(self):
        self.record()
        for lanes in (1, 2, 4, 6):
            with self.subTest(lanes=lanes):
                server = Server(lanes=lanes, budget_gib=8)
                status, out, r = self.compare(server)
                self.assertEqual(status, client.PASS, out)
                self.assertEqual((r['lanes'], r['cold_lanes']), (lanes, 1))
                bodies = [cache_long.body_hash(b) for _, b in server.posts]
                self.assertEqual(bodies[26:], [bodies[7], bodies[12], bodies[24], bodies[7], bodies[7], bodies[7]])
                self.assertTrue(all(row['expect'] != 'reuse' for row in r['turns'][25:]))
                self.assertEqual(len({k for k, _ in server.posts}), 2)

    def test_salt_per_key_is_explicitly_exercised(self):
        status, out, server, doc = self.record()
        self.assertEqual(status, client.PASS, out)
        # the same warmed request: own key, the other key, the own key again
        self.assertEqual([k for k, _ in server.posts[-3:]], [KEY, KEY2, KEY])
        server = Server(budget_gib=8)
        status, out, r = self.compare(server)
        self.assertEqual(status, client.PASS, out)
        # the same warmed request: own key, the other key, the own key again
        own, other, again = server.posts[-3:]
        self.assertEqual((own[0], other[0], again[0]), (KEY, KEY2, KEY))
        bodies = [cache_long.body_hash(b) for _, b in server.posts]
        self.assertEqual(bodies[-1], bodies[-3])
        self.assertEqual(bodies[-2], bodies[-3])
        self.assertEqual(bodies[7], bodies[-3])
        self.assertTrue(all(row['resumed'] >= 0.9 for row in r['turns'][-3:] if row['label'] != 'salt/other-key'))
        self.assertEqual(r['turns'][-2]['resumed'], 0)
        self.assertTrue(any('salt:' in n for n in r['notes']))
        server = Server(budget_gib=8, shared_keys=True)
        status, out, _ = self.compare(server)
        self.assertEqual(status, client.FAIL)
        self.assertIn('the keys share prompt states', out)

    def test_complete_tool_only_answers_match_by_call_and_arguments_not_server_ids(self):
        class Agent(Server):
            path = 'src/pool.py'

            def post(self, *args):
                response = super().post(*args)
                if self.chat == 4:
                    response['choices'][0] = {'finish_reason': 'tool_calls', 'message': {'content': None,
                        'tool_calls': [{'id': 'new' if self.budget_gib else 'old', 'function': {
                            'name': 'read_file', 'arguments': json.dumps({'path': self.path})}}]}}
                return response

        status, out, _, doc = self.record(Agent())
        self.assertEqual(status, client.PASS, out)
        self.assertNotIn(Agent.path, json.dumps(doc))
        warm = Agent(budget_gib=8)
        self.assertEqual(self.compare(warm)[0], client.PASS)
        warm = Agent(budget_gib=8)
        warm.path = 'src/timer.py'
        self.assertEqual(self.compare(warm)[0], client.FAIL)
        bad = Agent()
        bad.path = False
        self.assertEqual(self.record(bad)[0], client.FAIL)

    def test_a_warm_reply_with_other_tokens_fails(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8, wrong=5))
        self.assertEqual(status, client.FAIL)
        self.assertIn('token_sha differs from the cold reply', out)
        self.assertEqual(r['verdict'], 'FAIL')

    def test_a_turn_written_to_lose_reuse_is_not_a_mismatch(self):
        self.record()
        for reused in (0.0, 0.2, 0.5):
            with self.subTest(reused=reused):
                status, out, r = self.compare(Server(budget_gib=8, reused=reused))
                self.assertEqual(status, client.FAIL, out)   # the 16 reuse turns still need 90%
                self.assertIn('need at least 90%', out)
        self.assertEqual(self.compare(Server(budget_gib=8, lost=40))[0], client.PASS)

    def test_a_turn_that_should_resume_too_little_fails(self):
        self.record()
        server = Server(budget_gib=8)
        orig = server.post

        def post(path, body, timeout):
            r = orig(path, body, timeout)
            # main/1: the follow-up whose history ends with the question about where the test lives
            last = body['messages'][-1]['content']
            if isinstance(last, str) and last.startswith('Which file most likely holds the test'):
                r['usage']['prompt_tokens_details']['cached_tokens'] = 10
            return r
        server.post = post
        status, out, _ = self.compare(server)
        self.assertEqual(status, client.FAIL)
        self.assertIn('FAIL: main/1 (follow_up): resumed 10 of ', out)
        # the reply's own reason disagrees with the tampered usage: reported, and never turned into a pass
        self.assertIn('usage says 10', out)

    def test_a_reused_opening_on_a_warm_server_is_unchecked(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8, fresh=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('this server was not fresh', out)

    def test_a_server_that_is_not_idle_or_wrong_is_refused_before_any_chat(self):
        self.record()
        for server, code, text in ((Server(lanes=2, budget_gib=8, busy=1), client.CANNOT_RUN, 'dedicated idle server'),
                                   (Server(lanes=1, budget_gib=8), client.PASS, 'PASS'),
                                   (Server(budget_gib=4), client.FAIL, 'not the 8589934592 bytes'),
                                   (Server(lanes=6, budget_gib=8), client.PASS, 'PASS')):
            with self.subTest(server=server.lanes, budget=server.budget_gib):
                status, out, _ = self.compare(server)
                self.assertEqual(status, code, out)
                self.assertIn(text, out)

    def test_unreadable_metrics_leave_the_reason_counters_unverified(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8, no_metrics=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('reason counters unverified', out)
        self.assertEqual(r['counters'], {'lookups': None, 'lost': None})
        self.assertIsNone(r['turns'][0]['lookups'])

    def test_a_wrong_record_shape_or_another_model_is_refused_before_chat(self):
        _, _, server, original = self.record()
        self.assertEqual(len(server.posts), 32)
        for mutate in (lambda d: d.update(model='other'), lambda d: d.update(verdict='FAIL'),
                       lambda d: d['turns'].pop(), lambda d: d['turns'][3].update(request='0' * 64),
                       lambda d: d['turns'][5].update(cached=4), lambda d: d['turns'][9].update(finish='length'),
                       lambda d: d['turns'][1].pop('token_sha'), lambda d: d.update(pressure_tokens=30000),
                       lambda d: d.update(pdf=False), lambda d: d.update(settings={'seed': 1}),
                       lambda d: d.update(lanes=4), lambda d: d['turns'][1].update(cached=False),
                       lambda d: d['turns'][-1].update(text_sha256='a' * 64)):
            with self.subTest(mutate=mutate):
                doc = copy.deepcopy(original)
                mutate(doc)
                self.cold.write_text(json.dumps(doc))
                server = Server(budget_gib=8)
                status, out, _ = self.compare(server)
                self.assertEqual((status, server.chat), (client.FAIL, 0), out)
        self.cold.write_text(json.dumps(original))
        server = Server(budget_gib=8)
        status, out, _ = self.compare(server, pdf=('--no-pdf',))
        self.assertEqual((status, server.chat), (client.FAIL, 0))
        self.assertIn('was recorded with PDF parts', out)

    def test_no_pdf_fixtures_match_a_record_made_with_no_pdf(self):
        status, out, _, _ = self.record(Server(), '--no-pdf')
        self.assertEqual(status, client.PASS, out)
        status, out, r = self.compare(Server(budget_gib=8), pdf=('--no-pdf',))
        self.assertEqual(status, client.PASS, out)

    def test_missing_hashes_and_counts_are_unchecked_never_invented(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8, no_hash=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('missing token_sha', out)
        self.assertTrue(all(row['token_sha'] is None for row in r['turns']))
        server = Server(budget_gib=8)
        orig = server.post

        def post(path, body, timeout):
            r = orig(path, body, timeout)
            if len(server.posts) == 2:
                r['usage'].pop('prompt_tokens_details')
            return r
        server.post = post
        status, out, _ = self.compare(server)
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('the server reports no prompt or cached-token count', out)

    def test_per_turn_reasons_agree_with_the_reply_and_the_counters(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8))
        self.assertEqual(status, client.PASS, out)
        reuse = [row for row in r['turns'] if row['expect'] == 'reuse']
        self.assertTrue(all(row['why']['reason'] == 'none' for row in reuse))
        self.assertTrue(all(row['lookups'] == {'none': 1} for row in reuse))
        opening = r['turns'][0]                     # a fresh warm server: nothing was kept, the store says cold
        self.assertEqual((opening['why']['reason'], opening['lookups']), ('cold', {'cold': 1}))
        self.assertEqual({row['expect'] for row in r['turns'] if row['why']['reason'] != 'none'},
                         {'fresh', 'loss', 'any'})

    def test_a_reply_reason_that_contradicts_its_usage_or_counters_is_unchecked(self):
        self.record()
        for field, value in (('resumed', 5), ('reason', 'not-a-reason'), ('shared', -1)):
            with self.subTest(field=field):
                server = Server(budget_gib=8)
                orig = server.post

                def post(path, body, timeout, field=field, value=value):
                    r = orig(path, body, timeout)
                    if r['tensorfold'].get('prompt_cache') and len(server.posts) == 3:
                        r['tensorfold']['prompt_cache'][field] = value
                    return r
                server.post = post
                status, out, _ = self.compare(server)
                self.assertEqual(status, client.UNCHECKED, out)

    def test_without_tensorfold_prompt_cache_the_counters_still_verify_the_run(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=8, why=False))
        self.assertEqual(status, client.PASS, out)
        self.assertTrue(all(row['why'] is None for row in r['turns']))
        self.assertIn('no reply carried tensorfold.prompt_cache', out)

    def test_the_receipt_cannot_overwrite_the_cold_record(self):
        self.record()
        original = self.cold.read_bytes()
        argv = ['--compare', str(self.cold), '--receipt', str(self.cold), '--cache-gib', '8', '--pressure-tokens', '240000']
        status, out = self.run_tool(Server(budget_gib=8), argv)
        self.assertEqual(status, client.CANNOT_RUN)
        self.assertIn('would overwrite', out)
        self.assertEqual(self.cold.read_bytes(), original)

    def test_keys_and_their_absence_are_reported_without_naming_them(self):
        for env, text in (({'API_KEY': '', 'SECOND_API_KEY': KEY2}, 'set API_KEY and SECOND_API_KEY'),
                          ({'API_KEY': KEY, 'SECOND_API_KEY': KEY}, 'must be another')):
            with self.subTest(env=env):
                with patch.dict(os.environ, env):
                    status, out = self.run_tool(Server(), ['--record', str(self.dir / 'c2.json')])
                self.assertEqual(status, client.CANNOT_RUN)
                self.assertIn(text, out)
                self.assertNotIn(KEY, out)
                self.assertNotIn(KEY2, out)

    def test_keys_never_enter_a_receipt_even_when_a_server_echoes_one(self):
        self.record()

        class Echo(Server):
            def post(self, path, body, timeout):
                r = Server.post(self, path, body, timeout)
                r['tensorfold']['echo'] = KEY
                return r
        status, out, _ = self.compare(Echo(budget_gib=8))
        self.assertEqual(status, client.PASS, out)
        self.assertNotIn(KEY, self.warm.read_text())

    def test_another_pressure_size_is_refused(self):
        self.record()
        status, out, _ = self.compare(Server(budget_gib=8), '--pressure-tokens', '30000')
        self.assertEqual(status, client.FAIL)
        self.assertIn('was recorded with --pressure-tokens 240000', out)

    def test_the_cold_pass_needs_a_one_lane_zero_budget_server(self):
        for server, code, text in ((Server(lanes=4), client.CANNOT_RUN, 'one-lane server'),
                                   (Server(budget_gib=8), client.FAIL, 'PROMPT_CACHE_GIB=0')):
            with self.subTest(lanes=server.lanes, budget=server.budget_gib):
                status, out, _, doc = self.record(server)
                self.assertEqual(status, code, out)
                self.assertIn(text, out)
                self.assertIsNone(doc)

    def test_the_program_is_reproducible_and_sends_no_tool_to_a_tool_runner(self):
        first, second = agent_cache.program(4.2, True, 240000), agent_cache.program(4.2, True, 240000)
        self.assertEqual([t['messages'] for t in first], [t['messages'] for t in second])
        self.assertEqual(len({t['label'] for t in first}), len(first))
        kinds = {t['kind'] for t in first}
        self.assertTrue({'opening', 'follow_up', 'history_edit', 'compaction', 'image_changed', 'document_added',
                         'pressure', 'replay', 'salt'} <= kinds)
        self.assertGreaterEqual(len(first), 24)
        results = [m for t in first for m in t['messages'] if m['role'] == 'tool']
        self.assertGreaterEqual(len(results), 6)
        self.assertTrue(all(isinstance(m['content'], str) and m['tool_call_id'] and m['name'] for m in results))
        self.assertTrue(any('class ConnectionPool' in m['content'] for m in results))
        self.assertEqual([t['label'] for t in first if t['label'].startswith('subagent/')],
                         ['subagent/b0', 'subagent/c0', 'subagent/b1', 'subagent/c1', 'subagent/b2', 'subagent/c2'])
        for t in first:
            messages = t['messages']
            self.assertFalse(any(a == b for a, b in zip(messages, messages[1:])), t['label'])
        tools = first[0]['tools']
        self.assertEqual(len(tools), 5)
        self.assertEqual([t['function']['name'] for t in tools][:2], ['read_file', 'search'])

    def test_no_pdf_program_swaps_only_the_document_parts(self):
        pdf, text = agent_cache.program(4.2, True, 240000), agent_cache.program(4.2, False, 240000)
        self.assertEqual([t['label'] for t in pdf], [t['label'] for t in text])
        self.assertTrue(all(a['messages'] == b['messages'] for a, b in zip(pdf[6:8], text[6:8])))
        self.assertTrue(any(a['messages'] != b['messages'] for a, b in zip(pdf[19:20], text[19:20])))
        part = pdf[19]['messages'][1]['content'][0]
        self.assertEqual(part['type'], 'file')
        self.assertTrue(part['file']['file_data'].startswith('data:application/pdf;base64,'))
        self.assertEqual(text[19]['messages'][1]['content'][0]['type'], 'text')


class Parsing(unittest.TestCase):

    def test_metrics_series_and_their_differences(self):
        text = METRICS.replace('prompt_cache_lookups_total{reason="cold"} 0', 'prompt_cache_lookups_total{reason="cold"} 3') \
                       .replace('prompt_cache_lost_tokens_total{reason="cold"} 0', 'prompt_cache_lost_tokens_total{reason="cold"} 40')
        got = agent_cache.reasons(text)
        self.assertEqual(got['lookups']['cold'], 3)
        self.assertEqual(got['lost']['cold'], 40)
        base = agent_cache.reasons(METRICS)
        self.assertEqual(agent_cache.difference(base['lookups'], got['lookups']), {'cold': 3})
        self.assertEqual(agent_cache.difference(base['lost'], got['lost']), {'cold': 40})
        self.assertIsNone(agent_cache.difference(got['lookups'], base['lookups']))       # a counter fell
        self.assertIsNone(agent_cache.difference(None, got['lookups']))
        self.assertEqual(agent_cache.reasons(None), {'lookups': None, 'lost': None})
        self.assertEqual(agent_cache.reasons('tensorfold:prompt_tokens_total 5\n'), {'lookups': None, 'lost': None})

    def test_the_reply_reason_is_kept_only_when_well_formed(self):
        good = {'reason': 'evicted', 'shared': 90, 'resumed': 10, 'lost': 80}
        self.assertEqual(agent_cache.why_of(good), good)
        for bad in ({}, None, 'x', {'reason': 'nope', 'shared': 1, 'resumed': 1, 'lost': 0},
                    {'reason': 'none', 'shared': -1, 'resumed': 0, 'lost': 0}, {'reason': 'none', 'shared': 1.5, 'resumed': 0, 'lost': 1}):
            with self.subTest(bad=bad):
                out = agent_cache.why_of(bad)
                self.assertTrue(out is None or None in out.values())

    def test_read_metrics_ignores_what_is_not_the_family(self):
        with patch.object(client, '_open', side_effect=client.ApiError('/metrics answered HTTP 403')):
            self.assertIsNone(agent_cache.metrics_text())
        with patch.object(client, '_open', return_value=io.BytesIO(METRICS.encode())):
            self.assertIn('prompt_cache_lookups_total', agent_cache.metrics_text())


if __name__ == '__main__':
    unittest.main()
