"""cache_pressure.py against a scripted in-process server: N long agents on two keys, hot follow-ups, then noise.

The fake answers the tool's real request path (client.post_json, get_json, load_status, _open) with replies shaped
like the engine's: a greedy answer that depends only on the request, a store that resumes the longest kept prefix of
the same API key within a token capacity (oldest state evicted first, a longer turn superseding its own), /v1/load
counts of the requests in flight, /metrics reason counters and a /v1/memory budget. The key of each request is read
from the Authorization header client._headers builds, so a worker that sent another lane's key is caught. A wrong
reply, a key that resumes another key's state or a burst that never filled the lanes is FAIL; loss of reuse after
the noise is reported, never hidden; a missing count, hash or counter is UNCHECKED.
"""
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import agent_cache
import cache_long
import cache_pressure
import client

GIB = 1 << 30
KEY, KEY2 = 'first-test-key', 'second-test-key'
SECRET = 'zz-private-answer-zz'
LANES, PROMPT, PRESSURE, ROUNDS = 2, 4096, 3000, 2
TEMPLATE = 40                         # the chat template and tool names every request of the fake shares
WORDS = ('AMBER', 'BIRCH', 'CEDAR', 'DUNES', 'ELDER', 'FEN', 'GRANITE', 'HOLLIS')


def tokens_of(messages, tools):
    """The fake's token stream: a shared template, then each message's text four characters a token."""
    out = ['<template>'] * (TEMPLATE - len(tools or [])) + [t['function']['name'] for t in tools or []]
    for m in messages:
        out.append(m['role'])
        for part in (m['content'] if isinstance(m['content'], list) else [{'type': 'text', 'text': m['content'] or ''}]):
            out += [part['text'][i:i + 4] for i in range(0, len(part['text']), 4)]
        for call in m.get('tool_calls') or []:
            out += ['<call>', call['function']['name'], call['function']['arguments'], '</call>']
    return out


class Server:
    """What the tool talks to. `capacity` is the tokens of state the store holds; 0 holds everything."""

    def __init__(self, lanes=LANES, budget_gib=0, capacity=0, reused=1.0, shared_keys=False, no_block=False,
                 wrong=(), wrong_text=(), no_hash=False, no_metrics=False, no_stats=False, why=True, fresh=False,
                 under_report=False, noise_cached=0, no_cached_at=(), busy=0, model='m', reject=None, drift_once=False):
        self.lanes, self.budget_gib, self.capacity, self.reused = lanes, budget_gib, capacity, reused
        self.shared_keys, self.no_block = shared_keys, no_block
        self.wrong, self.wrong_text, self.no_hash = set(wrong), set(wrong_text), no_hash
        self.no_metrics, self.no_stats, self.why, self.fresh = no_metrics, no_stats, why, fresh
        self.under_report, self.noise_cached, self.no_cached_at = under_report, noise_cached, set(no_cached_at)
        self.busy, self.model, self.reject, self.drift_once = busy, model, reject, drift_once
        self.seen = {}
        self.lock = threading.Condition()
        self.sample, self.inflight, self.full = 0, 0, False
        self.kept, self.held, self.posts, self.keys_seen, self.stats_read = [], 0, [], [], 0
        self.evicted = self.refused = self.chat = 0
        self.counts = {f: dict.fromkeys(agent_cache.REASONS, 0) for f in ('lookups', 'lost')}

    # ---- routes ----
    def load(self, timeout=30):
        with self.lock:
            running = self.busy + (self.inflight if not self.under_report else max(self.inflight - 1, 0))
            self.sample += 1
            self.full = self.full or running >= self.lanes      # a sample that saw every lane busy
            self.lock.notify_all()
            return {'lanes': self.lanes, 'running': min(running, self.lanes), 'waiting': max(running - self.lanes, 0),
                    'http_active': {'chat_completions': self.inflight}}

    def get_json(self, path, timeout=30):
        if path == '/v1/models':
            if client.current_key() == self.reject:
                raise client.ApiError('/v1/models answered HTTP 401')
            return {'data': [{'id': self.model}]}
        if path == '/v1/memory':
            return {'prompt_cache_plan': {'budget_bytes': self.budget_gib * GIB}}
        assert path == '/stats', path
        self.stats_read += 1
        if self.no_stats:
            raise client.ApiError('/stats answered HTTP 404')
        return {'prompt_cache': dict.fromkeys(cache_long.STATS_FIELDS, 0) | {'budget_bytes': self.budget_gib * GIB,
                                                                              'evicted': self.evicted, 'refused': self.refused}}

    def metrics(self, path, body, timeout):
        assert (path, body) == ('/metrics', None)
        if self.no_metrics:
            raise client.ApiError('/metrics answered HTTP 404')
        text = ''.join(f'tensorfold:prompt_cache_{series}_total{{reason="{r}"}} {n}\n'
                       for name, series in (('lookups', 'lookups'), ('lost', 'lost_tokens'))
                       for r, n in self.counts[name].items())
        return io.BytesIO(text.encode())

    def post(self, path, body, timeout):
        if path == '/tokenize':
            return {'count': len(body['prompt']) // 4}
        assert path == '/v1/chat/completions', path
        stream, key = tokens_of(body['messages'], body.get('tools')), client.current_key()
        burst = threading.current_thread() is not threading.main_thread()
        with self.lock:
            self.posts.append((key, copy.deepcopy(body)))
            self.keys_seen.append((key, os.environ.get('API_KEY')))
            self.chat += 1
            nth = self.chat
            self.inflight += 1
            if burst:
                # hold until /v1/load was sampled with every lane busy; the tool's own peak check is the assertion.
                # under_report: one lane short however many are in flight
                self.lock.wait_for(lambda: self.full, 0.5)
            cached, reason = self.resume(stream, key, len(body['messages']))
            self.keep(stream, key)
            self.inflight -= 1
            if not self.inflight:
                self.full = False
        token = hashlib.sha256(json.dumps([stream, body['max_tokens']]).encode()).hexdigest()[:12]
        text = f'{SECRET} answer {token}.'
        joined = ''.join(stream)
        if joined.endswith('code only.') or 'Reply with the code only.' in joined[-200:]:
            # the needle turn: the lane's own code, as the model would read it from its history
            text = ' '.join(dict.fromkeys(re.findall(r'(?:%s)-\d+' % '|'.join(WORDS), joined))) + ' ' + text
        marked = any(w in joined for w in self.wrong_text)
        seen = self.seen.get(cache_long.body_hash(body), 0) + 1
        self.seen[cache_long.body_hash(body)] = seen
        if nth in self.wrong or marked and (seen >= 2 if self.drift_once else True):
            # drift_once: the reply changes the second time the same request goes out (no stable cold reference)
            token, text = '0' * 12, SECRET + ' drifted.'
        tf = {'token_sha': None if self.no_hash else token, 'sampling': 'greedy', 'drafts': True,
              'prefill_seconds': 0.4, 'time_to_first_token': 0.5}
        if self.why:
            tf['prompt_cache'] = {'reason': reason, 'shared': cached, 'resumed': cached, 'lost': 0}
        details = {} if nth in self.no_cached_at else {'cached_tokens': cached}
        return {'choices': [{'message': {'role': 'assistant', 'content': text}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': len(stream), 'completion_tokens': 8, 'prompt_tokens_details': details},
                'tensorfold': tf, 'speculative': {'rounds': 3, 'drafted': 6, 'accepted': 3}}

    # ---- the store ----
    def resume(self, stream, key, messages):
        """The longest kept prefix of this key's states; a fork past the system block gets the template alone when
        the engine keeps no shared cut (`no_block`)."""
        if not self.budget_gib:
            return 0, 'none'
        best = 0
        for k, tokens in self.kept:
            if not (self.shared_keys or k == key):
                continue
            n = 0
            for a, b in zip(tokens, stream):
                if a != b:
                    break
                n += 1
            best = max(best, n)
        if self.no_block and messages == 4:
            best = min(best, TEMPLATE)
        if self.fresh and not self.kept:
            return int(len(stream) * 0.99), 'none'
        cached = int(min(best, len(stream) - 1) * self.reused)
        if messages == 1:
            cached = int(len(stream) * self.noise_cached)
        reason = 'none' if cached >= 0.9 * len(stream) else 'evicted' if best else 'cold'
        self.counts['lookups'][reason] += 1
        return cached, reason

    def keep(self, stream, key):
        if not self.budget_gib:
            return
        for i, (k, tokens) in enumerate(self.kept):      # a longer turn supersedes the state it extends
            if k == key and len(tokens) <= len(stream) and stream[:len(tokens)] == tokens:
                self.kept.pop(i)
                self.held -= len(tokens)
                break
        size = len(stream)
        while self.capacity and self.kept and self.held + size > self.capacity:
            self.held -= len(self.kept.pop(0)[1])
            self.evicted += 1
        if self.capacity and size > self.capacity:
            self.refused += 1
            return
        self.kept.append((key, stream))
        self.held += size


class CachePressure(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.cold, self.warm = self.dir / 'cold.json', self.dir / 'warm.json'
        env = patch.dict(os.environ, {'API_KEY': KEY, 'SECOND_API_KEY': KEY2})
        env.start()
        self.addCleanup(env.stop)
        model = patch.object(client, '_MODEL', 'm')
        model.start()
        self.addCleanup(model.stop)

    def run_tool(self, server, argv):
        out = io.StringIO()
        with (patch.object(client, '_MODEL', None), patch.dict(os.environ, {'MODEL': ''}),
              patch.object(client, 'server_version', return_value='1.4.2'), patch.object(client, 'window', return_value=262144),
              patch.object(client, 'load_status', side_effect=server.load),
              patch.object(client, 'get_json', side_effect=server.get_json),
              patch.object(client, '_open', side_effect=server.metrics),
              patch.object(client, 'post_json', side_effect=server.post),
              patch.object(cache_pressure, 'INTERVAL', 0.002), patch.object(cache_pressure, 'MEM_INTERVAL', 0.002),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(out),
              self.assertRaises(SystemExit) as stopped):
            client.run(lambda: cache_pressure.main(argv))
        return stopped.exception.code, out.getvalue()

    def args(self, *extra, lanes=LANES, gib=None):
        argv = ['--lanes', str(lanes), '--prompt-tokens', str(PROMPT), '--pressure-tokens', str(PRESSURE),
                '--rounds', str(ROUNDS), *extra]
        return argv if gib is None else argv + ['--cache-gib', str(gib)]

    def record(self, server=None, *extra, **kw):
        server = server or Server(**kw)
        status, out = self.run_tool(server, self.args('--record', str(self.cold), *extra, lanes=server.lanes))
        return status, out, server, (json.loads(self.cold.read_text()) if self.cold.exists() else None)

    def compare(self, server, *extra, lanes=LANES, gib=12):
        argv = self.args('--compare', str(self.cold), '--receipt', str(self.warm), '--cache-gib', str(gib),
                         *extra, lanes=lanes)
        status, out = self.run_tool(server, argv)
        return status, out, (json.loads(self.warm.read_text()) if self.warm.exists() else None)

    def step(self, doc, label):
        return next(r for r in doc['turns'] if r['label'] == label)

    # ---- the program ----
    def test_program_is_fixed_distinct_and_shares_one_block_on_each_key(self):
        first = cache_pressure.program(LANES, PROMPT, PRESSURE, ROUNDS, 4.2)
        second = cache_pressure.program(LANES, PROMPT, PRESSURE, ROUNDS, 4.2)
        self.assertEqual(first, second)
        self.assertEqual(len({t['label'] for t in first}), len(first))
        by = {t['label']: t for t in first}
        self.assertEqual(by['follow/0/1']['messages'][:len(by['open/0']['messages'])], by['open/0']['messages'],
                         'the first follow-up extends the opening it resumes')
        self.assertEqual([t['label'] for t in first if t['kind'] == 'opening'], ['open/0', 'open/1'])
        self.assertEqual([t['key'] for t in first if t['kind'] == 'opening'], [0, 1], 'the two long agents use two keys')
        self.assertEqual([by[f'noise/{r}']['key'] for r in (1, 2)], [1, 1])
        self.assertNotEqual(by['noise/1']['messages'], by['noise/2']['messages'])
        self.assertEqual([by[l]['key'] for l in ('salt/own-key', 'salt/other-key', 'salt/own-key-again')], [0, 1, 0])
        head = [t for t in first if t['kind'] == 'opening']
        self.assertEqual(head[0]['messages'][0], head[1]['messages'][0], 'both agents open with the same system block')
        self.assertEqual(head[0]['tools'], head[1]['tools'])
        self.assertNotEqual(head[0]['messages'][3], head[1]['messages'][3], 'each agent has its own long history')
        for label, again in (('salt/own-key', 'follow/0/1'), ('replay/1', 'follow/1/3')):
            self.assertEqual(by[label]['messages'][:len(by[again]['messages'])], by[again]['messages'], label)
        # the probe is a new conversation: the block every agent opens with, then a question no agent asked
        self.assertEqual(by['shared/0']['messages'][0], by['open/0']['messages'][0])
        self.assertEqual(by['shared/0']['messages'][:2], by['prime/0']['messages'])
        self.assertEqual(by['shared/0']['messages'][-1]['content'], by['template/0']['messages'][-1]['content'])
        self.assertNotEqual(by['shared/0']['messages'][0], by['template/0']['messages'][0])
        self.assertGreater(len(by['follow/1/2']['messages']), len(by['follow/1/1']['messages']))
        self.assertTrue(all('cache_salt' not in t for t in first), 'no step carries a salt: the API key is the partition')
        for t in first:
            self.assertNotIn(KEY, json.dumps(t))

    # ---- record ----
    def test_cold_record_is_private_complete_and_sends_no_salt(self):
        status, out, server, doc = self.record()
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(doc['verdict'], 'PASS')
        self.assertEqual(self.cold.stat().st_mode & 0o777, 0o600)
        text = out + self.cold.read_text()
        self.assertNotIn(SECRET, text)
        self.assertNotIn(KEY, text)
        self.assertNotIn(KEY2, text)
        self.assertTrue(all('cache_salt' not in body for _, body in server.posts), 'a cache-off server takes no salt')
        self.assertEqual({k for k, _ in server.posts}, {KEY, KEY2})
        rows = doc['turns']
        self.assertEqual([r['label'] for r in rows], [t['label'] for t in cache_pressure.program(
            LANES, PROMPT, PRESSURE, ROUNDS, doc['chars_per_token'])])
        self.assertTrue(all(r['cached'] == 0 and r['finish'] == 'stop' and r['sampling'] == 'greedy' for r in rows))
        self.assertEqual([r['key'] for r in rows if r['kind'] == 'salt'], [0, 1, 0])
        self.assertEqual({k for k, _ in server.posts}, {KEY, KEY2})
        row = self.step(doc, 'follow/0/1')
        for field in ('request', 'prompt', 'cached', 'completion', 'finish', 'token_sha', 'text_sha256',
                      'calls_sha256', 'sampling', 'drafts', 'prefill', 'ttft', 'e2e_s', 'resumed', 'lane', 'key'):
            self.assertIn(field, row)
        sent = {(k, cache_long.body_hash(b)) for k, b in server.posts}
        self.assertIn((KEY, row['request']), sent, 'the row is the request as transmitted, under its own key')
        self.assertNotIn('text', row, 'no reply text is kept')
        self.assertNotIn('code', row, 'the access code is not kept either')

    def test_cold_turns_must_be_complete_greedy_and_hashed(self):
        # a cold reply that changes when the same request goes out again (the salt turn repeats it) is no reference
        status, out, _, doc = self.record(Server(wrong_text=('State the access code printed',), drift_once=True))
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('salt/own-key (salt): token_sha differs', out)
        self.assertFalse(self.cold.exists() or doc)
        # a needle turn that never names its code is no reference either
        status, out, _, doc = self.record(Server(wrong_text=('State the access code printed',)))
        self.assertEqual(status, client.FAIL, out)
        # a reply without a generated-token hash leaves the record unverified, and nothing is written
        status, out, _, doc = self.record(no_hash=True)
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('missing token_sha', out)
        self.assertFalse(self.cold.exists() or doc)

    # ---- compare ----
    def test_warm_run_passes_with_isolation_budget_shared_block_and_full_retention(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(r['verdict'], 'PASS')
        self.assertEqual((r['cache_gib'], r['budget_bytes'], r['lanes'], r['agents']), (12, 12 << 30, LANES, LANES))
        self.assertEqual(r['record_sha256'], hashlib.sha256(self.cold.read_bytes()).hexdigest())
        self.assertEqual([b['name'] for b in r['bursts']], ['opening', 'hot', 'noise_1', 'noise_2', 'replay'])
        self.assertEqual([b['peak_running'] for b in r['bursts']], [LANES] * 5)
        self.assertGreaterEqual(r['salt']['own'], 0.9)
        self.assertLessEqual(r['salt']['other_cached'], r['salt']['other_at_most'])
        self.assertEqual(r['salt']['other_at_most'], r['shared']['probes']['1']['probe']['cached'] + 32)
        self.assertGreaterEqual(r['salt']['again'], 0.9)
        self.assertGreaterEqual(r['shared']['benefit']['0'], 0.8 * r['shared']['block_tokens'])
        self.assertEqual(r['retention']['hot']['retained'], LANES)
        self.assertEqual([r['retention']['rounds'][i]['retained'] for i in range(ROUNDS)], [LANES] * ROUNDS)
        self.assertEqual(r['retention']['replay']['retained'], LANES)
        self.assertEqual(r['retention']['final'], 'retained')
        self.assertTrue(all(0 < b['fairness'] <= 1 and b['aggregate_tps'] > 0 for b in r['bursts']))
        self.assertLessEqual(r['memory']['min_available_gib'], r['memory']['first_available_gib'])
        self.assertIn('retention after pressure: 2 of 2 lanes', out)
        self.assertNotIn(SECRET, out + self.warm.read_text())
        self.assertNotIn(KEY, out + self.warm.read_text())
        self.assertNotIn(KEY2, out + self.warm.read_text())
        self.assertEqual(self.warm.stat().st_mode & 0o777, 0o600)
        self.assertTrue(all(row['matches_cold'] for row in r['turns']))

    def test_each_worker_sends_its_own_key_and_the_environment_is_never_changed(self):
        self.record()
        server = Server(budget_gib=12)
        status, out, r = self.compare(server)
        self.assertEqual(status, client.PASS, out)
        program = cache_pressure.program(LANES, PROMPT, PRESSURE, ROUNDS, json.loads(self.cold.read_text())['chars_per_token'])
        sent = [t for _, steps in cache_pressure.phases(program, LANES, ROUNDS) for t in steps]
        # Workers can arrive in any order: bind the key to the request rather than its arrival index.
        want = [((KEY, KEY2)[t['key']], cache_long.body_hash(client.chat_body(
            t['messages'], t['max_tokens'], tools=t['tools'], **cache_pressure.SETTINGS))) for t in sent]
        self.assertCountEqual([(k, cache_long.body_hash(b)) for k, b in server.posts], want)
        self.assertEqual({env for _, env in server.keys_seen}, {KEY})
        self.assertEqual(os.environ['API_KEY'], KEY)
        self.assertEqual(server.posts[0][0], KEY)
        self.assertEqual({r['turns'][i]['key'] for i in range(len(program))}, {0, 1})

    def test_loss_after_pressure_is_reported_not_hidden(self):
        self.record()
        # A noisy request fills the store on completion. Do not depend on worker arrival order.
        class PressureServer(Server):
            def keep(self, stream, key):
                super().keep(stream, key)
                if 'unrelated field log' in ''.join(stream):
                    self.evicted += len(self.kept)
                    self.held = 0
                    self.kept.clear()
        server = PressureServer(budget_gib=12)
        status, out, r = self.compare(server)
        self.assertEqual(status, client.PASS, out)
        self.assertGreater(server.evicted, 0)
        groups = [*r['retention']['rounds'], r['retention']['replay']]
        lost = [l for group in groups for l in group['lanes'] if not l['kept']]
        self.assertTrue(lost)
        for lane in lost:
            self.assertLess(lane['cached'], 0.9 * lane['prompt'])
            self.assertEqual(lane['resumed'], round(lane['cached'] / lane['prompt'], 4))
        self.assertIn(f'retention after pressure: {groups[-1]["retained"]} of 2 lanes', out)
        self.assertTrue(all(row['matches_cold'] for row in r['turns']), 'a lost state is a cost, not a wrong reply')
        self.assertNotIn('FAIL:', out)
        self.assertNotIn('UNCHECKED:', out)

    def test_a_fully_retained_budget_reports_no_eviction(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(r['store_changes']['evicted'], 0)
        self.assertEqual(r['retention']['final'], 'retained')

    def test_keys_that_share_states_fail(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12, shared_keys=True))
        self.assertEqual(status, client.FAIL)
        self.assertIn('the keys share prompt states', out)
        self.assertGreater(r['salt']['other_cached'], r['salt']['other_at_most'], 'the other key resumed the lane\'s '
                         'private history, not just the block')
        self.assertGreater(r['salt']['other'], 0.9)

    def test_a_warm_reply_with_other_tokens_fails_wherever_it_comes(self):
        self.record()
        plan = cache_pressure.program(LANES, PROMPT, PRESSURE, ROUNDS, json.loads(self.cold.read_text())['chars_per_token'])
        for label in ('replay/1', 'follow/0/2', 'noise/1'):
            with self.subTest(label=label):
                step = next(t for t in plan if t['label'] == label)
                digest = cache_long.body_hash(client.chat_body(step['messages'], step['max_tokens'], tools=step['tools'],
                                                                **cache_pressure.SETTINGS))
                server = Server(budget_gib=12)
                orig = server.post

                def post(path, body, timeout, digest=digest):
                    r = orig(path, body, timeout)
                    if cache_long.body_hash(body) == digest:
                        r['tensorfold']['token_sha'] = 'f' * 12
                    return r
                server.post = post
                status, out, r = self.compare(server)
                self.assertEqual(status, client.FAIL)
                self.assertIn(f'{label} ({step["kind"]}): token_sha differs from the cold reply', out)
                self.assertEqual(r['verdict'], 'FAIL')

    def test_a_hot_follow_up_that_resumes_too_little_fails(self):
        self.record()
        status, out, _ = self.compare(Server(budget_gib=12, reused=0.3))
        self.assertEqual(status, client.FAIL)
        self.assertIn('follow/0/1 (hot): resumed', out)
        self.assertIn('need at least 90%', out)

    def test_a_shared_block_without_measurable_benefit_fails(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12, no_block=True))
        self.assertEqual(status, client.FAIL)
        self.assertIn('shared system block', out)
        self.assertLess(r['shared']['benefit']['0'], 0.8 * r['shared']['block_tokens'])

    def test_a_reused_opening_on_a_warm_server_is_unchecked(self):
        self.record()
        status, out, _ = self.compare(Server(budget_gib=12, fresh=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('this server was not fresh', out)

    def test_a_burst_that_never_filled_the_lanes_fails(self):
        self.record()
        status, out, _ = self.compare(Server(budget_gib=12, under_report=True))
        self.assertEqual(status, client.FAIL)
        self.assertIn(f'observed peak running {LANES - 1}, not {LANES}', out)

    def test_a_completed_burst_drains_its_own_handlers_before_the_next_phase(self):
        class Lingering(Server):
            after = False
            drains = 0

            def post(self, path, body, timeout):
                if path == '/v1/chat/completions' and body['max_tokens'] == cache_pressure.NOISE_REPLY:
                    self.after = True
                return super().post(path, body, timeout)

            def load(self, timeout=30):
                result = super().load(timeout)
                if self.after and not self.inflight:
                    self.drains += 1
                    self.after = False
                    result.update(running=1, waiting=1, http_active={'chat_completions': 2})
                return result
        status, out, server, _ = self.record(Lingering())
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(server.drains, ROUNDS)

    def test_noise_that_did_not_prefill_is_unchecked(self):
        self.record()
        status, out, _ = self.compare(Server(budget_gib=12, noise_cached=0.95))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('did not prefill even half', out)

    def test_unreadable_store_or_reason_counters_leave_the_run_unverified(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12, no_stats=True))
        self.assertEqual((status, r['store_changes']), (client.UNCHECKED, None))
        self.assertIn('/stats is not served', out)
        status, out, r = self.compare(Server(budget_gib=12, no_metrics=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('reason counters unverified', out)
        self.assertEqual({name: c[k] for name, c in r['counters'].items() for k in ('lookups', 'lost')},
                         {name: None for name in r['counters'] for k in ('lookups', 'lost')})

    def test_missing_hashes_and_counts_are_unchecked_never_invented(self):
        self.record()
        status, out, r = self.compare(Server(budget_gib=12, no_hash=True))
        self.assertEqual((status, r['verdict']), (client.UNCHECKED, 'UNCHECKED'))
        self.assertIn('missing token_sha', out)
        self.assertTrue(all(row['token_sha'] is None for row in r['turns']))
        status, out, _ = self.compare(Server(budget_gib=12, no_cached_at=(3,)))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('no prompt or cached-token count', out)

    def test_wrong_budget_model_or_sizes_are_refused_before_any_chat(self):
        _, _, server, original = self.record()
        self.assertEqual(len(server.posts), len(cache_pressure.program(LANES, PROMPT, PRESSURE, ROUNDS, 4.2)))
        for server, code, text in ((Server(budget_gib=8), client.FAIL, 'not the 12884901888 bytes of 12 GiB'),
                                   (Server(budget_gib=12, model='other'), client.FAIL, 'server model differs'),
                                   (Server(budget_gib=12, lanes=1), client.CANNOT_RUN, 'at least 2 lanes'),
                                   (Server(budget_gib=12, busy=1), client.CANNOT_RUN, 'dedicated idle server'),
                                   (Server(budget_gib=12, lanes=3), client.PASS, 'PASS')):
            with self.subTest(server=server.budget_gib, server_lanes=server.lanes):
                status, out, _ = self.compare(server)
                self.assertEqual(status, code, out)
                self.assertIn(text, out)
                self.assertEqual(server.chat, 0 if code != client.PASS else len(server.posts))
        for extra, text in ((('--pressure-tokens', '30000'), '--pressure-tokens'), (('--rounds', '1'), '--rounds')):
            with self.subTest(extra=extra):
                server = Server(budget_gib=12)
                status, out, _ = self.compare(server, *extra)
                self.assertEqual((status, server.chat), (client.FAIL, 0), out)
                self.assertIn(text, out)
        # a record of another lane count is refused before any chat; so is a server with fewer lanes than the agents
        status, out, _ = self.compare(Server(budget_gib=12), '--lanes', '4')
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('was recorded with --lanes 2, this run asks 4', out)
        status, out, _ = self.compare(Server(budget_gib=12, lanes=1), '--lanes', '2', gib=12)
        self.assertEqual(status, client.CANNOT_RUN, out)
        self.assertIn('at least 2 lanes', out)
        for mutate in (lambda d: d.update(verdict='FAIL'), lambda d: d.update(engine_version='other'),
                       lambda d: d['turns'].pop(), lambda d: d['turns'][2].update(request='0' * 64),
                       lambda d: d['turns'][4].update(cached=4), lambda d: d['turns'][1].pop('token_sha'),
                       lambda d: d['turns'][7].update(finish='length'), lambda d: d['turns'][9].update(key=0),
                       lambda d: d.update(settings={'seed': 1}), lambda d: d.update(sized_with_tokenizer=False)):
            with self.subTest(mutate=mutate):
                doc = copy.deepcopy(original)
                mutate(doc)
                self.cold.write_text(json.dumps(doc))
                server = Server(budget_gib=12)
                status, out, _ = self.compare(server)
                self.assertEqual((status, server.chat), (client.FAIL, 0), out)

    def test_the_receipt_cannot_overwrite_the_record(self):
        self.record()
        original = self.cold.read_bytes()
        argv = self.args('--compare', str(self.cold), '--receipt', str(self.cold), '--cache-gib', '12')
        status, out = self.run_tool(Server(budget_gib=12), argv)
        self.assertEqual(status, client.CANNOT_RUN)
        self.assertIn('would overwrite', out)
        self.assertEqual(self.cold.read_bytes(), original)

    def test_keys_and_their_absence_are_reported_without_naming_them(self):
        for env, text in (({'API_KEY': '', 'SECOND_API_KEY': KEY2}, 'set API_KEY and SECOND_API_KEY'),
                          ({'API_KEY': KEY, 'SECOND_API_KEY': KEY}, 'must be another')):
            with self.subTest(env=env):
                with patch.dict(os.environ, env):
                    status, out = self.run_tool(Server(), self.args('--record', str(self.dir / 'c2.json')))
                self.assertEqual(status, client.CANNOT_RUN)
                self.assertIn(text, out)
                self.assertNotIn(KEY, out)
                self.assertNotIn(KEY2, out)
        server = Server(budget_gib=12, reject=KEY2)
        status, out, _ = self.compare(server)
        self.assertEqual(status, client.CANNOT_RUN)
        self.assertIn('a key was not accepted', out)
        self.assertEqual(server.chat, 0)

    def test_a_key_echoed_by_the_server_reaches_no_receipt_or_terminal(self):
        self.record()

        class Echo(Server):
            def post(self, path, body, timeout):
                r = Server.post(self, path, body, timeout)
                if path == '/v1/chat/completions':
                    r['tensorfold']['echo'] = KEY2
                return r
        status, out, _ = self.compare(Echo(budget_gib=12))
        self.assertEqual(status, client.PASS, out)
        self.assertNotIn(KEY2, out + self.warm.read_text())

    def test_more_lanes_and_rounds_follow_the_same_program(self):
        for lanes in (3, 4):
            with self.subTest(lanes=lanes):
                status, out, _, doc = self.record(Server(lanes=lanes), lanes=lanes)
                self.assertEqual(status, client.PASS, out)
                self.assertEqual({r['key'] for r in doc['turns'] if r['kind'] == 'opening'}, {0, 1})
                status, out, r = self.compare(Server(lanes=lanes, budget_gib=12), lanes=lanes)
                self.assertEqual(status, client.PASS, out)
                self.assertEqual(r['agents'], lanes)
                self.assertEqual(sorted(r['shared']['benefit']), ['0', '1'])
                self.assertEqual(r['retention']['replay']['retained'], lanes)

    # ---- command line ----
    def test_bad_arguments_never_reach_the_server(self):
        server = Server()
        good = ['--lanes', str(LANES), '--prompt-tokens', str(PROMPT), '--pressure-tokens', str(PRESSURE),
                '--rounds', str(ROUNDS), '--record', 'c.json']

        def bad(*change):
            argv = good.copy()
            for item in change:
                if item in argv:
                    argv.remove(item)
                else:
                    argv.append(item)
            return argv
        for argv in (bad('--lanes', '1'), bad('--record', 'c.json'), bad('--cache-gib', '1'), bad('--rounds', '0'),
                     bad('--prompt-tokens', '1024'), bad('--pressure-tokens', '262000'),
                     ['--compare', 'c.json', '--cache-gib', '12'], ['--compare', 'c.json', '--receipt', 'r.json'],
                     ['--compare', 'c.json', '--receipt', 'r.json', '--cache-gib', '65']):
            with self.subTest(argv=argv):
                out = io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit) as stopped:
                    cache_pressure.main(argv)
                self.assertEqual(stopped.exception.code, 2, argv)
                self.assertEqual(server.chat, 0)


if __name__ == '__main__':
    unittest.main()
