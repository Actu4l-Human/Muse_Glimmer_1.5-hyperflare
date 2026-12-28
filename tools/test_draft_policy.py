"""draft_policy.py: the policy's decisions, and its comparison against a scripted in-process server.

The fake answers the tool's real request path (client.post_json, client.get_json) with replies shaped like the
engine's: a greedy answer that depends only on the request's messages, the draft mode each way asked for, draft
counts that depend on the reply length and a per-arm rate, and a prompt cache that resumes what it kept under the
request's own cache_salt. A wrong reply is FAIL; a missing count or hash is UNCHECKED; nothing is printed with a
prompt, a reply or a key in it.
"""
import contextlib
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cache_long
import client
import draft_policy as dp

GIB = 1 << 30
KEY = 'first-test-key'
SECRET = 'zz-private-answer-zz'
TOOLS = [{'type': 'function', 'function': {'name': 'f', 'parameters': {'type': 'object'}}}]


class Reply:
    """A client.Reply as the engine reports a drafted or an undrafted one."""

    def __init__(self, accepted=20, offered=40, rounds=12, drafts=True, **changes):
        self.tensorfold = {'drafts': drafts, 'token_sha': 'ab12'}
        self.speculative = {} if not drafts else {'accepted': accepted, 'drafted': offered, 'rounds': rounds}
        for name, value in changes.items():
            target, field = (self.speculative, name) if name in ('accepted', 'drafted', 'rounds') else (self.tensorfold, name)
            target[field] = value


def feed(policy, messages, reply, **request):
    """decide() then observe(), as a caller that sends what it chose would."""
    policy.decide(messages, max_tokens=request.pop('max_tokens', 256), running=request.pop('running', 0),
                  lanes=request.pop('lanes', 1), **request)
    return policy.observe(reply)


class Server:
    """`lanes`, a `budget_gib` cache that keys by salt, the share of the tokens after the first that a drafted reply
    accepts (`accepted`), and the defects a run must catch.

    A request says which way sent it only through what the ways send: `draft`. `true` and `adaptive` both ask for
    drafts, so without a cache nothing in the request tells them apart. A test that needs the adaptive way to answer
    differently sets `accepted={'true': …, 'adaptive': …, 'false': …}` and wraps the tool's send() with `arming()`,
    which names the arm for the reply being served; the product code is not told."""

    def __init__(self, lanes=1, budget_gib=0, accepted=.6, drift=None, no_hash=False, no_flag=False,
                 wrong_salt=None, cached=0.97, share_salts=False, no_draft=False, running=None, no_budget=None,
                 keeps_undrafted=False):
        self.lanes, self.budget_gib, self.accepted, self.drift = lanes, budget_gib, dict(accepted) if isinstance(accepted, dict) else accepted, drift
        self.no_hash, self.no_flag, self.wrong_salt, self.cached = no_hash, no_flag, wrong_salt, cached
        self.share_salts, self.no_draft, self.running, self.no_budget = share_salts, no_draft, running, no_budget
        self.keeps_undrafted = keeps_undrafted   # a server that keeps a state for a request served without drafts
        self.posts, self.kept, self.active, self.peak, self.arm = [], {}, 0, 0, 'true'
        self.lock = threading.Lock()

    def arming(self):
        """A patch for the tool's send(): the fake answers each request as the way that sent it."""
        original = dp.send

        def send(spec, arm, *args, **kwargs):
            self.arm = arm        # a burst is one arm, so every thread of it names the same way
            return original(spec, arm, *args, **kwargs)
        return patch.object(dp, 'send', side_effect=send)

    def load(self, timeout=30):
        # `running` simulates a server whose lanes other clients keep busy; it is idle until this run's first request
        return {'lanes': self.lanes, 'running': self.active if self.running is None else self.running if self.posts else 0,
                'waiting': 0}

    def get_json(self, path, timeout=30):
        if path == '/v1/models':
            return {'data': [{'id': 'm', 'capabilities': {'cache_salt': True}}]}
        assert path == '/v1/memory', path
        if self.no_budget:
            return {}
        return {'prompt_cache_plan': {'budget_bytes': self.budget_gib * GIB}}

    def post(self, path, body, timeout):
        assert path == '/v1/chat/completions', path
        asked = body.get('draft') is not False
        draft = asked and not self.no_draft
        n = body['max_tokens']
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            return self.answer(body, draft, n)
        finally:
            with self.lock:
                self.active -= 1

    def answer(self, body, draft, n):
        """The reply: tokens from the messages alone (so every way of one request matches unless `drift`), draft
        counts from the mode, reuse from the salt's kept states.

        A kept state belongs to its drafting mode: a request served without drafts keeps none and, like the engine
        ("the cache never restores a prompt state across drafting modes"), finds only what its own mode kept."""
        text = f'{SECRET} {hashlib.sha256(json.dumps(body["messages"], sort_keys=True).encode()).hexdigest()[:12]}.'
        if body.get('response_format'):
            text = '{"title": "Harbor", "year": 1962, "tags": ["lamp", "quay"]}'
        call = None
        if body.get('tool_choice'):
            call = {'id': 'call_0', 'type': 'function', 'function': {
                'name': 'add_tags', 'arguments': '{"doc_id": 42, "tags": ["urgent", "q3"]}'}}
        if self.drift and draft and n >= self.drift:        # a drafted reply of this length or more goes wrong
            if call:
                call['function']['arguments'] = '{"doc_id": 43, "tags": ["urgent", "q3"]}'
            else:
                text += ' drifted'
        salt = body.get('cache_salt')
        if self.wrong_salt is not None:
            salt = self.wrong_salt(salt, body['max_tokens'])
        stream = json.dumps(body['messages'], sort_keys=True)
        prompt = len(stream) // 4 + 20
        cached = 0
        if self.budget_gib and salt and (draft or self.keeps_undrafted):
            kept = self.kept.setdefault(salt if not self.share_salts else 'shared', [])
            # a kept state is an earlier request's messages: the longest that opens this conversation
            size = lambda msgs: len(json.dumps(msgs, sort_keys=True))  # noqa: E731
            old = max((size(k) for k in kept if body['messages'][:len(k)] == k), default=0)
            cached = min(int(old // 4 * self.cached), prompt)
            kept.append(body['messages'])
        self.posts.append((draft, salt, body['max_tokens'], body['messages'][0]['content'][:24] if isinstance(
            body['messages'][0]['content'], str) else 'parts'))
        rounds = max(1, (n - 1) // 2) if draft else n
        share = self.accepted[self.arm] if isinstance(self.accepted, dict) else self.accepted
        accepted = max(1, int((n - 1) * share)) if draft and share else 0
        offered = (n - 1) * 3 // 2 if draft else 0
        tf = {'sampling': 'greedy', 'time_to_first_token': 0.1, 'prefill_seconds': 0.05, 'tokens_per_second': 40}
        if not self.no_hash:
            tf['token_sha'] = hashlib.sha256(text.encode()).hexdigest()[:16]
        if not self.no_flag:
            tf['drafts'] = draft
        return {'choices': [{'message': {'role': 'assistant', 'content': '' if body.get('tool_choice') else text}
                                     | ({'tool_calls': [call]} if body.get('tool_choice') else {}),
                            'finish_reason': 'tool_calls' if body.get('tool_choice') else 'length' if body.get('ignore_eos') else 'stop'}],
                'usage': {'prompt_tokens': prompt, 'completion_tokens': n,
                          'completion_tokens_details': {'reasoning_tokens': 36 if body['chat_template_kwargs']['enable_thinking'] else 0},
                          'prompt_tokens_details': {'cached_tokens': cached}},
                'tensorfold': tf, 'speculative': {'rounds': rounds, 'drafted': offered, 'accepted': accepted}}


class Policy(unittest.TestCase):

    def setUp(self):
        self.p = dp.DraftPolicy()
        self.m = [{'role': 'user', 'content': 'session one'}]

    def decide(self, **request):
        request = {'max_tokens': 256, 'running': 0, 'lanes': 1, **request}
        return self.p.decide(self.m, **request)

    def test_length_decides_until_evidence_exists(self):
        for tokens in (1, 8, 16, 32):
            self.assertIs(self.decide(max_tokens=tokens).draft, True)
        self.assertEqual(self.decide(max_tokens=33).reason, 'no-evidence')
        self.assertIs(self.decide(max_tokens=8192).draft, True, 'a long reply is drafted: it has the rounds to pay')
        self.assertIs(self.decide(max_tokens=None).draft, True, 'an unknown length takes the server default')

    def test_low_acceptance_turns_a_long_reply_undrafted_only_after_enough_evidence(self):
        for _ in range(3):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertEqual(self.decide().reason, 'insufficient-evidence')
        feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertEqual((self.decide().draft, self.decide().reason), (False, 'evidence-low-payoff'))
        self.assertIs(self.decide(max_tokens=32).draft, True, 'the opening window is drafted whatever came before')
        # a few rounds in four short replies are not the 64 rounds the bar needs
        p = dp.DraftPolicy()
        for _ in range(4):
            feed(p, self.m, Reply(accepted=0, offered=10, rounds=4))
        self.assertEqual(p.decide(self.m, max_tokens=256, running=0, lanes=1).reason, 'insufficient-evidence')

    def test_a_rate_that_pays_keeps_drafting_and_wins_it_back_with_hysteresis(self):
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=30, offered=40, rounds=20))      # 1.5 saved tokens a round
        self.assertEqual(self.decide().reason, 'evidence-pays')
        for _ in range(16):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertIs(self.decide().draft, False)
        for _ in range(16):
            feed(self.p, self.m, Reply(accepted=7, offered=60, rounds=30))       # 0.23: pays, but under the margin
        self.assertIs(self.decide().draft, False, 'a middling rate does not flip the session back at once')
        for _ in range(16):
            feed(self.p, self.m, Reply(accepted=40, offered=60, rounds=30))      # 1.33
        self.assertIs(self.decide().draft, True)

    def test_under_load_the_bar_is_higher(self):
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertEqual(self.decide(running=1, lanes=1).reason, 'insufficient-evidence-under-load')
        self.assertIs(self.decide(running=1, lanes=1).draft, True)
        self.assertEqual(self.decide(running=1, lanes=3).reason, 'evidence-low-payoff',
                         'a third of the lanes busy is not load: the session is off on its own evidence')
        self.assertEqual(self.decide(running=1, lanes=2).reason, 'insufficient-evidence-under-load',
                         'half the lanes busy is load, and takes its higher bar')
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertEqual((self.decide(running=2, lanes=2).draft, self.decide(running=2, lanes=2).reason),
                         (False, 'evidence-low-payoff-under-load'))
        p = dp.DraftPolicy()
        for _ in range(4):                                  # four low replies: idle that is evidence, under load not
            feed(p, self.m, Reply(accepted=3, offered=60, rounds=30))
        self.assertIs(p.decide(self.m, max_tokens=256, running=0, lanes=2).draft, False)
        self.assertEqual(p.decide(self.m, max_tokens=256, running=2, lanes=2).reason, 'insufficient-evidence-under-load')
        self.assertIs(self.decide(running=None, lanes=None).draft, False, 'an unknown load is not taken for idle')

    def test_a_cached_session_is_pinned_and_an_opt_out_decides_from_evidence(self):
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertIs(self.decide().draft, False)
        choice = self.decide(cached_session=True)
        self.assertEqual((choice.draft, choice.reason), (True, 'pinned-session'))
        self.assertIs(self.decide().draft, True, 'the session keeps its mode after the cached turn')
        self.assertIs(self.decide(cached_session=True, opt_out=True).draft, False)
        self.assertIs(self.decide().draft, True, 'an opt-out decision does not lift the pin')
        self.p.forget()
        self.assertIs(self.decide().draft, True)

    def test_evidence_stays_inside_its_session_and_request_class(self):
        other, tooled = [{'role': 'user', 'content': 'session two'}], []
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertIs(self.decide().draft, False)
        self.assertIs(self.p.decide(other, max_tokens=256, running=0, lanes=1).draft, True)
        self.assertEqual(self.p.evidence(self.decide().key)[1:], (4, 120))
        self.assertEqual(self.p.evidence(dp.DraftPolicy.session_key(other)), (None, 0, 0))
        self.assertIs(self.decide(tools=TOOLS).draft, True, 'tool-bearing requests are judged apart from plain ones')
        self.assertIs(self.decide(response_format={'type': 'json_object'}).draft, True)
        # a follow-up of the same conversation shares its session; another opening does not
        follow = self.m + [{'role': 'assistant', 'content': 'earlier'}, {'role': 'user', 'content': 'and now?'}]
        self.assertIs(self.p.decide(follow, max_tokens=256, running=0, lanes=1).draft, False)
        self.assertNotEqual(dp.DraftPolicy.session_key(self.m), dp.DraftPolicy.session_key(follow[1:]))
        for _ in range(4):
            self.p.decide(self.m, max_tokens=256, running=0, lanes=1, tools=TOOLS)
            self.p.observe(Reply(accepted=1, offered=60, rounds=30), structured=True)
        self.assertIs(self.decide(tools=TOOLS).draft, False)
        self.assertIs(self.decide(response_format={'type': 'json_object'}).draft, True,
                      'constrained output without tools is another session, and starts without evidence')
        for _ in range(4):
            self.p.decide(self.m, max_tokens=256, running=0, lanes=1, response_format={'type': 'json_object'})
            self.p.observe(Reply(accepted=1, offered=60, rounds=30), structured=True)
        self.assertIs(self.decide(response_format={'type': 'json_object'}).draft, False)

    def test_credentials_and_system_prompt_alone_cannot_share_decisions(self):
        common = [{'role': 'system', 'content': 'same'}]
        with patch.dict(os.environ, {'API_KEY': 'client-one'}):
            for _ in range(4):
                feed(self.p, common + self.m, Reply(accepted=1, offered=60, rounds=30))
            self.assertFalse(self.p.choose(common + self.m, max_tokens=256, running=0, lanes=1))
            self.assertTrue(self.p.choose(common + [{'role': 'user', 'content': 'another'}],
                                          max_tokens=256, running=0, lanes=1))
        with patch.dict(os.environ, {'API_KEY': 'client-two'}):
            self.assertTrue(self.p.choose(common + self.m, max_tokens=256, running=0, lanes=1))
            self.assertNotIn('client-one', str(self.p.sessions))

    def test_a_session_that_stopped_drafting_gets_a_new_measurement(self):
        for _ in range(4):
            feed(self.p, self.m, Reply(accepted=1, offered=60, rounds=30))
        self.assertFalse(self.decide().draft)
        self.assertTrue(any(self.decide().draft for _ in range(dp.HISTORY)))

    def test_a_caller_key_overrides_the_derived_one(self):
        for _ in range(4):
            self.p.decide(self.m, max_tokens=256, running=0, lanes=1, key='tenant-7')
            self.p.observe(Reply(accepted=1, offered=60, rounds=30), key='tenant-7')
        self.assertIs(self.decide(key='tenant-7').draft, False)
        self.assertIs(self.decide(key='tenant-8').draft, True)
        self.assertIs(self.decide().draft, True, 'the derived key saw nothing')

    def test_observe_keeps_only_what_a_drafted_reply_measured(self):
        reply = Reply()
        reply.tensorfold['drafts'] = False
        self.assertIsNone(self.p.observe(reply, key='k'), 'an undrafted reply has no acceptance')
        for broken in (Reply(accepted=9, offered=3), Reply(accepted=1, offered=4, rounds=0), Reply(accepted=None),
                       Reply(drafts=None), Reply(drafts='yes')):
            self.assertIsNone(self.p.observe(broken, key='k'))
        self.assertIsNone(self.p.observe(Reply()), 'nothing is recorded without a session to put it under')
        self.assertEqual(self.p.observe(Reply(accepted=3, offered=9, rounds=5), key='k', drafted=True), (3, 9, 5))
        self.assertEqual(self.p.evidence('k'), (.6, 1, 5))
        for _ in range(40):
            self.p.observe(Reply(accepted=3, offered=9, rounds=5), key='k')
        self.assertEqual(self.p.evidence('k')[1], dp.HISTORY, 'the window forgets replies older than its size')
        self.assertIsNone(self.p.observe(Reply(), key='k', drafted=False), 'the caller says it was not drafted')

    def test_threads_that_decide_at_once_do_not_take_each_other_s_replies(self):
        keys = [self.p.session_key([{'role': 'user', 'content': f'session {i}'}]) for i in range(8)]
        errors = []

        def run(i):
            try:
                for _ in range(4):
                    messages = [{'role': 'user', 'content': f'session {i}'}]
                    self.p.decide(messages, max_tokens=256, running=0, lanes=1)
                    self.p.observe(Reply(accepted=1, offered=60, rounds=30))
            except Exception as exc:  # pragma: no cover - reported below
                errors.append(exc)
        threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        for key in keys:
            self.assertEqual(self.p.evidence(key)[1:], (4, 120), 'each session holds exactly its own four replies')


class Comparison(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.receipt = self.dir / 'draft-policy.json'
        env = patch.dict(os.environ, {'API_KEY': KEY})
        env.start()
        self.addCleanup(env.stop)

    def fake(self, server, extra=()):
        """The fake is the tool's whole transport. Anything that would get past it raises here instead of opening a
        socket, so no test can reach a real server."""
        def no_network(path, body=None, timeout=3600):
            raise AssertionError(f'a test tried to open a real connection: {path}')
        return [patch.object(client, 'model_id', return_value='m'),
                patch.object(client, 'server_version', return_value='1.4.2'),
                patch.object(client, 'window', return_value=262144),
                patch.object(client, 'count_tokens', side_effect=lambda t: len(t) // 4),
                patch.object(client, '_open', side_effect=no_network),
                patch.object(client, 'load_status', side_effect=server.load),
                patch.object(client, 'get_json', side_effect=server.get_json),
                patch.object(client, 'post_json', side_effect=server.post), server.arming(), *extra]

    def run_tool(self, server, *argv, extra=()):
        """main()'s exit code and receipt, with the fake as the transport: the receipt is always written, so a
        refusal and a pass are told apart by the code and by what the fake was asked."""
        argv = list(argv)
        while '--receipt' in argv:                      # the receipt is this method's to name, whatever a test passes
            at = argv.index('--receipt')
            del argv[at:at + 2]
        out, receipt = io.StringIO(), ['--receipt', str(self.receipt)]
        self.receipt.unlink(missing_ok=True)
        with (contextlib.ExitStack() as stack, contextlib.redirect_stdout(out), contextlib.redirect_stderr(out)):
            for patcher in self.fake(server, extra):
                stack.enter_context(patcher)
            stopped = stack.enter_context(self.assertRaises(SystemExit))
            client.run(lambda: dp.main(receipt + list(argv)))
        self.out = out.getvalue()
        return stopped.exception.code, (json.loads(self.receipt.read_text()) if self.receipt.exists() else None)

    def test_no_cache_passes_without_salts_and_with_rotated_send_orders(self):
        server = Server()
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0')
        self.assertEqual(code, client.PASS, self.out)
        self.assertEqual((r['verdict'], r['salted'], r['budget_bytes']), ('PASS', False, 0))
        self.assertEqual(r['peak_running'], 0, 'one lane: nothing ran together, so no load reading saw one')
        names = [row['name'] for row in r['rows']]
        self.assertEqual(names[:3], ['short-8'] * 3, 'each request goes through the three ways before the next')
        self.assertEqual(set(names), {f['name'] for f in dp.fixtures()} | {'follow-up/0', 'follow-up/1', 'follow-up/2'})
        self.assertEqual(len(r['rows']), 3 * 2 * 11, 'three ways, two repetitions, eleven requests')
        self.assertFalse(any(salt for _, salt, _, _ in server.posts), 'no cache_salt without a funded cache')
        first = [row['arm'] for row in r['rows'][:3]]
        self.assertEqual(first, ['true', 'false', 'adaptive'])
        self.assertEqual([row['arm'] for row in r['rows'][3:6]], ['false', 'adaptive', 'true'], 'the order rotates')
        self.assertTrue(all(row['cached'] == 0 for row in r['rows']))
        self.assertTrue(all(row['drafts'] == (row['arm'] != 'false') for row in r['rows']))
        self.assertNotIn(SECRET, self.out + self.receipt.read_text())
        self.assertNotIn(KEY, self.out + self.receipt.read_text())
        self.assertEqual(self.receipt.stat().st_mode & 0o777, 0o600)
        self.assertIn('not a speed comparison', self.out)
        for row in r['rows']:
            self.assertNotIn('messages', row)
            self.assertRegex(row['work'], r'^[0-9a-f]{64}$')
            if row['name'] == 'reasoning':
                self.assertGreater(row['reasoning'], 0)

    def test_every_way_did_the_same_work_and_the_adaptive_way_recorded_reasons(self):
        server = Server()
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0')
        self.assertEqual(code, client.PASS, self.out)
        for name in {row['name'] for row in r['rows']}:
            works = {row['work'] for row in r['rows'] if row['name'] == name}
            self.assertEqual(len(works), 1, name)
        adaptive = [row for row in r['rows'] if row['arm'] == 'adaptive']
        self.assertTrue(all(row['chose'] for row in adaptive))
        self.assertLessEqual({row['chose'] for row in adaptive},
                             {'opening-window', 'no-evidence', 'insufficient-evidence', 'evidence-pays'},
                             'this fake accepts 60% of drafts: drafting pays, so the policy never turns it off')
        self.assertTrue(all(row['drafts'] is True for row in adaptive))
        self.assertEqual(sum(row['accepted'] for row in adaptive if row['name'] == 'short-64'),
                         2 * int(63 * .6), 'the adaptive arm learned from its own replies')

    def test_a_drifting_drafted_reply_fails_by_tokens_and_text(self):
        for tokens in (64, 128, 512):
            with self.subTest(tokens=tokens):
                server = Server(drift=tokens)
                code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
                self.assertEqual(code, client.FAIL, self.out)
                self.assertIn('token_sha differs', self.out)
                self.assertIn('text_sha256 differs', self.out)
                self.assertEqual(r['verdict'], 'FAIL')

    def test_a_server_that_never_drafts_is_refused_before_any_request(self):
        server = Server(no_draft=True)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.CANNOT_RUN, self.out)
        self.assertIn('does not draft when asked', self.out)
        self.assertEqual(len(server.posts), 1, 'only the probe was sent')

    def test_the_reported_mode_is_checked_against_the_request(self):
        # a server that drafted one long reply but reports it did not: the flag is evidence the tool does not have
        server = Server()
        answer, muted = server.answer, []
        def patched(body, draft, n):
            if draft and body['max_tokens'] >= 512 and not muted:
                muted.append(1)
                reply = answer(body, draft, n)
                reply['tensorfold']['drafts'] = False
                return reply
            return answer(body, draft, n)
        with patch.object(server, 'answer', side_effect=patched):
            code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('drafts-off reply reports', self.out, 'a flag saying undrafted beside draft counts is a contradiction')
        # a reply that reports no mode for a drafted request leaves the mode unverified
        server = Server()
        answer = server.answer
        def muted(body, draft, n):
            reply = answer(body, draft, n)
            if body['max_tokens'] >= 512:
                del reply['tensorfold']['drafts']
            return reply
        with patch.object(server, 'answer', side_effect=muted):
            code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('does not report the draft mode', self.out)
        # a "draft": false request the server drafted anyway is a wrong reply, whoever caused it
        server = Server()
        answer = server.answer
        def drafted_anyway(body, draft, n):
            return answer(body, True, n) if body['max_tokens'] == 64 and not draft else answer(body, draft, n)
        with patch.object(server, 'answer', side_effect=drafted_anyway):
            code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('asked draft False, the server reports drafts True', self.out)

    def test_missing_evidence_is_unchecked_never_a_pass(self):
        code, _ = self.run_tool(Server(no_hash=True), '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('missing token_sha', self.out)
        server = Server(no_flag=True)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.CANNOT_RUN, self.out)
        self.assertIn('does not draft when asked', self.out)
        self.assertEqual(len(server.posts), 1, 'a server that never names its mode is refused at the probe')
        # one that names it on the probe and then stops naming it: each such reply is unverified
        server = Server()
        answer = server.answer
        def quiet(body, draft, n):
            reply = answer(body, draft, n)
            if body['max_tokens'] >= 512:
                del reply['tensorfold']['drafts']
            return reply
        with patch.object(server, 'answer', side_effect=quiet):
            code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('does not report the draft mode', self.out)
        code, r = self.run_tool(Server(no_budget=True), '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('did not confirm its funded cache budget', self.out)
        self.assertIsNone(r['budget_bytes'])
        server = Server(accepted={'true': 0, 'false': 0, 'adaptive': 0})
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('accepted a draft, so the drafted path barely ran', self.out)

    def test_wrong_cache_budget_or_window_is_refused_before_any_request(self):
        server = Server(budget_gib=8)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '12', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('funded 8589934592 bytes, not the 12884901888 of 12 GiB', self.out)
        self.assertEqual(server.posts, [])
        server = Server()
        code, _ = self.run_tool(server, '--cache-gib', '0', '--reps', '1',
                                extra=[patch.object(client, 'window', return_value=1048576)])
        self.assertEqual(code, client.CANNOT_RUN)
        self.assertIn('window 1048576', self.out)
        self.assertEqual(server.posts, [])

    def test_a_funded_cache_isolates_the_ways_by_salt_and_primes_each(self):
        server = Server(budget_gib=8, accepted={'true': .6, 'false': 0, 'adaptive': .6})
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.PASS, self.out)
        self.assertEqual((r['salted'], r['budget_bytes'], r['cache_gib']), (True, 8 << 30, 8))
        probe, rest = server.posts[0], server.posts[1:]
        self.assertIsNone(probe[1], 'the probe carries no salt: no way has been chosen for it yet')
        # on a funded cache the ways go in a fixed order: each request's way is its place in its group of three
        ways = [dp.ARMS[i % len(dp.ARMS)] for i in range(len(rest))]
        salts = {arm: {salt for (_, salt, _, _), w in zip(rest, ways) if w == arm} for arm in dp.ARMS}
        self.assertTrue(all(len(v) == 1 for v in salts.values()), 'one salt a way: ' + str({k: len(v) for k, v in salts.items()}))
        self.assertEqual(len({next(iter(v)) for v in salts.values()}), 3, 'three different salts')
        self.assertFalse(any(salt is None for _, salt, _, _ in rest), 'every measured request carries its way\'s salt')
        follow = [(row['arm'], row['cached'], row['prompt'], row['drafts']) for row in r['rows']
                  if row['name'] == 'follow-up/1']
        self.assertEqual([arm for arm, _, _, _ in follow], ['true', 'false', 'adaptive'])
        for arm, cached, prompt, drafted in follow:
            if drafted:
                self.assertGreaterEqual(cached, .9 * prompt, f'{arm}: its own way primed its own state')
            else:
                self.assertEqual(cached, 0, 'a way that drafts keeps a state; one that does not, resumes none')
        opening = [row for row in r['rows'] if row['name'] == 'follow-up/0']
        self.assertTrue(all(row['cached'] == 0 for row in opening), 'an opening turn under a salt first used here is cold')
        # the policy's own way: a turn that follows a kept state is pinned to drafting. The "false" way is the
        # fixed control and asks for no drafts by design, so the pin is read off the adaptive way alone.
        self.assertTrue(all(row['asked'] and row['drafts'] for row in r['rows']
                            if row['arm'] == 'adaptive' and row['name'].startswith('follow-up/')),
                        'a session with a kept state is pinned to drafting')
        self.assertTrue(all(row['chose'] == 'pinned-session' for row in r['rows']
                            if row['arm'] == 'adaptive' and row['name'].startswith('follow-up/')))

    def test_a_draft_off_follow_up_that_resumes_nothing_is_recorded_not_failed(self):
        """The engine never restores a state across drafting modes, and nothing recorded says whether a conversation
        served without drafts keeps its own. So the tool reports what that way resumed instead of requiring it, and
        a run where the server does resume an undrafted follow-up passes as well."""
        server = Server(budget_gib=8, accepted={'true': .6, 'false': 0, 'adaptive': .6})
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1',
                                '--exercise-off')
        self.assertEqual(code, client.PASS, self.out)
        self.assertIn('not resumed, served without drafts (recorded, not required): follow-up/1/false, '
                      'follow-up/2/false', self.out)
        self.assertIn('follow-up/1/false#0: resumed 0 of', self.out)
        # a server whose undrafted requests keep states too: that way resumes, reports drafts off, and nothing is
        # said against it
        server = Server(budget_gib=8, accepted={'true': .6, 'false': 0, 'adaptive': .6}, keeps_undrafted=True)
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.PASS, self.out)
        self.assertTrue(all(row['drafts'] is False for row in r['rows'] if row['arm'] == 'false'))
        self.assertNotIn('not resumed, served without drafts', self.out)
        self.assertTrue(all(row['cached'] >= .9 * row['prompt'] for row in r['rows']
                            if row['name'] == 'follow-up/1'))

    def test_shared_prompt_states_between_ways_fail(self):
        server = Server(budget_gib=8, share_salts=True)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('the ways share prompt states', self.out)
        # a server that ignores the salt on one kind of request: the other ways' openings resume, and that is caught
        server = Server(budget_gib=8, wrong_salt=lambda salt, tokens: 'one-salt' if tokens == 64 else salt)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('the ways share prompt states', self.out)

    def test_a_drafted_follow_up_that_resumes_too_little_fails_and_an_unfunded_one_refuses_salts(self):
        server = Server(budget_gib=8, cached=0.5)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.FAIL, self.out)
        self.assertIn('FAIL: follow-up/1/true#0: resumed', self.out, 'the way that drafts must resume')
        self.assertIn('FAIL: follow-up/1/adaptive#0: resumed', self.out)
        self.assertNotIn('FAIL: follow-up/1/false#0', self.out)
        server = Server(budget_gib=8)
        listing, memory = {'data': [{'id': 'm', 'capabilities': {'cache_salt': False}}]}, {'prompt_cache_plan': {'budget_bytes': 8 << 30}}
        server.get_json = lambda path, timeout=30: listing if path == '/v1/models' else memory
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '8', '--reps', '1')
        self.assertEqual(code, client.CANNOT_RUN, self.out)
        self.assertIn('refuses cache_salt', self.out)
        self.assertEqual(server.posts, [])
        server = Server(cached=0.97)
        server.posts = []
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.PASS, self.out)
        self.assertFalse(any(salt for _, salt, _, _ in server.posts))

    @contextlib.contextmanager
    def hold_bursts(self, server):
        """Only burst workers block; release them once the main thread has measured all of them."""
        release = threading.Event()
        answer, load = server.answer, server.load
        def held(body, draft, n):
            if threading.current_thread() is not threading.main_thread() and not release.wait(5):
                raise AssertionError('burst was never observed')
            return answer(body, draft, n)
        def measured(timeout=30):
            status = load(timeout)
            if threading.current_thread() is threading.main_thread():
                if status['running'] == 8:
                    release.set()
                elif not status['running']:
                    release.clear()
            return status
        original = dp.burst
        def burst(*args, **kwargs):
            release.clear()
            return original(*args, **kwargs)
        with patch.object(server, 'answer', held), patch.object(server, 'load', measured), patch.object(dp, 'burst', burst):
            yield

    def test_several_lanes_run_the_single_prompts_together(self):
        server = Server(lanes=4, accepted={'true': .6, 'false': 0, 'adaptive': .6})
        with self.hold_bursts(server):
            code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.PASS, self.out)
        self.assertEqual(r['peak_running'], 8, 'eight requests were read running at once')
        self.assertEqual(server.peak, 8, 'eight requests were in flight at once')
        burst = [row for row in r['rows'] if row['phase'] == 'burst']
        self.assertEqual(len(burst), 3 * len(dp.fixtures()))
        self.assertTrue(all(row['drafts'] == (row['arm'] != 'false') for row in burst))
        for name in {row['name'] for row in burst}:     # the burst's replies equal the serial ones, way for way
            serial = {row['arm']: row for row in r['rows'] if row['name'] == name and row['phase'] == 'serial'}
            for row in (x for x in burst if x['name'] == name):
                self.assertEqual(row['token_sha'], serial[row['arm']]['token_sha'], name)

    def test_pressure_the_load_readings_never_saw_is_unverified_not_claimed(self):
        # No running lanes in any sampled load ledger, even if two worker threads overlap.
        server = Server(lanes=4, running=0)
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1', '--lanes', '4')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertEqual(r['peak_running'], 0)
        self.assertIn('never two requests running at once', self.out)
        self.assertNotIn('FAIL', self.out, 'unverified pressure is not a wrong reply')

    def test_load_is_read_and_never_two_at_once_leaves_pressure_unverified(self):
        server = Server(lanes=4)
        original = client.load_counts
        def serial(status):
            return (0, 0) if server.active else original(status)
        with patch.object(client, 'load_counts', side_effect=serial):
            code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.UNCHECKED, self.out)
        self.assertIn('never two requests running at once', self.out)
        server = Server(lanes=2)
        code, _ = self.run_tool(server, '--cache-gib', '0', '--reps', '1', '--lanes', '4')
        self.assertEqual(code, client.CANNOT_RUN)
        self.assertIn('with 4 lanes', self.out)
        # a remote API_URL: refused by name, before any route is read, so nothing is sent anywhere
        remote = patch.object(client, 'API_URL', 'http://spark.lan:8888')
        server = Server()
        code, _ = self.run_tool(server, '--cache-gib', '0', '--reps', '1', extra=[remote])
        self.assertEqual(code, client.CANNOT_RUN)
        self.assertIn('dedicated loopback server', self.out)
        self.assertEqual(server.posts, [])

    def test_under_load_the_policy_reads_the_load_and_takes_its_higher_bar(self):
        server = Server(lanes=4, accepted={'true': .6, 'false': 0, 'adaptive': .3}, running=4)
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '2')
        self.assertEqual(code, client.PASS, self.out)
        adaptive = [row for row in r['rows'] if row['arm'] == 'adaptive' and row['phase'] == 'serial']
        self.assertTrue(all(tuple(row['load']) == (4, 4) for row in adaptive),
                        {tuple(row['load']) for row in adaptive})
        # the opening-window rule is about reply length alone, so it is the one reason without the load suffix
        self.assertTrue(all('-under-load' in row['chose'] for row in adaptive if row['chose'] != 'opening-window'),
                        {row['chose'] for row in adaptive})
        # At this acceptance rate the measured savings exceed the busy threshold.
        self.assertNotIn('evidence-low-payoff-under-load', {row['chose'] for row in adaptive})
        self.assertTrue(all(row['drafts'] for row in adaptive if row['name'] in ('short-8', 'short-16', 'short-32')))

    def test_under_load_a_low_rate_turns_a_long_reply_undrafted_once_evidence_is_there(self):
        # About 0.10 accepted per round: below both thresholds, including under load.
        server = Server(lanes=4, accepted={'true': .05, 'false': 0, 'adaptive': .05}, running=4)
        code, r = self.run_tool(server, '--cache-gib', '0', '--reps', '3')
        self.assertEqual(code, client.PASS, self.out)
        adaptive = [row for row in r['rows'] if row['arm'] == 'adaptive' and row['phase'] == 'serial']
        self.assertIn('evidence-low-payoff-under-load', {row['chose'] for row in adaptive}, {row['chose'] for row in adaptive})
        off = [row for row in adaptive if row['chose'] == 'evidence-low-payoff-under-load']
        self.assertTrue(all(row['asked'] is False and row['drafts'] is False for row in off), 'served as it asked')

    def test_exercise_off_sends_the_policy_s_draft_off_requests(self):
        # At 0.10 saved per round the policy can turn drafting off after the first measured reply.
        server = Server(accepted={'true': .05, 'false': 0, 'adaptive': .05})
        code, r = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '2',
                                '--exercise-off')
        self.assertEqual(code, client.PASS, self.out)
        self.assertTrue(r['exercise_off'])
        adaptive = [row for row in r['rows'] if row['arm'] == 'adaptive']
        self.assertIn('evidence-low-payoff', {row['chose'] for row in adaptive})
        self.assertTrue(any(row['asked'] is False and row['drafts'] is False for row in adaptive))
        self.assertTrue(all(row['drafts'] is row['asked'] for row in adaptive), 'a draft-off request was served undrafted')
        self.assertTrue(all(row['drafts'] is True for row in adaptive if row['name'] in ('short-8', 'short-16', 'short-32')))

    def test_a_busy_or_non_drafting_server_is_refused_before_any_request(self):
        server = Server(no_draft=True)
        code, _ = self.run_tool(server, '--receipt', str(self.receipt), '--cache-gib', '0', '--reps', '1')
        self.assertEqual(code, client.CANNOT_RUN, self.out)
        self.assertIn('does not draft when asked', self.out)
        server = Server()
        code, _ = self.run_tool(server, '--cache-gib', '0', '--reps', '1', extra=[
            patch.object(client, 'load_status', return_value={'lanes': 1, 'running': 1, 'waiting': 0})])
        self.assertEqual(code, client.CANNOT_RUN)
        self.assertIn('dedicated idle server (running 1', self.out)
        self.assertEqual(server.posts, [])


if __name__ == '__main__':
    unittest.main()
