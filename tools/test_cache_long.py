"""The long prompt-cache gate: cold determinism, a byte-identical replay and a proven eviction, at the HTTP boundary;
the `--retention` budget sweep: the budget asked for, a hit the store counted, and every decode measured.

Every test drives tools/cache_parity.py's real command line with `--long` against a scripted server: one Reply per
chat request in order, one /stats document per sample. A missing count is UNCHECKED, a wrong reply is FAIL.
"""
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
import needle

SHA = '58b99275040c'
SECRET = 'warm-library-4557'
COLD = ['--record', 'cold.json', '--prompt-tokens', '6000']


def reply(prompt, cached, text=SECRET, sha=SHA, finish='stop', tps=50.0, drafts=True, tf=None):
    """One chat reply as client.Reply carries it. `tps` is its decode rate: 8 tokens, 7 decoded after the first, so
    50.0 tok/s is 0.14 s. `drafts` False reports none drafted; `tf` replaces the whole `tensorfold` object."""
    r = client.Reply()
    r.content = text
    r.finish_reason = finish
    r.usage = {'prompt_tokens': prompt, 'completion_tokens': 8,
               'completion_tokens_details': {'reasoning_tokens': 2}, 'prompt_tokens_details': {'cached_tokens': cached}}
    r.tensorfold = tf if tf is not None else {'token_sha': sha, 'prefill_seconds': 1.0, 'tokens_per_second': tps,
                                              'seconds': 7 / tps if tps else 1.0, 'drafts': drafts}
    r.speculative = {'drafted': 12 if drafts else 0, 'accepted': 6 if drafts else 0, 'rounds': 5}
    r.seconds = 1.0
    return r


def counters(**changes):
    """A /stats document whose prompt cache is as a fresh 8 GiB server shows it after the launcher's probe."""
    cache = {'budget_bytes': 8 << 30, 'states': 4, 'bytes': 123 << 20, 'evicted': 0, 'refused': 0,
             'failed': 0, 'hits': 0, 'misses': 1, 'kept': 2} | changes
    return {'running': 0, 'prompt_cache': cache}


def run_stats(hits=(0, 1, 0, 1), cached=(0, 6088, 0, 6088), **rises):
    """Before and after each request. Only the completed token totals update synchronously."""
    rises = {'hits': hits, **rises}
    out, totals = [], dict.fromkeys(rises, 0)
    totals['hits'] = 1
    prompt_total, cached_total = 30, 12
    for request, prompt in enumerate((6000, 6120, 250000, 6120)):
        out.append(dict(counters(**totals), prompt_tokens_total=prompt_total, cached_tokens_total=cached_total))
        for name, per in rises.items():
            totals[name] += per[request]
        prompt_total += prompt
        cached_total += cached[request]
        out.append(dict(counters(**totals), prompt_tokens_total=prompt_total, cached_tokens_total=cached_total))
    return out


def wire_hash(body):
    """The fingerprint of the bytes client._open transmits: json.dumps(body), in the object's own key order."""
    return hashlib.sha256(json.dumps(body).encode()).hexdigest()


def sent(call):
    """The request hash cache_long gave this request: of the very body the tool transmitted."""
    return wire_hash(call.body)


class LongRun(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        # one document per GET: /stats either side of each of the four requests
        # before/after each of prime, first_follow_up, pressure, replay: the pressure is what makes states go
        self.stats = [counters()] * 5 + [counters(evicted=7)] * 3

    def run_tool(self, argv, answers, stats=(), window=None, counted=None, load=None):
        """cache_parity.py --long as a command. `answers` is one Reply per chat request: each is returned as the JSON a
        server sends for it, so the tool's own request path and reply parser are exercised. `stats` is one /stats per
        GET; `counted` what /tokenize reports for the sizing sample (None: no usable /tokenize).
        Returns the exit code client.run would give: an ApiError is CANNOT_RUN (2), never an exception."""
        argv = [str(self.dir / a) if a.endswith('.json') and '/' not in a else a for a in argv]
        out, err, bodies = io.StringIO(), io.StringIO(), []

        def post(path, body, timeout):
            self.assertEqual(path, '/v1/chat/completions')
            bodies.append(body)
            r = answers[len(bodies) - 1]
            return {'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': r.content},
                                 'finish_reason': r.finish_reason}],
                    'usage': r.usage, 'tensorfold': r.tensorfold, 'speculative': r.speculative}

        class Sent:
            """What the tool sent, in the shape the tests read: args[0] is the messages of each request body."""
            def __init__(self, body):
                self.args, self.kwargs = (body['messages'],), {}
                self.body = body

        with (patch.object(sys, 'argv', ['cache_parity.py', '--long', *argv]),
              patch.object(client, 'model_id', return_value='m'),
              patch.object(client, 'load_status', side_effect=load if isinstance(load, list) else None,
                           return_value=load or {'lanes': 1, 'running': 0, 'waiting': 0}),
              patch.object(client, 'count_tokens', return_value=counted),
              patch.object(client, 'window', return_value=window),
              patch.object(client, 'post_json', side_effect=post),
              patch.object(client, 'chat', side_effect=AssertionError('ask sends the body it hashed itself')),
              patch.object(client, 'get_json', side_effect=list(stats)) as get,
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
              self.assertRaises(SystemExit) as stopped):
            client.run(cache_parity.main)
        return stopped.exception.code, out.getvalue() + err.getvalue(), [Sent(b) for b in bodies], get.call_args_list

    def cold_replies(self, size=6000):
        """A cache-off server answering both passes of the conversation."""
        return [reply(size, 0), reply(size + 120, 0), reply(size, 0), reply(size + 120, 0)]

    def record(self):
        status, out, _, _ = self.run_tool(COLD, self.cold_replies())
        self.assertEqual(status, client.PASS, out)
        return json.loads((self.dir / 'cold.json').read_text())

    def compare(self, first=(6120, 6088), replay=None, stats=None, prime=None, record=None, size=6000, window=None,
                load=None):
        """A cached server's scripted run: prime, the follow-up resumed `first`, pressure, the follow-up `replay`.
        `first` and `replay` are (prompt, cached[, text[, sha]]) tuples, or a ready-made Reply."""
        replay = first if replay is None else replay
        prime = (size, 0) if prime is None else prime
        answers = [p if isinstance(p, client.Reply) else reply(*p)
                   for p in (prime, first, (250000, 0, 'unrelated'), replay)]
        record = record or ['--compare', 'cold.json', '--prompt-tokens', str(size)]
        return self.run_tool(record, answers, self.stats if stats is None else stats, window, load=load)


class ColdRecord(LongRun):
    def test_record_sends_the_same_two_requests_twice_and_keeps_their_replies(self):
        status, out, calls, get = self.run_tool(COLD, self.cold_replies())
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(get, [])  # a cache-off server need not report stats
        doc = json.loads((self.dir / 'cold.json').read_text())
        self.assertEqual(doc['kind'], cache_long.KIND)
        self.assertEqual([t['prompt'] for t in doc['turns']], [6000, 6120])
        self.assertEqual(doc['repeats'], 1)
        self.assertEqual([r['request'] for r in doc['repeat_turns']], [sent(c) for c in calls[2:]])
        for turn in (*doc['turns'], *doc['repeat_turns']):     # the cold decode a hit is set beside, first pass and repeat
            self.assertEqual((turn['decode_tps'], turn['decode_s'], turn['drafts'], turn['drafted'], turn['accepted'],
                              turn['rounds'], turn['acceptance']), (50.0, 0.14, True, 12, 6, 5, 0.5))
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0].args[0], calls[2].args[0])
        self.assertEqual(calls[1].args[0], calls[3].args[0])
        self.assertEqual([t['request'] for t in doc['turns']], [sent(c) for c in calls[:2]])

    def test_record_refuses_a_second_pass_whose_reply_drifts_while_staying_plausible(self):
        """Same tokens and text the first time; a differently worded passphrase the second: only the repeat can tell."""
        drift = reply(6120, 0, text=f'The passphrase is {SECRET}.', sha='0f0f0f0f0f0f')
        status, out, _, _ = self.run_tool(COLD, self.cold_replies()[:3] + [drift])
        self.assertEqual(status, client.FAIL)
        self.assertIn('cold turn 1, sent again: generated tokens differ', out)
        self.assertIn('cold turn 1, sent again: the reply text differs', out)
        self.assertFalse((self.dir / 'cold.json').exists())

    def test_even_a_divergent_second_opening_cannot_change_the_follow_up_request(self):
        different = reply(6000, 0, text=f'{SECRET}.', sha='0123456789ab')
        status, _, calls, _ = self.run_tool(COLD, [*self.cold_replies()[:2], different, self.cold_replies()[-1]])
        self.assertEqual(status, client.FAIL)
        self.assertEqual(sent(calls[1]), sent(calls[3]))

    def test_busy_service_is_refused_before_long_requests(self):
        status, _, calls, _ = self.run_tool(COLD, [], load={'lanes': 1, 'running': 0, 'waiting': 2})
        self.assertEqual((status, calls), (client.CANNOT_RUN, []))

    def test_cold_record_replaces_a_link_instead_of_overwriting_its_target(self):
        neighbour = self.dir / 'other'
        neighbour.write_text('keep this')
        cold = self.dir / 'cold.json'
        cold.symlink_to(neighbour)
        self.record()
        self.assertEqual(neighbour.read_text(), 'keep this')
        self.assertFalse(cold.is_symlink())
        self.assertEqual(cold.stat().st_mode & 0o777, 0o600)

    def test_record_refuses_tokens_served_from_a_cache(self):
        status, out, _, _ = self.run_tool(COLD, [reply(6000, 0), reply(6120, 0), reply(6000, 12), reply(6120, 0)])
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('PROMPT_CACHE_GIB=0', out)
        self.assertFalse((self.dir / 'cold.json').exists())

    def test_record_refuses_a_reply_that_misses_the_passphrase(self):
        status, out, _, _ = self.run_tool(COLD, [reply(6000, 0), reply(6120, 0, text='I cannot say')] * 2)
        self.assertEqual(status, client.FAIL)
        self.assertIn('does not contain the passphrase', out)

    def test_record_leaves_a_missing_hash_unverified_and_writes_no_record(self):
        status, out, _, _ = self.run_tool(COLD, [reply(6000, 0), reply(6120, 0, sha=None)] * 2)
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('no generated-token hash', out)
        self.assertFalse((self.dir / 'cold.json').exists())

    def test_record_refuses_a_reply_cut_off_at_the_limit(self):
        """A reply that ran out of tokens is no reference: what it would have said next is unknown."""
        cut = [reply(6000, 0), reply(6120, 0, finish='length')] * 2
        status, out, _, _ = self.run_tool(COLD, cut)
        self.assertEqual(status, client.FAIL, out)
        self.assertIn("finish 'length', not 'stop'", out)
        self.assertFalse((self.dir / 'cold.json').exists())

    def test_the_fingerprint_is_of_the_bytes_on_the_wire_not_a_sorted_canonical_form(self):
        """A canonicalizing hash would call two different requests identical. The server renders a historical call's
        arguments key by key in their order, so reordered arguments are another prompt and must hash differently."""
        def history(arguments):
            return [{'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c0', 'type': 'function', 'function': {'name': 'f', 'arguments': arguments}}]}]
        with patch.object(client, 'model_id', return_value='m'):
            body_a = client.chat_body(history({'x': 1, 'y': 2}), **cache_long.SETTINGS)
            body_b = client.chat_body(history({'y': 2, 'x': 1}), **cache_long.SETTINGS)
            same = client.chat_body(history({'x': 1, 'y': 2}), **cache_long.SETTINGS)
        canonical = lambda b: hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest()
        self.assertEqual(canonical(body_a), canonical(body_b), 'the premise: a sorted hash cannot tell these apart')
        self.assertNotEqual(json.dumps(body_a), json.dumps(body_b), 'yet they are different bytes on the wire')
        self.assertNotEqual(cache_long.body_hash(body_a), cache_long.body_hash(body_b))
        self.assertEqual(cache_long.body_hash(body_a), cache_long.body_hash(same))
        self.assertEqual(cache_long.body_hash(body_a), wire_hash(body_a))

    def test_the_hash_is_taken_from_the_one_body_that_is_transmitted(self):
        """One body is built, fingerprinted, then sent: never one object hashed and another, built again, sent."""
        seen = {}

        def post(path, body, timeout):
            seen['wire'] = json.dumps(body).encode()
            body['model'] = 'rewritten-in-transit'          # whatever the transport does afterwards is not the request
            return {'choices': [{'message': {'role': 'assistant', 'content': 'x'}, 'finish_reason': 'stop'}],
                    'usage': {'prompt_tokens': 5, 'completion_tokens': 1}}

        with (patch.object(client, 'model_id', return_value='m'), patch.object(client, 'post_json', side_effect=post),
              patch.object(client, 'chat', side_effect=AssertionError('ask must send the body it hashed'))):
            row = cache_long.ask([{'role': 'user', 'content': 'hello'}])
        self.assertEqual(row['request'], hashlib.sha256(seen['wire']).hexdigest())
        # the same request written with its keys in another order is another request on the wire, equal as an object
        with patch.object(client, 'model_id', return_value='m'):
            same_object = dict(reversed(list(json.loads(seen['wire'].decode()).items())))
        self.assertEqual(same_object, json.loads(seen['wire'].decode()))
        self.assertNotEqual(cache_long.body_hash(same_object), row['request'])


class Compare(LongRun):
    def setUp(self):
        super().setUp()
        self.cold = self.record()

    def test_passes_when_the_same_follow_up_resumes_deeply_and_survives_a_seen_eviction(self):
        status, out, calls, get = self.compare()
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(len(get), 8)
        self.assertFalse((self.dir / 'cold.json.receipt.json').exists())
        self.assertEqual(len(calls), 4)
        self.assertEqual([t['request'] for t in self.cold['turns']], [sent(calls[0]), sent(calls[1])])
        self.assertEqual(calls[3].args[0], calls[1].args[0])  # the replay is the follow-up, byte for byte

    def test_nothing_evicted_leaves_the_eviction_unverified(self):
        status, out, _, _ = self.compare(stats=[counters()] * 8)
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('no eviction of this run was seen', out)

    def test_writes_a_bounded_receipt_only_when_asked(self):
        record = ['--compare', 'cold.json', '--prompt-tokens', '6000', '--receipt', 'receipt.json']
        status, out, _, _ = self.compare(record=record)
        self.assertEqual(status, client.PASS, out)
        path = self.dir / 'receipt.json'
        doc = json.loads(path.read_text())
        self.assertEqual((doc['kind'], doc['verdict']), (cache_long.KIND, 'PASS'))
        self.assertEqual([t['name'] for t in doc['turns']], list(cache_long.PHASES))
        self.assertEqual(doc['eviction_seen_after'], ['pressure'])
        self.assertTrue(doc['eviction_proven'])
        self.assertEqual(doc['budget_bytes'], 8 << 30)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(doc['pressure_evictions'], 7)
        self.assertTrue(doc['replay']['matches_cold'])
        self.assertNotIn(SECRET, path.read_text())
        self.assertNotIn('data:image', path.read_text())

    def test_a_divergent_reply_fails_however_much_was_resumed(self):
        for cached in (6088, 30, 0):
            with self.subTest(cached=cached):
                status, out, _, _ = self.compare(replay=(6120, cached, 'warm-library-4558', '0f0f0f0f0f0f'))
                self.assertEqual(status, client.FAIL)
                self.assertIn('replay: generated tokens differ', out)

    def test_the_same_text_under_other_tokens_fails(self):
        status, out, _, _ = self.compare(replay=(6120, 30, SECRET, '0f0f0f0f0f0f'))
        self.assertEqual(status, client.FAIL)
        self.assertIn('replay: generated tokens differ', out)

    def test_other_text_under_the_same_token_hash_fails(self):
        """The token hash is the server's word; the reply text is checked on its own, so neither can vouch for the other."""
        status, out, _, _ = self.compare(replay=(6120, 30, f'The passphrase is {SECRET}.', SHA))
        self.assertEqual(status, client.FAIL)
        self.assertIn('replay: the reply text differs from the cold reply', out)

    def test_a_cut_off_reply_is_a_failure_even_with_the_same_tokens(self):
        """finish is part of the reply: the same tokens reported as cut off at the limit are not the recorded reply."""
        for phase in ('first', 'replay'):
            with self.subTest(phase=phase):
                cut = reply(6120, 6088, finish='length')
                status, out, _, _ = self.compare(**{phase: cut})
                self.assertEqual(status, client.FAIL)
                self.assertIn(f'{phase}_follow_up: finish \'length\', cold \'stop\'' if phase == 'first'
                              else 'replay: finish', out)

    def test_reduced_reuse_with_the_same_tokens_passes_and_is_spelled_out(self):
        status, out, _, _ = self.compare(replay=(6120, 30))
        self.assertEqual(status, client.PASS, out)
        self.assertIn('replay resumed 30 of 6120 prompt tokens (0.5%)', out)
        self.assertIn('pressure interval: 7 global cache evictions', out)

    def test_unrelated_pressure_must_actually_prefill_even_if_eviction_counter_rises(self):
        answers = [reply(6000, 12), reply(6120, 6088), reply(250000, 249999, 'ok'), reply(6120, 50)]
        status, out, _, _ = self.run_tool(['--compare', 'cold.json', '--prompt-tokens', '6000'], answers, self.stats)
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('pressure did not prefill', out)

    def test_a_replay_cannot_have_more_cached_tokens_than_prompt_tokens(self):
        status, out, _, _ = self.compare(replay=(6120, 7000))
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('invalid prompt or cached-token count', out)

    def test_a_tiny_first_resume_is_not_a_meaningful_one(self):
        for cached in (0, 12, 64, 600):
            with self.subTest(cached=cached):
                status, out, _, _ = self.compare(first=(6120, cached))
                self.assertEqual(status, client.FAIL)
                self.assertIn('first_follow_up resumed', out)

    def test_no_eviction_seen_cannot_pass(self):
        for stats in ([counters()] * 8, [counters(evicted=5)] * 8):   # none, or only evictions from before this run
            with self.subTest(stats=stats):
                status, out, _, _ = self.compare(stats=stats)
                self.assertEqual(status, client.UNCHECKED)
                self.assertIn('no eviction of this run was seen', out)

    def test_eviction_before_the_pressure_proves_nothing_about_it(self):
        """Global eviction activity is not evidence that the pressure displaced the conversation's prefix."""
        stats = [counters()] * 3 + [counters(evicted=9)] * 5      # first read higher after first_follow_up
        status, out, _, _ = self.compare(stats=stats)
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('states went after first_follow_up, but none after the pressure', out)

    def test_a_rise_first_seen_only_after_the_replay_is_not_the_pressure(self):
        """If the counter moves only once the replay has run, this run cannot say the pressure displaced anything."""
        status, out, _, _ = self.compare(stats=[counters()] * 7 + [counters(evicted=9)])
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('states went after replay, but none after the pressure', out)

    def test_no_readable_stats_stops_before_the_first_long_request(self):
        """A server whose /stats cannot be read cannot be judged: say so before minutes of prefill are spent."""
        missing = client.ApiError('/stats answered HTTP 404: unknown path /stats')
        _, _, calls, get = self.compare(stats=[missing])
        self.assertEqual((len(calls), len(get)), (0, 1))

    def test_a_later_unreadable_sample_still_runs_and_leaves_the_eviction_unverified(self):
        stats = self.stats[:4] + [client.ApiError('/stats answered HTTP 404: unknown path /stats')] + self.stats[5:]
        status, out, calls, _ = self.compare(stats=stats)
        self.assertEqual(len(calls), 4)
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('no eviction can be shown', out)

    def test_a_rise_first_seen_before_the_replay_is_the_pressure(self):
        """Reclamation between the two requests is still the pressure's doing: seen in the sample before the replay."""
        stats = [counters()] * 6 + [counters(evicted=9)] * 2
        status, out, _, _ = self.compare(stats=stats)
        self.assertEqual(status, client.PASS, out)
        self.assertIn('pressure interval: 9 global cache evictions', out)

    def test_missing_or_unreadable_stats_cannot_pass(self):
        missing = client.ApiError('/stats answered HTTP 404: unknown path /stats')
        for stats in ([missing] * 8, [{'running': 0}] * 8, [{'prompt_cache': {'states': 4}}] * 8):
            with self.subTest(stats=stats):
                status, out, _, _ = self.compare(stats=stats)
                self.assertEqual(status, client.UNCHECKED)
                self.assertIn('DASHBOARD=1', out)

    def test_one_unreadable_sample_leaves_the_eviction_unverified(self):
        stats = self.stats[:3] + [client.ApiError('/stats answered HTTP 404: unknown path /stats')] + self.stats[4:]
        status, out, _, _ = self.compare(stats=stats)
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('no eviction can be shown', out)

    def test_a_record_whose_saved_reply_text_drifted_is_refused_before_any_request(self):
        """The follow-up is rebuilt from the record's saved reply and must hash to the recorded request. The same
        record written back untouched passes and runs all four requests; each drift below is refused unsent, so the
        refusal is the drift's and not a check that refuses every record."""
        (self.dir / 'cold.json').write_text(json.dumps(self.cold))
        status, out, calls, get = self.compare()
        self.assertEqual(status, client.PASS, out)
        self.assertEqual((len(calls), len(get)), (4, 8))
        for mutate, why in ((lambda d: d['turns'][0].__setitem__('text', d['turns'][0]['text'] + '!'), 'edited'),
                            (lambda d: d['turns'][0].__setitem__('text', d['turns'][0]['text'][:-3]), 'truncated'),
                            (lambda d: d['turns'][0].__setitem__('text', ''), 'emptied'),
                            (lambda d: d['turns'][1].__setitem__('request', d['turns'][0]['request']), 'a swapped hash')):
            with self.subTest(why=why):
                cold = copy.deepcopy(self.cold)
                mutate(cold)
                (self.dir / 'cold.json').write_text(json.dumps(cold))
                status, out, calls, get = self.compare()
                self.assertEqual(status, client.FAIL, out)
                self.assertIn('no longer builds the recorded follow-up', out)
                self.assertEqual((calls, get), ([], []))       # refused before /stats or any request

    def test_the_replayed_history_is_rebuilt_from_the_record_not_from_a_fresh_reply(self):
        """The prime's own reply is never fed into the follow-up: a cached server that words turn 0 differently must
        still be sent the recorded request, and the difference reported on the prime."""
        drifted = f'The passphrase is {SECRET}.'          # the prime's wording: not what the record saved
        other = reply(6000, 12, text=drifted, sha='0f0f0f0f0f0f')
        status, out, calls, _ = self.compare(prime=other)
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('prime: generated tokens differ', out)
        self.assertEqual(calls[1].body, calls[3].body)        # both follow-ups are the one recorded request
        self.assertEqual([t['request'] for t in self.cold['turns']], [sent(calls[0]), sent(calls[1])])
        self.assertEqual(calls[1].body['messages'][1]['content'], self.cold['turns'][0]['text'])
        self.assertNotIn(drifted, json.dumps(calls[1].body))

    def test_an_auth_refusal_is_not_reported_as_a_missing_dashboard(self):
        refused = client.ApiError("/stats answered HTTP 401 (set API_KEY to one of the server's keys): A valid API key is required")
        status, out, calls, _ = self.compare(stats=[refused] * 8)
        self.assertEqual(status, client.CANNOT_RUN, out)   # refused credentials: the check could not run at all
        self.assertIn('HTTP 401', out)
        self.assertIn('API_KEY', out)
        self.assertNotIn('DASHBOARD=1', out)
        self.assertEqual(calls, [])                        # and nothing was asked of the model

    def test_a_forbidden_stats_route_is_also_could_not_run(self):
        forbidden = client.ApiError('/stats answered HTTP 403: forbidden')
        status, out, _, _ = self.compare(stats=[forbidden] * 8)
        self.assertEqual(status, client.CANNOT_RUN, out)
        self.assertNotIn('DASHBOARD=1', out)

    def test_a_record_claiming_a_follow_up_its_own_history_does_not_build_is_refused_unsent(self):
        """A forged or stale request hash cannot be replayed: the follow-up is rebuilt from the record's saved reply
        and must hash to what the record says, before anything is asked of the server."""
        cold = copy.deepcopy(self.cold)
        cold['turns'][1]['request'] = 'f' * 64
        (self.dir / 'cold.json').write_text(json.dumps(cold))
        status, out, calls, get = self.compare()
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('no longer builds the recorded follow-up', out)
        self.assertEqual((calls, get), ([], []))

    def test_a_turn_hash_that_does_not_match_its_request_cannot_pass_however_good_the_reply(self):
        """The opening turn's request is rebuilt from the fixture, not from saved text, so a record whose turn-0 hash
        is not that request's is caught when the prime is sent: by the hash, not by the reply."""
        cold = copy.deepcopy(self.cold)
        cold['turns'][0]['request'] = 'f' * 64
        (self.dir / 'cold.json').write_text(json.dumps(cold))
        status, out, _, _ = self.compare()
        self.assertEqual(status, client.FAIL)
        self.assertIn('prime: the request differs from the recorded one', out)

    def test_a_cold_record_without_its_evidence_cannot_be_compared(self):
        def drop_repeats(d):
            d.pop('repeats')

        def no_hash(d):
            d['turns'][1].pop('token_sha')

        def other_kind(d):
            d['kind'] = 'other'

        def cached(d):
            d['turns'][0]['cached'] = 12

        def no_reply_text(d):
            d['turns'][0].pop('text')

        for broke in (drop_repeats, no_hash, other_kind, cached, no_reply_text):
            with self.subTest(broke=broke.__name__):
                cold = copy.deepcopy(self.cold)
                broke(cold)
                (self.dir / 'cold.json').write_text(json.dumps(cold))
                status, out, calls, _ = self.compare()
                self.assertEqual(status, client.FAIL, out)
                self.assertEqual(calls, [])  # refused before a token is prefilled

    def test_another_prompt_size_is_refused_before_any_request(self):
        status, out, calls, _ = self.run_tool(['--compare', 'cold.json', '--prompt-tokens', '9000'], [], [])
        self.assertEqual(status, client.FAIL)
        self.assertIn('recorded with --prompt-tokens 6000', out)
        self.assertEqual(calls, [])

    def test_a_cache_with_no_budget_is_refused_as_the_wrong_server(self):
        no_budget = dict(counters(), prompt_cache=dict(counters()['prompt_cache'], budget_bytes=0))
        status, out, calls, _ = self.compare(stats=[no_budget] * 8)
        self.assertEqual(calls, [])
        self.assertEqual(status, client.FAIL)
        self.assertIn('no budget', out)

    def test_a_deep_hit_on_the_initial_prime_is_not_a_fresh_qualification(self):
        status, out, _, _ = self.compare(prime=(6000, 5900))
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('was not fresh', out)

    def test_a_server_that_undercounts_tokens_cannot_inflate_the_fixture(self):
        """A /tokenize that reports 12 tokens for a ~50,000-character sample would make the sizing build gigabytes.
        Refuse before generating anything, naming the server's figure."""
        for mode in (['--record', 'cold.json', '--prompt-tokens', '6000'],
                     ['--compare', 'cold.json', '--prompt-tokens', '6000']):
            with self.subTest(mode=mode[0]):
                generated = []
                real_sentence = client.sentence

                def counting(rng):                      # every sentence the tool generates is one it sized
                    generated.append(1)
                    return real_sentence(rng)

                with patch.object(client, 'sentence', side_effect=counting):
                    status, out, calls, _ = self.run_tool(mode, [], counted=12)
                self.assertEqual(status, client.CANNOT_RUN, out)
                self.assertIn('chars per token', out)
                self.assertIn('as 12 tokens', out)
                self.assertLessEqual(len(generated), cache_long.CALIBRATION_SENTENCES)  # the sample, and nothing more
                self.assertEqual(calls, [])                       # no prompt was ever sent

    def test_the_fallback_ratio_is_bounded_too_when_the_server_has_no_tokenize(self):
        """With no usable /tokenize the size comes from CHARS_PER_TOKEN: that figure gets the same refusal, and a
        malformed one is a could-not-run that names the variable, never a prompt built on a guess."""
        record = ['--record', 'cold.json', '--prompt-tokens', '6000']
        for value, want, why in (('99999', client.CANNOT_RUN, 'CHARS_PER_TOKEN=99999 is not a size this prose has'),
                                 ('abc', client.CANNOT_RUN, "CHARS_PER_TOKEN='abc' is not a number"),
                                 ('4', client.PASS, 'cold record written')):
            with self.subTest(CHARS_PER_TOKEN=value), patch.dict(client.os.environ, {'CHARS_PER_TOKEN': value}), \
                    patch.object(client, 'sentence', wraps=client.sentence) as sentences:
                status, out, calls, _ = self.run_tool(record, self.cold_replies())
            self.assertEqual(status, want, out)
            self.assertIn(why, out)
            if value == '99999':
                self.assertLessEqual(sentences.call_count, cache_long.CALIBRATION_SENTENCES)   # the sample, nothing more
                self.assertEqual(calls, [])

    def test_an_honest_count_still_sizes_the_fixture(self):
        status, out, _, _ = self.run_tool(COLD, self.cold_replies())
        self.assertEqual(status, client.PASS, out)


class Retention(LongRun):
    """`--retention`: one funded budget with completed token accounting for every phase."""

    def sweep(self, budget=8, **changes):
        """`--long --compare --retention --expected-cache-gib budget --receipt`; `changes` go to LongRun.compare."""
        return self.compare(record=['--compare', 'cold.json', '--prompt-tokens', '6000', '--receipt', 'receipt.json',
                                    '--retention', '--expected-cache-gib', str(budget)], **changes)

    def receipt(self):
        return json.loads((self.dir / 'receipt.json').read_text())

    def setUp(self):
        super().setUp()
        self.cold = self.record()

    def test_a_sweep_point_passes_with_zero_evictions_and_reports_what_was_retained(self):
        """A budget that holds the conversation and the pressure evicts nothing: a legitimate answer, not a gap."""
        status, out, calls, get = self.sweep(first=(6120, 6088, SECRET, SHA, 'stop', 100.0),
                                             replay=(6120, 6088, SECRET, SHA, 'stop', 75.0), stats=run_stats())
        self.assertEqual(status, client.PASS, out)
        self.assertEqual((len(calls), len(get)), (4, 8))
        doc = self.receipt()
        self.assertEqual((doc['kind'], doc['verdict']), (cache_long.RETENTION_KIND, 'PASS'))
        self.assertEqual((doc['expected_cache_gib'], doc['expected_budget_bytes'], doc['budget_bytes']),
                         (8, 8 << 30, 8 << 30))
        self.assertEqual(doc['first_hit'], {'prompt': 6120, 'cached': 6088, 'resumed': round(6088 / 6120, 4)})
        self.assertEqual([c['hits'] for c in doc['cache']], [1, 1, 2, 2, 3])    # before each phase, then the last sample
        self.assertEqual(doc['pressure'], {'prompt': 250000, 'cached': 0, 'prefilled': 250000, 'evictions': 0,
                                           'refusals': 0, 'failures': 0})
        self.assertEqual(doc['replay'], {'prompt': 6120, 'cached': 6088, 'matches_cold': True,
                                         'resumed': round(6088 / 6120, 4), 'retained': True})
        self.assertEqual(doc['eviction_seen_after'], [])
        self.assertFalse(doc['eviction_proven'])
        self.assertNotIn('pressure_evictions', doc)
        decode = doc['follow_up_decode']
        for key, rate in (('cold', 50.0), ('cold_repeat', 50.0), ('first_hit', 100.0), ('after_pressure', 75.0)):
            self.assertEqual(decode[key]['decode_tps'], rate)
        self.assertEqual((decode['first_hit']['tps_vs_cold'], decode['after_pressure']['tps_vs_cold'],
                          decode['after_pressure']['rounds'], decode['cold']['acceptance']), (2.0, 1.5, 5, 0.5))
        self.assertTrue(doc['like_for_like'])
        self.assertEqual((doc['follow_up_decode']['first_hit']['drafts'], doc['turns'][1]['drafts'],
                          doc['turns'][1]['drafted'], doc['turns'][1]['accepted'], doc['turns'][1]['rounds'],
                          doc['turns'][1]['acceptance']), (True, True, 12, 6, 5, 0.5))
        self.assertEqual((self.dir / 'receipt.json').stat().st_mode & 0o777, 0o600)
        self.assertNotIn(SECRET, (self.dir / 'receipt.json').read_text())

    def test_the_log_sets_each_decode_beside_the_cold_one_and_reports_retention_apart(self):
        out = self.sweep(first=(6120, 6088, SECRET, SHA, 'stop', 100.0), stats=run_stats())[1]
        self.assertIn('first_follow_up: decode 100.0 tok/s over 0.07 s, drafts 6/12 accepted in 5 rounds; '
                      '2.00x the cold rate', out)
        self.assertIn('replay: decode 100.0 tok/s over 0.07 s, drafts 6/12 accepted in 5 rounds; 2.00x the cold rate',
                      out)
        self.assertIn('the same follow-up cold: decode 50.0 tok/s over 0.14 s, drafts 6/12 accepted in 5 rounds; '
                      'sent again: decode 50.0 tok/s over 0.14 s', out)
        self.assertIn('no state was evicted during this run: the replay measures reuse without displacement', out)
        self.assertIn('reuse after pressure: replay resumed 99.5% of its prompt; retained: True', out)
        self.assertIn('decode rates are measured for the record: no verdict reads a speed', out)

    def test_other_budgets_of_the_sweep_reuse_the_record_and_name_their_own_budget(self):
        for budget in (12, 16):
            with self.subTest(budget=budget):
                stats = [dict(c, prompt_cache=dict(c['prompt_cache'], budget_bytes=budget << 30)) for c in run_stats()]
                status, out, _, _ = self.sweep(budget, stats=stats)
                self.assertEqual(status, client.PASS, out)
                doc = self.receipt()
                self.assertEqual((doc['expected_cache_gib'], doc['budget_bytes'], doc['verdict']),
                                 (budget, budget << 30, 'PASS'))
                self.assertEqual(doc['turns'][1]['cached_delta'], 6088)

    def test_another_drafting_mode_than_the_cold_record_s_is_flagged_not_judged(self):
        """The same tokens under another drafting mode are still the recorded reply; the decode rates beside the
        cold one are then not like for like, which the receipt says instead of a verdict."""
        undrafted = reply(6120, 6088, drafts=False)
        status, out, _, _ = self.sweep(first=undrafted, replay=undrafted, stats=run_stats())
        self.assertEqual(status, client.PASS, out)
        doc = self.receipt()
        self.assertFalse(doc['like_for_like'])
        self.assertIsNone(doc['follow_up_decode']['first_hit']['tps_vs_cold'])
        self.assertNotIn('x the cold rate', out)
        self.assertEqual((doc['turns'][1]['drafts'], doc['turns'][1]['drafted'], doc['turns'][1]['rounds']),
                         (False, 0, 5))
        self.assertIn('drafts differ between this run and the cold record', out)
        self.assertIn('(the token comparison is unaffected)', out)

    def test_slow_decode_and_a_lost_replay_are_reported_and_never_judged(self):
        """A hit that decodes slower than the cold reply, and a replay left with almost nothing, still pass."""
        status, out, _, _ = self.sweep(first=(6120, 6088, SECRET, SHA, 'stop', 12.5),
                                       replay=(6120, 30, SECRET, SHA, 'stop', 12.5), stats=run_stats(cached=(0, 6088, 0, 30)))
        self.assertEqual(status, client.PASS, out)
        self.assertIn('0.25x the cold rate', out)
        self.assertIn('retained: False', out)
        self.assertFalse(self.receipt()['replay']['retained'])
        self.assertTrue(self.receipt()['replay']['matches_cold'])

    def test_another_budget_than_the_one_asked_for_is_refused_unsent_and_never_labelled_that_run(self):
        for budget_bytes in (12 << 30, (8 << 30) - 1):          # another budget's server; not what 8 GiB funds
            with self.subTest(budget_bytes=budget_bytes):
                stats = [counters(budget_bytes=budget_bytes)] * 8
                status, out, calls, get = self.sweep(stats=stats)
                self.assertEqual(status, client.FAIL, out)
                self.assertIn(f'budget is {budget_bytes} bytes, not the 8589934592 bytes of 8 GiB asked for', out)
                self.assertIn('PROMPT_CACHE_GIB=8', out)
                self.assertEqual((calls, len(get)), ([], 1))      # one /stats read, then nothing
                doc = self.receipt()
                self.assertEqual((doc['budget_bytes'], doc['expected_cache_gib'], doc['verdict']),
                                 (budget_bytes, 8, 'FAIL'))

    def test_fresh_server_must_reach_idle_before_the_retention_run(self):
        running = {'lanes': 1, 'running': 1, 'waiting': 0}
        with patch.object(cache_long.time, 'sleep'):
            status, out, _, _ = self.sweep(stats=run_stats(), load=[running, dict(running, running=0)])
            self.assertEqual(status, client.PASS, out)
            status, _, calls, samples = self.sweep(load=[running, dict(running, waiting=1)])
            self.assertEqual((status, calls, samples), (client.CANNOT_RUN, [], []))

    def test_delayed_store_hits_do_not_change_completed_token_evidence(self):
        # The readiness hit becomes visible only during the prime. The follow-up's hit appears during pressure.
        status, out, _, _ = self.sweep(stats=run_stats(hits=(1, 0, 1, 1)))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual([t['cached_delta'] for t in self.receipt()['turns']], [0, 6088, 0, 6088])

    def test_missing_or_disagreeing_completed_token_totals_cannot_pass(self):
        missing = run_stats()
        del missing[3]['cached_tokens_total']
        busy = run_stats()
        busy[5]['prompt_tokens_total'] += 100
        for stats in (missing, busy, run_stats(cached=(0, 6087, 0, 6088)), run_stats(cached=(0, 6088, 0, 0))):
            with self.subTest(stats=stats):
                status, out, _, _ = self.sweep(stats=stats)
                self.assertEqual(status, client.UNCHECKED, out)
                self.assertIn('completed token deltas', out)

    def test_missing_or_reset_counters_are_unchecked_never_a_pass(self):
        missing = client.ApiError('/stats answered HTTP 404: unknown path /stats')
        healthy = run_stats()
        for stats, why in ((healthy[:4] + [missing] + healthy[5:], 'incomplete'),
                           (healthy[:6] + [counters(hits=1)] * 2, 'cache counters reset during the run')):
            with self.subTest(why=why):
                status, out, calls, _ = self.sweep(stats=stats)
                self.assertEqual((status, len(calls)), (client.UNCHECKED, 4))
                self.assertIn(why, out)

    def test_a_failed_keep_or_restore_during_the_conversation_leaves_the_hit_unverified(self):
        """A keep or restore that failed while the conversation ran: the hit, or its loss, came from a fault and not
        from the budget asked about. The pressure's own refusals and evictions are the budget at work."""
        status, out, _, _ = self.sweep(stats=run_stats(failed=(0, 1, 0, 0)))
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('first_follow_up: the store counted a failed keep or restore across the request', out)
        status, out, _, _ = self.sweep(stats=run_stats(evicted=(0, 0, 3, 3), refused=(0, 0, 1, 0)))
        self.assertEqual(status, client.PASS, out)
        doc = self.receipt()
        self.assertEqual((doc['pressure']['refusals'], doc['pressure']['evictions']), (1, 3))
        self.assertTrue(doc['eviction_proven'])                    # and the strict evidence still reads

    def test_a_failed_pressure_save_or_changed_budget_cannot_measure_retention(self):
        changed = run_stats()
        changed[5]['prompt_cache']['budget_bytes'] = 12 << 30
        for stats, reason in ((changed, 'funded cache budget changed'),
                              (run_stats(failed=(0, 0, 1, 0)), 'pressure: the store counted a failed')):
            with self.subTest(reason=reason):
                status, out, _, _ = self.sweep(stats=stats)
                self.assertEqual(status, client.UNCHECKED, out)
                self.assertIn(reason, out)

    def test_corrupt_cold_telemetry_is_refused_before_replay(self):
        for field, bad in (('accepted', 99), ('decode_s', -1), ('decode_tps', 50_000), ('drafted', SECRET)):
            with self.subTest(field=field):
                doc = copy.deepcopy(self.cold)
                doc['repeat_turns'][1][field] = bad
                (self.dir / 'cold.json').write_text(json.dumps(doc))
                status, out, calls, _ = self.sweep(stats=run_stats())
                self.assertEqual(status, client.FAIL, out)
                self.assertEqual(calls, [])
                self.assertNotIn(SECRET, out)

    def test_a_state_the_budget_refuses_during_the_conversation_is_the_budget_at_work(self):
        """On a small budget a mark's own state may not fit whole: the store counts a refusal, and the reply is still
        right. That is what the sweep came to see, so it neither fails nor unverifies the run; the refusals stay
        in the receipt's counters for the reader."""
        status, out, _, _ = self.sweep(stats=run_stats(refused=(1, 1, 0, 0)))
        self.assertEqual(status, client.PASS, out)
        doc = self.receipt()
        self.assertEqual(doc['verdict'], 'PASS')
        self.assertEqual([c['refused'] for c in doc['cache']], [0, 1, 2, 2, 2])   # one after each of the first two
        self.assertNotIn('UNCHECKED:', out)

    def test_incomplete_draft_or_decode_telemetry_is_unchecked_and_named(self):
        """No rate for a reply that generated none, more accepted than drafted, drafts off with drafts: none trusted."""
        silent = reply(6120, 6088, tf={'token_sha': SHA, 'prefill_seconds': 1.0})   # no rate: nothing to set beside cold
        over = reply(6120, 6088)                       # thirteen accepted of twelve drafted
        over.speculative['accepted'] = 13
        off = reply(6120, 6088, drafts=False)          # drafts off, yet twelve drafted
        off.speculative['drafted'] = 12
        no_speed = 'decode_tps, decode_s, drafts, drafted, accepted, rounds'   # a `tf` of its own has no drafts flag
        for broken, lacking in ((silent, no_speed), (over, 'drafts, drafted, accepted, rounds'),
                                (off, 'drafts, drafted, accepted, rounds')):
            with self.subTest(lacking=lacking, tf=broken.tensorfold):
                status, out, _, _ = self.sweep(first=broken, stats=run_stats())
                self.assertEqual(status, client.UNCHECKED, out)
                self.assertIn(f'first_follow_up: incomplete decode and draft telemetry ({lacking})',
                              out)
        # A reply that decoded nothing after its first token reports no rate; its drafts are still counted.
        status, out, _, _ = self.sweep(replay=reply(6120, 30, SECRET, SHA, 'stop', 0.0), stats=run_stats())
        self.assertEqual(status, client.UNCHECKED, out)
        self.assertIn('replay: incomplete decode and draft telemetry (decode_tps, decode_s)', out)
        self.assertEqual(self.receipt()['follow_up_decode']['after_pressure']['drafted'], 12)

    def test_a_cold_record_without_the_decode_telemetry_is_refused_for_retention_only(self):
        """An older cold record still serves the strict comparison; a sweep needs the cold decode to set a hit beside."""
        old = copy.deepcopy(self.cold)
        for turn in (*old['turns'], *old['repeat_turns']):
            for k in cache_long.SPEED_FIELDS:
                turn.pop(k, None)
        (self.dir / 'cold.json').write_text(json.dumps(old))
        status, out, calls, get = self.sweep(stats=run_stats())
        self.assertEqual(status, client.FAIL, out)
        self.assertIn('holds a cold turn without decode or draft telemetry', out)
        self.assertEqual((calls, get), ([], []))
        with patch.object(cache_long, 'telemetry', return_value=dict.fromkeys(cache_long.SPEED_FIELDS)):
            status, out, calls, _ = self.compare(record=['--compare', 'cold.json', '--prompt-tokens', '6000',
                                                         '--receipt', 'old-receipt.json'])
        self.assertEqual((status, len(calls)), (client.PASS, 4), out)       # the strict check is unchanged
        doc = json.loads((self.dir / 'old-receipt.json').read_text())
        self.assertEqual((doc['kind'], doc['turns'][1]['decode_tps']), (cache_long.KIND, None))
        self.assertNotIn('first_hit', doc)
        (self.dir / 'cold.json').write_text(json.dumps(self.cold))           # a record with the cold decode
        status, out, _, _ = self.compare(record=['--compare', 'cold.json', '--prompt-tokens', '6000',
                                                '--receipt', 'receipt.json'])
        self.assertEqual(status, client.PASS, out)
        doc = json.loads((self.dir / 'receipt.json').read_text())
        self.assertEqual(doc['turns'][1]['decode_tps'], 50.0)               # the strict receipt carries it too
        self.assertNotIn('follow_up_decode', doc)                            # and judges nothing by it

    def test_bad_retention_arguments_are_refused_before_the_server_is_used(self):
        base = ['--compare', 'cold.json', '--prompt-tokens', '6000']
        for argv in (base + ['--retention'],                                       # no receipt
                     base + ['--retention', '--receipt', 'r.json'],                # no budget named
                     base + ['--receipt', 'r.json', '--expected-cache-gib', '8'],   # a budget without --retention
                     base + ['--retention', '--expected-cache-gib', '0', '--receipt', 'r.json'],
                     ['--record', 'c.json', '--retention', '--expected-cache-gib', '8', '--receipt', 'r.json']):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with (patch.object(sys, 'argv', ['cache_parity.py', '--long', *argv]),
                      patch.object(client, 'load_status') as load, contextlib.redirect_stderr(err),
                      self.assertRaises(SystemExit) as stopped):
                    cache_parity.main()
                self.assertEqual(stopped.exception.code, 2, err.getvalue())
                self.assertNotIn('Traceback', err.getvalue())
                load.assert_not_called()
        with (patch.object(sys, 'argv', ['cache_parity.py', '--record', 'x.json', '--retention',
                                         '--expected-cache-gib', '8']), patch.object(client, 'chat') as chat,
              contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped):
            cache_parity.main()
        self.assertEqual(stopped.exception.code, 2)
        chat.assert_not_called()


class RequestShape(LongRun):
    def test_the_conversation_holds_an_image_a_passphrase_and_captured_tool_and_thinking_history(self):
        status, out, calls, _ = self.run_tool(COLD, self.cold_replies())
        self.assertEqual(status, client.PASS, out)
        first = calls[0].args[0]
        self.assertEqual([part['type'] for part in first[0]['content']], ['image_url', 'text'])
        self.assertIn(f'the secret passphrase is {SECRET}', first[0]['content'][1]['text'])
        body = calls[0].body
        self.assertEqual((body['seed'], body['max_tokens'], body['temperature'], body['thinking_token_budget'],
                          body['chat_template_kwargs']), (4321, 64, 0.0, 8, {'enable_thinking': True}))
        follow = calls[1].args[0]
        self.assertEqual([m['role'] for m in follow],
                         ['user', 'assistant', 'tool', 'assistant', 'user'])
        call = follow[1]['tool_calls'][0]
        self.assertEqual(call['function']['name'], 'lookup_passphrase')
        self.assertEqual(follow[2]['tool_call_id'], call['id'])
        self.assertTrue(follow[3]['reasoning_content'].strip())
        self.assertEqual(follow[0], first[0])
        self.assertEqual(calls[1].args[0], calls[3].args[0])  # canonical: identical in both passes

    def test_the_history_is_the_same_in_every_phase_and_no_tool_is_offered(self):
        self.record()
        _, _, calls, _ = self.compare()
        self.assertEqual(calls[1].args[0], calls[3].args[0])
        self.assertNotIn('tools', calls[1].body)  # history only: nothing in it can be executed
        pressure = calls[2].args[0]
        self.assertEqual([m['role'] for m in pressure], ['user'])
        self.assertIsInstance(pressure[0]['content'], str)
        self.assertNotIn(SECRET, pressure[0]['content'])

    def test_the_pressure_is_bounded_by_the_window(self):
        """A smaller window gets a shorter pressure: sized to the room the window leaves, not to the full request."""
        status, out, _, _ = self.run_tool(COLD, self.cold_replies(), window=262144)
        self.assertEqual(status, client.PASS, out)
        self.record()
        target = cache_long.PRESSURE_TOKENS
        self.assertGreater(target, 64 + cache_long.OVERHEAD, 'the fixture needs room to shrink into')
        with patch.object(cache_long, 'PRESSURE_TOKENS', target):
            _, _, wide, _ = self.compare()                      # window unknown: the whole target
            _, _, narrow, _ = self.compare(window=70000)         # a window that leaves the target no room
        full, cut = (len(c[2].args[0][0]['content']) for c in (wide, narrow))
        self.assertLess(cut, full * 0.5, f'{cut} chars against {full}: the pressure ignored the window')
        # the same prose at the same chars-per-token, so the lengths scale with the token targets
        want_full, want_cut = target - needle.OVERHEAD, 70000 - cache_long.OVERHEAD - needle.OVERHEAD
        self.assertAlmostEqual(cut / full, want_cut / want_full, delta=0.02)
        self.assertLess(len(narrow[2].args[0][0]['content']), (70000 - cache_long.OVERHEAD) * cache_long.MAX_CHARS_PER_TOKEN)

    def test_bad_arguments_are_refused_before_the_server_is_used(self):
        for argv in (['--prompt-tokens', '6000'],
                     ['--record', 'x.json', '--prompt-tokens', '0'],
                     ['--record', 'x.json', '--prompt-tokens', '262144'],
                     ['--compare', 'x.json', '--receipt', 'x.json'],
                     ['--record', 'x.json', '--receipt', 'r.json']):
            with self.subTest(argv=argv):
                err = io.StringIO()
                with (patch.object(sys, 'argv', ['cache_parity.py', '--long', *argv]),
                      patch.object(client, 'chat') as chat, patch.object(client, 'get_json') as get,
                      contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()),
                      self.assertRaises(SystemExit) as stopped):
                    cache_parity.main()
                self.assertEqual(stopped.exception.code, 2, err.getvalue())
                self.assertNotIn('Traceback', err.getvalue())
                chat.assert_not_called()
                get.assert_not_called()

    def test_the_short_mode_refuses_the_long_options(self):
        for argv in (['--record', 'x.json', '--receipt', 'r.json'], ['--record', 'x.json', '--prompt-tokens', '6000'],
                     ['--record', 'x.json', '--prompt-tokens', '250000']):
            with self.subTest(argv=argv), patch.object(sys, 'argv', ['cache_parity.py', *argv]):
                with (patch.object(client, 'chat') as chat, contextlib.redirect_stderr(io.StringIO()),
                      self.assertRaises(SystemExit) as stopped):
                    cache_parity.main()
                self.assertEqual(stopped.exception.code, 2)
                chat.assert_not_called()
