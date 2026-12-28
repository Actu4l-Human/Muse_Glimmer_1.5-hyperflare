"""cache_burst.py against a scripted in-process server: N conversations answered at once, cache off then on.

The fake answers the tool's real request path (client.post_json, get_json, load_status) with replies shaped as the
engine's: a greedy fixed-length answer per conversation, a cache that resumes what it kept, /stats counters and
`speculative.first_8_rounds`. A missing or inconsistent count is UNCHECKED, a wrong reply or burst is FAIL.
"""
import contextlib
import hashlib
import io
import json
import random
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cache_burst
import client

GIB = 1 << 30
SENTINEL = 'zzsentinelzz'


def tokens_of(messages):
    n = 0
    for m in messages:
        c = m['content']
        for part in (c if isinstance(c, list) else [{'type': 'text', 'text': c}]):
            n += 64 if part['type'] == 'image_url' else len(part['text']) // 4
        n += 6
    return n


class Server:
    """What the tool talks to. `frac` is the share of a kept conversation's prompt a follow-up resumes."""

    def __init__(self, streams, budget_gib=0, frac=0.95, evict=False, early=True, wrong=None, running=None,
                 stale=False, drift_replay=False):
        self.streams, self.budget_gib, self.frac, self.evict = streams, budget_gib, frac, evict
        self.early, self.wrong, self.stale, self.drift_replay = early, wrong, stale, drift_replay
        self.running_override = running
        self.lock = threading.Condition()
        self.sample = 0
        self.inflight, self.expected = 0, streams
        self.kept, self.posts, self.followups = set(), 0, {}
        self.evicted = self.prompt_total = self.cached_total = 0

    def load(self, timeout=30):
        with self.lock:
            n = self.inflight if self.running_override is None else min(self.inflight, self.running_override)
            if self.inflight == self.expected:
                self.sample += 1
                self.lock.notify_all()
            return {'lanes': self.streams, 'running': n, 'waiting': 0}

    def stats(self, path, timeout=30):
        if path == '/v1/memory':
            return {'prompt_cache_plan': {'budget_bytes': self.budget_gib * GIB}}
        assert path == '/stats'
        with self.lock:
            return {'prompt_cache': {'budget_bytes': self.budget_gib * GIB, 'evicted': self.evicted, 'refused': 0,
                                     'failed': 0, 'hits': 1, 'misses': 1, 'kept': 1, 'states': 1, 'bytes': 1},
                    'prompt_tokens_total': self.prompt_total, 'cached_tokens_total': self.cached_total}

    def post(self, path, body, timeout):
        assert path == '/v1/chat/completions'
        messages = body['messages']
        first = messages[0]['content']
        text = next(p['text'] for p in first if p['type'] == 'text') if isinstance(first, list) else first
        found = re.search(r'secret passphrase is ([a-z]+-[a-z]+-\d+)\.', text)
        prompt = tokens_of(messages)
        with self.lock:
            self.posts += 1
            self.inflight += 1
            self.expected = self.streams if found else 1
            last_sample = self.sample
            if not self.lock.wait_for(lambda: self.sample > last_sample, 3):
                raise AssertionError('burst not sampled while active')
            self.inflight -= 1
            key = found[1] if found else None
            cached = 0
            if key and self.budget_gib and key in self.kept and len(messages) > 1:
                cached = int(prompt * self.frac)
            if key:
                self.kept.add(key)
            elif self.evict:
                self.kept.clear()
                self.evicted += 3
            if len(messages) > 1:
                self.followups[key] = self.followups.get(key, 0) + 1
            self.prompt_total += prompt
            self.cached_total += 0 if self.stale else cached
            nth = self.followups.get(key, 0)
        n = body['max_tokens']
        rng = random.Random(f'{key}-{n}')
        words = ' '.join(rng.choice(('river', 'lantern', 'harbor', 'meadow', 'garden')) + str(rng.randint(0, 99))
                         for _ in range(40))
        reply = f'{SENTINEL} The secret passphrase is {key}. {words}' if key else 'OK'
        sha = hashlib.sha256(f'{key}-{n}'.encode()).hexdigest()[:12]
        if self.wrong is not None and key == self.wrong:
            sha = '0' * 12
        if self.drift_replay and nth > 1 and len(messages) > 1 and nth == self.drift_replay:
            sha = 'f' * 12
        rounds = n // 2
        drafted, accepted = rounds * 3, rounds * 2
        spec = {'drafted': drafted, 'accepted': accepted, 'rounds': rounds}
        if self.early:
            e = rounds if rounds <= 8 else 8
            spec['first_8_rounds'] = ({'rounds': e, 'drafted': drafted, 'accepted': accepted} if rounds <= 8
                                      else {'rounds': 8, 'drafted': 24, 'accepted': 22})
        return {'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': reply},
                             'finish_reason': 'length'}],
                'usage': {'prompt_tokens': prompt, 'completion_tokens': n,
                          'prompt_tokens_details': {'cached_tokens': cached}},
                'tensorfold': {'token_sha': sha, 'prefill_seconds': 0.5, 'tokens_per_second': 100.0,
                               'seconds': (n - 1) / 100, 'drafts': True, 'sampling': 'greedy'},
                'speculative': spec}


class Burst(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def run_tool(self, server, argv):
        out, err = io.StringIO(), io.StringIO()
        with (patch.object(client, 'model_id', return_value='m'),
              patch.object(client, 'server_version', return_value='1.4.2'),
              patch.object(client, 'window', return_value=4000),
              patch.object(client, 'count_tokens', side_effect=lambda t: len(t) // 4),
              patch.object(client, 'load_status', side_effect=server.load),
              patch.object(client, 'get_json', side_effect=server.stats),
              patch.object(client, 'post_json', side_effect=server.post),
              patch.object(cache_burst, 'INTERVAL', 0.002),
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
              self.assertRaises(SystemExit) as stopped):
            client.run(lambda: cache_burst.main(argv))
        return stopped.exception.code, out.getvalue() + err.getvalue()

    def args(self, *extra, streams=2, reps=2):
        return ['--streams', str(streams), '--prompt-tokens', '1000', '--tokens', '256', '--reps', str(reps), *extra]

    def record(self, streams=2, reps=2, **kw):
        cold = self.dir / 'cold.json'
        status, out = self.run_tool(Server(streams, **kw), self.args('--record', str(cold), streams=streams, reps=reps))
        return status, out, cold

    def warm(self, server, streams=2, reps=2, gib=12):
        receipt = self.dir / 'warm.json'
        status, out = self.run_tool(server, self.args('--compare', str(self.dir / 'cold.json'), '--expected-cache-gib',
                                                      str(gib), '--receipt', str(receipt), streams=streams, reps=reps))
        return status, out, (json.loads(receipt.read_text()) if receipt.exists() else None)

    def test_cold_then_warm_passes_and_reports_early_and_sustained_by_group(self):
        status, out, cold = self.record()
        self.assertEqual(status, client.PASS, out)
        status, out, r = self.warm(Server(2, budget_gib=12))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual([p['name'] for p in r['phases']],
                         ['prime', 'follow_up_1', 'follow_up_2', 'pressure', 'replay'])
        self.assertEqual([p['group'] for p in r['phases']],
                         ['prime', 'first_hit', 'repeated_hits', 'pressure', 'post_pressure'])
        self.assertTrue(all(p['peak_running'] == 2 for p in r['phases'] if p['name'] != 'pressure'))
        for g in ('cold', 'first_hit', 'repeated_hits', 'post_pressure'):
            s = r['summary'][g]
            self.assertEqual(s['early']['rounds'], 8 * s['requests'])
            self.assertEqual(s['sustained']['rounds'], 120 * s['requests'])
            self.assertEqual(s['early']['acceptance'], round(22 / 24, 4))
            self.assertEqual(s['sustained']['acceptance'], round((256 - 22) / (384 - 24), 4))
            self.assertEqual(s['decode_tps'], 100.0)
        self.assertEqual(r['summary']['cold']['resumed'], 0)
        self.assertGreaterEqual(r['summary']['first_hit']['resumed'], 0.9)
        self.assertEqual(r['comparisons']['first_hit']['vs_cold']['decode_tps'], 1.0)
        self.assertEqual(r['comparisons']['repeated_hits']['vs_first_hit']['sustained_acceptance'], 0.0)
        self.assertEqual(r['verdict'], 'PASS')
        self.assertNotIn(SENTINEL, out + (self.dir / 'warm.json').read_text() + (self.dir / 'cold.json').read_text())

    def test_every_stats_delta_matches_the_replies_usage(self):
        self.record()
        _, _, r = self.warm(Server(2, budget_gib=12))
        for p in r['phases']:
            self.assertEqual((p['stats']['prompt_delta'], p['stats']['cached_delta']),
                             (p['stats']['prompt_sum'], p['stats']['cached_sum']))

    def test_pressure_eviction_is_counted_and_loss_of_reuse_is_reported_not_failed(self):
        self.record()
        status, out, r = self.warm(Server(2, budget_gib=12, evict=True))
        self.assertEqual(status, client.PASS, out)
        self.assertEqual(r['pressure']['evictions'], 3)
        self.assertTrue(r['pressure']['eviction_seen'])
        self.assertEqual(r['retention']['retained_after_pressure'], [False, False])
        self.assertEqual(r['summary']['post_pressure']['resumed'], 0)

    def test_a_warm_reply_with_other_tokens_fails_whichever_burst_it_comes_in(self):
        self.record()
        status, out, r = self.warm(Server(2, budget_gib=12, drift_replay=3))   # the third follow-up burst: the replay
        self.assertEqual(status, client.FAIL)
        self.assertIn('replay conversation', out)
        self.assertIn('generated tokens differ from cold', out)

    def test_a_first_hit_that_resumes_too_little_fails(self):
        self.record()
        status, out, _ = self.warm(Server(2, budget_gib=12, frac=0.3))
        self.assertEqual(status, client.FAIL)
        self.assertIn('follow_up_1 conversation 0 resumed', out)

    def test_wrong_budget_fails_before_any_conversation_is_sent(self):
        self.record()
        server = Server(2, budget_gib=8)
        status, out, r = self.warm(server)
        self.assertEqual(status, client.FAIL)
        self.assertIn('not the 12884901888 bytes of 12 GiB', out)
        self.assertEqual(server.posts, 0)

    def test_stale_completion_totals_leave_the_run_unverified(self):
        self.record()
        status, out, _ = self.warm(Server(2, budget_gib=12, stale=True))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('/stats completed token deltas', out)

    def test_a_burst_that_never_ran_all_streams_at_once_fails(self):
        status, out, _ = self.record()
        self.assertEqual(status, client.PASS, out)
        status, out, _ = self.warm(Server(2, budget_gib=12, running=1))
        self.assertEqual(status, client.FAIL)
        self.assertIn('observed peak running 1, not 2', out)

    def test_missing_first_8_rounds_is_unchecked_and_forms_no_ratio(self):
        status, out, _ = self.record()
        self.assertEqual(status, client.PASS, out)
        status, out, r = self.warm(Server(2, budget_gib=12, early=False))
        self.assertEqual(status, client.UNCHECKED)
        self.assertIn('lack consistent speculative.first_8_rounds', out)
        s = r['summary']['first_hit']
        self.assertEqual((s['early']['rows'], s['early']['acceptance'], s['sustained']['acceptance']), (0, None, None))
        self.assertNotIn('comparisons', r)
        self.assertEqual(s['decode_tps'], 100.0)

    def test_empty_but_enabled_cache_does_not_qualify_as_cold(self):
        status, out, cold = self.record(budget_gib=12, frac=0.0)
        self.assertEqual(status, client.FAIL, out)
        self.assertFalse(cold.exists())

    def test_altered_or_incomplete_cold_evidence_is_not_reused(self):
        _, _, cold = self.record()
        original = cold.read_text()
        for key, value in [('token_sha', '0' * 12), ('early', None), ('cached', 30), ('drafts', False)]:
            with self.subTest(key=key):
                doc = json.loads(original)
                doc['bursts'][1]['requests'][1][key] = value
                cold.write_text(json.dumps(doc))
                server = Server(2, budget_gib=12)
                status, out, _ = self.warm(server)
                self.assertEqual((status, server.posts), (client.FAIL, 0), out)

    def test_warm_receipt_cannot_overwrite_the_cold_record(self):
        _, _, cold = self.record()
        original = cold.read_bytes()
        args = self.args('--compare', str(cold), '--expected-cache-gib', '12', '--receipt', str(cold))
        status, _ = self.run_tool(Server(2, budget_gib=12), args)
        self.assertEqual(status, client.CANNOT_RUN)
        self.assertEqual(cold.read_bytes(), original)

    def test_a_cold_record_of_another_shape_is_refused(self):
        self.record(reps=3)
        status, out, r = self.warm(Server(2, budget_gib=12), reps=2)
        self.assertEqual(status, client.FAIL)
        self.assertIn('is not a cold record of this run', out)

    def test_one_stream_runs_and_needs_a_one_lane_server(self):
        status, out, _ = self.record(streams=1, reps=1)
        self.assertEqual(status, client.PASS, out)
        status, out = self.run_tool(Server(2), self.args('--record', str(self.dir / 'c2.json'), streams=1))
        self.assertEqual(status, client.CANNOT_RUN)
        self.assertIn('needs a server with 1 lanes', out)


class Rounds(unittest.TestCase):

    def m(self, **kw):
        return {'rounds': 20, 'drafted': 60, 'accepted': 40, **kw}

    def test_early_and_sustained_split_the_totals(self):
        early, late = cache_burst.split_rounds(self.m(), {'first_8_rounds': {'rounds': 8, 'drafted': 24, 'accepted': 20}})
        self.assertEqual((early['rounds'], late['rounds'], late['drafted'], late['accepted']), (8, 12, 36, 20))
        self.assertEqual((early['acceptance'], late['acceptance']), (0.8333, 0.5556))

    def test_short_reply_has_no_sustained_offers_and_no_ratio(self):
        early, late = cache_burst.split_rounds(self.m(rounds=5), {'first_8_rounds': {'rounds': 5, 'drafted': 60, 'accepted': 40}})
        self.assertEqual((late['rounds'], late['drafted'], late['acceptance']), (0, 0, None))
        self.assertEqual(early['acceptance'], round(40 / 60, 4))

    def test_inconsistent_counts_are_refused_rather_than_made_negative(self):
        for bad in ({'rounds': 8, 'drafted': 61, 'accepted': 20},      # more drafted early than in all
                    {'rounds': 8, 'drafted': 24, 'accepted': 25},      # accepted above drafted
                    {'rounds': 7, 'drafted': 24, 'accepted': 20},      # not min(8, rounds)
                    {'rounds': 8, 'drafted': 59, 'accepted': 41},      # later accepted would exceed later drafted
                    {'rounds': 8, 'drafted': 24, 'accepted': -1}, {'rounds': 8, 'drafted': 24}, 'x', None):
            self.assertEqual(cache_burst.split_rounds(self.m(), {'first_8_rounds': bad}), (None, None), bad)
        self.assertEqual(cache_burst.split_rounds(self.m(), {}), (None, None))
        self.assertEqual(cache_burst.split_rounds(self.m(rounds=None), {'first_8_rounds': {'rounds': 8, 'drafted': 1, 'accepted': 1}}),
                         (None, None))
        # a reply that fits entirely inside the first 8 rounds must have identical early and total counts
        self.assertEqual(cache_burst.split_rounds(self.m(rounds=8), {'first_8_rounds': {'rounds': 8, 'drafted': 59, 'accepted': 40}}),
                         (None, None))


if __name__ == '__main__':
    unittest.main()
