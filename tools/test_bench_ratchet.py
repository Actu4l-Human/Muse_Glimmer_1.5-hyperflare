from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench_ratchet as bench
import bench_streams
import ratchet_score as score

HASH = hashlib.sha256(b'stable answer').hexdigest()   # what bench_ratchet.metrics writes for a reply
GREEDY = {'temperature': 0.0, 'observed_mode': 'greedy'}
SAMPLED = {'observed_mode': 'exact'}
BUILD, OTHER_BUILD = 'b' * 12, 'c' * 12
IMAGE, OTHER_IMAGE = 'sha256:' + '1' * 64, 'sha256:' + '2' * 64
GIB = 1 << 20


def local_evidence(launch):
    return dict(checkpoint='owner/model', revision='a' * 40, draft_mode='0', image_id=IMAGE, container_id=launch * 2,
                memory={'trial_id': launch, 'samples': 10, 'min_available_kib': 80 * GIB})


def trial(path, profile, tps, launch=None, **changes):
    """One plain trial in `path`: four fixtures, two repetitions and one trial_id, a fresh one unless `launch` is given."""
    launch = launch or uuid.uuid4().hex
    rows = [dict(trial_id=launch, fixture=str(i), repetition=rep, profile=profile, suite='tune', build=BUILD,
                 model='model', engine_version='1', request_sha256=f'r{i}', max_tokens=64, prompt_tokens=24,
                 completion_tokens=64, cached_tokens=0, finish_reason='length', answer_sha256=HASH,
                 token_sha=HASH[:12], decode_tps=tps, decode_s=1.8, ttft_s=.1, prefill_s=.09, prefill_tps=300,
                 wall_s=2, drafts_enabled=False, drafted=0, accepted=0, rounds=63, **GREEDY)
            | local_evidence(launch) | changes
            for i in range(4) for rep in range(2)]
    (path / 'score.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return launch


class LocalTrialTest(unittest.TestCase):
    @staticmethod
    def qualification(container='4' * 64):
        command = ['/opt/tensorfold/native/bin/tensorfold-native', 'serve',
                   '/models/tensorfold-model/owner-model-' + 'a' * 40 + '-v2',
                   '--name', 'model', '--host', '127.0.0.1', '--port', '18894', '--no-drafts']
        return f'{container} true {IMAGE} {BUILD} owner/model@{"a" * 40} 0 {json.dumps(command)}\n'

    @staticmethod
    def reply(messages, **settings):
        return SimpleNamespace(prompt_tokens=24, cached_tokens=0, prefill_seconds=.1, first_token_s=.2, seconds=2,
                               finish_reason='length', usage={'completion_tokens': settings['max_tokens']},
                               tensorfold={'seconds': 1.8, 'tokens_per_second': 35, 'drafts': False, 'sampling': 'greedy'},
                               speculative={'drafted': 0, 'accepted': 0, 'rounds': 63},
                               token_sha='abc', content='text', reasoning='', tool_calls=[])

    def setUp(self):
        self.addCleanup(setattr, bench.client, 'API_URL', bench.client.API_URL)
        control = {'container': 'model-qualification', 'view_root': '/models/tensorfold-model'}
        self.enterContext(patch('stack.get', return_value={'tensorfold_control': control}))
        for name, value in (('server_version', '1.4.2'), ('window', 262144), ('model_id', 'model'),
                            ('load_status', {'lanes': 1, 'running': 0, 'waiting': 0})):
            self.enterContext(patch.object(bench.client, name, return_value=value))
        self.inspect = self.enterContext(patch.object(bench.receipts.subprocess, 'check_output',
                                                      return_value=self.qualification()))
        self.chat = self.enterContext(patch.object(bench.client, 'chat', side_effect=self.reply))
        self.enterContext(patch.object(bench.gpu_telemetry, 'query',
                                       side_effect=bench.gpu_telemetry.Unavailable('nvidia-smi-missing')))
        self.enterContext(patch.object(bench, 'fixtures', return_value={'short': 'prompt'}))

    def cli(self, *options, url='http://127.0.0.1:18894'):
        out, err = io.StringIO(), io.StringIO()
        argv = ['bench_streams.py', url, '--ratchet', 'tune', '--build', BUILD, '--profile', 'plain',
                '--tokens', '64', '--reps', '2', *options]
        with (patch.object(sys, 'argv', argv), redirect_stdout(out), redirect_stderr(err),
              self.assertRaises(SystemExit) as exited):
            bench_streams.main()
        return exited.exception.code, [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()

    def test_memory_captures_an_in_flight_dip_and_stops_after_success_or_error(self):
        for interrupted in (False, True):
            with self.subTest(interrupted=interrupted):
                active, sampled = threading.Event(), threading.Event()
                workers, readings = [], []

                def read():
                    value = 8 * GIB if active.is_set() else 80 * GIB
                    readings.append(value)
                    if value == 8 * GIB:
                        workers.append(threading.current_thread())
                        sampled.set()
                    return value

                def chat(messages, **settings):
                    if settings['max_tokens'] == 64 and not sampled.is_set():
                        active.set()
                        try:
                            self.assertTrue(sampled.wait(2), 'no MemAvailable reading during the request')
                            if interrupted:
                                raise bench.client.ApiError('request interrupted')
                        finally:
                            active.clear()
                    return self.reply(messages, **settings)

                self.chat.side_effect = chat
                with patch('concurrent_vision.read_meminfo', side_effect=read):
                    code, rows, err = self.cli('--local-trial')
                self.assertTrue(workers)
                self.assertFalse(any(worker.is_alive() for worker in workers))
                if interrupted:
                    self.assertEqual((code, rows), (2, []), err)
                    self.assertIn('request interrupted', err)
                else:
                    self.assertEqual(code, 0, err)
                    self.assertEqual(len(rows), 2)
                    self.assertEqual((readings[0], readings[-1]), (80 * GIB, 80 * GIB))
                    for row in rows:
                        self.assertEqual(row['memory'], {'trial_id': row['trial_id'], 'samples': len(readings),
                                                         'min_available_kib': 8 * GIB})

    def test_no_missing_zero_or_partial_memory_can_be_published(self):
        for missing in (None, 0):
            for partial in (False, True):
                values = iter([80 * GIB] if partial else [])
                with (self.subTest(missing=missing, partial=partial),
                      patch('concurrent_vision.read_meminfo', side_effect=lambda: next(values, missing))):
                    code, rows, err = self.cli('--local-trial')
                self.assertEqual((code, rows), (2, []), err)
                self.assertIn('MemAvailable', err)

    def test_a_changed_or_missing_closing_binding_leaves_no_rows(self):
        for closing in (self.qualification('5' * 64), OSError()):
            with (self.subTest(closing=type(closing)), patch('concurrent_vision.read_meminfo', return_value=80 * GIB)):
                self.inspect.side_effect = [self.qualification(), closing]
                code, rows, err = self.cli('--local-trial')
            self.assertEqual((code, rows), (2, []), err)
            self.assertIn('qualification' if isinstance(closing, str) else 'local control/unbound trial', err)

    def test_unbound_diagnostics_never_attach_host_memory(self):
        with patch('concurrent_vision.read_meminfo', side_effect=AssertionError('unbound trial read host memory')):
            for url in ('http://127.0.0.1:18894', 'https://example.invalid'):
                code, rows, err = self.cli(url=url)
                self.assertEqual(code, 0, err)
                self.assertEqual(len(rows), 2)
                self.assertTrue(all('memory' not in row and 'image_id' not in row for row in rows))


class QualificationScoreTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [root / str(i) for i in range(4)]
        for path in self.paths:
            path.mkdir()
            # Deliberately untrusted: the legacy scorer could freeze and pass using only this detached file.
            (path / 'min-memory-gib').write_text('80\n')
            trial(path, 'plain', 30)
        self.budget = root / 'budget.json'
        code, self.frozen, err = self.cli('baseline')
        self.assertEqual(code, 0, err)
        self.budget.write_text(json.dumps(self.frozen))
        for i, path in enumerate(self.paths):
            trial(path, 'candidate' if i in (1, 2) else 'plain', 39 if i in (1, 2) else 30)

    def cli(self, mode='compare', *flags):
        out, err = io.StringIO(), io.StringIO()
        args = ('--budget', self.budget) if mode == 'compare' else ()
        with (patch.object(sys, 'argv', ['ratchet_score.py', mode, *map(str, (*args, *flags, *self.paths))]),
              redirect_stdout(out), redirect_stderr(err)):
            code = score.main()
        return code, json.loads(out.getvalue()) if out.getvalue() else None, err.getvalue()

    def test_invalid_evidence_in_a_later_row_is_not_ignored(self):
        path = self.paths[1] / 'score.jsonl'
        rows = list(map(json.loads, path.read_text().splitlines()))
        last = rows[-1]
        memory = last['memory']
        malformed = [memory | {field: value} for field, value in (
            ('trial_id', '0' * 32), ('samples', 0), ('samples', True), ('samples', 11),
            ('min_available_kib', 0), ('min_available_kib', True), ('min_available_kib', float(80 * GIB)),
            ('min_available_kib', 79 * GIB))]
        for field, value, evidence in [('memory', v, 'memory') for v in (None, *malformed)] + [
                ('image_id', None, 'binding'), ('image_id', 'sha256:' + 'F' * 64, 'binding'),
                ('image_id', OTHER_IMAGE, 'binding'), ('container_id', '4' * 63, 'binding'),
                ('container_id', '5' * 64, 'binding'), ('model', 'other', 'binding'),
                ('draft_mode', '1', 'binding'), ('revision', 'f' * 40, 'binding'), ('build', 'recipe', 'binding')]:
            with self.subTest(field=field, value=value):
                changed = last | {field: value} if value is not None else {k: v for k, v in last.items() if k != field}
                path.write_text(''.join(json.dumps(row) + '\n' for row in [*rows[:-1], changed]))
                for mode in ('baseline', 'compare'):
                    code, result, err = self.cli(mode)
                    self.assertEqual((code, result), (2, None), err)
                    self.assertIn(evidence, err)

    def test_memory_floor_uses_the_sampled_minimum_without_rounding(self):
        self.assertEqual(self.frozen['min_memory_gib'], 72)
        for kib, expected in ((72 * GIB - 1, 1), (72 * GIB, 0)):
            launch = '5' * 32
            trial(self.paths[1], 'candidate', 39, launch=launch,
                  memory={'trial_id': launch, 'samples': 3, 'min_available_kib': kib})
            code, result, err = self.cli()
            self.assertEqual(code, expected, err)
            self.assertEqual(result['failures'], ['run 2: memory floor'] if expected else [])

    def test_cross_image_applies_only_to_a_consistent_challenger_and_not_its_build(self):
        for path in self.paths[1:3]:
            trial(path, 'candidate', 39, image_id=OTHER_IMAGE)
        for flags, expected in (((), 2), (('--cross-build',), 2), (('--cross-image',), 0)):
            code, _, err = self.cli('compare', *flags)
            self.assertEqual(code, expected, err)
        trial(self.paths[2], 'candidate', 39)
        self.assertEqual(self.cli('compare', '--cross-image')[0], 2)
        for path in self.paths[1:3]:
            trial(path, 'candidate', 39, image_id=OTHER_IMAGE, build=OTHER_BUILD)
        self.assertEqual(self.cli('compare', '--cross-image')[0], 2)
        both = ('--cross-image', '--cross-build')
        self.assertEqual(self.cli('compare', *both)[0], 0)
        trial(self.paths[3], 'plain', 30, image_id=OTHER_IMAGE)
        self.assertEqual(self.cli('compare', *both)[0], 2)
        trial(self.paths[0], 'plain', 30, image_id=OTHER_IMAGE)
        code, _, err = self.cli('compare', *both)
        self.assertEqual(code, 2)
        self.assertIn('baseline budget', err)

    def test_drafted_incumbent_can_use_a_separate_plain_budget(self):
        for path in (self.paths[0], self.paths[3]):
            trial(path, 'incumbent-dflash2', 30, draft_mode='dflash2', drafts_enabled=True, drafted=15, accepted=10)
        for path in self.paths[1:3]:
            trial(path, 'challenger-mtp', 39, draft_mode='1', drafts_enabled=True, drafted=15, accepted=10)
        code, result, err = self.cli('compare', '--drafted')
        self.assertEqual(code, 0, err)
        self.assertEqual(result['decision'], 'PASS')
        trial(self.paths[3], 'incumbent-dflash2', 30, draft_mode='1', drafts_enabled=True, drafted=15, accepted=10)
        self.assertEqual(self.cli('compare', '--drafted')[0], 2)

    def test_frozen_budget_must_keep_every_launch_bound(self):
        for changed in ({'memory': None}, {'memory': {'trial_id': '0' * 32, 'samples': 10, 'min_available_kib': 80 * GIB}},
                        {'image_id': OTHER_IMAGE}, {'container_id': self.frozen['runs'][0].get('container_id')},
                        {'profile': 'other'}, {'draft_mode': '1'}):
            with self.subTest(changed=changed):
                run = self.frozen['runs'][-1] | changed
                frozen = self.frozen | {'runs': [*self.frozen['runs'][:-1], run]}
                self.budget.write_text(json.dumps(frozen))
                self.assertEqual(self.cli()[0], 2)
        legacy = self.frozen | {'identity': {k: v for k, v in self.frozen['identity'].items() if k != 'image_id'},
                                'runs': [{k: r[k] for k in ('trial_id', 'profile', 'build', 'min_memory_gib')}
                                         for r in self.frozen['runs']]}
        for frozen in (legacy, self.frozen | {'min_memory_gib': 1}):
            self.budget.write_text(json.dumps(frozen))
            self.assertEqual(self.cli()[0], 2)

    def test_different_trial_ids_cannot_reuse_a_qualification_container(self):
        launch = trial(self.paths[1], 'candidate', 39)
        trial(self.paths[2], 'candidate', 39, container_id=launch * 2)
        code, _, err = self.cli()
        self.assertEqual(code, 2)
        self.assertIn('container_id', err)
        trial(self.paths[2], 'candidate', 39, container_id=self.frozen['runs'][0]['container_id'])
        code, _, err = self.cli()
        self.assertEqual(code, 2)
        self.assertIn('reuses a baseline container', err)


class RatchetTest(unittest.TestCase):
    def test_fixtures_reproduce_without_overlap(self):
        tune = bench.fixtures('tune')
        self.assertEqual(tune, bench.fixtures('tune'))
        heldout = bench.fixtures('heldout')
        self.assertEqual(len(tune), 4)
        self.assertTrue({bench.digest(x) for x in tune.values()}.isdisjoint(
            bench.digest(x) for x in heldout.values()))
        self.assertNotEqual(tune['short-image'][0], heldout['short-image'][0])

    def test_heldout_prefill_uses_distinct_long_text_and_image_prompts(self):
        tuning = bench.fixtures('prefill')
        confirmation = bench.fixtures('prefill-heldout')
        self.assertEqual(len(confirmation), 4)  # The scorer rejects incomplete rounds.
        self.assertEqual(confirmation, bench.fixtures('prefill-heldout'))
        self.assertTrue({bench.digest(x) for x in tuning.values()}.isdisjoint(
            bench.digest(x) for x in confirmation.values()))
        text = confirmation['prefill-180k']
        image, caption = confirmation['prefill-72k-image']
        self.assertGreater(len(text), len(caption['text']))
        self.assertGreater(len(caption['text']), len(bench.fixtures('heldout')['medium-code']))
        self.assertNotEqual(image, tuning['prefill-64k-image'][0])

    def test_invalid_samples_are_not_scoreable(self):
        reply = SimpleNamespace(prompt_tokens=24, cached_tokens=0, prefill_seconds=.1,
                                first_token_s=.2, seconds=2, finish_reason='length',
                                usage={'completion_tokens': 64}, tensorfold={'seconds': 1.8, 'drafts': False, 'sampling': 'greedy'},
                                speculative={'drafted': 0, 'accepted': 0, 'rounds': 63},
                                token_sha='abc', content='text', reasoning='', tool_calls=[])
        with self.assertRaisesRegex(ValueError, 'decode_tps'):
            bench.metrics(reply, 64)
        reply.tensorfold['tokens_per_second'] = 35
        self.assertEqual(bench.metrics(reply, 64)['decode_tps'], 35)
        self.assertEqual(bench.metrics(reply, 64)['prefill_tps'], 240)
        reply.usage['completion_tokens'] = 63
        with self.assertRaisesRegex(ValueError, 'completion'):
            bench.metrics(reply, 64)
        reply.usage['completion_tokens'] = 64
        for field, value, why in (('token_sha', None, 'token hash'), ('token_sha', 'not a hash', 'token hash'),
                                  ('token_sha', '', 'token hash'), ('content', '', 'nothing to compare as an answer')):
            with self.subTest(field=field, value=value):
                saved = getattr(reply, field)
                setattr(reply, field, value)
                with self.assertRaisesRegex(ValueError, why):
                    bench.metrics(reply, 64)
                setattr(reply, field, saved)
        reply.content, reply.reasoning = '', 'reasoned'
        self.assertEqual(bench.metrics(reply, 64)['completion_tokens'], 64)  # a reasoned-only reply is an answer too

    def test_paired_scoring_requires_replicated_comparable_gain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]
            for path in paths:
                path.mkdir()

            def sample(path, profile, tps, request='request', output='answer', build=BUILD, prefill=300, **extra):
                # the server's own short token hash and this tool's 64-hex answer hash
                hashes = {'answer_sha256': bench.digest(output), 'token_sha': hashlib.sha256(output.encode()).hexdigest()[:12]}
                launch = uuid.uuid4().hex  # one per written receipt: a launch fills one run
                rows = [dict(trial_id=launch, fixture=str(i), repetition=rep, profile=profile, suite='tune', build=build,
                             model='model', engine_version='1.3.10', request_sha256=f'{request}{i}',
                             max_tokens=64, prompt_tokens=24, completion_tokens=64, cached_tokens=0,
                             finish_reason='length', **hashes, decode_tps=tps,
                             decode_s=1.8, ttft_s=.1, prefill_s=.09, prefill_tps=prefill, wall_s=2, drafts_enabled=False,
                             drafted=0, accepted=0, rounds=63, **(GREEDY | extra)) | local_evidence(launch)
                        for i in range(4) for rep in range(2)]
                (path / 'score.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
                (path / 'prefill.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

            def cli(*args):
                return subprocess.run([sys.executable, score.__file__, *args, *paths],
                                      capture_output=True, text=True, timeout=3)

            for path in paths:
                sample(path, 'plain', 30)
            baseline = cli('baseline')
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            budget = root / 'budget.json'
            budget.write_text(baseline.stdout)
            for path in (paths[0], paths[3]):
                sample(path, 'plain', 30)

            sample(paths[1], 'candidate', 39)
            sample(paths[2], 'candidate', 29)
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn('both paired gains must exceed threshold', json.loads(result.stdout)['failures'])

            sample(paths[2], 'candidate', 39, output='different')
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIsNone(json.loads(result.stdout)['pair_gains'])

            sample(paths[2], 'candidate', 39)
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertAlmostEqual(json.loads(result.stdout)['pair_gains'][0], .3)

            for index, path in enumerate(paths):
                sample(path, 'candidate' if index in (1, 2) else 'plain',
                       39 if index in (1, 2) else 30, request='other')
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn('baseline budget', result.stderr)

            for path in paths:
                sample(path, 'plain', 30)
            prefill = ('--metric', 'prefill', '--score', 'prefill.jsonl')
            baseline = cli('baseline', *prefill)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            self.assertEqual(json.loads(baseline.stdout)['metric'], 'prefill')
            budget.write_text(baseline.stdout)
            for path in (paths[0], paths[3]):
                sample(path, 'plain', 30)
            for path in paths[1:3]:
                sample(path, 'candidate', 30, build=OTHER_BUILD, prefill=360)
            self.assertEqual(cli('compare', '--budget', budget, '--cross-build').returncode, 2)
            self.assertEqual(cli('compare', '--budget', budget, *prefill).returncode, 2)
            result = cli('compare', '--budget', budget, *prefill, '--cross-build')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertAlmostEqual(json.loads(result.stdout)['pair_gains'][0], .2)
            for path in paths[1:3]:
                sample(path, 'candidate', 30, output='different', build=OTHER_BUILD, prefill=360)
            result = cli('compare', '--budget', budget, *prefill, '--cross-build', '--allow-output-change')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['exactness_mismatches'], ['0', '1', '2', '3'])

            # sampled trials: scored on their own budget, never against a greedy one, and never mixed in one comparison
            sampled = dict(temperature=1.0, top_p=.95, top_k=20, request='sampled', **SAMPLED)
            for path in paths:
                sample(path, 'plain', 30, **sampled)
            self.assertEqual(cli('compare', '--budget', budget, *prefill).returncode, 2)
            baseline = cli('baseline')
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            frozen = json.loads(baseline.stdout)
            self.assertEqual(frozen['sampling'], {'temperature': 1.0, 'top_p': .95, 'top_k': 20})
            self.assertEqual(frozen['runs'][0]['tokens_per_round'], 64 / 63)
            budget.write_text(baseline.stdout)
            for path in (paths[0], paths[3]):
                sample(path, 'plain', 30, **sampled)
            for path in paths[1:3]:
                sample(path, 'candidate', 39, **sampled)
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['sampling']['top_k'], 20)
            sample(paths[2], 'candidate', 39, **(sampled | {'temperature': 0.7}))
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn('sampling', result.stderr)
            for path in paths:  # a greedy run scored against the sampled budget
                sample(path, 'plain', 30, request='sampled')
            for path in paths[1:3]:
                sample(path, 'candidate', 39, request='sampled')
            result = cli('compare', '--budget', budget)
            self.assertEqual(result.returncode, 2, result.stdout)
            self.assertIn('sampling', result.stderr)

    def test_an_arm_whose_repetitions_disagree_is_unstable_even_with_allow_output_change(self):
        """A fixture must give the same tokens and answer on every run of an arm. One that does not makes the
        comparison a REJECT with no gains, whether or not --allow-output-change is given: the opt-in accepts a stable
        difference between the arms, not an arm that cannot repeat itself."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]
            for path in paths:
                path.mkdir()

            def sample(path, profile, tps, answers=None):
                """One trial. `answers`, fixture index -> the answer each repetition returned (default: one answer)."""
                launch = uuid.uuid4().hex
                rows = [dict(trial_id=launch, fixture=str(i), repetition=rep, profile=profile, suite='tune', build=BUILD,
                             model='model', engine_version='1.3.10', request_sha256=f'r{i}', max_tokens=64,
                             prompt_tokens=24, completion_tokens=64, cached_tokens=0, finish_reason='length',
                             answer_sha256=bench.digest(said), token_sha=hashlib.sha256(said.encode()).hexdigest()[:12],
                             decode_tps=tps, decode_s=1.8, ttft_s=.1, prefill_s=.09, prefill_tps=300, wall_s=2,
                             drafts_enabled=False, drafted=0, accepted=0, rounds=63, **GREEDY) | local_evidence(launch)
                        for i in range(4) for rep in range(2)
                        for said in [(answers or {}).get(i, ['same', 'same'])[rep]]]
                (path / 'score.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

            def cli(*args):
                return subprocess.run([sys.executable, score.__file__, *args, *paths],
                                      capture_output=True, text=True, timeout=3)

            def scored(*args):
                result = cli('compare', '--budget', budget, *args)
                return result.returncode, json.loads(result.stdout) if result.stdout else None

            for path in paths:
                sample(path, 'plain', 30)
            budget = root / 'budget.json'
            budget.write_text(cli('baseline').stdout)
            moved = ['same', 'moved']           # a fixture that cannot repeat itself within one launch
            switched = ['moved', 'moved']       # a fixture that answers differently on a later launch of one arm
            for label, trials, arm in (
                    ('a challenger repetition differs', {'b': {2: moved}}, 'challenger'),
                    ('an incumbent repetition differs', {'a': {2: moved}}, 'incumbent'),
                    ('two launches of one incumbent differ', {0: {2: switched}}, 'incumbent'),
                    ('two launches of one challenger differ', {1: {2: switched}}, 'challenger'),
                    ('the incumbent changed only its tokens', {'a': {2: 'tokens'}}, 'incumbent')):
                with self.subTest(label=label):
                    for index, path in enumerate(paths):
                        odd = trials.get('a' if index in (0, 3) else 'b', trials.get(index))
                        if odd == 'tokens':  # the same answer text under another token hash
                            rows = [json.loads(line) for line in (path / 'score.jsonl').read_text().splitlines()]
                            for row in rows:
                                if row['fixture'] == '2':
                                    row['token_sha'] = 'feedfacefeed'
                            (path / 'score.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
                        else:
                            sample(path, 'candidate' if index in (1, 2) else 'plain', 39 if index in (1, 2) else 30, odd)
                    for extra in ((), ('--allow-output-change',)):
                        code, out = scored(*extra)
                        self.assertEqual(code, 1, out)
                        self.assertEqual(out['decision'], 'REJECT')
                        self.assertEqual(out['failures'], [f'unstable output within an arm: {arm} 2'])
                        self.assertIsNone(out['pair_gains'], 'a gain was reported for output that cannot be compared')
                        self.assertEqual(out['unstable_fixtures'],
                                         {a: ['2'] if a == arm else [] for a in ('incumbent', 'challenger')})
            # a stable difference between the arms is a mismatch by default and, with the opt-in, an allowed change
            for path in paths[1:3]:
                sample(path, 'candidate', 39, {2: ['changed', 'changed']})
            for path in (paths[0], paths[3]):
                sample(path, 'plain', 30)
            code, out = scored()
            self.assertEqual((code, out['decision'], out['pair_gains']), (1, 'REJECT', None))
            self.assertEqual(out['failures'], ['greedy output differs'])
            self.assertEqual(out['unstable_fixtures'], {'incumbent': [], 'challenger': []})
            code, out = scored('--allow-output-change')
            self.assertEqual((code, out['decision'], out['unstable_fixtures']), (0, 'PASS', {'incumbent': [], 'challenger': []}))
            self.assertAlmostEqual(out['pair_gains'][0], .3)
            self.assertEqual(out['exactness_mismatches'], ['2'])
            # a baseline is four runs of one profile: a fixture that cannot repeat one of them is refused
            sample(paths[3], 'plain', 30, {2: ['same', 'moved']})
            result = cli('baseline')
            self.assertEqual((result.returncode, json.loads(result.stdout) if result.stdout else None), (2, None))
            self.assertIn('one output per fixture; varying: [\'2\']', result.stderr)

    def test_a_baseline_or_trial_without_output_evidence_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]
            for path in paths:
                path.mkdir()
            row = dict(profile='plain', suite='tune', build=BUILD, model='model', engine_version='1', max_tokens=64,
                       request_sha256='r', prompt_tokens=24, completion_tokens=64, cached_tokens=0, finish_reason='length',
                       answer_sha256=HASH,
                       token_sha=HASH[:12], decode_tps=30, decode_s=1.8, ttft_s=.1, prefill_s=.09, wall_s=2,
                       drafts_enabled=False, drafted=0, accepted=0, rounds=63, **GREEDY)

            def write(path, **changes):
                launch = uuid.uuid4().hex
                rows = [row | {'trial_id': launch, 'fixture': str(i), 'repetition': rep} | local_evidence(launch) | changes
                        for i in range(4) for rep in range(2)]
                (path / 'score.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))

            def baseline():
                result = subprocess.run([sys.executable, score.__file__, 'baseline', *paths],
                                        capture_output=True, text=True, timeout=3)
                return result.returncode, result.stderr

            for path in paths:
                write(path)
            self.assertEqual(baseline()[0], 0)
            for field, value in (('token_sha', None), ('token_sha', ''), ('token_sha', 'not a hash'),
                                 ('answer_sha256', None), ('answer_sha256', 'a' * 63)):
                with self.subTest(field=field, value=value):
                    write(paths[1], **{field: value})
                    code, err = baseline()
                    self.assertEqual((code, 'missing token or answer evidence' in err), (2, True), err)
                    write(paths[1])  # back to the server's own short hash and a full answer hash
            self.assertEqual(baseline()[0], 0)
            for field in ('repetition', 'completion_tokens', 'finish_reason'):
                with self.subTest(field=field):
                    write(paths[1], **{field: 'private-telemetry'})
                    code, err = baseline()
                    self.assertEqual(code, 2)
                    self.assertNotIn('private-telemetry', err)

    def test_every_run_must_be_its_own_launch(self):
        """Four runs are four launches. A receipt fills one slot, whether it is given twice, through a symlink, or as
        a copy under another directory with the same or edited rows. Rows without an ID, or with a malformed or a
        mixed one, are refused: no ID is invented for them."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]
            for path in paths:
                path.mkdir()

            def cli(mode, *options, runs=paths):
                result = subprocess.run([sys.executable, score.__file__, mode, *options, *runs],
                                        capture_output=True, text=True, timeout=3)
                return result.returncode, result.stdout, result.stderr

            for path in paths:
                trial(path, 'plain', 30)
            code, out, err = cli('baseline')
            self.assertEqual(code, 0, err)
            self.assertEqual(len({run['trial_id'] for run in json.loads(out)['runs']}), 4)
            budget = root / 'budget.json'
            budget.write_text(out)
            copy, link = root / 'copy', root / 'link'
            shutil.copytree(paths[3], copy)
            link.symlink_to(paths[0])
            shared = trial(paths[1], 'candidate', 39)
            trial(paths[2], 'candidate', 29, launch=shared)  # an edited copy: the same launch with slower rows
            for label, mode, runs, message in (
                    ('the same directory twice', 'compare', [paths[0], paths[0], paths[2], paths[3]],
                     f'runs 1 ({paths[0]}) and 2 ({paths[0]}) are one launch'),
                    ('a symlink to it', 'compare', [paths[0], link, paths[2], paths[3]],
                     f'runs 1 ({paths[0]}) and 2 ({link}) are one launch'),
                    ('a copy under another name', 'baseline', [paths[0], paths[1], copy, paths[3]],
                     f'runs 3 ({copy}) and 4 ({paths[3]}) are one launch'),
                    ('a copy whose rows were edited', 'compare', paths,
                     f'runs 2 ({paths[1]}) and 3 ({paths[2]}) are one launch, trial_id {shared}')):
                with self.subTest(label):
                    options = ('--budget', budget) if mode == 'compare' else ()
                    code, out, err = cli(mode, *options, runs=runs)
                    self.assertEqual((code, out), (2, ''), err)
                    self.assertIn(message, err)
            # rows that cannot name their launch are refused with the reason; no score and no ID is produced for them
            receipt = paths[1] / 'score.jsonl'
            trial(paths[1], 'plain', 30)
            rows = list(map(json.loads, receipt.read_text().splitlines()))

            def rewrite(changed):
                receipt.write_text(''.join(json.dumps(row) + '\n' for row in changed))

            rewrite([{k: v for k, v in row.items() if k != 'trial_id'} for row in rows])  # written before IDs
            code, out, err = cli('baseline')
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn(f'{receipt}: row', err)
            self.assertIn('has no trial_id', err)
            self.assertIn('tools/bench_streams.py --ratchet', err)
            rewrite([row | {'trial_id': 'ABC'} for row in rows])
            code, out, err = cli('baseline')
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('invalid trial_id', err)
            rewrite(rows[:-1] + [rows[-1] | {'trial_id': uuid.uuid4().hex}])
            code, out, err = cli('baseline')
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('trial_ids in one receipt', err)
            for path in paths[1:3]:
                trial(path, 'candidate', 39)
            # The four input slots now differ, but the A runs were also used to freeze the budget.
            code, out, err = cli('compare', '--budget', budget)
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('reuses a baseline trial', err)
            for path in (paths[0], paths[3]):
                trial(path, 'plain', 30)
            code, out, err = cli('compare', '--budget', budget)
            self.assertEqual(code, 0, err)
            old = json.loads(budget.read_text())
            del old['runs'][0]['trial_id']
            budget.write_text(json.dumps(old))
            code, out, err = cli('compare', '--budget', budget)
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('baseline trial IDs', err)

    def test_cross_build_frees_only_the_challengers_build(self):
        """The budget is frozen on the incumbent's build. --cross-build lets the challenger differ in its build alone:
        never the incumbent, and never the challenger's model, engine or suite."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]
            for path in paths:
                path.mkdir()

            def cli(mode, *options):
                result = subprocess.run([sys.executable, score.__file__, mode, *options, *paths],
                                        capture_output=True, text=True, timeout=3)
                return result.returncode, result.stdout, result.stderr

            for path in paths:
                trial(path, 'plain', 30, build=OTHER_BUILD)
            budget = root / 'budget.json'
            code, out, err = cli('baseline')
            self.assertEqual(code, 0, err)
            budget.write_text(out)
            for path in (paths[0], paths[3]):
                trial(path, 'plain', 30)
            for path in paths[1:3]:
                trial(path, 'candidate', 39, build=OTHER_BUILD)
            code, out, err = cli('compare', '--budget', budget, '--cross-build')  # the incumbent is not that build
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('baseline budget', err)
            for path in paths:
                trial(path, 'plain', 30)
            code, out, err = cli('baseline')
            self.assertEqual(code, 0, err)
            budget.write_text(out)
            for path in (paths[0], paths[3]):
                trial(path, 'plain', 30)
            for path in paths[1:3]:
                trial(path, 'candidate', 39, build=OTHER_BUILD)
            code, out, err = cli('compare', '--budget', budget, '--cross-build')
            self.assertEqual(code, 0, err)
            trial(paths[1], 'candidate', 39, build=OTHER_BUILD, engine_version='2')
            code, out, err = cli('compare', '--budget', budget, '--cross-build')
            self.assertEqual((code, out), (2, ''), err)
            self.assertIn('noncomparable requests or completions', err)

    def test_sampled_trials_send_the_served_sampling_settings_with_a_fixed_seed(self):
        import contextlib
        import io
        from unittest.mock import patch

        sent = []

        def reply(messages, **settings):
            sent.append(settings)
            return SimpleNamespace(prompt_tokens=24, cached_tokens=0, prefill_seconds=.1, first_token_s=.2, seconds=2,
                                   finish_reason='length', usage={'completion_tokens': settings['max_tokens']},
                                   tensorfold={'seconds': 1.8, 'tokens_per_second': 35, 'drafts': True,
                                               'sampling': 'exact' if settings.get('temperature') else 'greedy'},
                                   speculative={'drafted': 40, 'accepted': 20, 'rounds': 30},
                                   token_sha='abc', content='text', reasoning='', tool_calls=[])

        def run(sampled=False):
            sent.clear()
            args = SimpleNamespace(url='http://127.0.0.1:1', ratchet='tune', tokens=64, reps=2, profile='p', build='b',
                                   sampled=sampled, local_trial=False)
            out = io.StringIO()
            with (patch.object(bench.client, 'chat', side_effect=reply),
                  patch.object(bench.client, 'load_status', return_value={'lanes': 1, 'running': 0, 'waiting': 0}),
                  patch.object(bench.client, 'server_version', return_value='1.4.2'),
                  # /health names no lanes once keys are set: a trial that reads it has nothing to admit the server by
                  patch.object(bench.client, 'get_json', side_effect=AssertionError('/health was asked')),
                  patch.object(bench.client, 'window', return_value=262144),
                  patch.object(bench.client, 'model_id', return_value='m'),
                  patch.object(bench.gpu_telemetry, 'query', side_effect=bench.gpu_telemetry.Unavailable('nvidia-smi-missing')),
                  contextlib.redirect_stdout(out)):
                bench.run(args)
            return [json.loads(line) for line in out.getvalue().splitlines()]

        greedy = run()
        measured = [s for s in sent if s['max_tokens'] == 64]
        self.assertTrue(all(s['temperature'] == 0.0 and 'top_k' not in s for s in measured))
        self.assertNotIn('top_k', greedy[0])
        self.assertEqual({r['observed_mode'] for r in greedy}, {'greedy'})  # what the server said, on every row
        first, = {r['trial_id'] for r in greedy}
        again, = {r['trial_id'] for r in run()}
        self.assertEqual(uuid.UUID(hex=first).version, 4)
        self.assertNotEqual(first, again)
        rows = run(sampled=True)
        measured = [s for s in sent if s['max_tokens'] == 64]
        self.assertEqual(len(measured), 8)
        for s in measured:
            self.assertEqual((s['temperature'], s['top_p'], s['top_k'], s['seed']), (1.0, .95, 20, bench.SEED))
        self.assertEqual({r['observed_mode'] for r in rows}, {'exact'})
        self.assertEqual(rows[0]['engine_version'], '1.4.2')  # /api/version's, never /health's absent word
        self.assertNotEqual(rows[0]['request_sha256'], greedy[0]['request_sha256'])
        self.assertEqual(rows[0]['suite'], 'tune')
        # A missing GPU sensor does not prevent measurement, even for an unbound diagnostic.
        self.assertEqual(rows[0]['gpu'], {'source': 'nvidia-smi', 'available': False, 'reason': 'nvidia-smi-missing'})

    def test_the_sensor_is_read_only_inside_the_measured_request(self):
        import contextlib
        import io
        from unittest.mock import patch

        reads, during = [], []

        def chat(messages, **settings):
            measured = settings['max_tokens'] == 64
            during.append(measured)
            if measured:
                time.sleep(.12)
            return SimpleNamespace(prompt_tokens=24, cached_tokens=0, prefill_seconds=.1, first_token_s=.2, seconds=2,
                                   finish_reason='length', usage={'completion_tokens': settings['max_tokens']},
                                   tensorfold={'seconds': 1.8, 'tokens_per_second': 35, 'drafts': False, 'sampling': 'greedy'},
                                   speculative={'drafted': 0, 'accepted': 0, 'rounds': 63},
                                   token_sha='abc', content='text', reasoning='', tool_calls=[])

        def read():
            reads.append(during[-1] if during else None)  # whether the latest request is a measured one
            return (1500.0, 55.0, 12.5)

        args = SimpleNamespace(url='http://127.0.0.1:1', ratchet='tune', tokens=64, reps=1, profile='p', build='b',
                               sampled=False, local_trial=False)
        out = io.StringIO()
        real = bench.gpu_telemetry.Sampler
        with (patch.object(bench.client, 'chat', side_effect=chat),
              patch.object(bench.client, 'load_status', return_value={'lanes': 1, 'running': 0, 'waiting': 0}),
              patch.object(bench.client, 'server_version', return_value='1.4.2'),
              patch.object(bench.client, 'window', return_value=262144),
              patch.object(bench.client, 'model_id', return_value='m'),
              patch.object(bench.gpu_telemetry, 'Sampler', lambda url: real(url, interval=.02, read=read)),
              contextlib.redirect_stdout(out)):
            bench.run(args)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(r['gpu']['available'] and r['gpu']['samples'] >= 2 for r in rows), rows[0]['gpu'])
        self.assertEqual(rows[0]['gpu']['power_w'], {'count': rows[0]['gpu']['samples'], 'min': 12.5, 'max': 12.5, 'mean': 12.5})
        self.assertEqual(set(reads[1:]), {True})  # nothing sampled during warmups (the probe read comes first)

    def test_gpu_telemetry_is_summarized_per_arm_and_never_decides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / str(i) for i in range(4)]

            def sample(path, profile, tps, gpu=None):
                launch = uuid.uuid4().hex
                rows = [dict(trial_id=launch, fixture=str(i), repetition=rep, profile=profile, suite='tune',
                             build=BUILD, model='model', engine_version='1', request_sha256=f'r{i}', max_tokens=64,
                             prompt_tokens=24,
                             completion_tokens=64, cached_tokens=0, finish_reason='length', answer_sha256=HASH,
                             token_sha=HASH[:12], decode_tps=tps, decode_s=1.8, ttft_s=.1, prefill_s=.09, wall_s=2,
                             drafts_enabled=False, drafted=0, accepted=0, rounds=63, **GREEDY) | local_evidence(launch)
                        for i in range(4) for rep in range(2)]
                for row in rows:
                    if gpu:
                        row['gpu'] = gpu
                (path / 'score.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))

            def reading(lo, hi):
                f = lambda a, b: {'count': 4, 'min': a, 'max': b, 'mean': (a + b) / 2}
                return {'source': 'nvidia-smi', 'available': True, 'samples': 4, 'interval_s': .5,
                        'clock_mhz': f(lo, hi), 'temperature_c': f(50, 60), 'power_w': f(10, 20)}

            def cli(*args):
                return subprocess.run([sys.executable, score.__file__, *args, *paths],
                                      capture_output=True, text=True, timeout=3)
            for path in paths:
                path.mkdir()
                sample(path, 'plain', 30)  # legacy rows: no gpu object
            baseline = cli('baseline')
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            self.assertEqual(json.loads(baseline.stdout)['runs'][0]['gpu']['rows_with_samples'], 0)
            (root / 'budget.json').write_text(baseline.stdout)
            plain, fast = reading(1000, 2000), reading(1500, 3000)
            sample(paths[0], 'plain', 30, plain)
            sample(paths[3], 'plain', 30, plain)
            sample(paths[1], 'candidate', 39, fast)
            sample(paths[2], 'candidate', 39, {'source': 'nvidia-smi', 'available': False, 'reason': 'remote-server'})
            result = cli('compare', '--budget', root / 'budget.json')
            self.assertEqual(result.returncode, 0, result.stderr)  # an arm with half its rows unmeasured still passes
            gpu = json.loads(result.stdout)['gpu']
            self.assertEqual(gpu['arms']['incumbent']['rows_with_samples'], 16)
            self.assertEqual(gpu['arms']['challenger']['rows_with_samples'], 8)
            self.assertEqual(gpu['arms']['challenger']['rows'], 16)
            self.assertEqual(gpu['comparable']['clock_mhz'], {'min': 1500, 'max': 2000})
            sample(paths[1], 'candidate', 39, reading(2500, 3000))  # wholly different clocks: reported, decided on gains
            sample(paths[2], 'candidate', 39, reading(2500, 3000))
            result = cli('compare', '--budget', root / 'budget.json')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIsNone(json.loads(result.stdout)['gpu']['comparable']['clock_mhz'])

    def test_a_trial_refuses_a_server_that_is_not_single_stream_or_not_idle(self):
        from unittest.mock import patch

        # A ratchet row is single-stream work: another lane or an open request would make it someone else's measure.
        args = SimpleNamespace(url='http://127.0.0.1:1', ratchet='tune', tokens=64, reps=2, profile='p', build='b',
                               sampled=False, local_trial=False)
        for status, why in (({'lanes': 8, 'running': 0, 'waiting': 0}, 'single-stream'),
                            ({'lanes': 1, 'running': 1, 'waiting': 0}, 'not idle'),
                            ({'lanes': 1, 'running': 0, 'waiting': 3}, 'not idle'),
                            ({'lanes': 1}, 'requires an idle server: /v1/load reports no request counts')):
            with self.subTest(status=status):
                with (patch.object(bench.client, 'chat') as chat,
                      patch.object(bench.client, 'load_status', return_value=status),
                      patch.object(bench.client, 'server_version', return_value='1.4.2'),
                      patch.object(bench.client, 'window', return_value=262144),
                      patch.object(bench.client, 'model_id', return_value='m')):
                    with self.assertRaisesRegex(bench.client.ApiError, why):
                        bench.run(args)
                    chat.assert_not_called()

    def test_a_sampled_trial_that_the_server_decoded_greedily_is_not_scoreable(self):
        reply = SimpleNamespace(prompt_tokens=24, cached_tokens=0, prefill_seconds=.1, first_token_s=.2, seconds=2,
                                finish_reason='length', usage={'completion_tokens': 64},
                                tensorfold={'seconds': 1.8, 'tokens_per_second': 35, 'drafts': False, 'sampling': 'greedy'},
                                speculative={'drafted': 0, 'accepted': 0, 'rounds': 63},
                                token_sha='abc', content='text', reasoning='', tool_calls=[])
        for sampled, wanted in ((False, 'greedy'), (True, 'exact')):
            reply.tensorfold['sampling'] = wanted
            result = bench.metrics(reply, 64, sampled=sampled)
            self.assertEqual((result['decode_tps'], result['observed_mode']), (35, wanted))
            for mode in ('greedy' if sampled else 'exact', None, 'other'):
                reply.tensorfold['sampling'] = mode
                with self.subTest(sampled=sampled, mode=mode), self.assertRaisesRegex(ValueError, 'sampl'):
                    bench.metrics(reply, 64, sampled=sampled)

    def test_malformed_telemetry_is_not_echoed_or_written_as_a_trial(self):
        import contextlib
        import io
        from unittest.mock import patch

        marker = 'private-telemetry'
        args = SimpleNamespace(ratchet='prefill', tokens=64, reps=1, profile='plain', build='b', sampled=False)
        sensor = SimpleNamespace(window=lambda: contextlib.nullcontext({'gpu': None}))
        for count, reason, token in ((marker, 'length', 'abc'), ([marker], 'length', 'abc'),
                                     (64, marker, 'abc'), (64, 'length', marker)):
            r = bench.client.Reply()
            r.content, r.finish_reason, r.first_token_s, r.seconds = 'answer', reason, .2, 2
            r.usage = {'prompt_tokens': 24, 'completion_tokens': count, 'cached_tokens': 0}
            r.tensorfold = dict(sampling='greedy', token_sha=token, prefill_seconds=.1, seconds=1.8,
                                tokens_per_second=35, drafts=False)
            r.speculative = dict(drafted=0, accepted=0, rounds=63)
            out, err = io.StringIO(), io.StringIO()
            with (self.subTest(count=count, reason=reason, token=token),
                  patch.object(bench.client, 'chat', return_value=r), patch.object(bench.client, 'model_id', return_value='m'),
                  contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as exited):
                bench.client.run(lambda: list(bench.trial(args, {'fixture': 'prompt'}, 'm', '1.4.2', sensor,
                                                         binding={}, trial_id='0' * 32)))
            self.assertEqual(exited.exception.code, bench.client.CANNOT_RUN)
            self.assertEqual(out.getvalue(), '')
            self.assertIn('fixture, repetition 1', err.getvalue())
            self.assertNotIn(marker, err.getvalue())

    def test_prefill_requires_both_gains_and_decode_within_frozen_variation(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder, str(i)) for i in range(4)]
            for path in paths:
                path.mkdir()
            budget = Path(folder, 'budget.json')

            def cli(mode, *options):
                args = ['--budget', budget] if mode == 'compare' else []
                result = subprocess.run([sys.executable, score.__file__, mode, '--metric', 'prefill', *args, *options, *paths],
                                        capture_output=True, text=True, timeout=5)
                return result.returncode, json.loads(result.stdout) if result.stdout else result.stderr

            def measure(suite, rates, *, spread=0, baseline=False):
                for index, (path, rate) in enumerate(zip(paths, rates)):
                    candidate = not baseline and index in (1, 2)
                    trial(path, 'candidate' if candidate else 'plain', rate, suite=suite,
                          prefill_tps=360 if candidate else 300)
                    if spread and (baseline or candidate):
                        file = path / 'score.jsonl'
                        rows = [json.loads(line) for line in file.read_text().splitlines()]
                        for row in rows:
                            row['decode_tps'] += spread if row['repetition'] else -spread
                        file.write_text(''.join(json.dumps(row) + '\n' for row in rows))

            for suite in ('prefill', 'prefill-heldout'):
                with self.subTest(suite=suite):
                    measure(suite, [100] * 4, spread=4, baseline=True)
                    code, frozen = cli('baseline')
                    self.assertEqual(code, 0, frozen)
                    self.assertAlmostEqual(frozen['decode_noise'], .04)
                    self.assertAlmostEqual(frozen['threshold'], .02)
                    budget.write_text(json.dumps(frozen))
                    for left, right, decision in ((97, 97, 'PASS'), (95, 100, 'REJECT'), (100, 95, 'REJECT')):
                        # Extra variation on the candidate must not widen the frozen budget.
                        measure(suite, [100, left, right, 100], spread=12)
                        code, report = cli('compare')
                        self.assertEqual((code, report['decision']), (int(decision == 'REJECT'), decision))
                        self.assertEqual((report['scope'], report['suite']), ('suite', suite))
                        if code:
                            self.assertIn('decode', report['failures'][0])
                        self.assertAlmostEqual(report['decode_gains'][0], left / 100 - 1)

                    # An unstable arm cannot report gains, even with the opt-in. A stable change
                    # between arms is comparable only with the opt-in. Decode losses still reject.
                    measure(suite, [100, 90, 90, 100])
                    for index in (1, 2):
                        trial(paths[index], 'candidate', 90, suite=suite, prefill_tps=360, token_sha='abcd')
                        code, report = cli('compare')
                        self.assertEqual((code, report['pair_gains'], report['decode_gains']), (1, None, None))
                        self.assertTrue(any('decode' in reason for reason in report['failures']))
                        code, report = cli('compare', '--allow-output-change')
                        self.assertEqual(code, 1)
                        if index == 1:
                            self.assertIsNone(report['pair_gains'])
                            self.assertIsNone(report['decode_gains'])
                        else:
                            self.assertAlmostEqual(report['pair_gains'][0], .2)
                            self.assertAlmostEqual(report['decode_gains'][0], -.1)
            measure('prefill', [100] * 4)
            self.assertEqual(cli('compare')[0], 2, 'held-out budget must not score tuning work')
            measure('prefill-heldout', [100, 99, 100, 100])
            for field in ('decode_noise', 'observed_mode'):
                budget.write_text(json.dumps({k: v for k, v in frozen.items() if k != field}))
                self.assertEqual(cli('compare')[0], 2)
            for invalid in (None, -.01, float('nan'), '0.04', True):
                budget.write_text(json.dumps(frozen | {'decode_noise': invalid}))
                self.assertEqual(cli('compare')[0], 2)
            budget.write_text(json.dumps(frozen | {'decode_noise': 0}))
            self.assertEqual(cli('compare')[0], 1)

    def test_missing_or_inverted_mode_evidence_cannot_be_scored(self):
        for temperature, mode in ((0, 'greedy'), (1, 'exact')):
            row = {'temperature': temperature, 'observed_mode': mode}
            if temperature:
                row.update(top_p=.95, top_k=20)
            self.assertEqual(bool(score.sampling([{'a': row}])), bool(temperature))
            for value in (None, True, 'greedy' if temperature else 'exact'):
                with self.subTest(mode=value), self.assertRaises(ValueError):
                    score.sampling([{'a': row, 'b': row | {'observed_mode': value}}])
            for invalid in (False, None, '0', float('nan'), -1):
                with self.subTest(temperature=invalid), self.assertRaises(ValueError):
                    score.sampling([{'a': row | {'temperature': invalid}}])
            for missing in ('temperature', 'observed_mode'):
                with self.assertRaises(ValueError):
                    score.sampling([{'a': {k: v for k, v in row.items() if k != missing}}])
