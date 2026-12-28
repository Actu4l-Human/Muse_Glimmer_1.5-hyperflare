"""Offline numerical and CLI checks for the native Flare fidelity benchmark."""
import contextlib
import copy
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bench_fidelity as fidelity
import client


CHECKPOINT = 'example/Model@' + 'a' * 40
MODEL = 'model-local'
URL = 'http://127.0.0.1:18888'


def distribution(**probabilities):
    return {int(k.removeprefix('t')): math.log(p) for k, p in probabilities.items()}


class FidelityMathTests(unittest.TestCase):
    def test_kl_marginalizes_unshared_tokens_instead_of_assuming_zero(self):
        row = fidelity.compare_rows(distribution(t1=.6, t2=.25), distribution(t1=.25, t3=.7))
        expected = .6 * math.log(.6 / .25) + .4 * math.log(.4 / .75)
        self.assertAlmostEqual(row['shared_plus_other_kl_ref_to_candidate_nats'], expected)
        self.assertAlmostEqual(row['reference_top_mass'], .85)
        self.assertAlmostEqual(row['candidate_top_mass'], .95)
        self.assertAlmostEqual(row['reference_shared_mass'], .6)
        self.assertAlmostEqual(row['candidate_shared_mass'], .25)
        self.assertFalse(row['top1_match'])
        self.assertIsNone(row['mean_abs_relative_logit_delta_nats'])

    def test_relative_logits_remove_a_common_offset_but_kl_detects_mass_shift(self):
        row = fidelity.compare_rows(distribution(t1=.6, t2=.3), distribution(t1=.4, t2=.2))
        self.assertAlmostEqual(row['mean_abs_relative_logit_delta_nats'], 0.)
        self.assertAlmostEqual(row['mean_abs_shared_logprob_delta_nats'], math.log(1.5))
        self.assertGreater(row['shared_plus_other_kl_ref_to_candidate_nats'], 0.)
        self.assertTrue(row['top1_match'])

    def test_disjoint_support_exposes_no_shared_mass_or_score_evidence(self):
        row = fidelity.compare_rows(distribution(t1=.7, t2=.2), distribution(t3=.7, t4=.2))
        self.assertEqual(row['shared_plus_other_kl_ref_to_candidate_nats'], 0.)
        self.assertEqual(row['reference_shared_mass'], 0.)
        self.assertEqual(row['candidate_shared_mass'], 0.)
        self.assertIsNone(row['mean_abs_shared_logprob_delta_nats'])

    def test_fp32_near_one_residual_does_not_claim_infinite_kl(self):
        row = fidelity.compare_rows(distribution(t1=.6, t2=.4), distribution(t1=.5, t2=.5))
        self.assertIsNone(row['shared_plus_other_kl_ref_to_candidate_nats'])


class FidelityTransportTests(unittest.TestCase):
    def test_transport_does_not_forward_ambient_api_key_or_echo_server_error(self):
        def opener(req, timeout):
            self.assertFalse(req.has_header('Authorization'))
            raise client.urllib.error.HTTPError(req.full_url, 401, 'refused', {},
                                                io.BytesIO(b'{"error":"untrusted server error"}'))

        with (patch.dict(os.environ, {'API_KEY': 'not-a-real-key'}),
              patch.object(client._OPENER, 'open', side_effect=opener), self.assertRaises(client.ApiError) as caught):
            fidelity.request(URL, '/v1/models', None, 5)
        self.assertIn('HTTP 401', str(caught.exception))
        self.assertNotIn('untrusted server error', str(caught.exception))


class FidelityCliTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.tokenizer = self.directory / 'tokenizer.json'
        self.tokenizer.write_text('{"version":"1.0"}')
        self.prompts = {}
        self.salts = set()

    def server(self, url, path, body, timeout, *, cached=0, omit_scores=False):
        self.assertEqual(url, URL)
        if path == '/v1/models':
            return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model',
                   'flare': {'vocab_size': 248320, 'max_top_logprobs': 20, 'prefill_chunk_size': 4096}}]}
        self.assertEqual(body['model'], MODEL)
        if path == '/tokenize':
            self.assertIs(body['add_special_tokens'], False)
            text = body['prompt']
            ids = self.prompts.get(text)
            if ids is None:
                # Each synthetic probe is distinct; long prompts correspond to long token streams.
                ids = [len(self.prompts) + 100] + [91] * (4300 if len(text) > 16000 else 9)
                self.prompts[text] = ids
            return dict(count=len(ids), tokens=ids, max_model_len=16384, token_strs=None)
        self.assertEqual(path, '/v1/completions')
        self.assertIn(body['prompt'], self.prompts.values())
        self.assertEqual(body['max_tokens'], 1)
        self.assertIs(body['return_tokens_as_token_ids'], True)
        self.assertIs(body['ignore_eos'], True)
        self.assertFalse({'messages', 'echo', 'prompt_logprobs'} & body.keys())
        self.assertNotIn(body['cache_salt'], self.salts)
        self.salts.add(body['cache_salt'])
        size = len(body['prompt'])
        scores = dict(tokens=['token_id:20'], token_logprobs=[math.log(.2)],
                      top_logprobs=[{'token_id:10': math.log(.6), 'token_id:20': math.log(.2)}],
                      text_offset=[0])
        return {'model': MODEL, 'object': 'text_completion',
                'choices': [{'index': 0, 'finish_reason': 'length', 'logprobs': None if omit_scores else scores,
                             'text': 'server-produced text must stay out of evidence'}],
                'usage': {'prompt_tokens': size, 'completion_tokens': 1, 'total_tokens': size + 1,
                          'prompt_tokens_details': {'cached_tokens': cached}}}

    def capture(self, *, name='reference', checkpoint=CHECKPOINT, url=URL, response=None, panel='mixed'):
        output = self.directory / f'{name}.json'
        args = ['capture', '--url', url, '--checkpoint', checkpoint, '--tokenizer', str(self.tokenizer),
                '--label', name, '--output', str(output), '--alternatives', '2', '--panel', panel]
        with patch.object(fidelity, 'request', side_effect=response or self.server), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(fidelity.main(args), 0)
        return output

    def compare(self, *paths, allow_different=False):
        args = ['compare', *map(str, paths)]
        if allow_different:
            args += ['--allow-different-checkpoints']
        result = io.StringIO()
        with (patch.object(fidelity, 'request', side_effect=AssertionError('compare must not access a server')),
              contextlib.redirect_stdout(result)):
            self.assertEqual(fidelity.main(args), 0)
        return json.loads(result.getvalue())

    def test_separate_captures_compare_matched_independent_prefill_and_show_long_probe_evidence(self):
        ref = self.capture()
        candidate = self.capture(name='candidate')
        report = self.compare(ref, candidate)
        rows = report['comparisons'][0]['probes']
        self.assertGreaterEqual(len(rows), 12)
        self.assertEqual(len(self.prompts), len(rows))
        self.assertEqual(len(self.salts), 2 * len(rows))
        self.assertGreaterEqual(sum(row['prompt_tokens'] > 4096 for row in rows), 2)
        self.assertTrue(all(row['top1_match'] and row['reference_top1'] == 10 for row in rows))
        self.assertNotIn('server-produced text', ref.read_text())
        self.assertNotIn('server-produced text', json.dumps(report))
        self.assertEqual(report['comparisons'][0]['summary']['top1_matches'], len(rows))

    def test_prefill_panel_requires_positions_beyond_the_legacy_fast_path_boundary(self):
        with self.assertRaisesRegex(client.ApiError, '512'):
            self.capture(panel='prefill')
        self.assertFalse((self.directory / 'reference.json').exists())

    def test_prefill_compare_cannot_mix_short_positions_or_change_suite(self):
        def tokenizer(url, path, body, timeout):
            if path == '/tokenize':
                self.prompts.setdefault(body['prompt'], [len(self.prompts) + 2000] + [91] * 1024)
            return self.server(url, path, body, timeout)
        new = self.capture(name='large', panel='prefill', response=tokenizer)
        old = self.capture()
        with self.assertRaisesRegex(client.ApiError, 'panel'):
            self.compare(old, new)
        data = json.loads(new.read_text())
        data['probes'][0]['prompt_tokens'] = 512
        new.write_text(json.dumps(data))
        with self.assertRaisesRegex(client.ApiError, 'position'):
            self.compare(new, new)

    def test_capture_refuses_cache_reuse_or_missing_scores_without_writing_evidence(self):
        for response, diagnostic in (({'cached': 1}, 'cache'), ({'omit_scores': True}, 'logprob')):
            with self.subTest(response=response), self.assertRaisesRegex(client.ApiError, diagnostic):
                self.capture(response=lambda *args: self.server(*args, **response))
            self.assertFalse((self.directory / 'reference.json').exists())

    def test_compare_refuses_tokenizer_and_exact_token_position_mismatches(self):
        ref = self.capture()
        original = json.loads(ref.read_text())
        candidate = self.directory / 'candidate.json'
        for field, diagnostic in (('tokenizer_sha256', 'tokenizer'), ('prompt_ids_sha256', 'token IDs')):
            with self.subTest(field=field), self.assertRaisesRegex(client.ApiError, diagnostic):
                changed = copy.deepcopy(original)
                target = changed if field == 'tokenizer_sha256' else changed['probes'][0]
                target[field] = 'b' * 64
                candidate.write_text(json.dumps(changed))
                self.compare(ref, candidate)

    def test_compare_cross_checkpoint_requires_opt_in_and_labels_it_a_distribution_shift(self):
        ref = self.capture()
        other = self.capture(name='other', checkpoint='example/Model@' + 'b' * 40)
        with self.assertRaisesRegex(client.ApiError, 'checkpoint'):
            self.compare(ref, other)
        comparison = self.compare(ref, other, allow_different=True)['comparisons'][0]
        self.assertEqual(comparison['scope'], 'cross_checkpoint_distribution_shift')

    def test_capture_cannot_overwrite_a_receipt_created_after_requests_begin(self):
        reported = self.directory / 'reference.json'

        def racing_capture(url, path, body, timeout):
            if path == '/v1/completions' and not reported.exists():
                reported.write_text('previous evidence')
            return self.server(url, path, body, timeout)

        with self.assertRaisesRegex(client.ApiError, 'already exists'):
            self.capture(response=racing_capture)
        self.assertEqual(reported.read_text(), 'previous evidence')
        self.assertEqual(set(self.directory.iterdir()), {reported, self.tokenizer})

    def test_capture_rejects_nonfinite_or_unnormalized_scores(self):
        for scores, diagnostic in (({'token_id:10': -.01, 'token_id:20': -.02}, 'mass'),
                                   ({'token_id:10': -9999., 'token_id:20': -.02}, 'non-finite'),
                                   ({'token_id:10': -20., 'token_id:20': -20.}, 'normalization')):
            def malformed(url, path, body, timeout):
                data = self.server(url, path, body, timeout)
                if path == '/v1/completions':
                    data['choices'][0]['logprobs']['top_logprobs'] = [scores]
                    data['choices'][0]['logprobs']['token_logprobs'] = [scores['token_id:20']]
                return data

            with self.subTest(scores=scores), self.assertRaisesRegex(client.ApiError, diagnostic):
                self.capture(response=malformed)
            self.assertFalse((self.directory / 'reference.json').exists())

    def test_compare_exposes_each_core_prefill_chunk_size(self):
        ref = self.capture()
        candidate = self.capture(name='candidate')
        edited = json.loads(candidate.read_text())
        edited['prefill_chunk_size'] = 8192
        candidate.write_text(json.dumps(edited))
        report = self.compare(ref, candidate)
        self.assertEqual(report['reference_prefill_chunk_size'], 4096)
        self.assertEqual(report['comparisons'][0]['candidate_prefill_chunk_size'], 8192)

    def test_refuses_non_numeric_or_non_origin_addresses_before_contacting_server(self):
        for url in ('http://localhost:18888', 'http://127.0.0.1:18888/relay', 'http://192.0.2.1:18888'):
            with (self.subTest(url=url), self.assertRaisesRegex(client.ApiError, 'numeric loopback')):
                self.capture(url=url, response=lambda *args: self.fail('unexpected request'))


if __name__ == '__main__':
    unittest.main()
