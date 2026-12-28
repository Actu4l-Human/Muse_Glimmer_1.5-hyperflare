"""Offline tests for semantic grading, retrieval coverage and safe receipts."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import unittest
from unittest.mock import patch

from glimmer_client import ClientError
from numerical import MIN_COSINE, compare_logits
from parity_trace import (FirstRow, LAYER_COMPONENTS, ParityTrace, compare_vectors, reference_layer,
                          single_key_value, summarize_components)
import qualify


def reply(content='', *, calls=None, finish='stop', prompt=0):
    return {'content': content, 'tool_calls': calls or [], 'finish': finish, 'prompt': prompt, 'n': 12,
            'cached': None, 'reasoning': None, 'first_s': 0.01, 'visible_s': 0.02, 'wall_s': 0.03,
            'draft': None, 'accepted': None}


class GradingTests(unittest.TestCase):
    def test_integer_code_grades_negative_zero_and_both_branches(self):
        expected = [(n, 4*n + 3 if n % 5 == 0 else n*n - 7) for n in range(-17, 18)]
        case = qualify.Case('code', '', 'code', expected)
        text = '```python\ndef score(n):\n    return 4*n+3 if not_allowed(n) else n*n-7\n```'
        valid = text.replace('not_allowed(n)', 'n % 5 == 0')
        self.assertTrue(all(qualify.grade(case, reply(valid)).values()))
        wrong = valid.replace('n*n-7', 'n*n+7')
        self.assertFalse(qualify.grade(case, reply(wrong))['correct_values'])
        self.assertFalse(qualify.grade(case, reply(text))['safe_formula'])

    def test_rejects_unsupported_syntax_even_in_dead_branch(self):
        for text in ('return n if n == n else __import__("os").system("false")',
                     'return n.__class__', 'return n**100', 'return [n][0]',
                     'return True'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                qualify.integer_formula(f'def score(n):\n    {text}')
        for text in ('import os\ndef score(n): return n', '@decorator\ndef score(n): return n',
                     'def score(n: int): return n', 'def score(n): print(n)\n'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                qualify.integer_formula(text)

    def test_arithmetic_errors_fail_without_aborting_remaining_trials(self):
        case = qualify.Case('code', '', 'code', [(0, 0)])
        result = qualify.grade(case, reply('def score(n): return 1 // n'))
        self.assertTrue(result['safe_formula'])
        self.assertFalse(result['correct_values'])

    def test_schema_and_tool_require_exact_keys_and_value_types(self):
        case = qualify.Case('schema', '', 'json', {'count': 1, 'ready': False})
        for text in ('{"count":true,"ready":false}', '{"count":1,"ready":0}',
                     '{"count":1,"count":1,"ready":false}', '{"count":1,"ready":false,"extra":0}'):
            with self.subTest(text=text):
                self.assertFalse(all(qualify.grade(case, reply(text)).values()))
        self.assertTrue(all(qualify.grade(case, reply('{"count":1,"ready":false}')).values()))
        tool = qualify.Case('tool', '', 'tool', {'nights': 3})
        call = {'id': 'call-1', 'type': 'function',
                'function': {'name': 'reserve_room', 'arguments': '{"nights":3}'}}
        self.assertTrue(all(qualify.grade(tool, reply(calls=[call], finish='tool_calls')).values()))
        self.assertFalse(qualify.grade(tool, reply(calls=[call, call], finish='tool_calls'))['single_call'])
        self.assertFalse(qualify.grade(tool, reply(calls=[call], finish='stop'))['tool_finish'])
        call['function']['arguments'] = '{"nights":3.0}'
        self.assertFalse(qualify.grade(tool, reply(calls=[call], finish='tool_calls'))['nights'])


class QualificationTests(unittest.TestCase):
    def test_nondefault_sampling_matches_the_request_and_receipt(self):
        class Endpoint:
            def chat(self, messages, **parameters):
                return reply('OK' if parameters['top_k'] == 20 and parameters['top_p'] == 1 else 'wrong')

        case = qualify.Case('exact', 'prompt', 'exact', 'OK')
        with patch.object(qualify, 'make_cases', return_value=[case]):
            result = qualify.qualify(Endpoint(), backend='hyperflare', profile='speculative', sizes=[],
                                     effort='low', tokens=16, reps=1, seed=42, quick=True,
                                     sampling={'top_k': 20, 'top_p': 1.})
        self.assertEqual(result['summary']['passed'], 1)
        self.assertEqual(result['settings']['sampling'], {'temperature': 1., 'top_k': 20, 'top_p': 1.})

    def test_sampling_rejects_unavailable_ranges_and_ignored_options(self):
        for flags in (['--top-k', '0'], ['--top-k', '65'], ['--top-p', 'nan'], ['--top-p', '0'],
                      ['--top-p', '1.01'], ['--numerical', '--top-k', '20']):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stopped:
                qualify.main([*flags, '--dry-run'])
            self.assertEqual(stopped.exception.code, 2)

    def test_atem_named_tool_rejects_unexpected_arguments_without_a_server_grammar(self):
        class AtemEndpoint:
            def chat(self, messages, *, tools, tool_choice, **options):
                if tools[0]['function'].get('strict'):
                    raise ClientError('strict function schemas not supported on Atem')
                arguments = {'city': 'Oslo', 'nights': 3, 'quiet': True, 'upcharge': True}
                call = {'type': 'function', 'id': 'call-1', 'function': {
                    'name': tool_choice['function']['name'], 'arguments': json.dumps(arguments)}}
                return reply(calls=[call], finish='tool_calls')

        case, = (c for c in qualify.make_cases(42, [], quick=True, backend='hyperflare') if c.kind == 'tool')
        with patch.object(qualify, 'make_cases', return_value=[case]):
            result = qualify.qualify(AtemEndpoint(), backend='hyperflare', profile='native', sizes=[],
                                     effort='low', tokens=512, reps=1, seed=42, quick=True)
        row, = result['rows']
        self.assertTrue(row['checks']['tool_name'])
        self.assertFalse(row['checks']['fields'])
        self.assertFalse(row['passed'])
    def test_retrieval_values_are_unique_and_spread_with_paraphrased_clues(self):
        cases = qualify.make_cases(42, [1536], quick=True, backend='hyperflare')
        literal, paraphrased = (case for case in cases if case.kind == 'retrieval')
        self.assertIn('cedar-bridge', literal.prompt)
        self.assertNotIn('seedlings', paraphrased.prompt)
        self.assertIn('young plants', paraphrased.prompt)
        document = qualify.retrieval_messages(paraphrased, 50)[0]['content']
        lines = document.splitlines()
        indices = []
        start, middle, end = paraphrased.options['keys_by_position']
        for key in (start, middle, end):
            code = paraphrased.answer[key]
            self.assertEqual(document.count(code), 1)
            self.assertNotIn(code, paraphrased.prompt)
            indices.append(next(i for i, line in enumerate(lines) if code in line))
        self.assertLess(indices[0], 12)
        self.assertTrue(24 < indices[1] < 34)
        self.assertGreater(indices[2], 44)
        bad = paraphrased.answer | {middle: paraphrased.answer[start]}
        checks = qualify.grade(paraphrased, reply(json.dumps(bad)))
        self.assertTrue(checks['start'] and checks['end'])
        self.assertFalse(checks['middle'])

    def test_chain_requires_lots_from_selected_ticket_and_their_sum(self):
        import re

        for seed in range(4):
            cases = qualify.make_cases(seed, [1024], quick=False, backend='hyperflare')
            case, = (item for item in cases if item.kind == 'chain')
            ledger = qualify.retrieval_messages(case, 24)[0]['content']
            ticket = re.search(r'ticket (T\d+)', case.prompt)[1]
            lots = sorted(re.search(rf'Ticket {ticket} covers lots (L\d+) and (L\d+)', ledger).groups())
            units = dict(re.findall(r'Lot (L\d+) contains (\d+) units', ledger))
            answer = dict(first=lots[0], second=lots[1], total=sum(int(units[key]) for key in lots))
            self.assertTrue(all(qualify.grade(case, reply(json.dumps(answer))).values()))
            answer['total'] += 1
            self.assertFalse(qualify.grade(case, reply(json.dumps(answer)))['total'])
    def test_retrieval_fits_prepared_tokens_and_detects_chat_count_drift(self):
        class TokenCountingEndpoint:
            def count(self, messages, *, effort):
                return 16 + len(messages[0]['content'].split()) + messages[0]['content'].count('\n')

            def chat(self, messages, *, effort, **_):
                return reply(fixture, prompt=self.count(messages, effort=effort) - 1)

        case = next(c for c in qualify.make_cases(42, [1536], quick=True, backend='sglang')
                    if c.kind == 'retrieval')
        client = TokenCountingEndpoint()
        messages, count = qualify.fit_retrieval(client, case, 'low')
        self.assertEqual(count, client.count(messages, effort='low'))
        self.assertLessEqual(count, 1536)
        self.assertGreater(count, 1504)
        fixture = json.dumps(case.answer)
        with patch.object(qualify, 'make_cases', return_value=[case]):
            report = qualify.qualify(client, backend='sglang', profile='unspecified', sizes=[1536],
                                     effort='low', tokens=128, reps=1, seed=42, quick=True)
        row = report['rows'][0]
        self.assertEqual(report['retrieval_positions'], {'attempted': 1, 'correct': dict.fromkeys(
            ('start', 'middle', 'end'), 1)})
        self.assertFalse(row['checks']['prompt_tokens_agree'])
        self.assertFalse(row['passed'])

    def test_blank_and_truncation_are_independent_and_errors_are_sanitized(self):
        outputs = iter([reply(finish='length'), reply('OK', finish='length'), reply('PRIVATE_REPLY'),
                        ClientError('PRIVATE_ERROR')])

        class Endpoint:
            def chat(self, *_, **__):
                result = next(outputs)
                if isinstance(result, ClientError):
                    raise result
                return result

        case = qualify.Case('exact', 'PRIVATE_PROMPT', 'exact', 'OK')
        with patch.object(qualify, 'make_cases', return_value=[case]):
            result = qualify.qualify(Endpoint(), backend='hyperflare', profile='native', sizes=[],
                                     effort='low', tokens=16, reps=4, seed=42, quick=True)
        self.assertEqual(result['summary'], {'total': 4, 'passed': 0, 'failed': 4,
                                            'blank': 1, 'truncated': 2, 'error': 1})
        self.assertTrue(result['rows'][0]['blank'] and result['rows'][0]['truncated'])
        self.assertFalse(result['rows'][1]['passed'])
        self.assertEqual(result['rows'][3]['error'], 'chat_request')
        self.assertNotIn('PRIVATE_', json.dumps(result))

    def test_profile_comparison_uses_task_outcomes_not_outputs(self):
        rows = [{'case': 'code', 'rep': 0, 'seed': 42, 'passed': True, 'content': 'private-A'},
                {'case': 'schema', 'rep': 0, 'seed': 42, 'passed': True}]
        native = {'suite': qualify.SUITE, 'backend': 'hyperflare', 'operator_profile': 'native',
                  'checkpoint_revision_expected': qualify.TARGET.revision, 'settings': {'effort': 'low'},
                  'rows': rows}
        speculative = native | {'operator_profile': 'speculative', 'rows': [
            rows[0] | {'content': 'private-B'}, rows[1] | {'passed': False}]}
        result = qualify.comparison(native, speculative)
        self.assertEqual(result['outcomes'], {'both_passed': 1, 'both_failed': 0, 'improved': 0, 'regressed': 1})
        self.assertFalse(result['passed'])
        self.assertFalse(result['token_identity_checked'])
        self.assertNotIn('private-', json.dumps(result))
        with self.assertRaisesRegex(ValueError, 'settings and matched tasks'):
            qualify.comparison(native, speculative | {'settings': {'effort': 'high'}})
        with self.assertRaisesRegex(ValueError, 'settings and matched tasks'):
            qualify.comparison(native, speculative | {'rows': speculative['rows'][:1]})


class NumericalTraceTests(unittest.TestCase):
    def test_trace_needs_explicit_numerical_opt_in_and_supports_dry_run(self):
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit) as stopped:
            qualify.main(['--numerical-mode', 'trace', '--dry-run'])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn('--numerical-mode requires --numerical', error.getvalue())
        with redirect_stdout(StringIO()) as output:
            status = qualify.main(['--numerical', '--numerical-mode', 'trace', '--dry-run'])
        self.assertEqual(status, 0)
        self.assertIn('numerical qualification (trace)', output.getvalue())

    def test_trace_rejects_overlays_with_missing_taps_and_no_target_experiments(self):
        for flags in (['--numerical-profile', 'swiglu'],
                      ['--numerical', '--numerical-profile', 'selector'],
                      ['--numerical', '--numerical-mode', 'trace', '--numerical-profile', 'fused']):
            with self.subTest(flags=flags), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stopped:
                qualify.main([*flags, '--dry-run'])
            self.assertEqual(stopped.exception.code, 2)

    def test_first_small_difference_is_not_mislabeled_as_below_cosine_landmark(self):
        rows = [dict(component='embedding', finite=True, different_values=0, cosine=1.0),
                dict(layer_index_0_based=0, component='q_projection', finite=True, different_values=1, cosine=0.999),
                dict(layer_index_0_based=0, component='attention', finite=False),
                dict(layer_index_0_based=1, component='input_norm', finite=True, different_values=8, cosine=0.8)]
        trace = summarize_components(rows, MIN_COSINE)
        self.assertEqual(trace['first_deviation'], {'layer_index_0_based': 0, 'component': 'q_projection'})
        self.assertEqual(trace['first_below_logit_cosine_or_invalid'],
                         {'layer_index_0_based': 0, 'component': 'attention'})

    @unittest.skipUnless(find_spec('torch'), 'requires exporter PyTorch (CPU only)')
    def test_strict_logits_gate_requires_both_top1_and_cosine(self):
        import torch

        single_peak = torch.tensor([1.0, 0.0, 0.0])
        different_shape = compare_logits('strict', 1, torch.tensor([0.8, 0.7, 0.2]), single_peak)
        self.assertTrue(different_shape['top1_match'])
        self.assertFalse(different_shape['passed'])
        close_peaks = compare_logits('strict', 1, torch.tensor([0.98, 1.0, 0.0]), torch.tensor([1.0, 0.98, 0.0]))
        self.assertFalse(close_peaks['top1_match'])
        self.assertGreaterEqual(close_peaks['cosine'], MIN_COSINE)
        self.assertFalse(close_peaks['passed'])

    @unittest.skipUnless(find_spec('torch'), 'requires exporter PyTorch (CPU only)')
    def test_single_key_probe_checks_gqa_head_mapping_and_handles_zero_and_nonfinite(self):
        import torch

        values = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        correct = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [3.0, 4.0]]).flatten()
        expected = single_key_value(values.flatten(), head_dim=2, groups=2)
        self.assertEqual(compare_vectors(correct, expected)['different_values'], 0)
        interleaved = values.repeat(2, 1).flatten()
        self.assertEqual(compare_vectors(interleaved, expected)['different_values'], 4)
        self.assertGreater(compare_vectors(interleaved, expected)['relative_l2_error'], 0.0)
        zero = torch.zeros_like(expected)
        self.assertEqual(compare_vectors(zero, zero)['cosine'], 1.0)
        self.assertIsNone(compare_vectors(correct, zero)['relative_l2_error'])
        corrupt = correct.clone()
        corrupt[0] = float('nan')
        self.assertEqual(json.dumps(compare_vectors(corrupt, expected), allow_nan=False), '{"finite": false}')

    @unittest.skipUnless(find_spec('torch') and find_spec('hyperflare_recipes'), 'requires exporter recipes (CPU only)')
    def test_nvfp4_scale_math_diverges_on_a_block_scale_rounding_tie(self):
        import torch

        # The micro expression rounds exactly to the E4M3 midpoint 1.5625.
        # FlashInfer's intermediate FP32 amax * (1/6) rounds up, selecting 1.625 instead of 1.5.
        values = torch.zeros(16, dtype=torch.bfloat16)
        values[0] = 3.125
        trace = ParityTrace()
        trace.compare_scaling(0, 'mlp.up_proj', values, torch.tensor(1 / 3, dtype=torch.float32))
        row, = trace.quantization
        self.assertEqual(row['different_values'], 1)
        self.assertAlmostEqual(row['max_absolute_error'], 0.25, places=6)

    @unittest.skipUnless(find_spec('torch') and find_spec('transformers'), 'requires exporter Transformers (CPU only)')
    def test_reference_trace_observes_real_causal_first_row_not_the_last_row(self):
        import torch
        from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig
        from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

        cfg = MuseGlimmerTextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                    num_attention_heads=4, num_key_value_heads=2, head_dim=4,
                                    layer_types=['full_attention'], layer_rope_theta=[0],
                                    rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0})
        cfg._attn_implementation = 'eager'
        generator = torch.Generator().manual_seed(42)
        values = torch.randn((1, 5, 16), generator=generator)
        causal = torch.zeros(5, 5).masked_fill(torch.ones(5, 5, dtype=torch.bool).triu(1), float('-inf'))
        tape = FirstRow()
        with torch.no_grad():
            layer = MuseGlimmerTextDecoderLayer(cfg, 0).eval()
            for p in layer.parameters():
                p.copy_(torch.randn(p.shape, generator=generator) / 8)
            with reference_layer(tape, layer, 0):
                hidden = layer(values, attention_mask=causal[None, None])
            plain = layer(values, attention_mask=causal[None, None])
        self.assertEqual(set(tape.rows), {(0, component) for component in LAYER_COMPONENTS})
        self.assertTrue(torch.equal(hidden, plain))
        self.assertTrue(torch.equal(tape.rows[0, 'layer_residual'], plain[0, 0]))
        self.assertFalse(torch.equal(tape.rows[0, 'layer_residual'], plain[0, -1]))
        attention, v = (tape.rows[0, name] for name in ('attention', 'v_projection'))
        self.assertTrue(torch.equal(attention, single_key_value(v, cfg.head_dim, groups=2)))
