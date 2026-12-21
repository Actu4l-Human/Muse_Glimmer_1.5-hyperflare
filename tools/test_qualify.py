"""Offline tests for semantic grading, retrieval coverage and safe receipts."""
import json
import unittest
from unittest.mock import patch

from client import ClientError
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
