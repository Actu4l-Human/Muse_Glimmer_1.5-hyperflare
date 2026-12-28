import json
import unittest

import client
import structured as s


COUNT = {'type': 'object', 'additionalProperties': False, 'required': ['n'],
         'properties': {'n': {'type': 'integer', 'minimum': -3, 'maximum': 8}}}


def reply(text, finish='stop'):
    r = client.Reply()
    r.content, r.finish_reason = text, finish
    return r


class StructuredTest(unittest.TestCase):
    def test_closed_types_are_checked_even_when_the_engine_sent_json(self):
        for text in ('{"n":true}', '{"n":8.0}', '{"n":-4}', '{"n":9}', '{"n":6,"n":3}',
                     '{"n":NaN}', '{"n":1e500}', '{"n":7,"z":0}', '{}', '```json\n{"n":2}\n```'):
            with self.subTest(text=text), self.assertRaises(s.InvalidOutput):
                s.generate(lambda *a, **k: reply(text), [], COUNT, max_tokens=32)
        self.assertEqual(s.generate(lambda *a, **k: reply('{"n":-3}'), [], COUNT, max_tokens=32).content, '{"n":-3}')

    def test_reject_ambiguous_or_unbounded_schemas_locally(self):
        for node in ({'type': 'string', 'pattern': '.*'}, {'type': ['array', 'null']}, {'type': 'object'},
                     {'type': 'integer', 'maximum': True}, {'type': 'integer', 'minimum': 3, 'maximum': 2},
                     {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 10**9},
                     {'type': 'number', 'enum': [1, True]}, {'type': 'string', 'minItems': 3},
                     {'type': 'string', 'const': 4}, COUNT | {'required': ['n', 'n']}):
            with self.subTest(schema=node), self.assertRaises(s.SchemaUnsupported):
                s.generate(lambda *a, **k: self.fail('sent unsafe schema'), [], node, max_tokens=32)

    def test_one_domain_retry_does_not_disclose_validator_text_or_mutate_input(self):
        messages = [{'role': 'user', 'content': 'count them'}]
        sent = []
        def ask(history, **fields):
            sent.append(list(history))
            self.assertTrue(fields['response_format']['json_schema']['strict'])
            return reply('{"n":7}' if len(sent) == 1 else '{"n":3}')
        ans = s.generate(ask, messages, COUNT, max_tokens=16, retry=True,
                         validate=lambda x: None if x['n'] == 3 else 'confidential-answer')
        self.assertEqual((ans.content, len(sent), len(messages)), ('{"n":3}', 2, 1))
        self.assertNotIn('confidential', str(sent))
        self.assertNotIn('"n":3', str(sent))
        self.assertEqual(sent[1][-2]['role'], 'assistant')
        with self.assertRaises(s.InvalidOutput) as err:
            s.generate(ask, messages, COUNT, max_tokens=16, retry=True, validate=lambda v: 'bad')
        self.assertEqual(err.exception.calls, 2)

    def test_no_replay_of_transport_tool_or_incomplete_response(self):
        for finish in ('length', 'tool_calls', 'deadline'):
            with self.subTest(finish=finish), self.assertRaises(s.InvalidOutput) as error:
                s.generate(lambda *a, **k: reply('{"n":3}', finish), [], COUNT, max_tokens=32, retry=True)
            self.assertEqual(error.exception.calls, 1)
        def fail(*args, **kw):
            raise client.ApiError('offline')
        with self.assertRaisesRegex(client.ApiError, 'offline'):
            s.generate(fail, [], COUNT, max_tokens=32, retry=True)

    def test_every_applied_task_has_a_non_oracle_schema_and_consistent_domain(self):
        fixtures = list(s.tasks())
        self.assertEqual(len(fixtures), 8)
        for case, schema, check in fixtures:
            with self.subTest(case=case.id):
                s.check_schema(schema)
                self.assertIsNone(s.judge(reply(case.reference[0]), schema, check))
                if case.id.startswith('ruler-rain'):
                    value = json.loads(case.reference[0]); value['total'] += 1
                    self.assertIsNotNone(check(value))

    def test_nested_lists_type_and_value_constraints(self):
        schema = {'type': 'array', 'items': {'type': 'string', 'enum': ['yes', 'no']}, 'minItems': 1}
        s.check_schema(schema)
        self.assertIsNone(s.fits(['yes', 'no'], schema))
        for wrong in (['maybe'], [False], [], {'yes': 'no'}):
            self.assertIsNotNone(s.fits(wrong, schema))

    def test_enum_and_const_are_exact_json_equality_not_the_benchmark_tolerance(self):
        """A number has exact value equality; integer fields still require integer syntax."""
        const = {'type': 'number', 'const': 1.0}
        self.assertIsNone(s.fits(1, const))
        self.assertIsNone(s.fits(1.0, const), 'a number equal to 1 is the same JSON number, whatever its spelling')
        self.assertEqual(s.fits(1.0000000005, const), 'wrong-constant')       # inside qc.same's 1e-9 window
        self.assertEqual(s.fits(0.9999999995, const), 'wrong-constant')
        self.assertEqual(s.fits(True, const), 'wrong-type')                    # a boolean is never a number
        integer, boolean = {'type': 'integer', 'const': 1}, {'type': 'boolean', 'const': True}
        self.assertIsNone(s.fits(1, integer))
        self.assertEqual(s.fits(1.0, integer), 'wrong-type')
        self.assertEqual(s.fits(True, integer), 'wrong-type')
        self.assertIsNone(s.fits(True, boolean))
        self.assertEqual(s.fits(1, boolean), 'wrong-type')
        enum = {'type': 'number', 'enum': [0.5, 2]}
        self.assertIsNone(s.fits(.5, enum))
        self.assertIsNone(s.fits(2.0, enum))
        self.assertEqual(s.fits(.5 + 1e-10, enum), 'not-in-enum')
        self.assertEqual(s.fits(1, enum), 'not-in-enum')
        self.assertEqual(s.fits(True, enum), 'wrong-type')
        self.assertEqual(s.fits(2 + 4e-10, enum), 'not-in-enum')

    def test_validation_preserves_decimal_digits_before_comparing(self):
        for text, schema, reason in (
            ('1.0000000000000001', {'const': 1.0}, 'wrong-constant'),
            ('-1e-500', {'enum': [0, .1]}, 'not-in-enum'),
            ('9007199254740993.0', {'enum': [9007199254740992]}, 'not-in-enum'),
            ('0.10000000000000001', {'maximum': .1}, 'out-of-range'),
            ('0.099999999999999999', {'minimum': .1}, 'out-of-range'),
            ('1.0e-1', {'const': .1}, None),
            ('9007199254740993.0', {'const': 9007199254740993}, None),
            ('1e999999999999999999999999', {'const': 0}, 'bad-json'),
        ):
            with self.subTest(text=text, schema=schema):
                self.assertEqual(s.judge(reply(text), {'type': 'number', **schema}), reason)

    def test_exact_equality_reaches_nested_enum_const_and_array_items(self):
        record = {'type': 'object', 'additionalProperties': False, 'required': ['n', 'on'],
                  'properties': {'n': {'type': 'number'}, 'on': {'type': 'boolean'}}}
        value = {'n': .5, 'on': True}
        for field, constraint, error in (('const', [value], 'wrong-constant'), ('enum', [[value]], 'not-in-enum')):
            schema = {'type': 'array', 'items': record, field: constraint}
            s.check_schema(schema)
            self.assertIsNone(s.fits([value], schema))
            for wrong in ([dict(value, n=.5 + 1e-12)], [dict(value, on=1)], [], [value, value]):
                with self.subTest(field=field, wrong=wrong):
                    self.assertEqual(s.fits(wrong, schema), error)
        pair = {'type': 'array', 'items': {'type': 'number'}, 'const': [1, 0]}
        self.assertIsNone(s.fits([1.0, 0.0], pair))
        for wrong in ([True, 0], [1, False], [0, 1]):
            self.assertEqual(s.fits(wrong, pair), 'wrong-constant')

    def test_schema_refuses_a_const_or_enum_that_is_not_of_its_type(self):
        """The schema is the caller's contract: a constant no reply could match exactly is refused before anything is sent."""
        for node in ({'type': 'integer', 'const': 1.0}, {'type': 'integer', 'enum': [1, 2.0]}, {'type': 'number', 'const': True},
                     {'type': 'boolean', 'enum': [1, 0]}, {'type': 'integer', 'const': True}):
            with self.subTest(schema=node), self.assertRaisesRegex(s.SchemaUnsupported, 'enum or constant'):
                s.check_schema(node)
        # an exact float constant or enumeration for a number type is supported
        for node in ({'type': 'number', 'const': 1.0}, {'type': 'number', 'enum': [0, .5, 2.5]}):
            with self.subTest(schema=node):
                s.check_schema(node)
        self.assertIsNone(s.fits(1, {'type': 'number', 'const': 1.0}))
