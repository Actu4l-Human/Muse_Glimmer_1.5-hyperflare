import json
import unittest

import benchmark
from schema_suite import CASES, grade, prime, run


TASKS = {case.name: case for case in CASES}


def reply(content, *, finish='stop', tool_calls=(), cached=0, wall_s=2.):
    return {'content': content, 'finish': finish, 'tool_calls': tool_calls, 'cached': cached,
            'n': 10, 'prompt': 64, 'wall_s': wall_s}


class SchemaSuiteTests(unittest.TestCase):
    def test_invalid_responses_are_not_counted_as_valid_value_misses(self):
        task = TASKS['station-original']
        valid = '{"station":"Kestrel","count":4,"ready":false}'
        for content, finish, calls, error in (
            ('{"station":"Kestrel","count":4,"count":4,"ready":false}', 'stop', (), 'duplicate_key'),
            (valid + ' followed by commentary', 'stop', (), 'malformed_json'),
            (valid.replace('4', 'NaN'), 'stop', (), 'malformed_json'),
            ('[' + valid + ']', 'stop', (), 'not_object'),
            (valid, 'length', (), 'bad_finish'),
            (valid, 'stop', ({'function': {'arguments': 'private-tool-arguments'}},), 'tool_calls'),
        ):
            with self.subTest(error=error, content=content):
                result = grade(task, reply(content, finish=finish, tool_calls=calls))
                self.assertFalse(result['schema_valid'])
                self.assertFalse(result['exact'])
                self.assertEqual(result['errors'], [error])
                self.assertNotIn('private-tool-arguments', json.dumps(result))

    def test_field_failures_separate_wrong_types_missing_fields_and_exact_values(self):
        task = TASKS['coldroom-reading']
        for content, errors, fields, extra in (
            ('{"reading":{"cleared":false,"degrees_c":-6},"bay":"north"}', [], {}, 0),
            ('{"bay":"North","reading":{"degrees_c":-6,"cleared":false}}', [], {'bay': 'value_mismatch'}, 0),
            ('{"bay":"north","reading":{"degrees_c":-6.0,"cleared":0}}',
             ['wrong_type'], {'reading.degrees_c': 'wrong_type', 'reading.cleared': 'wrong_type'}, 0),
            ('{"bay":"north","reading":{"degrees_c":true,"private-field":false}}',
             ['missing_field', 'wrong_type', 'unexpected_field'],
             {'reading.degrees_c': 'wrong_type', 'reading.cleared': 'missing_field'}, 1),
            ('{"bay":"north","reading":{"degrees_c":-6,"cleared":false,"cleared":false}}',
             ['duplicate_key'], {}, 0),
        ):
            with self.subTest(content=content):
                result = grade(task, reply(content))
                self.assertEqual(result['schema_valid'], not errors)
                self.assertEqual(result['exact'], not (errors or fields))
                self.assertEqual(result['errors'], errors)
                self.assertEqual(result['field_failures'], fields)
                self.assertEqual(result['unexpected_fields'], extra)
                self.assertNotIn('private-field', json.dumps(result))

    def test_array_values_keep_order_and_repeats_but_require_typed_elements(self):
        task = TASKS['ordered-picklist']
        for labels, valid, error in ((['mx-2', 'mx-2', 'Q1'], True, None),
                                     (['Q1', 'mx-2', 'mx-2'], True, 'value_mismatch'),
                                     (['mx-2', 'Q1'], True, 'value_mismatch'),
                                     (['mx-2', True, 'Q1'], False, 'wrong_type')):
            with self.subTest(labels=labels):
                result = grade(task, reply(json.dumps({'pick_list': labels, 'picks': 3})))
                self.assertEqual(result['schema_valid'], valid)
                self.assertEqual(result['exact'], error is None)
                self.assertEqual(result['field_failures'].get('pick_list'), error)

    def test_independent_priming_and_same_seed_pairs_split_cache_failures_from_quality(self):
        args = benchmark.options(['--receipt', 'unused.json', '--reps', '2', '--seed', '20'])
        by_prompt = {case.prompt: case for case in CASES}

        class LocalCache:
            def __init__(self):
                self.namespaces = {}
                self.calls = []

            def chat(self, messages, *, seed, cache_salt, response_format, **_):
                task = by_prompt[messages[0]['content']]
                fmt = response_format['json_schema']
                signature = (task.name, fmt)
                previous = self.namespaces.setdefault(cache_salt, signature)
                if previous != signature:
                    raise AssertionError('cache salt crossed case boundary')
                reuse = any(salt == cache_salt for _, _, salt in self.calls)
                self.calls.append((task.name, seed, cache_salt))
                if task.name == 'station-original' and reuse and seed == 20:
                    content = json.dumps(task.answer | {'station': 'private-reply-value'})
                else:
                    content = json.dumps(task.answer)
                cached = 24 if reuse else 0
                if task.name == 'station-original' and not reuse and seed == 21:
                    cached = None
                return reply(content, cached=cached, wall_s=1. if reuse else 2.)

        client = LocalCache()
        state = prime(client, args)
        primed = {name: salt for name, _, salt in client.calls}
        self.assertEqual({seed for _, seed, _ in client.calls}, {22})
        self.assertEqual(len(set(primed.values())), len(TASKS))

        perf, grading = run(client, args, state)
        self.assertEqual(len(perf['excluded_prime']['requests']), len(TASKS))
        for name, salt in primed.items():
            self.assertEqual([(seed, cache_salt == salt) for case, seed, cache_salt in client.calls if case == name],
                             [(22, True), (20, False), (20, True), (21, True), (21, False)])
        fresh_salts = [salt for name, _, salt in client.calls if salt != primed[name]]
        self.assertEqual(len(set(fresh_salts)), len(TASKS) * args.reps)
        counts = grading['counts']
        self.assertEqual((counts['schema_valid'], counts['exact'], counts['cache_observed'], counts['total']),
                         (4 * len(TASKS), 4 * len(TASKS) - 1, 4 * len(TASKS) - 1, 4 * len(TASKS)))
        reused = grading['by_case']['station-original']['reuse']
        self.assertEqual(reused['valid_nonexact'], 1)
        self.assertEqual(reused['field_failures'], {'station': {'value_mismatch': 1}})
        observed, unknown = [pair for pair in perf['pairs'] if pair['case'] == 'station-original']
        self.assertEqual((observed['rep'], observed['seed'], observed['reuse_minus_fresh']['wall_s']), (1, 20, -1.))
        self.assertFalse(unknown['cache_observed'])
        self.assertEqual(unknown['reuse_minus_fresh'], {})
        timing = perf['by_case']['station-original']
        self.assertEqual(timing['phases']['fresh']['wall_s'], {'samples': 2, 'p50': 2., 'p95': 2.})
        self.assertEqual(timing['pair_deltas']['reuse_minus_fresh']['wall_s'], {'samples': 1, 'p50': -1., 'p95': -1.})
        receipt = json.dumps((perf, grading), allow_nan=False)
        self.assertNotIn('private-reply-value', receipt)
        self.assertNotIn('Kestrel', receipt)
        for salt in (*primed.values(), *fresh_salts):
            self.assertNotIn(salt, receipt)


if __name__ == '__main__':
    unittest.main()
