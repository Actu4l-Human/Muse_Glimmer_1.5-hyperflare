from unittest.mock import patch
import json
import unittest

import client
import quality_lab as lab
import request_policy as rp
import smart_client
import verified


class WorkflowTests(unittest.TestCase):
    def test_second_router_detects_work_not_case_ids(self):
        def profile(prompt, tools=None, policy='auto-v2'):
            return rp.resolve(policy, [{'role': 'user', 'content': prompt}], tools=tools)
        for text in ('Repair two modules across src/worker.py and src/store.py.',
                     'Исправьте ошибку в нескольких файлах.', 'How many permutations of the integers are possible?',
                     'Solve the polynomial $x^4 - 5x^2 + 4=0$.'):
            self.assertEqual(profile(text), 'balanced', text)
        self.assertEqual(profile('What is the weather?', [{}]), 'instant')
        self.assertEqual(profile('First search the city and then book the cheapest flight.', [{}, {}]), 'balanced')
        self.assertEqual(profile('Implement a sorting function.'), 'instant')
        self.assertEqual(profile('Please summarize this log: math500-test-12, heldout-ru, gsm8k.'), 'instant')
        self.assertEqual(profile('How many permutations are possible?', policy='auto'), 'instant')
        self.assertEqual(profile('Extract JSON.', policy='instant'), 'instant')

    def test_independent_allowances_are_not_doubled(self):
        for profile, cap in [('instant', 0), ('light', 128), ('standard', 256), ('balanced', 512),
                             ('extended', 1024), ('reasoning', 2048)]:
            with self.subTest(profile=profile):
                self.assertEqual(lab.options(profile, 7, 37, reserve=2050)['max_tokens'], 37)
                self.assertEqual(lab.options(profile, None, 37)['max_tokens'], cap + 38 if cap else 37)
                if cap:
                    with self.assertRaises(ValueError):
                        rp.reasoning(profile, 37, reserve=cap)

    def test_schema_domain_escalation_rechecks_both_types_and_totals(self):
        def reply(text):
            r = client.Reply()
            r.finish_reason, r.content = 'stop', text
            return r
        check = verified.record_check({'name': ['Stone']}, {'count': [1, 3]})
        self.assertIsNotNone(check({'name':'Glass', 'count':4}))
        self.assertIsNotNone(check({'name':'Stone', 'count':True}))
        schema = {'type':'object','properties':{'name':{'type':'string'},'count':{'type':'integer'}},
                  'additionalProperties':False,'required':['name','count']}
        chat = smart_client.Session(profile='adaptive')
        with patch.object(client, 'chat', side_effect=[reply('{"count":5,"name":"Stone"}'),
                  reply('{"count":4,"name":"Stone"}')]) as call:
            result = chat.solve([{'role':'user','content':'Compute the count as JSON'}], schema=schema,
                                validate=check, corrections=1, max_tokens=128)
        self.assertEqual(json.loads(result.reply.content)['count'], 4)
        self.assertGreater(call.call_args_list[1].kwargs['thinking_token_budget'],
                           call.call_args_list[0].kwargs['thinking_token_budget'])
        self.assertIn('sum-mismatch',call.call_args_list[1].args[0][-1]['content'])
        self.assertNotIn('"count":4',str(call.call_args_list[1].args))

    def test_tool_argument_retry_never_executes_or_injects_bad_tool(self):
        tools = [{'type':'function','function':{'name':'schedule','parameters':{
            'type':'object','additionalProperties':False,'properties':{'day':{'type':'integer'}},'required':['day']}}}]
        replies = []
        for value in (True, 4):
            r = client.Reply();r.finish_reason = 'tool_calls'
            r.tool_calls = [{'id':'abc','name':'schedule','arguments':json.dumps({'day':value})}]
            replies.append(r)
        with patch.object(client,'chat',side_effect=replies) as send:
            result = smart_client.Session(profile='auto-v2').solve([{'role':'user','content':'schedule day four'}],
                      tools=tools, corrections=1)
        self.assertEqual(json.loads(result.reply.tool_calls[0]['arguments']), {'day':4})
        self.assertNotIn('abc', str(send.call_args.args))
        self.assertEqual(send.call_count, 2)
