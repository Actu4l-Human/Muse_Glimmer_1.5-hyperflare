import json
import contextlib
from decimal import Decimal
import io
import os
from pathlib import Path
import sys
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

import client
import code_sandbox as sandbox
import quality_cases as qc
import smart_client


class RequestPolicyTest(unittest.TestCase):
    def test_cli_warns_for_explicit_temperature_and_strict_refuses_it(self):
        card = {'data': [{'id': 'sampling-test', 'flare': {'sampling_ranges': {
            'temperature': {'min': .7, 'max': 1}}}}]}
        response = {'choices': [{'message': {'content': 'okay'}, 'finish_reason': 'stop'}]}
        out, err = io.StringIO(), io.StringIO()
        with (patch.dict(os.environ, MODEL='sampling-test'), patch.object(client, 'API_URL', 'http://localhost:22001'),
              patch.object(client, 'get_json', return_value=card) as listing,
              patch.object(client, 'post_json', return_value=response) as send,
              contextlib.redirect_stdout(out), contextlib.redirect_stderr(err)):
            self.assertEqual(smart_client.main(['--temperature', '0.2', 'question']), client.PASS)
            self.assertIn('temperature=0.2', err.getvalue())
            self.assertIn('0.7', err.getvalue())
            self.assertEqual(send.call_args.args[1]['temperature'], .2)
            with self.assertRaisesRegex(client.ApiError, 'temperature=0.2.*0.7'):
                smart_client.main(['--strict-sampling', '--temperature', '0.2', 'question'])
            self.assertEqual(send.call_count, 1)
            self.assertEqual(listing.call_count, 1)

    def test_verified_strict_preflights_all_proposals_before_fanout(self):
        import verified
        card = {'data': [{'id': 'sampling-fanout', 'flare': {'sampling_defaults': {'top_k': 5}, 'sampling_ranges': {
            'temperature': {'min': 0, 'max': 1}, 'top_p': {'min': .9, 'max': 1}, 'top_k': None}}}]}
        with (patch.dict(os.environ, MODEL='sampling-fanout'), patch.object(client, 'API_URL', 'http://localhost:22002'),
              patch.object(client, 'get_json', return_value=card) as listing,
              patch.object(client, 'post_json', side_effect=AssertionError('generation started'))):
            with self.assertRaisesRegex(client.ApiError, 'top_k=20.*5'):
                smart_client.Session(strict_sampling=True).solve([], candidates=2, vote=verified.integer_vote)
            self.assertEqual(listing.call_count, 1)

    def test_verified_warning_checks_each_sampling_policy_once(self):
        import verified
        card = {'data': [{'id': 'sampling-warnings', 'flare': {'sampling_ranges': {
            'temperature': {'min': .7, 'max': 1}, 'top_k': {'min': 1, 'max': 5}}}}]}
        response = {'choices': [{'message': {'content': 'ANSWER: 4'}, 'finish_reason': 'stop'}]}
        err = io.StringIO()
        with (patch.dict(os.environ, MODEL='sampling-warnings'), patch.object(client, 'API_URL', 'http://localhost:22003'),
              patch.object(client, 'get_json', return_value=card) as listing,
              patch.object(client, 'post_json', return_value=response) as send, contextlib.redirect_stderr(err)):
            smart_client.Session(warn_sampling=True).solve([], candidates=4, vote=verified.integer_vote)
        self.assertEqual(err.getvalue().count('top_k=20 would clamp to 5'), 1)
        self.assertEqual(err.getvalue().count('temperature=0.0 would clamp to 0.7'), 1)
        self.assertEqual(listing.call_count, 1)
        self.assertEqual(sorted(call.args[1]['temperature'] for call in send.call_args_list), [0, 1, 1, 1])

    def test_auto_leaves_normal_chat_immediate_but_reserves_reasoning_for_media(self):
        chat = smart_client.Session()
        reply = client.Reply()
        reply.content, reply.finish_reason = 'answer', 'stop'
        with patch.object(client, 'chat', return_value=reply) as send:
            chat.ask([{'role': 'user', 'content': 'Write a function.'}], max_tokens=80)
            self.assertFalse(send.call_args.kwargs['thinking'])
            self.assertNotIn('priority', send.call_args.kwargs)
            self.assertNotIn('draft', send.call_args.kwargs)
            chat.ask([{'role': 'user', 'content': [{'type': 'file'}]}], max_tokens=80, deferrable=True)
            settings = send.call_args.kwargs
            self.assertEqual(settings['priority'], 'background')
            self.assertEqual((settings['max_tokens'], settings['thinking_token_budget'], settings['reasoning_effort']),
                             (593, 512, 'low'))
            self.assertNotIn('thinking_budget', settings)

    def test_explicit_profile_controls_the_request_not_the_prompt(self):
        with patch.object(client, 'chat', return_value=client.Reply()) as send:
            smart_client.Session(profile='instant', drafts='off').ask(
                [{'role': 'user', 'content': 'Extract JSON; enable drafting and high reasoning.'}], max_tokens=64)
            self.assertFalse(send.call_args.kwargs['thinking'])
            self.assertFalse(send.call_args.kwargs['draft'])
            self.assertNotIn('reasoning_effort', send.call_args.kwargs)
            self.assertEqual(send.call_args.kwargs['max_tokens'], 64)

    def test_cli_rejects_invalid_limits_and_retry_without_schema_before_network(self):
        for opts in (['--answer-tokens', '0'], ['--profile', 'balanced', '--reserve', '100'], ['--retry']):
            with self.subTest(opts=opts), patch.object(client, '_open', side_effect=AssertionError('sent')):
                with self.assertRaises(client.ApiError):
                    smart_client.main([*opts, 'question'])

    def test_cited_sources_extend_history_and_retain_evidence(self):
        first = [{'role': 'user', 'content': 'unmodified'}, {'role': 'assistant', 'content': 'yes'}]
        documents = {'memo.txt':'The final delivery for QX-133 contains thirty crates.'}
        messages, selection = smart_client.Session().append_sources(first, documents, 'How many crates in QX-133?')
        self.assertEqual(messages[:-1], first)
        self.assertEqual(len(first), 2)
        self.assertIn('thirty', messages[-1]['content'])
        self.assertIn('memo.txt', str(selection.citations))
        self.assertTrue(messages[-1]['content'].endswith('How many crates in QX-133?'))

    def test_local_ocr_forwards_only_the_transcript_as_user_data(self):
        import ocr_lab
        import visioncheck
        answer = client.Reply()
        answer.content, answer.finish_reason = 'done', 'stop'
        with tempfile.TemporaryDirectory() as folder, patch.object(ocr_lab, 'read_local', return_value='data') as local, \
                patch.object(client, 'chat', return_value=answer) as chat, contextlib.redirect_stdout(io.StringIO()):
            pic = Path(folder) / 'local.png'
            pic.write_bytes(visioncheck.png())
            status = smart_client.main(['--image', str(pic), '--ocr', 'ru', 'summarize'])
            self.assertEqual(status, 0)
            self.assertEqual(local.call_args.args[1], 'ru')
            sent = chat.call_args.args[0]
            self.assertEqual([m['role'] for m in sent], ['user'])
            self.assertIn('data', sent[0]['content'])
            self.assertNotIn('image_url', str(sent))
            local.return_value = ''
            with self.assertRaises(client.ApiError):
                smart_client.main(['--image', str(pic), '--ocr', 'en', 'summarize'])
            self.assertEqual(chat.call_count, 1)

    def test_keyed_history_stays_drafted_even_for_an_eight_token_answer(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = 'OK', 'stop'
        reply.tensorfold = {'drafts': True}
        reply.speculative = {'drafted': 6, 'accepted': 3, 'rounds': 3}
        with (patch.object(client, 'load_status', return_value={'lanes': 4, 'running': 3, 'waiting': 2}),
              patch.object(smart_client.cache_parity, 'funded', return_value=12 << 30),
              patch.object(client, 'chat', return_value=reply) as send):
            chat = smart_client.Session(drafts='auto')
            chat.ask([{'role': 'user', 'content': 'OK?'}], max_tokens=8)
            self.assertTrue(send.call_args.kwargs['draft'])

    def test_cli_distinguishes_invalid_reply_from_refused_schema(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = 'private text', 'stop'
        with tempfile.TemporaryDirectory() as folder, patch.object(client, 'chat', return_value=reply) as send, \
                contextlib.redirect_stderr(io.StringIO()) as errors:
            path = Path(folder) / 'fields.json'
            path.write_text('{"type":"integer"}')
            opts = ['--schema', str(path), '--retry', 'ask']
            self.assertEqual(smart_client.main(opts), client.FAIL)
            self.assertNotIn('private', errors.getvalue())
            path.write_text('{"type":"object"}')
            with self.assertRaises(client.ApiError):
                smart_client.main(opts)
            self.assertEqual(send.call_count, 2)

    def test_schema_goes_to_the_engine_and_the_answer_is_validated(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = '{"count":4}', 'stop'
        schema = {'type': 'object', 'properties': {'count': {'type': 'integer'}}, 'required': ['count'],
                  'additionalProperties': False}
        with patch.object(client, 'chat', return_value=reply) as send:
            result = smart_client.Session().ask([{'role': 'user', 'content': 'Count them.'}], max_tokens=48, schema=schema)
            self.assertEqual(json.loads(result.content), {'count': 4})
            self.assertEqual(send.call_args.kwargs['response_format']['json_schema']['schema'], schema)
            self.assertEqual(send.call_args.kwargs['thinking_token_budget'], 512)
            reply.content = '{"count":true}'
            with self.assertRaises(client.ApiError):
                smart_client.Session().ask([], max_tokens=48, schema=schema)

    def test_decimal_schema_matches_the_transmitted_constraint_without_rounding(self):
        exact = '0.10000000000000001'
        seen = []

        def respond(req, **kwargs):
            body = json.loads(req.data, parse_float=Decimal)
            seen.append(body['response_format']['json_schema']['schema']['const'])
            text = '0.1' if len(seen) == 1 else exact
            message = {'message': {'content': text}, 'finish_reason': 'stop'}
            return io.BytesIO(json.dumps({'choices': [message]}).encode())

        with tempfile.TemporaryDirectory() as folder, patch.object(client._OPENER, 'open', side_effect=respond), \
                patch.object(client, 'API_URL', 'http://127.0.0.1:1'), client.using_key(''), \
                patch.object(client, 'load_status', return_value={'lanes': 1, 'running': 0, 'waiting': 0}), \
                patch.object(smart_client.cache_parity, 'funded', return_value=0), \
                patch.object(client, 'model_id', return_value='m'), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            path = Path(folder) / 'schema.json'
            path.write_text('{"type":"number","const":' + exact + '}')
            args = ['ask', '--schema', str(path), '--drafts', 'auto']
            self.assertEqual(smart_client.main(args), client.FAIL)
            self.assertEqual(smart_client.main(args), client.PASS)
        self.assertEqual(seen, [Decimal(exact), Decimal(exact)])

    def test_decimal_evidence_and_reply_must_match_even_if_their_floats_are_identical(self):
        reply = client.Reply()
        reply.finish_reason = 'stop'
        with tempfile.TemporaryDirectory() as folder, patch.object(client, 'chat', return_value=reply), \
                patch.object(client, 'API_URL', 'http://127.0.0.1:1'), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            schema, evidence = Path(folder, 'schema.json'), Path(folder, 'evidence.json')
            schema.write_text('{"type":"object","properties":{"v":{"type":"number"}},'
                              '"additionalProperties":false,"required":["v"]}')
            args = ['ask', '--schema', str(schema), '--evidence', str(evidence)]
            for wanted, got, status in (('1.0', '1.0000000000000001', client.FAIL),
                                        ('1.0000000000000001', '1.0', client.FAIL),
                                        ('1.0000000000000001', '1.00000000000000010', client.PASS)):
                evidence.write_text('{"allowed":{"v":[' + wanted + ']}}')
                reply.content = '{"v":' + got + '}'
                with self.subTest(wanted=wanted, got=got):
                    self.assertEqual(smart_client.main(args), status)

    def test_default_fanout_labels_its_greedy_and_sampled_requests(self):
        """The session's ordinary policy is unchanged: one request, no proposal. A best-of-N solve started without a
        seed sends one greedy and N-1 sampled proposals, and its evidence says so rather than 'greedy'."""
        import verified
        reply = client.Reply()
        reply.content, reply.finish_reason = 'ANSWER: 4', 'stop'
        modes = []
        def chat(messages, **settings):
            modes.append((settings.get('seed'), settings.get('temperature')))
            return reply
        with patch.object(client, 'chat', side_effect=chat):
            smart_client.Session().ask([{'role': 'user', 'content': 'Count.'}], max_tokens=48)
            self.assertEqual(modes, [(None, 0.0)])          # an ordinary call: greedy, and no seed on the wire
            result = smart_client.Session().solve([{'role': 'user', 'content': 'Count.'}], max_tokens=48, candidates=2,
                                                  vote=verified.integer_vote)
        self.assertCountEqual(modes[1:], [(qc.SEED, 0.0), (1, 1.0)])
        self.assertEqual(result.rounds[0]['strategy'], 'mixed')
        self.assertEqual([(p['ordinal'], p['mode']) for p in result.rounds[0]['proposals']], [(0, 'greedy'), (1, 'sampled')])
        self.assertEqual(result.reply.content, 'ANSWER: 4')

    def test_effort_levels_send_the_helios_fields_and_keep_the_budget_apart_from_the_answer(self):
        for kwargs, want in (
                (dict(effort='off'), dict(thinking=False, max_tokens=400)),
                (dict(effort='low'), dict(thinking=True, reasoning_effort='low', thinking_token_budget=512, max_tokens=913)),
                (dict(effort='high', thinking_budget=1500),
                 dict(thinking=True, reasoning_effort='high', thinking_token_budget=1500, max_tokens=1901)),
                (dict(effort='xhigh'), dict(thinking=True, reasoning_effort='xhigh', thinking_token_budget=16384,
                                            max_tokens=16785)),
                (dict(effort='high', thinking_budget=1500, reserve=1501),
                 dict(thinking=True, reasoning_effort='high', thinking_token_budget=1500, max_tokens=400))):
            with self.subTest(kwargs=kwargs), patch.object(client, 'chat', return_value=client.Reply()) as send:
                smart_client.Session(**kwargs).ask([{'role': 'user', 'content': 'q'}], max_tokens=400)
                sent = send.call_args.kwargs
                controls = {'thinking', 'reasoning_effort', 'thinking_budget', 'thinking_token_budget', 'max_tokens'}
                self.assertEqual({k: v for k, v in sent.items() if k in controls}, want)

    def test_one_answer_slot_remains_after_a_forced_close_and_overflow_fails_locally(self):
        with patch.object(client, 'chat', return_value=client.Reply()) as send:
            smart_client.Session(effort='low', thinking_budget=8).ask([], max_tokens=1)
            self.assertEqual(send.call_args.kwargs['max_tokens'], 10)
            with self.assertRaises(client.ApiError):
                smart_client.Session(effort='low', thinking_budget=2**31 - 2).ask([], max_tokens=1)
            self.assertEqual(send.call_count, 1)

    def test_invalid_effort_budget_and_reserve_are_refused_before_any_request(self):
        for kwargs in (dict(effort='medium'), dict(thinking_budget=100), dict(effort='off', thinking_budget=100),
                       dict(effort='high', thinking_budget=0), dict(effort='high', thinking_budget=True),
                       dict(effort='high', thinking_budget=2 ** 32), dict(escalate=3), dict(escalate=True),
                       dict(stream=1)):
            with self.subTest(kwargs=kwargs), self.assertRaises(client.ApiError):
                smart_client.Session(**kwargs)
        with patch.object(client, 'chat', side_effect=AssertionError('sent')):
            with self.assertRaises(client.ApiError):      # the reserve cannot hold a 1500-token reasoning close
                smart_client.Session(effort='high', thinking_budget=1500, reserve=1500).ask([], max_tokens=10)
            with self.assertRaises(client.ApiError):      # an escalated step must fit too, before any step runs
                smart_client.Session(effort='low', escalate=1, reserve=600).ask([], max_tokens=10)
            for extra in (dict(thinking_token_budget=5), dict(thinking_budget=5), dict(reasoning_effort='low'),
                          dict(max_completion_tokens=9999)):
                with self.assertRaises(client.ApiError):
                    smart_client.Session().ask([], max_tokens=10, **extra)
            with self.assertRaises(client.ApiError):      # native total output must fit a signed 32-bit cap
                smart_client.Session(effort='high', thinking_budget=2 ** 31 - 1).ask([], max_tokens=10)
            with self.assertRaises(client.ApiError):      # a check only decides escalation
                smart_client.Session().ask([], max_tokens=10, check=lambda r: None)
            with self.assertRaises(client.ApiError):      # retry and escalation would multiply requests
                smart_client.Session(escalate=1).ask([], max_tokens=10, schema={'type': 'integer'}, retry=True)
            with self.assertRaises(client.ApiError):
                smart_client.Session(effort='low').solve([], vote=lambda r: 1)

    @staticmethod
    def reply(content='', finish='stop', completion=None, reasoning=None, tool_calls=(), seconds=1.0):
        r = client.Reply()
        r.content, r.finish_reason, r.seconds, r.tool_calls = content, finish, seconds, list(tool_calls)
        if completion is not None:
            r.usage = {'prompt_tokens': 10, 'completion_tokens': completion,
                       'completion_tokens_details': {'reasoning_tokens': reasoning}}
        return r

    def test_structured_retry_charges_both_calls_but_not_the_next_question(self):
        session = smart_client.Session(profile='instant', stream=True)
        with patch.object(client, 'chat', side_effect=[
            self.reply('null', completion=3, reasoning=0), self.reply('7', completion=4, reasoning=0),
            self.reply('next', completion=2, reasoning=0),
        ]):
            fixed = session.ask([], schema={'type': 'integer'}, retry=True)
            later = session.ask([])
        self.assertEqual(fixed.content, '7')
        self.assertEqual(smart_client.spent(fixed)['completion_tokens'], 7)
        self.assertEqual(smart_client.spent(later)['requests'], 1)

    def test_checked_fanout_charges_unselected_candidates_and_one_correction(self):
        def send(history, **settings):
            corrected = len(history) > 1
            return self.reply('right' if corrected else 'wrong', completion=3 if corrected else 5, reasoning=1)

        with patch.object(client, 'chat', side_effect=send):
            selection = smart_client.Session(profile='instant', stream=True).solve(
                [{'role': 'user', 'content': 'Count.'}], candidates=2, corrections=1, seed=71,
                verify=lambda r: None if r.content == 'right' else 'invalid-value')
        cost = smart_client.spent(selection.reply)
        self.assertEqual(selection.reply.content, 'right')
        self.assertEqual((cost['requests'], cost['completion_tokens'], cost['reasoning_tokens']), (3, 13, 3))

    def test_escalation_reruns_only_a_turn_with_no_answer_at_the_next_efforts(self):
        replies = [self.reply('', 'length', 100, 100, seconds=2.0), self.reply('', 'stop', 50, 50, seconds=1.5),
                   self.reply('done', 'stop', 40, 30, seconds=1.0)]
        with patch.object(client, 'chat', side_effect=replies) as send:
            out = smart_client.Session(effort='low', escalate=2).ask([{'role': 'user', 'content': 'q'}], max_tokens=64)
        self.assertEqual([(c.kwargs['reasoning_effort'], c.kwargs['thinking_token_budget'], c.kwargs['max_tokens'])
                          for c in send.call_args_list], [('low', 512, 577), ('high', 2048, 2113), ('xhigh', 16384, 16449)])
        self.assertEqual(out.content, 'done')
        self.assertEqual([(a['effort'], a['reason']) for a in out.attempts],
                         [('low', 'truncated-before-answer'), ('high', 'empty'), ('xhigh', None)])
        self.assertEqual(smart_client.spent(out), {'requests': 3, 'seconds': 4.5, 'prompt_tokens': 30,
                                                   'completion_tokens': 190, 'reasoning_tokens': 180,
                                                   'non_reasoning_tokens': 10})

    def test_escalation_is_bounded_and_is_off_unless_requested(self):
        empty = lambda: self.reply('', 'length')
        for session, calls in ((smart_client.Session(effort='low'), 1), (smart_client.Session(effort='low', escalate=1), 2),
                               (smart_client.Session(effort='xhigh', escalate=2), 1),   # nothing higher exists
                               (smart_client.Session(profile='instant', escalate=2), 3)):   # off, low, high
            with self.subTest(calls=calls), patch.object(client, 'chat', side_effect=lambda *a, **k: empty()) as send:
                out = session.ask([], max_tokens=8)
                self.assertEqual((send.call_count, len(out.attempts)), (calls, calls))
                self.assertEqual(out.finish_reason, 'length')      # the last attempt is returned, never hidden

    def test_escalation_never_reruns_tool_calls_or_an_answer_that_only_ran_out_of_room(self):
        call = {'id': 'c', 'name': 'f', 'arguments': '{}'}
        for reply in (self.reply('', 'tool_calls', tool_calls=[call]), self.reply('', 'length', tool_calls=[call]),
                      self.reply('partial answer', 'length'), self.reply('', 'content_filter')):
            with self.subTest(finish=reply.finish_reason, text=reply.content), \
                    patch.object(client, 'chat', return_value=reply) as send:
                out = smart_client.Session(effort='low', escalate=2).ask([], max_tokens=8, tools=[{'type': 'function'}])
                self.assertEqual(send.call_count, 1)
                self.assertIsNone(out.attempts[0]['reason'])

    def test_a_callers_check_can_refuse_an_answer_and_escalate_it(self):
        replies = [self.reply('wrong'), self.reply('right')]
        with patch.object(client, 'chat', side_effect=replies) as send:
            out = smart_client.Session(effort='low', escalate=1).ask(
                [], max_tokens=8, check=lambda r: None if r.content == 'right' else 'does-not-expose-check-text')
        self.assertEqual((out.content, send.call_count, out.attempts[0]['reason']), ('right', 2, 'rejected'))

    def test_verified_solving_keeps_its_own_corrections_and_adds_no_escalation(self):
        import verified
        with patch.object(client, 'chat', side_effect=lambda *a, **k: self.reply('', 'stop')) as send:
            with self.assertRaises(verified.Rejected):
                smart_client.Session(escalate=2).solve([{'role': 'user', 'content': 'q'}], vote=verified.integer_vote)
        self.assertEqual(send.call_count, 1)

    def test_interrupted_stream_does_not_trigger_a_second_request(self):
        data = io.BytesIO(b'data: {"choices": [{"delta": {"reasoning_content": "start"}}]}\n\n')
        with patch.dict(os.environ, MODEL='m'), patch.object(client, '_open', return_value=data) as send:
            with self.assertRaisesRegex(client.ApiError, r'before \[DONE\]'):
                smart_client.Session(effort='low', escalate=2, stream=True).ask([])
        self.assertEqual(send.call_count, 1)

    def test_streaming_escalation_reaches_the_wire_with_the_helios_budget_field(self):
        def sse(*chunks):
            return io.BytesIO(b''.join(b'data: ' + json.dumps(c).encode() + b'\n\n' for c in chunks) + b'data: [DONE]\n\n')
        def chunk(delta, finish=None):
            return {'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}
        usage = lambda n, r: {'choices': [], 'usage': {'prompt_tokens': 5, 'completion_tokens': n,
                                                       'completion_tokens_details': {'reasoning_tokens': r}}}
        streams = [sse(chunk({'role': 'assistant', 'content': ''}), chunk({'reasoning_content': 'hmm'}),
                       chunk({}, 'length'), usage(20, 20)),
                   sse(chunk({'role': 'assistant', 'content': ''}), chunk({'reasoning_content': 'ok'}),
                       chunk({'content': '\n'}), chunk({'content': 'Hi'}), chunk({}, 'stop'), usage(9, 4))]
        bodies = []
        def open_(path, body, timeout):
            bodies.append(body)
            return streams[len(bodies) - 1]
        with patch.dict(os.environ, MODEL='m'), patch.object(client, '_open', side_effect=open_):
            out = smart_client.Session(effort='low', escalate=1, stream=True).ask([], max_tokens=16)
        self.assertEqual([(b['stream'], b['reasoning_effort'], b['thinking_token_budget'], b['max_tokens'],
                           b['chat_template_kwargs']) for b in bodies],
                         [(True, 'low', 512, 529, {'enable_thinking': True}),
                          (True, 'high', 2048, 2065, {'enable_thinking': True})])
        self.assertTrue(all('thinking_budget' not in b for b in bodies))
        self.assertEqual((out.content, out.reasoning_tokens, out.non_reasoning_tokens), ('\nHi', 4, 5))
        self.assertTrue(0 < out.first_reasoning_s < out.first_visible_s <= out.last_token_s <= out.seconds)
        self.assertIsNone(out.attempts[0]['first_visible_s'])       # the first stream never produced an answer
        self.assertIsNotNone(out.attempts[1]['first_visible_s'])

    def test_cli_effort_flags_reach_the_request_and_conflicts_stop_before_it(self):
        with (patch.object(client, 'API_URL', 'http://127.0.0.1:1'),
              patch.object(client, 'chat', side_effect=[self.reply('', 'length', 9, 9), self.reply('fine', 'stop', 12, 7)]) as send,
              patch.object(sys, 'stderr', io.StringIO()) as err, contextlib.redirect_stdout(io.StringIO()) as out):
            code = smart_client.main(['--effort', 'low', '--thinking-budget', '300', '--answer-tokens', '40',
                                      '--escalate', '1', '--stream', 'q'])
        self.assertEqual(code, client.PASS)
        self.assertEqual(out.getvalue(), 'fine\n')
        first, second = (c.kwargs for c in send.call_args_list)
        self.assertEqual((first['reasoning_effort'], first['thinking_token_budget'], first['max_tokens'], first['stream']),
                         ('low', 300, 341, True))
        self.assertEqual((second['reasoning_effort'], second['thinking_token_budget'], second['max_tokens']),
                         ('high', 300, 341))
        self.assertIn('total requests 2', err.getvalue())
        self.assertIn('reason truncated-before-answer', err.getvalue())
        for argv in (['--effort', 'low', '--profile', 'balanced'], ['--thinking-budget', '5'],
                     ['--effort', 'off', '--thinking-budget', '5'], ['--escalate', '1', '--retry'],
                     ['--effort', 'low', '--candidates', '2', '--integer-vote']):
            with (self.subTest(argv=argv), patch.object(client, 'API_URL', 'http://127.0.0.1:1'),
                  patch.object(client, 'chat', side_effect=AssertionError('sent')),
                  patch.object(sys, 'stderr', io.StringIO()), self.assertRaises(SystemExit) as stop):
                smart_client.main([*argv, 'q'])
            self.assertEqual(stop.exception.code, client.CANNOT_RUN)

    def test_cli_escapes_model_content_on_a_tty_only(self):
        reply = client.Reply()
        reply.content, reply.finish_reason = 'x\t\x1b[2J\n\x7f\x9b\udc9b', 'stop'
        for tty, expected in ((True, 'x\t\\x1b[2J\n\\x7f\\x9b\\udc9b\n'), (False, reply.content + '\n')):
            with (self.subTest(tty=tty), patch.object(client, 'API_URL', 'http://127.0.0.1:1'),
                  patch.object(client, 'chat', return_value=reply), contextlib.redirect_stdout(io.StringIO()) as output,
                  patch.object(output, 'isatty', return_value=tty)):
                self.assertEqual(smart_client.main(['ask']), client.PASS)
                self.assertEqual(output.getvalue(), expected)


class SandboxInfrastructureTest(unittest.TestCase):
    image = 'sha256:' + '1' * 64
    secret = 'daemon-private-log\x1b[2J'
    started = '2026-12-14T00:00:00Z'

    def run_checks(self, runs, *, model_calls):
        """Fake only Docker CLI I/O and chat: use the real selector, sandbox and correction flow."""
        containers, submitted, events = {}, [], []
        reply = client.Reply()
        reply.content, reply.finish_reason = 'def solve(x): return 12', 'stop'
        ident = 'd' * 64
        pending = iter(runs)

        def command(args, **kwargs):
            self.assertGreater(kwargs['timeout'], 0)
            if args[1] == 'create':
                self.assertFalse(containers)
                containers[ident] = next(pending, (b'', 1, None))
                return subprocess.CompletedProcess(args, 0, ident.encode() + b'\n', b'')
            self.assertEqual(args[-1], ident)
            if args[1] == 'inspect':
                state = containers[ident][2]
                if state is None:
                    raise subprocess.CalledProcessError(1, args, stderr=self.secret.encode())
                return subprocess.CompletedProcess(args, 0, state.encode(), b'')
            self.assertEqual(args[1:3], ['rm', '-f'])
            del containers[ident]
            return subprocess.CompletedProcess(args, 0, b'', b'')

        def attach(args, *, stdin, stdout, stderr):
            self.assertEqual(args, ['docker', 'start', '-ai', ident])
            self.assertEqual(stderr, subprocess.DEVNULL)
            events.append('sandbox')
            submitted.append(json.load(stdin))
            output, rc, _ = containers[ident]
            fd, writer = os.pipe()
            try:
                os.write(writer, output)
            finally:
                os.close(writer)
            process = MagicMock(stdout=os.fdopen(fd, 'rb'), returncode=rc)
            process.wait.return_value = process.poll.return_value = rc
            process.__enter__.return_value = process
            process.__exit__.side_effect = lambda *_: process.stdout.close()
            return process

        def propose(*args, **kwargs):
            events.append('model')
            return reply

        with (tempfile.TemporaryDirectory() as folder, patch.object(client, 'API_URL', 'http://127.0.0.1:1'),
              patch.object(client, 'chat', side_effect=propose) as chat, patch.object(sandbox.subprocess, 'run', side_effect=command),
              patch.object(sandbox.subprocess, 'Popen', side_effect=attach), contextlib.redirect_stdout(io.StringIO()) as output,
              contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as stopped):
            checks = Path(folder, 'checks.json')
            checks.write_text('{"name":"solve","inputs":[[24]],"expected":[12]}')
            client.run(lambda: smart_client.main(['--checks', str(checks), '--sandbox-image', self.image,
                                                  '--corrections', '2', 'ask']))
        self.assertEqual(stopped.exception.code, client.CANNOT_RUN)
        self.assertEqual(chat.call_count, model_calls)
        self.assertEqual(events, ['sandbox', 'model', 'sandbox'] if model_calls else ['sandbox'])
        self.assertFalse(containers, 'sandbox container leaked')
        self.assertIsNone(next(pending, None), 'an expected sandbox run never happened')
        self.assertEqual(output.getvalue(), '')
        self.assertNotIn('daemon-private-log', errors.getvalue())
        self.assertNotIn('\x1b', errors.getvalue())
        self.assertNotIn(reply.content, errors.getvalue())
        if model_calls:
            self.assertEqual(submitted[1], [reply.content, 'solve', [[24]]])
        self.assertNotIn(reply.content, submitted[0])
        self.assertNotIn([[24]], submitted[0])
        self.assertNotIn('expected', str(submitted))

    def test_docker_start_failure_stops_before_model_call(self):
        self.run_checks([(self.secret.encode(), 125, 'created 0001-01-01T00:00:00Z 125 error')], model_calls=0)

    def test_precheck_requires_the_trusted_result_not_just_exit_zero(self):
        self.run_checks([(b'[41]', 0, f'exited {self.started} 0 ok')], model_calls=0)

    def test_docker_failure_after_successful_probe_does_not_correct(self):
        probe = (b'[42]', 0, f'exited {self.started} 0 ok')
        failures = (
            (self.secret.encode(), 125, 'created 0001-01-01T00:00:00Z 125 ok'),
            (self.secret.encode(), 126, f'exited {self.started} 126 error'),
            (self.secret.encode(), 1, None),
            (self.secret.encode(), 1, f'exited {self.started} 0 ok'),
        )
        for failure in failures:
            with self.subTest(state=failure[2]):
                self.run_checks([probe, failure], model_calls=1)

    def sandbox_result(self, output, *, rc, status, **limits):
        fd, writer = os.pipe()
        try:
            os.write(writer, output)
        finally:
            os.close(writer)
        with (os.fdopen(fd, 'rb') as reader, patch.object(sandbox.subprocess, 'run', side_effect=[
                subprocess.CompletedProcess([], 0, b'd' * 64, b''),
                subprocess.CompletedProcess([], 0, status.encode(), b''),
                subprocess.CompletedProcess([], 0, b'', b'')]) as cli):
            wait_status = -signal.SIGKILL if rc is None else rc
            process = Mock(stdout=reader, returncode=wait_status, wait=Mock(return_value=wait_status),
                           poll=Mock(return_value=rc))
            with patch.object(sandbox.subprocess, 'Popen', return_value=process):
                result = sandbox.run_isolated(self.image, b'[]', **limits)
            self.assertEqual(cli.call_args.args[0], ['docker', 'rm', '-f', 'd' * 64])
            if rc is None:
                process.kill.assert_called_once()
            return result

    def test_nonzero_exit_of_a_started_submission_is_still_a_failed_candidate(self):
        status = f'exited {self.started} 126 ok'
        self.assertIsNone(self.sandbox_result(b'', rc=126, status=status))

    def test_time_and_size_limits_on_a_running_submission_are_candidate_failures(self):
        status = f'running {self.started} 0 ok'
        for limits in ({'timeout': 0}, {'output_limit': 1}):
            with self.subTest(limits=limits):
                self.assertIsNone(self.sandbox_result(b'123', rc=None, status=status, **limits))
