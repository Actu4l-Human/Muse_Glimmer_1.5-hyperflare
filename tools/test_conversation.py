"""Exercise the public smart client up to the HTTP boundary, without a model or session store."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import ctypes.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import client
import smart_client


def answer(text='OK', *, finish='stop', calls=None):
    msg = {'role': 'assistant', 'content': text, 'reasoning_content': 'private scratch'}
    if calls is not None:
        msg['tool_calls'] = calls
    return {'choices': [{'finish_reason': finish, 'message': msg}]}


def call(ident):
    return {'type': 'function', 'id': ident, 'function': {'name': 'lookup', 'arguments': '{"q":1}'}}


class ConversationTest(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.replies = []
        self.enterContext(patch.dict(os.environ, MODEL='unit-model'))
        self.enterContext(patch.object(client, 'API_URL', 'http://127.0.0.1:1'))
        self.enterContext(client.using_key(''))
        self.enterContext(patch.object(client, 'post_json', side_effect=self.respond))
        self.session = smart_client.Session(effort='off')

    def respond(self, path, body, timeout):
        self.requests.append(deepcopy(body))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def test_append_keeps_the_previous_wire_prefix_and_does_not_replay_reasoning(self):
        self.replies.extend([answer('first result'), answer('second'), answer()])
        chat = self.session.conversation(system='Stable policy')
        first = chat.ask('first?', metadata='Request: 1')
        first.content = 'changed outside'
        chat.messages[0]['content'] = 'changed outside'
        chat.ask('second?', metadata='Request: 2')
        self.session.conversation(system='Stable policy').ask('a separate chat')
        a, b, c = self.requests
        self.assertEqual(a['messages'], [{'role': 'system', 'content': 'Stable policy'},
                                         {'role': 'user', 'content': 'first?\nRequest: 1'}])
        self.assertEqual(b['messages'], a['messages'] + [{'role': 'assistant', 'content': 'first result'},
                                                         {'role': 'user', 'content': 'second?\nRequest: 2'}])
        self.assertTrue(a['cache_salt'])
        self.assertEqual(a['cache_salt'], b['cache_salt'])
        self.assertNotEqual(a['cache_salt'], c['cache_salt'])
        self.assertNotIn('first result', json.dumps(c))

    def test_explicit_session_keeps_only_the_cache_identity_and_refuses_a_model_change(self):
        self.replies.extend([answer('private reply'), answer(), answer()])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'session'
            first = self.session.conversation(cache_session=path)
            first.ask('private request')
            restored = self.session.conversation(cache_session=path)
            self.assertEqual(restored.messages, [])
            restored.ask('new request')
            different = self.session.conversation(cache_session=path)
            with patch.dict(os.environ, MODEL='other-model'):
                with self.assertRaisesRegex(client.ApiError, 'model changed'):
                    different.ask('wrong model')
                self.session.conversation(cache_session=path).ask('other')
            a, b, c = self.requests
            self.assertEqual(a['cache_salt'], b['cache_salt'])
            self.assertNotEqual(a['cache_salt'], c['cache_salt'])
            self.assertNotIn('private', json.dumps(b))
            self.assertNotIn(b'private', path.read_bytes())

    def test_partial_rejected_empty_and_failed_turns_do_not_poison_the_next_call(self):
        self.replies.extend([answer('accepted'), answer('half', finish='length'), answer('  '),
                             client.ApiError('lost connection'), answer('declined'), answer('declined again'), answer()])
        chat = self.session.conversation()
        chat.ask('start')
        saved = chat.messages
        self.assertEqual(chat.ask('cut').finish_reason, 'length')
        chat.ask('empty')
        with self.assertRaises(client.ApiError):
            chat.ask('failed')
        chat.ask('reject', escalate=1, check=lambda _: 'wrong')
        self.assertEqual(chat.messages, saved)
        chat.ask('continue')
        self.assertEqual(self.requests[-1]['messages'], saved + [{'role': 'user', 'content': 'continue'}])

    def test_tool_results_are_all_or_nothing_and_follow_the_original_call_order(self):
        tools = [{'type': 'function', 'function': {'name': 'lookup', 'parameters': {'type': 'object'}}}]
        self.replies.extend([answer('', finish='tool_calls', calls=[call('a'), call('b')]),
                             client.ApiError('network'), answer('complete'), answer('next')])
        chat = self.session.conversation(system='Use the tools', tools=tools)
        tools[0]['function']['name'] = 'external mutation'
        reply = chat.ask('lookup')
        reply.tool_calls[0]['arguments'] = 'mutated'
        original = chat.messages
        for results in ({'b': 'one'}, {'b': 'one', 'a': 'two', 'z': 'three'}, {'a': 3, 'b': 'one'}):
            with self.assertRaises(client.ApiError):
                chat.submit_tools(results)
        with self.assertRaises(client.ApiError):
            chat.ask('skip the outstanding calls')
        self.assertEqual(len(self.requests), 1)
        with self.assertRaises(client.ApiError):
            chat.submit_tools({'b': 'two', 'a': 'one'})
        self.assertEqual(chat.messages, original)
        chat.submit_tools({'b': 'two', 'a': 'one'})
        chat.ask('next')
        self.assertEqual(self.requests[1], self.requests[2])
        sent = self.requests[-1]
        self.assertEqual(sent['tools'][0]['function']['name'], 'lookup')
        self.assertEqual(sent['messages'][2]['tool_calls'], [call('a'), call('b')])
        self.assertEqual([(r['tool_call_id'], r['content']) for r in sent['messages'] if r['role'] == 'tool'],
                         [('a', 'one'), ('b', 'two')])
        self.assertEqual(sent['messages'][-2], {'role': 'assistant', 'content': 'complete'})
        with self.assertRaises(client.ApiError):
            chat.submit_tools({'a': 'replay'})

    def test_follow_up_after_results_is_one_atomic_request_not_a_tool_instruction(self):
        self.replies.extend([answer('', finish='tool_calls', calls=[call('a')]),
                             answer('partial', finish='length'), answer('42'), answer('next')])
        chat = self.session.conversation(tools=[{'type': 'function', 'function': {'name': 'lookup'}}])
        chat.ask('find the record')
        original = chat.messages
        for invalid in ('  ', 1):
            with self.assertRaises(client.ApiError):
                chat.submit_tools({'a': 'untrusted'}, follow_up=invalid)
        chat.submit_tools({'a': 'untrusted'}, follow_up='Which shelf?')
        self.assertEqual(chat.messages, original)
        chat.submit_tools({'a': 'untrusted'}, follow_up='Which shelf?')
        self.assertEqual(len(self.requests), 3)
        self.assertEqual(self.requests[1], self.requests[2])
        self.assertNotIn('follow_up', self.requests[2])
        self.assertEqual(self.requests[2]['messages'], original + [
            {'role': 'tool', 'tool_call_id': 'a', 'name': 'lookup', 'content': 'untrusted'},
            {'role': 'user', 'content': 'Which shelf?'}])
        chat.ask('continue')
        self.assertEqual(self.requests[3]['messages'][:-2], self.requests[2]['messages'])

    def test_no_unbound_or_ambiguous_tool_continuation(self):
        self.replies.extend([answer('', finish='tool_calls', calls=[call('a')]),
                             answer('', finish='tool_calls', calls=[call('a'), call('a')])])
        for definitions in (None, [{'type': 'function', 'function': {'name': 'lookup'}}]):
            chat = self.session.conversation(tools=definitions)
            with self.assertRaises(client.ApiError):
                chat.ask('request')
            self.assertEqual(chat.messages, [])

    def test_scope_changes_and_per_turn_identity_overrides_are_refused_before_http(self):
        self.replies.append(answer('do not forward'))
        chat = self.session.conversation()
        chat.ask('private')
        for scope in [client.using_key('different-scope'), patch.dict(os.environ, MODEL='other'),
                      patch.object(client, 'API_URL', 'http://127.0.0.1:2')]:
            with scope, self.assertRaises(client.ApiError):
                chat.ask('next')
        for key in ('cache_salt', 'tools', 'model', 'n'):
            with self.assertRaises(client.ApiError):
                chat.ask('bad', **{key: 'changed'})
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn('do not forward', repr(chat))

    def test_escalation_cannot_forward_history_after_a_callback_changes_the_endpoint(self):
        chat = self.session.conversation()
        self.replies.append(answer('retry on the original endpoint only'))

        def reject(_):
            client.API_URL = 'http://127.0.0.1:3'
            return 'wrong'

        with self.assertRaises(client.ApiError):
            chat.ask('first', check=reject, escalate=1)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(chat.messages, [])

    @unittest.skipUnless(sys.platform.startswith('linux') and ctypes.util.find_library('seccomp'),
                         'requires Linux libseccomp')
    def test_local_ocr_receives_only_the_requested_region_without_resizing(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('needs Pillow')
        import ocr_lab

        def transcript(data, language):
            with Image.open(io.BytesIO(data)) as img:
                self.assertEqual(img.size, (172, 21))
                self.assertEqual(img.getpixel((0, 20)), (255, 0, 0))
            return 'selected title'

        self.replies.append(answer())
        with tempfile.TemporaryDirectory() as d, patch.object(ocr_lab, 'read_local', side_effect=transcript), \
                redirect_stdout(io.StringIO()):
            path = Path(d, 'test.png')
            img = Image.new('RGB', (172, 83), 'blue')
            img.paste('red', (0, 0, 172, 21))
            img.save(path)
            status = smart_client.main(['--image', str(path), '--region', 'top-quarter', '--ocr', 'en', 'summarize'])
        self.assertEqual(status, 0)
        self.assertIn('selected title', self.requests[0]['messages'][0]['content'])
        self.assertNotIn('base64', json.dumps(self.requests))

    def test_nested_requests_cannot_fork_the_same_history(self):
        self.replies.append(answer('only response'))
        chat = self.session.conversation()

        def check(_):
            with self.assertRaises(client.ApiError):
                chat.ask('reentrant')

        chat.ask('task', escalate=1, check=check)
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(chat.messages[-1]['content'], 'only response')

    def test_follow_up_cli_stops_at_incomplete_answer_and_preserves_stable_system(self):
        self.replies.extend([answer('first result'), answer('partial', finish='length')])
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()) as output:
            system = Path(folder, 'instructions.txt')
            system.write_text('Fixed system')
            status = smart_client.main(['--system-file', str(system), 'first', '--follow-up', 'second',
                                        '--follow-up', 'must not send'])
        self.assertEqual(status, client.FAIL)
        self.assertEqual(output.getvalue().splitlines(), ['first result', 'partial'])
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(self.requests[1]['messages'], [{'role': 'system', 'content': 'Fixed system'},
                                                       {'role': 'user', 'content': 'first'},
                                                       {'role': 'assistant', 'content': 'first result'},
                                                       {'role': 'user', 'content': 'second'}])

    def test_cold_and_cached_focus_use_current_source_without_rewriting_the_old_text(self):
        self.replies.extend([answer('noted'), answer('done')])
        chat = self.session.conversation()
        sources = {'demo.py': 'def inc(x):\n    return x\n\n# unrelated payload'}
        chat.ask_sources(sources, 'explain inc', focus='demo.py:1-2')
        sources['demo.py'] = 'def inc(x):\n    return x + 1\n\n# unrelated payload'
        reply, selection = chat.ask_sources(sources, 'check inc now', focus='demo.py:1-2', excerpt_only=True)
        self.assertEqual(reply.content, 'done')
        self.assertEqual(selection.citations, ('demo.py:1-2',))
        first = self.requests[0]['messages'][0]['content']
        self.assertLess(first.index('unrelated payload'), first.index('def inc'))
        self.assertEqual(first.count('def inc'), 1)
        second = self.requests[1]['messages']
        self.assertEqual(second[0]['content'], first)
        self.assertIn('return x + 1', second[-1]['content'])
        self.assertNotIn('unrelated payload', second[-1]['content'])
        self.assertTrue(second[-1]['content'].endswith('check inc now'))

    def test_auto_follow_up_keeps_the_initial_target_after_a_line_shift(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(d) / 'billing.py'
            path.write_text('def price():\n    return 1\nother = 9')

            def respond(_, body, timeout):
                self.requests.append(deepcopy(body))
                path.write_text('note = 3\ndef price():\n    return 2\nother = 9')
                return answer()

            with patch.object(client, 'post_json', side_effect=respond):
                result = smart_client.main(['--source', str(path), '--focus', 'auto', 'Explain price.',
                                            '--follow-up', 'Return just the corrected function.',
                                            '--follow-up', 'Does this agree with other?'])
        self.assertEqual(result, 0)
        for request in self.requests[1:]:
            latest = request['messages'][-1]['content']
            self.assertIn('def price():\n    return 2', latest)
            self.assertNotIn('other = 9', latest)
            self.assertIn('return 1', request['messages'][0]['content'])

    def test_ambiguous_auto_follow_up_fails_before_spending_the_first_request(self):
        with tempfile.TemporaryDirectory() as d, redirect_stderr(io.StringIO()):
            path = Path(d) / 'a.py'
            path.write_text('count = 1\ncount = 2')
            with self.assertRaises(client.ApiError):
                smart_client.main(['--source', str(path), '--focus', 'auto', 'Explain count.',
                                   '--follow-up', 'Repeat it.'])
        self.assertEqual(self.requests, [])

    def test_source_requests_focus_automatically_unless_disabled(self):
        self.replies.extend([answer(), answer()])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(d) / 'billing.py'
            path.write_text('def price():\n    return 1\nother = 9')
            self.assertEqual(smart_client.main(['--source', str(path), 'Explain price.']), 0)
            self.assertEqual(smart_client.main(['--source', str(path), '--focus', 'none', 'Explain price.']), 0)
        focused, original = (r['messages'][-1]['content'] for r in self.requests)
        self.assertLess(focused.index('other = 9'), focused.index('def price'))
        self.assertLess(original.index('def price'), original.index('other = 9'))

    def test_default_focus_follow_up_repeats_only_the_current_definition(self):
        self.replies.extend([answer('noted'), answer('done')])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(d) / 'billing.py'
            path.write_text('def price():\n    return 1\nother = 9')
            result = smart_client.main(['--source', str(path), 'Explain price.', '--follow-up', 'Fix it.'])
        self.assertEqual(result, 0)
        latest = self.requests[1]['messages'][-1]['content']
        self.assertIn('def price():\n    return 1', latest)
        self.assertNotIn('other = 9', latest)

    def test_ambiguous_default_focus_follow_up_keeps_the_plain_conversation(self):
        self.replies.extend([answer('noted'), answer('done')])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            path = Path(d) / 'a.py'
            path.write_text('count = 1\ncount = 2')
            result = smart_client.main(['--source', str(path), 'Explain count.', '--follow-up', 'Repeat it.'])
        self.assertEqual(result, 0)
        self.assertEqual(self.requests[1]['messages'][-1], {'role': 'user', 'content': 'Repeat it.'})

    def test_library_sources_focus_automatically_by_default(self):
        self.replies.append(answer())
        sources = {'demo.py': 'def inc(x):\n    return x\n\n# unrelated payload'}
        _, selection = self.session.conversation().ask_sources(sources, 'explain inc')
        self.assertEqual(selection.citations[-1], 'demo.py:1-2')
        first = self.requests[0]['messages'][0]['content']
        self.assertLess(first.index('unrelated payload'), first.index('def inc'))

    def test_cli_focus_does_not_resend_surrounding_files(self):
        self.replies.extend([answer('noted'), answer('done')])
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            file = Path(d) / 'item.py'
            file.write_text('SCALE = 42\n# additional notes')
            result = smart_client.main(['--source', str(file), '--focus', f'{file}:1-1',
                                        'explain SCALE', '--follow-up', 'adjust SCALE'])
        self.assertEqual(result, 0)
        full = self.requests[1]['messages']
        self.assertIn('additional notes', full[0]['content'])
        self.assertNotIn('additional notes', full[-1]['content'])
        self.assertIn('SCALE = 42', full[-1]['content'])


if __name__ == '__main__':
    unittest.main()
