import http.client
import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch

from glimmer_client import CHAT, Client, ClientError, safe_row
from glimmer_receipts import write_receipt
from study_service import service


class Response(io.BytesIO):
    status = 200


def model_card():
    return {'data': [{'id': 'muse-alias', 'flare': {
        'sampling_ranges': {'temperature': None, 'top_p': {'min': .949999988079071, 'max': 1.0}},
        'sampling_defaults': {'temperature': 1, 'top_k': 64},
    }}]}


def frame(delta, finish=None):
    return {'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}


def usage():
    return {'choices': [], 'usage': {'completion_tokens': 13, 'prompt_tokens': 700,
                                    'completion_tokens_details': {'reasoning_tokens': 4},
                                    'prompt_tokens_details': {'cached_tokens': 128}},
            'timings': {'prompt_ms': 3000, 'predicted_ms': 750, 'draft_n': 9, 'draft_n_accepted': 6}}


def sse(*frames, done=True):
    return (b': proxy keepalive\r\n\r\n' + b''.join(b'data: ' + json.dumps(item).encode() + b'\r\n\r\n'
                                                     for item in frames)
            + (b'data: [DONE]\r\n\r\n' if done else b''))


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {'SERVED_NAME': 'muse-alias', 'PORT': '9914',
                                           'FLARE_API_KEY_FILE': '/not-read-by-test'}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        key = patch.object(service, 'read_key', return_value='local-test-key')
        self.key = key.start()
        self.addCleanup(key.stop)
        transport = patch.object(http.client, 'HTTPConnection')
        self.transport = transport.start()
        self.addCleanup(transport.stop)
        self.connection = self.transport.return_value

    def replies(self, *items):
        self.connection.getresponse.side_effect = [Response(item if isinstance(item, bytes) else json.dumps(item).encode())
                                                   for item in items]

    def test_chat_separates_phases_and_reassembles_tool_arguments(self):
        self.replies(model_card(), sse(
            frame({'role': 'assistant', 'content': ''}), frame({'reasoning_content': 'never retain'}),
            frame({'tool_calls': [{'index': 0, 'id': 'call_one', 'type': 'function',
                                   'function': {'name': 'lookup', 'arguments': '{"query":'}}]}),
            frame({'tool_calls': [{'index': 0, 'function': {'arguments': '"private"}'}}]}),
            frame({'content': 'Public '}), frame({'content': 'reply'}), frame({}, 'tool_calls'), usage()))
        client = Client()
        with patch('time.perf_counter', side_effect=range(10)):
            reply = client.chat([{'role': 'user', 'content': 'sensitive input'}], cache_salt='isolated')
        self.transport.assert_called_with('127.0.0.1', 9914, timeout=900)
        self.assertEqual(reply['content'], 'Public reply')
        self.assertEqual(reply['tool_calls'], [{'id': 'call_one', 'type': 'function',
                          'function': {'name': 'lookup', 'arguments': '{"query":"private"}'}}])
        self.assertEqual((reply['first_s'], reply['reasoning_s'], reply['tool_s'], reply['visible_s'],
                          reply['last_s'], reply['wall_s']), (2, 2, 3, 5, 6, 9))
        self.assertEqual((reply['n'], reply['reasoning'], reply['prompt'], reply['cached'], reply['draft'],
                          reply['accepted'], reply['server_prefill_s'], reply['server_decode_s']),
                         (13, 4, 700, 128, 9, 6, 3, .75))
        body = json.loads(self.connection.request.call_args.args[2])
        self.assertEqual(self.connection.request.call_args.args[3]['Authorization'], 'Bearer local-test-key')
        self.assertEqual((body['cache_salt'], body['reasoning_effort']), ('isolated', 'low'))
        self.assertNotIn('Public reply', str(safe_row(reply)))
        self.assertNotIn('private', str(safe_row(reply)))

    def test_hidden_token_frames_do_not_move_text_boundaries(self):
        first = {'choices': [{'index': 0, 'token_ids': [34]}]}
        last = {'choices': [{'index': 0, 'token_ids': [56]}]}
        self.replies(model_card(), sse(first, frame({'reasoning_content': 'wait'}),
                                      frame({'content': '1'}), last, frame({}, 'stop'), usage()))
        with patch('time.perf_counter', side_effect=range(8)):
            result = safe_row(Client().chat([], return_token_ids=True))
        self.assertEqual((result['token_first_s'], result['token_last_s']), (1, 4))
        self.assertEqual((result['first_s'], result['visible_s'], result['last_s']), (2, 3, 3))
        self.assertNotIn('token_ids', result)

    def test_hyperflare_native_timings_without_drafts_mean_zero_speculation(self):
        final = usage() | {'timings': {'prompt_ms': 100, 'predicted_n': 13, 'predicted_ms': 75}}
        self.replies(model_card(), sse(frame({'content': 'Done'}, 'stop'), final))
        reply = Client().chat([])
        self.assertEqual((reply['draft'], reply['accepted']), (0, 0))

    def test_rejects_clamped_temperature_before_posting(self):
        self.replies(model_card())
        with self.assertRaisesRegex(ClientError, 'would clamp temperature'):
            Client().chat([], temperature=0)
        self.connection.request.assert_called_once_with('GET', '/v1/models', None,
                                                        {'Authorization': 'Bearer local-test-key'})

    def test_closed_chunk_without_done_is_not_success(self):
        self.replies(model_card(), sse(frame({'content': 'completed-looking'}, 'stop'), usage(), done=False))
        with self.assertRaisesRegex(ClientError, 'ended without'):
            Client().chat([])

    def test_done_without_final_usage_is_not_success(self):
        self.replies(model_card(), sse(frame({'content': 'completed-looking'}, 'stop')))
        with self.assertRaisesRegex(ClientError, 'omitted finish or final token usage'):
            Client().chat([])

    def test_stream_error_does_not_echo_server_body(self):
        self.replies(model_card(), sse({'error': {'message': 'sensitive prompt'}}))
        with self.assertRaises(ClientError) as ctx:
            Client().chat([])
        self.assertNotIn('sensitive prompt', str(ctx.exception))

    def test_hyperflare_prepared_tokenizer_uses_openai_prompt(self):
        self.replies({'count': 8192, 'tokens': [5, 7]})
        messages = [{'role': 'system', 'content': 'system test'}, {'role': 'user', 'content': 'input'}]
        self.assertEqual(Client(port=7777).count(messages, effort='medium'), 8192)
        method, path, body, _ = self.connection.request.call_args.args
        self.assertEqual((method, path, json.loads(body)), ('POST', '/tokenize', {
            'messages': messages, 'model': 'muse-alias', 'reasoning_effort': 'medium'}))

    def test_visible_token_count_excludes_template_and_control_tokens(self):
        self.replies({'count': 2})
        client = Client()
        self.assertEqual(client.visible_tokens(''), 0)
        self.assertEqual(client.visible_tokens('short answer'), 2)
        self.assertEqual(json.loads(self.connection.request.call_args.args[2]), {
            'model': 'muse-alias', 'prompt': 'short answer', 'add_special_tokens': False})

    def test_sglang_uses_template_effort_salt_and_actual_drafts_without_key(self):
        final = {'usage': {'prompt_tokens': 700, 'completion_tokens': 30},
                 'sglext': {'spec_tokens_details': {'spec_num_proposed_drafts': 12,
                            'spec_num_correct_drafts': 7, 'spec_verify_ct': 4}}}
        self.replies({'count': 700}, sse(frame({'content': 'Yes'}, 'stop'), final))
        client = Client(7777, backend='sglang')
        self.assertEqual(client.count([], effort='high'), 700)
        reply = client.chat([], effort='high', cache_salt='isolated', temperature=.8, ignore_eos=True)
        method, path, body, headers = self.connection.request.call_args.args
        body = json.loads(body)
        self.assertEqual((method, path, body['temperature']), ('POST', CHAT, .8))
        self.assertEqual(body['chat_template_kwargs'], {'reasoning_effort': 'high'})
        self.assertEqual(json.loads(self.connection.request.call_args_list[0].args[2])['chat_template_kwargs'],
                         body['chat_template_kwargs'])
        self.assertEqual(self.connection.request.call_args_list[0].args[1], '/v1/tokenize')
        self.assertNotIn('Authorization', headers)
        self.assertEqual(body['cache_salt'], 'isolated')
        self.assertNotIn('reasoning_effort', body)
        self.key.assert_not_called()
        self.assertEqual((reply['draft'], reply['accepted'], reply['verify_rounds']), (12, 7, 4))
        self.assertIsNone(reply['reasoning'])
        self.assertIsNone(reply['cached'])

    def test_safe_row_does_not_pass_unknown_string_or_text_from_metric_key(self):
        self.assertEqual(safe_row({'content': 'secret', 'token_ids': [1, 2], 'tool_calls': ['secret'],
                                   'finish': 'secret', 'first_s': 'secret', 'wall_s': .5, 'n': 2}),
                         {'finish': 'other', 'wall_s': .5, 'n': 2})


class ReceiptTests(unittest.TestCase):
    def test_private_receipt_cannot_replace_existing_file_or_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'receipt.json'
            write_receipt(path, {'generated_tokens': 42})
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                write_receipt(path, {'generated_tokens': 0})
            self.assertEqual(json.loads(path.read_text()), {'generated_tokens': 42})
            link = path.with_name('link.json')
            dangling = path.with_name('other.json')
            link.symlink_to(dangling)
            with self.assertRaises(FileExistsError):
                write_receipt(link, {})
            self.assertTrue(link.is_symlink())
            self.assertFalse(dangling.exists())
            self.assertEqual(set(Path(directory).iterdir()), {path, link})

    def test_failed_json_serialization_does_not_publish_or_leave_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'receipt.json'
            with self.assertRaises(ValueError):
                write_receipt(path, {'invalid_sample': float('nan')})
            self.assertEqual(list(Path(directory).iterdir()), [])
