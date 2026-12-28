"""Stateful trials must neither leak server-side state nor conceal missing usage."""
import json
import unittest
from unittest.mock import patch

import bench_responses as br
import client


class ResponsesTest(unittest.TestCase):
    def test_never_form_paths_from_untrusted_ids(self):
        for value in ('../other', 'resp/other', 'resp?x', 'resp%2F1', '', None, True):
            with self.subTest(value=value), self.assertRaises(client.ApiError):
                br.response_id({'id': value})

    def test_failure_in_chained_turn_still_releases_only_the_retained_response(self):
        created = {'id': 'resp-abc', 'store': True, 'status': 'completed', 'output': [
            {'type': 'message', 'content': [{'type': 'output_text', 'text': 'OK'}]}],
            'usage': {'input_tokens': 120, 'input_tokens_details': {'cached_tokens': 0}, 'output_tokens': 1}}
        deleted = {'id': created['id'], 'object': 'response.deleted', 'deleted': True}
        with (patch.object(client, 'model_id', return_value='local'),
              patch.object(client, 'post_json', side_effect=[created, client.ApiError('branch failed')]),
              patch.object(client, 'get_json', return_value=created),
              patch.object(client, 'delete_response', return_value=deleted) as delete):
            with self.assertRaisesRegex(client.ApiError, 'branch failed'):
                br.trial('chained', 1, 'short fixture', [('left', '7')])
            delete.assert_called_once_with('resp-abc')

    def test_usage_rejects_partial_and_overstated_cache_hit_counts(self):
        for cached in (None, -1, 33, True):
            reply = {'status': 'completed', 'usage': {'input_tokens': 32, 'output_tokens': 1,
                     'input_tokens_details': {'cached_tokens': cached}}}
            with self.assertRaises(client.ApiError):
                br.measure(reply, 0.05, 100, 'test')

    def test_stateless_never_claims_stored_history_or_emits_model_output(self):
        def reply(text):
            return {'id': 'resp-1', 'status': 'completed', 'output': [{'type': 'message', 'content': [
                {'type': 'output_text', 'text': text}]}], 'usage': {'input_tokens': 123, 'output_tokens': 3,
                'input_tokens_details': {'cached_tokens': 0}}}
        with (patch.object(client, 'model_id', return_value='local'),
              patch.object(client, 'post_json', side_effect=[reply('OK'), reply('private output')]) as post):
            rows = br.trial('stateless', 28, 'first private prompt', [('2nd', '7')])
        self.assertFalse(rows[1]['correct'])
        self.assertNotIn('private', json.dumps(rows))
        body = post.call_args.args[1]
        self.assertNotIn('store', body)
        self.assertNotIn('previous_response_id', body)
        self.assertEqual([msg['role'] for msg in body['input']], ['user', 'assistant', 'user'])
