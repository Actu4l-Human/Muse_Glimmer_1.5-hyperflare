import base64
import os
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zlib

import client
import agent_cache
import bench_documents as bench
import document_input as docs


PDF = b'%PDF-1.4\nfixture'


def _png(edge):
    def chunk(tag, data):
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data))

    dimensions = struct.pack('>IIBBBBB', edge, edge, 1, 0, 0, 0, 0)
    scanlines = bytes((1 + (edge + 7) // 8) * edge)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', dimensions) + chunk(b'IDAT', zlib.compress(scanlines)) + chunk(b'IEND', b'')
    return base64.b64encode(png).decode('ascii')


class PageSessionTest(unittest.TestCase):
    def setUp(self):
        self.worker = Mock(side_effect=lambda kind, data, *, pages, mode: {
            'count': 3, 'pages': [[p, 'text', 'test page ' + str(p)] for p in pages or [1, 2, 3]]})
        module = patch.dict(sys.modules, media_input=SimpleNamespace(run_worker=self.worker))
        module.start()
        self.addCleanup(module.stop)
        self.session = docs.DocumentSession()

    def test_append_does_not_surgically_edit_prompt_or_share_mutable_parts(self):
        original = [{'role': 'user', 'content': 'existing'}]
        updated = self.session.append(original, PDF, 'find', pages=[3, 1])
        self.assertEqual(original, [{'role': 'user', 'content': 'existing'}])
        self.assertEqual(updated[:-1], original)
        parts = updated[-1]['content']
        self.assertIn('test page 3', parts[0]['text'])
        self.assertIn('test page 1', parts[1]['text'])
        self.assertNotIn('test page 2', str(updated))
        parts[0]['text'] = 'changed'
        replay = self.session.append([], PDF, 'second', pages=[3])
        self.assertIn('test page 3', str(replay))
        self.assertEqual(self.session.hits, 1)
        self.session.append([], PDF, 'all')
        self.assertEqual(self.session.hits, 3)
        self.worker.assert_called_with('pdf', PDF, pages=[2], mode='auto')

    def test_page_parts_are_question_free_and_use_source_numbers(self):
        self.worker.side_effect = None
        self.worker.return_value = {'count': 512, 'pages': [[512, 'text', 'last'], [17, 'text', 'chapter']]}
        parts = self.session.parts(PDF, pages=(512, 17))
        self.assertEqual(parts, [{'type': 'text', 'text': 'Document page 512 of 512 (source material):\nlast'},
                                 {'type': 'text', 'text': 'Document page 17 of 512 (source material):\nchapter'}])
        with self.assertRaises(client.ApiError):
            self.session.parts(PDF)
        self.assertEqual(self.session.parts(PDF, pages=[17]), parts[1:])
        self.assertEqual(self.worker.call_count, 1)

    def test_combining_cached_visual_pages_respects_total_pixels(self):
        large = _png(2000)
        small = _png(1500)
        self.worker.side_effect = lambda kind, data, *, pages, mode: {'count': 4, 'pages': [
            [n, 'png', large if len(pages) == 1 else small] for n in pages]}
        for n in range(1, 5):
            self.assertTrue(self.session.parts(PDF, pages=[n], mode='visual')[1]['image_url']['url'].endswith(large))
        combined = self.session.parts(PDF, pages=[4, 2, 1, 3], mode='visual')
        self.assertEqual([part['text'].split()[2] for part in combined[::2]], ['4', '2', '1', '3'])
        self.assertEqual([part['image_url']['url'] for part in combined[1::2]], ['data:image/png;base64,' + small] * 4)
        self.assertEqual(self.session.parts(PDF, pages=[4, 2, 1, 3], mode='visual'), combined)
        self.assertEqual(self.session.hits, 4)

    def test_pdf_resolution_does_not_depend_on_earlier_page_selections(self):
        large, small = _png(1900), _png(1500)
        self.worker.side_effect = lambda kind, data, *, pages, mode: {'count': 5, 'pages': [
            [n, 'png', large if len(pages) <= 3 else small] for n in pages]}

        def render(pages):
            parts = self.session.parts(PDF, pages=pages, mode='visual')
            return [part['image_url']['url'].split(',', 1)[1] for part in parts[1::2]]

        self.assertEqual(render([1, 2, 3, 4]), [small] * 4)
        self.assertEqual(render([2]), [large])
        self.assertEqual(render([2, 3, 4, 5]), [small] * 4)
        self.assertEqual(render([2]), [large])

    def test_key_endpoint_mode_and_bytes_are_security_boundaries(self):
        with patch.dict(os.environ, API_KEY='first-secret'):
            self.session.append([], PDF, 'ask', pages=[1])
            self.session.append([], PDF + b'other', 'ask', pages=[1])
            self.session.append([], PDF, 'ask', pages=[1], mode='text')
            with patch.object(client, 'API_URL', 'http://localhost:9999'):
                self.session.append([], PDF, 'ask', pages=[1])
            with patch.dict(os.environ, API_KEY='second-secret'):
                self.session.append([], PDF, 'ask', pages=[1])
            self.assertEqual(self.session.hits, 0)
            self.session.append([], PDF, 'ask', pages=[1])
            self.assertEqual(self.session.hits, 1)
            self.assertNotIn('first-secret', repr(vars(self.session)))

    def test_bounds_and_invalid_selections(self):
        for pages in ([], [0], [1, 1], [True], [513], [-1], list(range(1, 18))):
            with self.subTest(pages=pages), self.assertRaises(client.ApiError):
                self.session.append([], PDF, 'ask', pages=pages)
        for data in (b'', b'not-pdf', b'https://example.invalid/a.pdf', b'%PDF-' + b'a' * (32 << 20)):
            with self.assertRaises(client.ApiError):
                self.session.append([], data, 'ask')
        self.worker.assert_not_called()
        with self.assertRaises(client.ApiError):
            self.session.append([], PDF, 'ask', pages=[5])

    def test_cache_limit_does_not_drop_any_requested_page(self):
        s = docs.DocumentSession(cache_bytes=1)
        for _ in range(2):
            reply = s.append([], PDF, 'ask')
            self.assertIn('test page 3', str(reply))
        self.assertEqual(s.hits, 0)


class DocumentTrialTest(unittest.TestCase):
    def test_append_keeps_preceding_turns_and_both_documents(self):
        plan = [t for t in agent_cache.program(4, True, 128) if t['label'].startswith('document/')][:5]
        native = list(bench.turns(plan, 'append', None))
        self.assertEqual(native[1], plan[1]['messages'])
        self.assertEqual(native[2][:len(native[1])], native[1])
        self.assertEqual(native[2][-1]['content'][0], plan[2]['messages'][1]['content'][1])
        self.assertEqual(native[4][-1], plan[4]['messages'][-1])
        self.assertFalse(bench.correct(2, '3 or 4'))
        self.assertTrue(bench.correct(0, 'AMBER-41, BIRCH-42'))
        self.assertFalse(bench.correct(0, 'AMBER-41'))


class WorkerOutputTest(unittest.TestCase):
    def test_bad_worker_output_never_reaches_a_request(self):
        for result in (None, {'count': 513, 'pages': []}, {'count': 17, 'pages': []},
                       {'count': 1, 'pages': [[1, 'png', 'broken']]},
                       {'count': 2, 'pages': [[1, 'text', 'only']]},
                       {'count': 2, 'pages': [[2, 'text', 'reversed'], [1, 'text', 'reversed']]}):
            worker = SimpleNamespace(run_worker=lambda *args, **opts: result)
            with self.subTest(result=result), patch.dict(sys.modules, media_input=worker), self.assertRaises(client.ApiError):
                docs.DocumentSession().parts(PDF)
