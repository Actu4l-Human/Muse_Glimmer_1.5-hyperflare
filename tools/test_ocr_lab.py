"""Offline checks of the OCR helper: scoring, tiling, the request path and the receipt. No model, no Tesseract."""
import base64
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import client
import ocr_lab
import visioncheck

READY = ocr_lab.pillow() is not None and all(ocr_lab.truetype(kind, 12) is not None for kind in ocr_lab.FONTS)


def reply(content):
    r = client.Reply()
    r.content, r.finish_reason = content, 'stop'
    return r


def picture_of(messages):
    """The PNG bytes of the single picture a request carries (messages: the list client.chat takes)."""
    return base64.b64decode(messages[0]['content'][0]['image_url']['url'].split(',', 1)[1])


class Scoring(unittest.TestCase):
    def test_normalise_touches_layout_only(self):
        self.assertEqual(ocr_lab.normalise('  A  b \n\n c \n'), 'A b\nc')
        self.assertNotEqual(ocr_lab.normalise('Ab'), ocr_lab.normalise('ab'))

    def test_cer_is_edit_distance_over_the_reference_length(self):
        self.assertEqual(ocr_lab.cer('kitten', 'sitting'), round(3 / 7, 4))
        self.assertEqual((ocr_lab.cer('', 'abc'), ocr_lab.cer('abc', 'abc'), ocr_lab.cer('', '')), (1.0, 0.0, 0.0))
        self.assertGreater(ocr_lab.cer('abcdefgh', 'ab'), 1.0)      # not clamped
        self.assertEqual(ocr_lab.cer('x'*25, 'a'), 25.0)
        self.assertFalse(ocr_lab.scored('a b', 'a  b')['exact'])

    def test_exact_needs_the_same_lines_in_order(self):
        self.assertEqual(ocr_lab.score('b\na', 'a\nb'), (round(2 / 3, 4), False))
        self.assertEqual(ocr_lab.score('a\n\nb', 'a\nb'), (0.0, True))
        self.assertEqual(ocr_lab.score('a\nb', 'a\n b'), (0.0, False))
        self.assertEqual(ocr_lab.score('x\ny', 'x\ny\nz')[1], False)

    def test_prose_is_a_parse_failure_never_a_wrong_reading(self):
        for content in ('I cannot read this image.', '{"lines": ["a"]}', '["a", 3]', '```json\n{"a": 1}\n```', '',
                        '["a"] and ["b"]', None, 7):
            with self.subTest(content=content):
                self.assertIsNone(ocr_lab.parse_reply(content))
        self.assertEqual(ocr_lab.parse_reply('["b", "a"]'), 'b\na')
        self.assertEqual(ocr_lab.parse_reply('```json\n["a"]\n```'), 'a')
        self.assertEqual(ocr_lab.parse_reply('"one line"'), 'one line')
        failed = {**ocr_lab.scored(None, 'a'), 'status': 'parsed'}
        self.assertEqual((failed['parsed'], failed['cer'], ocr_lab.verdict(failed)), (False, None, 'parse'))
        wrong = {**ocr_lab.scored('c', 'a'), 'status': 'parsed'}
        self.assertEqual(ocr_lab.verdict(wrong), 'fail')
        self.assertEqual(ocr_lab.verdict({'status': 'error'}), 'error')


@unittest.skipUnless(READY, 'Pillow and the DejaVu fonts are not installed')
class Pictures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = ocr_lab.build()

    def test_suite_is_reproducible_bilingual_and_bounded(self):
        again = ocr_lab.build()
        self.assertEqual([c[0] for c in self.cases], [c[0] for c in again])
        self.assertEqual(len({c[0] for c in self.cases}), 8)
        self.assertEqual({c[1] for c in self.cases}, {'editor', 'document', 'serials', 'table', 'baseline'})
        self.assertEqual({c[2] for c in self.cases}, {'en', 'ru'})
        self.assertEqual(len({c[3][1] for c in self.cases}), 8)       # eight distinct pictures
        for (ident, _, _, (_, png), lines), (_, _, _, (_, png2), _) in zip(self.cases, again):
            with self.subTest(case=ident):
                self.assertEqual(png, png2)
                width, height = ocr_lab.png_size(png).values()
                self.assertLessEqual(len(png), ocr_lab.MAX_IMAGE_BYTES)
                self.assertLessEqual(width * height, ocr_lab.MAX_PIXELS)
                self.assertEqual(ocr_lab.reference_of(lines), '\n'.join(l for l in lines if l.strip()))
                self.assertNotIn(ocr_lab.reference_of(lines).splitlines()[0][:14],
                                 json.dumps(ocr_lab.message(png, 'ru'), ensure_ascii=False))

    def test_tiles_cover_with_overlap_and_stay_within_the_limit(self):
        if ocr_lab.pillow() is None:
            self.skipTest('Pillow is not installed')
        image = ocr_lab.pillow().new('RGB', (2048, 1536))
        boxes = ocr_lab.tiles(image)
        self.assertEqual(boxes[0][1], 0)
        self.assertEqual(boxes[-1][1] + boxes[-1][3], 1536)
        for left, right in zip(boxes, boxes[1:]):
            self.assertEqual((left[0], left[2], right[0], right[2]), (0, 2048, 0, 2048))
            self.assertLess(right[1], left[1] + left[3])
        big = ocr_lab.tiles(image.resize((4096, 4096), ocr_lab.pillow().NEAREST))
        self.assertLessEqual(len(big), 16)
        self.assertTrue(all(x == 0 and w == 4096 for x, y, w, h in big))
        self.assertEqual(ocr_lab.tiles(image.resize((300, 200))), [(0, 0, 300, 200)])

    def test_recombine_keeps_an_overlapping_line_once(self):
        self.assertEqual(ocr_lab.recombine(['a\nb\nc', 'b\nc\nd', 'd\ne']), 'a\nb\nc\nd\ne')
        self.assertEqual(ocr_lab.recombine(['a', 'x', '']), 'a\nx')

    def test_image_limits_are_enforced_before_decoding(self):
        pillow = ocr_lab.pillow()
        if pillow is None:
            self.skipTest('Pillow is not installed')
        good = self.cases[0][3][1]
        self.assertEqual(ocr_lab.load_image(good).size, (980, 540))
        for data, message in ((b'x', 'between 8 bytes'), (b'\x89PNG\r\n\x1a\n' + b'\x00' * 40, 'cannot be decoded')):
            with self.subTest(message=message), self.assertRaisesRegex(client.ApiError, message):
                ocr_lab.load_image(data)
        with patch.object(ocr_lab, 'MAX_IMAGE_BYTES', 1024), self.assertRaisesRegex(client.ApiError, '32 MiB|MiB'):
            ocr_lab.load_image(good)
        wide = pillow.new('RGB', (5000, 8))
        buffer = io.BytesIO()
        wide.save(buffer, 'PNG')
        with self.assertRaisesRegex(client.ApiError, 'exceeds 4096 x 4096'):
            ocr_lab.load_image(buffer.getvalue())


@unittest.skipUnless(READY, 'Pillow and the DejaVu fonts are not installed')
class Helper(unittest.TestCase):
    """transcribe() through the parent's ask contract: what is sent, and what comes back."""

    def setUp(self):
        self.png = ocr_lab.build()[0][3][1]

    def fake(self, text):
        calls = []

        def ask(messages, *, max_tokens, **extra):
            calls.append((messages, max_tokens, extra))
            return reply(json.dumps(text) if isinstance(text, list) else text)
        return ask, calls

    def test_whole_sends_one_picture_and_the_instruction_only(self):
        ask, calls = self.fake(['line one', 'line two'])
        self.assertEqual(ocr_lab.transcribe(self.png, 'whole', ask, max_tokens=77), 'line one\nline two')
        self.assertEqual(len(calls), 1)
        messages, max_tokens, extra = calls[0]
        self.assertEqual((max_tokens, extra), (77, {}))
        self.assertEqual([part['type'] for part in messages[0]['content']], ['image_url', 'text'])
        self.assertEqual(picture_of(messages), self.png)
        self.assertEqual(messages[0]['content'][1]['text'], ocr_lab.ASK['en'])

    def test_unparsable_reply_is_none_and_an_unknown_method_is_refused(self):
        ask, _ = self.fake('The image shows a dark window.')
        self.assertIsNone(ocr_lab.transcribe(self.png, 'whole', ask))
        with self.assertRaises(ValueError):
            ocr_lab.transcribe(self.png, 'turbo', ask)

    def test_partial_bands_or_truncated_json_never_count_as_complete(self):
        readings = iter([reply('["ok"]'), reply('unreadable')])
        self.assertIsNone(ocr_lab.transcribe(self.png, 'tiles', lambda *a, **k: next(readings)))
        incomplete = reply('["line"]')
        incomplete.finish_reason = 'length'
        self.assertIsNone(ocr_lab.transcribe(self.png, 'whole', lambda *a, **k: incomplete))

    def test_crop_and_tiles_send_pieces_with_the_language_instruction(self):
        if ocr_lab.pillow() is None:
            self.skipTest('Pillow is not installed')
        ask, calls = self.fake(['x'])
        self.assertEqual(ocr_lab.transcribe(self.png, 'crop', ask, language='ru'), 'x')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0][0]['content'][1]['text'], ocr_lab.ASK['ru'])
        sent = ocr_lab.load_image(picture_of(calls[0][0]))
        self.assertGreater(sent.width, ocr_lab.load_image(self.png).width)   # enlarged, never shrunk
        ask, calls = self.fake(['x'])
        self.assertEqual(ocr_lab.transcribe(self.png, 'tiles', ask, language='ru'), 'x')
        self.assertEqual(len(calls), len(ocr_lab.tiles(ocr_lab.load_image(self.png))))
        self.assertTrue(all(c[0][0]['content'][1]['text'] == ocr_lab.ASK['ru'] for c in calls))
        for messages, _, _ in calls:
            self.assertLessEqual(max(ocr_lab.load_image(picture_of(messages)).size), 1024)


@unittest.skipUnless(READY, 'Pillow and the DejaVu fonts are not installed')
class Receipt(unittest.TestCase):
    """main() at the HTTP boundary. A fake server answers each request from the picture it was sent."""

    @classmethod
    def setUpClass(cls):
        cls.transcripts = {c[3][1]: c[4] for c in ocr_lab.build()}      # picture bytes -> its transcript

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.receipt = self.folder / 'receipt.json'
        self.posts = []

    def chat(self, override):
        def chat(messages, **opts):
            self.posts.append((messages, opts))
            index = len(self.posts) - 1
            if override is not None and index in override:
                content = override[index]
            else:
                content = self.transcripts.get(picture_of(messages), ['piece'])
            return reply(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
        return chat

    def run_tool(self, argv, override=None, tesseract=None, url='http://127.0.0.1:8888'):
        """Exit code of main(argv); `override` maps a request's ordinal within this run to other reply content."""
        out, self.posts = io.StringIO(), []
        with (patch.object(client, 'API_URL', url), patch.object(client, 'model_id', return_value='model'),
              patch.object(client, 'server_version', return_value='1.4.2'),
              patch.object(client, 'chat', side_effect=self.chat(override)),
              patch.object(ocr_lab, 'tesseract', side_effect=tesseract), contextlib.redirect_stdout(out)):
            code = ocr_lab.main(argv)
        self.out, self.code = out.getvalue(), code
        return code

    def doc(self):
        return json.loads(self.receipt.read_text())

    def test_exact_readings_pass_and_the_receipt_holds_no_text(self):
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole']), client.PASS)
        self.assertEqual(len(self.posts), 8)                              # one request per picture
        doc = self.doc()
        self.assertEqual((doc['schema'], doc['verdict'], doc['model'], doc['engine_version']),
                         (ocr_lab.SCHEMA, 'PASS', 'model', '1.4.2'))
        self.assertEqual((doc['settings'], doc['limits']['pixels'], doc['limits']['tiles']),
                         (ocr_lab.SETTINGS, ocr_lab.MAX_PIXELS, ocr_lab.MAX_TILES))
        self.assertEqual(self.receipt.stat().st_mode & 0o777, 0o600)
        editor = next(r for r in doc['cases'] if r['id'] == 'editor-en')
        self.assertEqual((editor['exact'], editor['cer'], editor['requests'], editor['width'], editor['height']),
                         (True, 0.0, 1, 980, 540))
        reference = ocr_lab.reference_of(ocr_lab.build()[0][4])
        self.assertEqual((editor['chars'], editor['ref_chars'], editor['lines'], editor['ref_lines']),
                         (len(ocr_lab.normalise(reference)), len(ocr_lab.normalise(reference)), 17, 17))
        self.assertEqual(doc['summary']['editor/whole'], {'cases': 2, 'exact': 2, 'parse_failures': 0, 'errors': 0,
                                                         'mean_cer': 0.0, 'mean_length_ratio': 1.0, 'mean_requests': 1.0})
        text = self.receipt.read_text() + self.out
        for private in ('def total', 'УВЕДОМЛЕНИЕ', '4T7K', 'self.stock', 'Depot', 'HLR-4417'):
            self.assertNotIn(private, text)
        self.assertIn('ocr_lab: PASS', self.out)

    def test_every_method_and_tesseract_are_compared(self):
        """The fake server reads whole pictures and answers 'piece' for a crop or a tile, so those readings are
        wrong ones, while the whole-picture and Tesseract readings are exact."""
        known = {ocr_lab.png_of(ocr_lab.load_image(png)): lines for png, lines in self.transcripts.items()}
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), '--tesseract'],
                                       tesseract=lambda png, language: ocr_lab.reference_of(known[png])),
                         client.FAIL)
        doc = self.doc()
        expected = sum(2 + len(ocr_lab.tiles(ocr_lab.load_image(png))) for png in self.transcripts)
        self.assertEqual(len(self.posts), expected)
        self.assertEqual({r['method'] for r in doc['cases']}, {'whole', 'crop', 'tiles', 'tesseract'})
        tiles = next(r for r in doc['cases'] if r['id'] == 'document-en' and r['method'] == 'tiles')
        self.assertGreaterEqual(tiles['requests'], 2)
        self.assertEqual(doc['summary']['serials/whole']['exact'], 2)
        for method in ('whole', 'tesseract'):
            self.assertTrue(all(g['exact'] == g['cases'] for key, g in doc['summary'].items()
                                if key.endswith('/' + method)))
        self.assertTrue(all(g['exact'] == 0 for key, g in doc['summary'].items() if key.endswith('/crop')))

    def test_wrong_reading_fails_and_a_parse_failure_is_counted_apart(self):
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole'],
                                       override={0: ['totally different']}), client.FAIL)
        wrong = self.doc()['cases'][0]
        self.assertEqual((wrong['parsed'], ocr_lab.verdict(wrong)), (True, 'fail'))
        self.assertGreater(wrong['cer'], 0.9)
        self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole'],
                      override={0: 'Sorry, I cannot read this image.', 1: '["not it"]'})
        self.assertEqual(self.code, client.FAIL)
        rows = self.doc()['cases']
        self.assertEqual([ocr_lab.verdict(r) for r in rows[:2]], ['parse', 'fail'])
        self.assertIsNone(rows[0]['cer'])
        summary = self.doc()['summary']['editor/whole']
        self.assertEqual((summary['parse_failures'], summary['exact'], summary['mean_cer']), (1, 1, 0.0))

    def test_request_error_is_cannot_run_without_the_server_text(self):
        with patch.object(client, 'model_id', return_value='model'), \
                patch.object(client, 'server_version', return_value='1.4.2'), \
                patch.object(client, 'chat', side_effect=client.ApiError('/v1/chat/completions answered HTTP 400: secret')), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ocr_lab.main(['--receipt', str(self.receipt), '--methods', 'whole']), client.CANNOT_RUN)
        text = self.receipt.read_text() + out.getvalue()
        self.assertNotIn('secret', text)
        self.assertEqual(self.doc()['cases'][0]['reason'], 'HTTP 400')

    def test_constrained_transcription_does_not_disclose_reference_in_schema(self):
        code = self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole', '--schema', '--profile', 'balanced'])
        self.assertEqual(code, client.PASS)
        for _, settings in self.posts:
            self.assertTrue(settings['thinking'])
            self.assertEqual(settings['thinking_token_budget'], 512)
            self.assertEqual(settings['response_format']['json_schema']['schema'],
                             {'type': 'array', 'items': {'type': 'string'}})
        self.assertEqual(self.doc()['settings']['max_tokens'], 1024 + 512 + 1)

    def test_local_misread_does_not_fail_a_perfect_model(self):
        status = self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole', '--tesseract'],
                               tesseract=lambda png, language: 'misread')
        self.assertEqual(status, client.PASS)
        self.assertEqual((self.doc()['model_verdict'], self.doc()['local_verdict']), ('PASS', 'FAIL'))

    def test_a_requested_tesseract_that_cannot_run_is_cannot_run(self):
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), '--methods', 'whole', '--tesseract'],
                                       tesseract=client.ApiError('tesseract is not on PATH; /home/me/keys')),
                         client.CANNOT_RUN)
        self.assertEqual(self.doc()['verdict'], 'CANNOT RUN')
        self.assertTrue(all(r['exact'] for r in self.doc()['cases'] if r['method'] == 'whole'))
        row = self.doc()['cases'][-1]
        self.assertEqual((row['method'], row['status'], row['reason']), ('tesseract', 'error', 'tesseract-failed'))
        self.assertNotIn('/home/me/keys', self.receipt.read_text() + self.out)
        self.assertEqual(self.doc()['summary']['baseline/tesseract']['errors'], 1)

    def test_external_screenshot_with_transcript(self):
        if ocr_lab.pillow() is None:
            self.skipTest('Pillow is not installed')
        png, lines = ocr_lab.build()[2][3][1], ocr_lab.build()[2][4]
        shot, text = self.folder / 'shot.png', self.folder / 'shot.txt'
        shot.write_bytes(png)
        text.write_text('\n'.join(lines) + '\n')
        argv = ['--image', str(shot), '--transcript', str(text), '--lang', 'ru', '--methods', 'whole']
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), *argv], override={0: lines}), client.PASS)
        self.assertEqual(self.posts[0][0][0]['content'][1]['text'], ocr_lab.ASK['ru'])
        row = self.doc()['cases'][0]
        self.assertEqual((row['id'], row['kind'], row['language'], row['exact'], row['width']),
                         ('external', 'screenshot', 'ru', True, 900))
        self.assertNotIn(lines[0], self.receipt.read_text() + self.out)
        self.assertEqual(self.run_tool(['--receipt', str(self.receipt), *argv], override={0: ['nope']}), client.FAIL)
        self.assertGreater(self.doc()['cases'][0]['cer'], 0.9)
        with self.assertRaisesRegex(client.ApiError, 'loopback'):
            self.run_tool(['--receipt', str(self.receipt), *argv], override={0: lines}, url='http://10.0.0.5:8888')
        for bad in (argv[:1], argv[2:4]):
            with self.subTest(argv=bad), patch.object(client, 'model_id') as model, \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stopped:
                ocr_lab.main(bad + ['--receipt', str(self.receipt)])
            self.assertEqual(stopped.exception.code, 2)
            model.assert_not_called()
        with patch.object(client, 'model_id') as model, contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit) as stopped:
            ocr_lab.main(argv + ['--receipt', str(text)])
        self.assertEqual((stopped.exception.code, model.call_count), (2, 0))

    def test_inputs_are_refused_before_any_request(self):
        shot, text = self.folder / 'shot.png', self.folder / 'shot.txt'
        shot.write_bytes(ocr_lab.build()[0][3][1])
        text.write_text('one line\n')
        argv = ['--receipt', str(self.receipt), '--image', str(shot), '--transcript', str(text)]
        with patch.object(client, 'model_id', return_value='model'), patch.object(client, 'server_version') as version, \
                patch.object(client, 'chat') as chat:
            with patch.object(ocr_lab, 'MAX_IMAGE_BYTES', 16 << 10), self.assertRaisesRegex(client.ApiError, 'exceeds'):
                ocr_lab.main(argv)
            with patch.object(ocr_lab, 'MAX_TRANSCRIPT_BYTES', 1024), self.assertRaisesRegex(client.ApiError, 'exceeds'):
                text.write_text('x' * 4096 + '\n')
                ocr_lab.main(argv)
            for empty in (' \n ', ''):
                text.write_text(empty)
                with self.assertRaisesRegex(client.ApiError, 'transcript is empty'):
                    ocr_lab.main(argv)
            text.write_text('one line\n')
            shot.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * 40)
            with self.assertRaisesRegex(client.ApiError, 'cannot be decoded'):
                ocr_lab.main(argv)
            version.assert_not_called()
            chat.assert_not_called()



class TesseractProcess(unittest.TestCase):
    def test_subprocess_is_bounded_and_reports_only_a_status(self):
        png = visioncheck.png(width=32, height=32)
        with patch('subprocess.Popen', side_effect=FileNotFoundError), self.assertRaisesRegex(client.ApiError, 'not on PATH'):
            ocr_lab.tesseract(png, 'en')
        with patch.dict(os.environ, API_KEY='never-share'), patch('subprocess.Popen') as proc, \
                patch('code_sandbox.read_bounded', return_value=None) as bounded:
            with self.assertRaisesRegex(client.ApiError, 'tesseract failed'):
                ocr_lab.tesseract(png, 'ru')
            args, kwargs = proc.call_args
            self.assertEqual(args[0][2:], ['stdout', '--psm', '6', '-l', 'rus+eng'])
            self.assertNotIn('API_KEY', kwargs['env'])
            self.assertEqual(bounded.call_args.args[1:], (120, 65536))
            bounded.return_value = b'a\nb\f'
            self.assertEqual(ocr_lab.tesseract(png, 'en'), 'a\nb\n')


if __name__ == '__main__':
    unittest.main()
