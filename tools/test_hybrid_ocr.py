import json
import unittest
from unittest.mock import patch

import client
import hybrid_ocr as ocr
import ocr_lab


def table(*rows):
    return ''.join(f'5\t1\t1\t1\t{n}\t1\t{x}\t{y}\t{10 * len(text)}\t18\t{score}\t{text}\n'
                   for n, x, y, score, text in rows).encode()


def answer(*lines):
    r = client.Reply()
    r.content, r.finish_reason = json.dumps(lines), 'stop'
    return r


class Layout(unittest.TestCase):
    def test_gutter_is_not_part_of_indentation(self):
        lines = ocr._lines_of(table((1, 0, 0, 99, '1'), (1, 40, 0, 96, 'def'), (1, 80, 0, 96, 'total(x):'),
                                    (2, 0, 30, 97, '2'), (2, 80, 30, 97, 'return'), (2, 150, 30, 98, 'x')))
        self.assertEqual([line.text for line in lines], ['1 def total(x):', '2     return x'])

    def test_malformed_boxes_and_empty_word_table_do_not_supply_evidence(self):
        self.assertFalse(ocr._lines_of(table((1, -1, 5, 77, 'invisible'), (2, 0, 10, 'nan', 'missing'))))
        self.assertFalse(ocr._lines_of(b'level\tpage_num\n'))


@unittest.skipUnless(ocr_lab.pillow(), 'needs Pillow')
class Hybrid(unittest.TestCase):
    def setUp(self):
        self.png = ocr_lab.png_of(ocr_lab.pillow().new('RGB', (480, 360), 'white'))

    def test_confident_lines_do_not_enter_the_crop_and_serial_disagreement_is_flagged(self):
        data = table((1, 12, 8, 99, 'private'), (2, 12, 62, 87, 'AB-791'), (3, 12, 122, 96, 'stable'))
        with patch.object(ocr, 'tesseract_tsv', return_value=data), patch.object(ocr_lab, 'message', wraps=ocr_lab.message) as msg:
            r = ocr.read(self.png, 'en', lambda *a, **kw: answer('AB-797'))
        self.assertEqual(r.requests, 1)
        self.assertEqual(r.text, 'private\nAB-791\nstable')
        self.assertEqual([f.reason for f in r.flags], ['identifier-mismatch'])
        self.assertLess(ocr_lab.load_image(msg.call_args.args[0]).height, 300)

    def test_trusted_reading_needs_no_call_and_low_confidence_can_be_confirmed(self):
        def unexpected(*args, **kwargs):
            self.fail('a confident local reading must not need vision')
        with patch.object(ocr, 'tesseract_tsv', return_value=table((1, 10, 10, 99, 'отдел'))):
            self.assertEqual(ocr.read(self.png, 'ru', unexpected).text, 'отдел')
        with patch.object(ocr, 'tesseract_tsv', return_value=table((1, 10, 10, 81, 'отдел'))):
            r = ocr.read(self.png, 'ru', lambda *a, **kw: answer('отдел'))
            self.assertEqual((r.text, r.uncertain, r.requests), ('отдел', 0, 1))
            r = ocr.read(self.png, 'ru', lambda *a, **kw: answer('отдел', 'другой'))
            self.assertTrue(r.uncertain)
            self.assertEqual(r.text, 'отдел')

    def test_blank_local_reading_uses_vision_but_does_not_certify_an_identifier(self):
        with patch.object(ocr, 'tesseract_tsv', return_value=b''):
            r = ocr.read(self.png, 'en', lambda *a, **kw: answer('CD-71'))
            self.assertEqual((r.text, r.requests, r.fallback), ('CD-71', 1, 'vision'))
            self.assertTrue(r.uncertain)
            with self.assertRaises(client.ApiError):
                ocr.read(self.png, 'en', lambda *a, **kw: answer())

    def test_skewed_contrast_is_corrected_before_the_second_read(self):
        from PIL import ImageDraw
        page = ocr_lab.pillow().new('L', (400, 180), 60)
        pen = ImageDraw.Draw(page)
        for y in range(20, 167, 18):
            pen.rectangle((15,y,380,y+3), 100)
        tilted = page.rotate(3, fillcolor=60)
        clean = ocr.enhance(tilted, 2)
        self.assertGreaterEqual(clean.width, 800)
        self.assertEqual({v for _,v in clean.getcolors()}, {0,255})
        self.assertLessEqual(abs(ocr.skew(clean)), .5)

    def test_receipt_keeps_discrepancy_counts_without_source_or_model_text(self):
        with patch.object(ocr, 'tesseract_tsv', return_value=table((1, 10, 10, 80, 'ABC-133'))), \
             patch.object(client, 'chat', return_value=answer('ABC-139')):
            rows = ocr.run_case('external', 'screenshot', 'en', self.png, ['ABC-130'])
        self.assertNotIn('ABC-', json.dumps(rows))
        self.assertEqual(rows[-1]['identifiers_missing'], 1)
        self.assertEqual(rows[-1]['flags'], {'identifier-mismatch': 1})
        self.assertEqual(ocr_lab.exit_status(rows), client.FAIL)
