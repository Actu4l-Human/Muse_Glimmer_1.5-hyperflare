import base64
from importlib.util import find_spec
from io import BytesIO
import unittest

import pdf_worker
import pdfcheck


def _pdf(objects):
    data = bytearray(b'%PDF-1.4\n')
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += b'%d 0 obj\n' % n + body + b'\nendobj\n'
    start = len(data)
    data += b'xref\n0 %d\n0000000000 65535 f \n' % (len(objects) + 1)
    data += b''.join(b'%010d 00000 n \n' % offset for offset in offsets)
    data += b'trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n' % (len(objects) + 1, start)
    return bytes(data)


def _stream(content, attrs=b''):
    return b'<< /Length %d ' % len(content) + attrs + b' >>\nstream\n' + content + b'\nendstream'


@unittest.skipUnless(find_spec('pypdfium2') and find_spec('PIL'), 'requires pinned local PDF media dependencies')
class PDFWorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pdf_worker.preload()

    def test_text_uses_extraction_but_clipping_color_and_scan_use_images(self):
        fixture = pdfcheck.pdf_streams([
            b'BT /F1 24 Tf 72 620 Td (AMBER-41) Tj 0 -56 Td (BIRCH-42) Tj ET',
            b'q 72 620 10 10 re W n BT /F1 24 Tf 72 620 Td (PARTLY VISIBLE) Tj ET Q',
            b'1 0 0 rg BT /F1 24 Tf 72 620 Td (RED) Tj ET',
            b'q 120 0 0 120 72 240 cm BI /W 2 /H 2 /CS /G /BPC 8 ID \x00\xff\xff\x00 EI Q',
        ])
        result = pdf_worker.process(fixture)
        self.assertEqual([row[:2] for row in result['pages']], [[1, 'text'], [2, 'png'], [3, 'png'], [4, 'png']])
        self.assertEqual(result['pages'][0][2], 'AMBER-41\nBIRCH-42')
        with self.assertRaises(ValueError):
            pdf_worker.process(fixture, pages=[2], mode='text')

    def test_colored_type3_glyph_is_not_mistaken_for_black_text(self):
        fixture = _pdf([
            b'<< /Type /Catalog /Pages 2 0 R >>',
            b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> '
            b'/Contents 6 0 R >>',
            b'<< /Type /Font /Subtype /Type3 /BaseFont /Helvetica /Name /Helvetica /FontBBox [0 0 1000 1000] '
            b'/FontMatrix [.001 0 0 .001 0 0] /CharProcs << /A 5 0 R >> /FirstChar 65 /LastChar 65 /Widths [1000] '
            b'/Encoding << /Type /Encoding /Differences [65 /A] >> /Resources << >> >>',
            _stream(b'1000 0 d0 1 0 0 rg 0 0 1000 1000 re f'),
            _stream(b'BT /F1 24 Tf 72 620 Td (A) Tj ET'),
        ])
        self.assertEqual(pdf_worker.process(fixture)['pages'][0][:2], [1, 'png'])

    def test_black_tiling_pattern_is_not_mistaken_for_solid_text(self):
        fixture = _pdf([
            b'<< /Type /Catalog /Pages 2 0 R >>',
            b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 6 0 R '
            b'/Resources << /Font << /F1 4 0 R >> /Pattern << /P1 5 0 R >> /ColorSpace << /Pcs [/Pattern /DeviceRGB] >> >> >>',
            b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',
            _stream(b'0 0 4 4 re f', b'/Type /Pattern /PatternType 1 /PaintType 2 /TilingType 1 '
                    b'/BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << >>'),
            _stream(b'BT /F1 24 Tf 72 620 Td /Pcs cs 0 0 0 /P1 scn (PAINTED) Tj ET'),
        ])
        self.assertEqual(pdf_worker.process(fixture)['pages'][0][:2], [1, 'png'])

    def test_visual_page_preserves_widget_and_annotation_appearances(self):
        from PIL import Image

        fixture = _pdf([
            b'<< /Type /Catalog /Pages 2 0 R /AcroForm << /Fields [4 0 R] >> >>',
            b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] /Annots [4 0 R 6 0 R] >>',
            b'<< /Type /Annot /Subtype /Widget /FT /Tx /T (test) /V (VALUE) /P 3 0 R '
            b'/Rect [10 10 90 40] /AP << /N 5 0 R >> >>',
            _stream(b'0 0 1 rg 0 0 80 30 re f', b'/Type /XObject /Subtype /Form /BBox [0 0 80 30]'),
            b'<< /Type /Annot /Subtype /Square /Rect [110 10 190 40] /AP << /N 7 0 R >> >>',
            _stream(b'1 0 0 rg 0 0 80 30 re f', b'/Type /XObject /Subtype /Form /BBox [0 0 80 30]'),
        ])
        _, kind, encoded = pdf_worker.process(fixture)['pages'][0]
        self.assertEqual(kind, 'png')
        with Image.open(BytesIO(base64.b64decode(encoded))) as raw:
            with raw.convert('RGB') as image:
                self.assertEqual(image.getpixel((image.width // 4, image.height * 3 // 4)), (0, 0, 255))
                self.assertEqual(image.getpixel((image.width * 3 // 4, image.height * 3 // 4)), (255, 0, 0))

    def test_large_document_requires_explicit_selection_and_preserves_order(self):
        fixture = pdfcheck.pdf(512)
        output = pdf_worker.process(fixture, pages=[512, 17, 1])
        self.assertEqual(output['count'], 512)
        self.assertEqual(output['pages'], [[512, 'text', 'CODE LARK-552'], [17, 'text', 'CODE QUILL-57'],
                                          [1, 'text', 'CODE AMBER-41']])
        for pages in (None, [], [True], [1, 1], [513], list(range(1, 18))):
            with self.subTest(pages=pages), self.assertRaises(ValueError):
                pdf_worker.process(fixture, pages=pages)
        with self.assertRaises(ValueError):
            pdf_worker.process(pdfcheck.pdf(513), pages=[1])

    def test_visual_selection_does_not_exceed_page_or_total_pixel_budgets(self):
        from PIL import Image

        fixture = pdfcheck.pdf_streams([b'1 0 0 rg 0 0 500 500 re f'] * 4)
        for mode, per_page in (('auto', 1024 * 1024), ('visual', 4_000_000)):
            with self.subTest(mode=mode):
                sizes = []
                for _, kind, encoded in pdf_worker.process(fixture, mode=mode)['pages']:
                    self.assertEqual(kind, 'png')
                    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
                        self.assertLessEqual(max(image.size), 2048)
                        self.assertLessEqual(image.width * image.height, per_page)
                        sizes.append(image.width * image.height)
                self.assertLessEqual(sum(sizes), 12_000_000)
                self.assertGreater(sum(sizes), 3_000_000 if mode == 'auto' else 8_000_000)

    def test_scan_does_not_round_up_to_the_largest_vision_graph(self):
        from PIL import Image

        fixture = _pdf([
            b'<< /Type /Catalog /Pages 2 0 R >>',
            b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
            b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 920 1230] /Contents 4 0 R >>',
            _stream(b'0 0 1 rg 0 0 800 1200 re f'),
        ])
        _, _, encoded = pdf_worker.process(fixture)['pages'][0]
        with Image.open(BytesIO(base64.b64decode(encoded))) as image:
            self.assertLessEqual(round(image.width / 32) * round(image.height / 32), 1024)
            self.assertGreater(image.width * image.height, 980_000)
            self.assertAlmostEqual(image.width / image.height, 920 / 1230, delta=.002)

    def test_password_protected_and_empty_password_encryption_are_rejected(self):
        # Standard PDF security revision 2; the second vector uses an empty user password.
        for owner, user in ((b'91fa1f4546b6164d22883f1804485b0e722b7fb2d870d1b8e03ec0a4f01e2151',
                             b'2491982df27887c051c71ffb9d46bcf0701432ab662ef7bcdeb5b02b3042f6cd'),
                            (b'c92422687facee686e373f10b5c7d04738053152f7e2ee30e11c69ec442576ab',
                             b'ca1391d96ee32edafe6cd2ca685744b197741bdfafec10c060c7d7212dab2ee4')):
            fixture = _pdf([
                b'<< /Type /Catalog /Pages 2 0 R >>',
                b'<< /Type /Pages /Kids [3 0 R] /Count 1 >>',
                b'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>',
                b'<< /Filter /Standard /V 1 /R 2 /O <%s> /U <%s> /P -4 >>' % (owner, user),
            ]).replace(b'/Root 1 0 R', b'/Root 1 0 R /Encrypt 4 0 R /ID [<' + b'0' * 32 + b'> <' + b'0' * 32 + b'>]')
            with self.assertRaisesRegex(ValueError, 'encrypted'):
                pdf_worker.process(fixture)

    def test_truncated_and_rebuilt_xref_are_not_accepted(self):
        fixture = pdfcheck.pdf(1)
        damaged = fixture.replace(b'0000000015 00000 n', b'9999999999 00000 n')
        for data in (fixture[:-7], damaged, b'%PDF-1.4\n%%EOF\n'):
            with self.subTest(data=data[-30:]), self.assertRaises(ValueError):
                pdf_worker.process(data)
