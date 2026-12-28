from contextlib import closing
from hashlib import sha256
from importlib.util import find_spec
import io
import re
import unittest

from media_cases import Case, cases


HAS_PILLOW = find_spec('PIL') is not None
HAS_PYAV = find_spec('av') is not None
HAS_PDFIUM = find_spec('pypdfium2') is not None

# Reference swatches for identifying colors in decoded pixels, including lossy conversions.
_SWATCHES = {'red': (220, 40, 40), 'green': (25, 150, 65), 'blue': (40, 100, 220),
             'yellow': (245, 210, 35), 'purple': (145, 65, 200), 'orange': (240, 125, 25)}


def _color(rgb):
    distance, name = min((sum((a - b) ** 2 for a, b in zip(rgb, swatch)), name)
                         for name, swatch in _SWATCHES.items())
    return name if distance < 30 ** 2 else None


class GraderTest(unittest.TestCase):
    def test_case_ignores_case_and_separators_but_requires_the_whole_answer(self):
        case = Case('example', 'pdf', b'', 'application/pdf', '?', ('ORBIT-47', 'blue', 'blue'))
        for text in ('orbit-47, BLUE, blue', '  ORBIT-47\nblue;Blue.  '):
            with self.subTest(text=text):
                self.assertTrue(case.correct(text))
        for text in ('ORBIT-470, blue, blue', 'XORBIT-47, blue, blue', 'ORBIT-47-A, blue, blue',
                     'ORBIT-47, blueish, blue', 'ORBIT-47, blue', 'blue, ORBIT-47, blue',
                     'ORBIT-47, blue, blue, green', 'ORBIT-47, not blue, blue',
                     'Answer: ORBIT-47, blue, blue', 'ORBIT-47, blue, blue_',
                     'ORBIT-47, blue, blue..', 'ORBIT-47,, blue, blue', ''):
            with self.subTest(text=text):
                self.assertFalse(case.correct(text))

    def test_numbers_and_hyphenated_words_are_not_partial_matches(self):
        count = Case('example', 'image', b'', 'image/png', '?', ('4',))
        self.assertTrue(count.correct('4.'))
        for text in ('14', '04', '4.5', '-4', '4%', '4/4'):
            with self.subTest(text=text):
                self.assertFalse(count.correct(text))
        position = Case('example', 'image', b'', 'image/png', '?', ('top-left',))
        self.assertTrue(position.correct('TOP-LEFT'))
        for text in ('top left', 'left', 'top-left-hand', 'top-left or bottom-right'):
            with self.subTest(text=text):
                self.assertFalse(position.correct(text))


class FixtureTest(unittest.TestCase):
    def get_cases(self, kind):
        result = {case.name: case for case in cases(19, (kind,))}
        self.assertGreaterEqual(len(result), 4)
        mimes = {'image': 'image/png', 'video': 'video/mp4', 'pdf': 'application/pdf'}
        for case in result.values():
            self.assertEqual((case.kind, case.mime), (kind, mimes[kind]))
            self.assertTrue(case.data)
            words = re.findall(r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*', case.question.lower())
            self.assertFalse(set(map(str.lower, case.expected)).intersection(words), case.name)
        return result

    def assert_reproducible(self, before, kind):
        self.assertEqual(before, {case.name: case for case in cases(19, (kind,))})
        after = {case.name: case for case in cases(87, (kind,))}
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            self.assertNotEqual(before[name].data, after[name].data, name)
        self.assertTrue(any(before[name].expected != after[name].expected for name in before))

    @unittest.skipUnless(HAS_PILLOW, 'requires Pillow')
    def test_image_answers_follow_order_area_and_position(self):
        from PIL import Image, ImageDraw, ImageFont

        fixtures = self.get_cases('image')
        case = fixtures['image-shape-order']
        with Image.open(io.BytesIO(case.data)) as image:
            self.assertEqual(image.size, (2560, 1440))
            colors = tuple(_color(image.getpixel((x, 720))) for x in (320, 960, 1600, 2240))
            self.assertEqual(case.expected, colors)
            self.assertEqual(len(set(colors)), 4)
        case = fixtures['image-bar-chart']
        with Image.open(io.BytesIO(case.data)) as image:
            tops = {label: next(y for y in range(100, 460) if _color(image.getpixel((x, y))) == 'blue')
                    for label, x in zip('ABCD', (180, 360, 540, 720))}
            self.assertEqual(case.expected, (min(tops, key=tops.get), max(tops, key=tops.get)))
            self.assertEqual(len(set(tops.values())), 4)
        case = fixtures['image-ocr-label']
        with Image.open(io.BytesIO(case.data)) as image:
            # Re-render the answer independently and compare the label's actual pixels.
            ink = Image.new('RGB', (440, 105), 'white')
            ImageDraw.Draw(ink).text((0, 0), case.expected[0], font=ImageFont.load_default(size=76),
                                    fill=(27, 34, 47))
            shown = image.crop((130, 150, 570, 255))
            self.assertGreater(sum(shown.convert('L').histogram()[:80]), 1_000)
            self.assertEqual(shown.tobytes(), ink.tobytes())
        case = fixtures['image-position']
        with Image.open(io.BytesIO(case.data)) as image:
            dark = [name for name, point in (('top-left', (210, 170)), ('top-right', (590, 170)),
                                           ('bottom-left', (210, 430)), ('bottom-right', (590, 430)))
                    if max(image.getpixel(point)) < 90]
            self.assertEqual(case.expected, tuple(dark))
            self.assertEqual(len(dark), 1)
        self.assert_reproducible(fixtures, 'image')

    @unittest.skipUnless(HAS_PILLOW and HAS_PYAV, 'requires Pillow and PyAV')
    def test_video_holds_brief_event_and_return_survive_decoding(self):
        import av

        if 'libx264' not in av.codecs_available:
            self.skipTest('requires a PyAV build with the libx264 encoder')
        fixtures = self.get_cases('video')
        for name, case in fixtures.items():
            with self.subTest(case=name), av.open(io.BytesIO(case.data)) as container:
                duration = container.duration / av.time_base
                self.assertGreaterEqual(duration, 2)
                self.assertLessEqual(duration, 4)
                self.assertFalse(container.streams.audio)
                center, overlay, timestamps, locations, fingerprints = [], [], [], [], []
                for frame in container.decode(video=0):
                    pixels = frame.to_image()
                    center.append(_color(pixels.getpixel((240, 136))))
                    overlay.append(_color(pixels.getpixel((336, 136))))
                    timestamps.append(frame.time)
                    if name in ('video-holds', 'video-return'):
                        fingerprints.append(sha256(pixels.tobytes()).digest())
                    if name == 'video-motion':
                        occupied = [x for x in range(0, pixels.width, 4)
                                    if _color(pixels.getpixel((x, 136))) is not None]
                        locations.append((occupied[0] + occupied[-1]) / 2)
                self.assertGreater(len(timestamps), 2)
                self.assertTrue(all(a < b for a, b in zip(timestamps, timestamps[1:])))
                if name in ('video-holds', 'video-return'):
                    runs = [(color, i) for i, color in enumerate(center) if not i or center[i - 1] != color]
                    self.assertEqual(tuple(color for color, _ in runs), case.expected)
                    spans = [timestamps[i] for _, i in runs] + [duration]
                    self.assertTrue(all(b - a >= .9 for a, b in zip(spans, spans[1:])))
                    boundaries = [i for _, i in runs] + [len(fingerprints)]
                    for a, b in zip(boundaries, boundaries[1:]):
                        self.assertEqual(len(set(fingerprints[a:b])), 1)
                    if name == 'video-return':
                        self.assertEqual(fingerprints[0], fingerprints[-1])
                        self.assertNotEqual(center[0], runs[1][0])
                elif name == 'video-brief-event':
                    self.assertIsNone(overlay[0])
                    self.assertIsNone(overlay[-1])
                    shown = [i for i, color in enumerate(overlay) if color is not None]
                    self.assertGreaterEqual(timestamps[shown[-1]] - timestamps[shown[0]], .5)
                    self.assertEqual(shown, list(range(shown[0], shown[-1] + 1)))
                    self.assertEqual({overlay[i] for i in shown}, set(case.expected))
                elif name == 'video-motion':
                    delta = [b - a for a, b in zip(locations, locations[1:])]
                    direction = 'right' if all(step > 0 for step in delta) else 'left' if all(
                        step < 0 for step in delta) else None
                    self.assertGreater(abs(locations[-1] - locations[0]), 280)
                    self.assertEqual(case.expected, (direction,))
        self.assert_reproducible(fixtures, 'video')

    @unittest.skipUnless(HAS_PDFIUM and HAS_PILLOW, 'requires pypdfium2 and Pillow')
    def test_pdf_visible_material_matches_answers(self):
        from PIL import Image, ImageDraw, ImageFont
        from pypdfium2 import PdfDocument, PdfImage

        fixtures = self.get_cases('pdf')
        with PdfDocument(fixtures['pdf-page-codes'].data) as pdf:
            self.assertEqual(len(pdf), 3)
            codes = []
            for page in pdf:
                with closing(page), closing(page.get_textpage()) as text:
                    codes.extend(re.findall(r'\b[A-Z]+-[0-9]{3}\b', text.get_text_range()))
            self.assertEqual(fixtures['pdf-page-codes'].expected, tuple(codes))
        with PdfDocument(fixtures['pdf-table'].data) as pdf, closing(pdf[0]) as page, \
                closing(page.get_textpage()) as text:
            self.assertEqual(text.get_text_bounded(66, 578, 165, 615).strip(), 'QA')
            self.assertEqual(text.get_text_bounded(66, 464, 165, 507).strip(), 'WEST')
            target = text.get_text_bounded(326, 464, 510, 507).strip()
            self.assertEqual(fixtures['pdf-table'].expected, (target,))
        case = fixtures['pdf-raster-code']
        with PdfDocument(case.data) as pdf, closing(pdf[0]) as page, closing(page.get_textpage()) as text:
            self.assertEqual(text.get_text_range(), '')
            self.assertFalse(pdf.get_metadata_dict(skip_empty=True))
            self.assertNotIn(case.expected[0].encode(), case.data)
            (embedded,) = (obj for obj in page.get_objects() if isinstance(obj, PdfImage))
            scan = Image.frombytes('L', embedded.get_px_size(), bytes(embedded.get_data(decode_simple=True)))
            written = scan.crop((65, 130, 665, 245))
            expected = Image.new('L', written.size, 246)
            ImageDraw.Draw(expected).text((0, 0), case.expected[0], font=ImageFont.load_default(size=92), fill=19)
            self.assertGreater(sum(written.histogram()[:80]), 1_500)
            self.assertEqual(written.tobytes(), expected.tobytes())
            with closing(page.render()) as rendered:
                region = rendered.to_pil().convert('L').crop((80, 330, 534, 460))
                self.assertGreater(sum(region.histogram()[:80]), 500)
        case = fixtures['pdf-mixed-graphic']
        with PdfDocument(case.data) as pdf, closing(pdf[0]) as page, closing(page.get_textpage()) as text:
            self.assertIn('EAST', text.get_text_bounded(402, 574, 528, 610))
            with closing(page.render()) as rendered:
                self.assertEqual(case.expected, (_color(rendered.to_pil().convert('RGB').getpixel((458, 300))),))
        self.assert_reproducible(fixtures, 'pdf')


if __name__ == '__main__':
    unittest.main()
