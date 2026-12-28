"""In-memory synthetic benchmark attachments (import as ``media_cases`` with tools on sys.path)."""

from collections.abc import Iterator
from dataclasses import dataclass
import io
import random
import re
import zlib


_SEPARATORS = re.compile(r'\s*[,;]\s*|\s+')


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    data: bytes
    mime: str
    question: str
    expected: tuple[str, ...]

    def correct(self, text: str) -> bool:
        """Require just the ordered answer, ignoring case, separators and one final period."""
        values = _SEPARATORS.split(text.strip().removesuffix('.').lower())
        return tuple(values) == tuple(value.lower() for value in self.expected)


_COLORS = {'red': (220, 40, 40), 'green': (25, 150, 65), 'blue': (40, 100, 220),
           'yellow': (245, 210, 35), 'purple': (145, 65, 200), 'orange': (240, 125, 25)}
_COLOR_NAMES = tuple(_COLORS)
_CODE_LETTERS = 'ACDEFHJKMNPRSTWXY'
_CODE_DIGITS = '23456789'
_INK = (27, 34, 47)
_PAPER = (248, 249, 251)


def _code(rng):
    return ''.join(rng.choices(_CODE_LETTERS, k=4)) + '-' + ''.join(rng.choices(_CODE_DIGITS, k=3))


def _codes(rng, count):
    # Each printed code must be unique even in documents with distractor codes.
    values = {}
    while len(values) < count:
        values[_code(rng)] = None
    return tuple(values)


def _drawing(size, background=_PAPER):
    from PIL import Image, ImageDraw

    image = Image.new('RGB', size, background)
    return image, ImageDraw.Draw(image)


def _font(size):
    from PIL import ImageFont

    return ImageFont.load_default(size=size)


def _png(name, image, question, expected):
    with io.BytesIO() as buf:
        image.save(buf, 'PNG', compress_level=3)
        return Case(name, 'image', buf.getvalue(), 'image/png', question, expected)


def _shape(draw, shape, x, y, r, color):
    box = (x - r, y - r, x + r, y + r)
    if shape == 'circle':
        draw.ellipse(box, fill=color)
    elif shape == 'square':
        draw.rectangle(box, fill=color)
    elif shape == 'triangle':
        draw.polygon(((x, y - r), (x + r, y + r), (x - r, y + r)), fill=color)
    else:  # diamond
        draw.polygon(((x, y - r), (x + r, y), (x, y + r), (x - r, y)), fill=color)


def _image_order(name, rng):
    colors = tuple(rng.sample(_COLOR_NAMES, 4))
    shapes = rng.sample(('circle', 'square', 'triangle', 'diamond'), 4)
    image, draw = _drawing((2560, 1440))
    for x, color, shape in zip((320, 960, 1600, 2240), colors, shapes):
        _shape(draw, shape, x, 720, rng.randrange(210, 251), _COLORS[color])
    return _png(name, image, 'What are the colors of the shapes from left to right? '
                             'Reply with only the four colors, separated by commas.', colors)


def _image_ocr(name, rng):
    primary, alternate = _codes(rng, 2)
    image, draw = _drawing((1024, 576))
    draw.rounded_rectangle((72, 52, 952, 524), radius=18, fill='white', outline=_INK, width=4)
    label, code = _font(28), _font(76)
    draw.text((130, 105), 'PRIMARY CODE', font=label, fill=_INK)
    draw.text((130, 150), primary, font=code, fill=_INK)
    draw.line((130, 290, 894, 290), fill=(172, 181, 196), width=2)
    draw.text((130, 325), 'ALTERNATE CODE', font=label, fill=_INK)
    draw.text((130, 370), alternate, font=code, fill=_INK)
    return _png(name, image, 'What is the PRIMARY CODE on the label? Reply with only that code.', (primary,))


def _image_chart(name, rng):
    image, draw = _drawing((900, 560))
    heights = dict(zip('ABCD', rng.sample(range(100, 353, 28), 4)))
    draw.text((450, 42), 'Samples by group', anchor='mt', font=_font(34), fill=_INK)
    draw.line((80, 90, 80, 460, 820, 460), fill=_INK, width=4)
    label = _font(38)
    for x, (letter, height) in zip((180, 360, 540, 720), heights.items()):
        draw.rectangle((x - 46, 460 - height, x + 46, 459), fill=_COLORS['blue'])
        draw.text((x, 484), letter, anchor='mt', font=label, fill=_INK)
    expected = (max(heights, key=heights.get), min(heights, key=heights.get))
    return _png(name, image, 'Which bar is tallest and which is shortest? '
                             'Reply with only the two labels in that order, separated by commas.', expected)


def _image_position(name, rng):
    image, draw = _drawing((800, 600))
    positions = ('top-left', 'top-right', 'bottom-left', 'bottom-right')
    target = rng.choice(positions)
    for i, position in enumerate(positions):
        x, y = (210, 590)[i % 2], (170, 430)[i // 2]
        draw.rounded_rectangle((x - 122, y - 92, x + 122, y + 92), radius=18,
                               fill='white', outline=(151, 161, 177), width=4)
        radius = rng.randrange(45, 68)
        if position == target:
            _shape(draw, 'diamond', x, y, radius, _INK)
        else:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=_INK, width=7)
    return _png(name, image, 'Which cell of the two-by-two grid contains the filled diamond? '
                             'Use top or bottom for the row and left or right for the column. '
                             'Reply with only the row and column joined by a hyphen.', (target,))


_SIZE = (480, 272)
_FPS = 8


def _scene(color, shape, radius, *, x=240, y=136, event=None):
    image, draw = _drawing(_SIZE)
    _shape(draw, shape, x, y, radius, _COLORS[color])
    if event is not None:
        _shape(draw, 'triangle', 336, y, 48, _COLORS[event])
    return image


def _mp4(name, stages, question, expected):
    import av

    with io.BytesIO() as buf:
        with av.open(buf, mode='w', format='mp4') as container:
            # Lossless compression after YUV conversion keeps held and returning frames pixel-identical.
            stream = container.add_stream('libx264', rate=_FPS,
                                          options={'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': '0'})
            codec = stream.codec_context
            codec.width, codec.height = _SIZE
            codec.pix_fmt = 'yuv420p'
            codec.thread_count = 1
            pts = 0
            for image, count in stages:
                frame = av.VideoFrame.from_image(image).reformat(format=codec.pix_fmt)
                for _ in range(count):
                    frame.pts = pts
                    container.mux(stream.encode(frame))
                    pts += 1
            container.mux(stream.encode())
        return Case(name, 'video', buf.getvalue(), 'video/mp4', question, expected)


def _video_holds(name, rng):
    first, last = rng.sample(_COLOR_NAMES, 2)
    radius, y = rng.randrange(66, 86), rng.randrange(120, 153)
    stages = ((_scene(first, 'circle', radius, y=y), 12), (_scene(last, 'square', radius, y=y), 12))
    return _mp4(name, stages, 'What color is the first shape and what color is the final shape? '
                              'Reply with only those colors in order, separated by a comma.', (first, last))


def _video_event(name, rng):
    base, event = rng.sample(_COLOR_NAMES, 2)
    radius, y = rng.randrange(47, 63), rng.randrange(120, 153)
    background = _scene(base, 'circle', radius, x=152, y=y)
    stages = ((background, 10), (_scene(base, 'circle', radius, x=152, y=y, event=event), 8), (background, 10))
    return _mp4(name, stages, 'What color is the triangle that briefly appears beside the circle? '
                              'Reply with only the color.', (event,))


def _video_return(name, rng):
    first, middle = rng.sample(_COLOR_NAMES, 2)
    radius, y = rng.randrange(65, 88), rng.randrange(120, 153)
    start = _scene(first, 'square', radius, y=y)
    stages = ((start, 8), (_scene(middle, 'diamond', radius, y=y), 12), (start, 8))
    return _mp4(name, stages, 'What are the colors of the shapes across the three successive stages? '
                              'Reply with only the three colors in order, separated by commas.', (first, middle, first))


def _video_motion(name, rng):
    color = rng.choice(_COLOR_NAMES)
    radius = rng.randrange(33, 57)
    direction = rng.choice(('left', 'right'))
    y = rng.randrange(120, 153)
    steps = range(24) if direction == 'right' else range(23, -1, -1)
    stages = ((_scene(color, 'circle', radius, x=79 + 14 * i, y=y), 1) for i in steps)
    return _mp4(name, stages, 'Which side of the frame does the moving circle travel toward? '
                              'Reply with only the side, as one word.', (direction,))


def _pdf(name, data, question, expected):
    return Case(name, 'pdf', data, 'application/pdf', question, expected)


def _pdf_codes(name, rng):
    from pdfcheck import text_pdf

    codes = _codes(rng, 3)
    pages = [[f'PAGE {i}', f'CODE {code}'] for i, code in enumerate(codes, 1)]
    return _pdf(name, text_pdf(pages, size=44), 'List the three CODE values in page order. '
                                               'Reply with only those codes, separated by commas.', codes)


def _label(text, x, y, size):
    return f'0 g BT /F1 {size} Tf {x} {y} Td ({text}) Tj ET\n'


def _pdf_table(name, rng):
    from pdfcheck import pdf_streams

    codes = _codes(rng, 3)
    stream = _label('QA', 72, 590, 24)
    stream += '0.65 G 72 414 460 155 re S\n'
    stream += ''.join(f'72 {y} m 532 {y} l S\n' for y in (536, 505, 459))
    stream += ''.join(f'{x} 414 m {x} 569 l S\n' for x in (187, 321))
    for column, x in zip(('SITE', 'STATUS', 'CODE'), (72, 198, 332)):
        stream += _label(column, x, 546, 18)
    for y, site, status, value in zip((511, 478, 436), ('NORTH', 'WEST', 'SOUTH'),
                                      ('READY', 'READY', 'REVIEW'), codes):
        for cell, x in zip((site, status, value), (72, 198, 332)):
            stream += _label(cell, x, y, 19)
    return _pdf(name, pdf_streams([stream.encode('ascii')]),
                'What is the CODE in the WEST row of the table? Reply with only that code.', (codes[1],))


def _pdf_raster(name, rng):
    from PIL import Image, ImageDraw
    from pdfcheck import pdf_streams

    code = _code(rng)
    width, height = 816, 440
    image = Image.new('L', (width, height), 246)
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 10, 805, 429), outline=104, width=2)
    draw.text((65, 76), 'REFERENCE CODE', font=_font(42), fill=32)
    draw.text((65, 130), code, font=_font(92), fill=19)
    # An inline image needs no image object or resources beyond pdf_streams' page builder.
    # ASCIIHex wraps compressed grayscale samples so binary data cannot contain an inline EI marker.
    samples = zlib.compress(image.tobytes(), level=3).hex().encode('ascii')
    stream = (f'q 510 0 0 275 51 260 cm\nBI /W {width} /H {height} /BPC 8 /CS /G '
              '/F [/AHx /Fl] ID\n').encode('ascii') + samples + b'>\nEI\nQ'
    return _pdf(name, pdf_streams([stream]), 'What is the REFERENCE CODE on the scanned label? '
                                            'Reply with only that code.', (code,))


def _pdf_mixed(name, rng):
    from pdfcheck import pdf_streams

    colors = rng.sample(_COLOR_NAMES, 2)
    stream = _label('Color samples', 72, 690, 26)
    for label, color, x in zip(('WEST', 'EAST'), colors, (72, 402)):
        stream += _label(label, x, 582, 24)
        r, g, b = (c / 255 for c in _COLORS[color])
        size = rng.randrange(107, 123)
        stream += f'{r:.4f} {g:.4f} {b:.4f} rg {x} 436 {size} {size} re f\n'
    return _pdf(name, pdf_streams([stream.encode('ascii')]),
                'What color is the square labeled EAST? Reply with only the color.', (colors[1],))


_BUILDERS = {
    'image': (('image-shape-order', _image_order), ('image-ocr-label', _image_ocr),
              ('image-bar-chart', _image_chart), ('image-position', _image_position)),
    'video': (('video-holds', _video_holds), ('video-brief-event', _video_event),
              ('video-return', _video_return), ('video-motion', _video_motion)),
    'pdf': (('pdf-page-codes', _pdf_codes), ('pdf-table', _pdf_table),
            ('pdf-raster-code', _pdf_raster), ('pdf-mixed-graphic', _pdf_mixed)),
}


def cases(seed: int, kinds: tuple[str, ...] = ('image', 'video', 'pdf')) -> Iterator[Case]:
    """Yield one attachment at a time, in kind order; filtering leaves other fixtures unchanged.

    Image and scanned PDF cases require Pillow; video also requires PyAV with libx264.
    Encoded bytes repeat for a fixed seed within the same media library versions.
    """
    for kind in kinds:
        if kind not in _BUILDERS:
            raise ValueError(f'unknown media kind: {kind!r}')
        for name, build in _BUILDERS[kind]:
            yield build(name, random.Random(f'{seed}/{name}'))
