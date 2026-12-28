#!/usr/bin/env python3
"""Read text out of pictures: an exact-transcription suite for the served model, a local Tesseract cross-check and
a transcription helper for callers (Python standard library only at import; Pillow and DejaVu lazily).

  tools/ocr_lab.py --receipt FILE                       built-in bilingual suite, model transcription
  tools/ocr_lab.py --receipt FILE --tesseract           the same, plus a local Tesseract cross-check of each image
  tools/ocr_lab.py --receipt FILE --image PNG --transcript TXT
                                                        one external screenshot and its matching transcript

Everything is generated here except an --image you name: a synthetic code editor, printed notices, serial labels,
a stock table and the quality lab's own bitmap-font lines, in English and Russian. They are drawn with DejaVu
through Pillow, which the external image check also needs. Tesseract runs as a local subprocess on the
same picture; nothing is uploaded anywhere. The request is never told the expected text, and the reply is scored
against it by character error rate (CER) and an exact-match rule, apart from a reply that cannot be parsed at all.

Per picture the suite compares whole-image reading, an enlarged crop, and overlapping tiles recombined, so the
receipt shows which method suits screenshots, small print and serial numbers.

The receipt (schema ocr-lab-v1) keeps ids, method, sizes, CER, exact flags and hashes: no picture text, no
transcript, no reply. Exit codes as client.py: 0 pass, 1 fail, 2 could not run, 3 a check could not be verified.
"""
import argparse
import functools
import hashlib
import os
import subprocess
import time
import json
from pathlib import Path
import random
import re
import sys
from urllib.parse import urlsplit
import uuid

sys.dont_write_bytecode = True
import applied_cases
import client
from receipts import write_receipt
from request_policy import reasoning
import visioncheck

SCHEMA = 'ocr-lab-v1'
METHODS = ('whole', 'crop', 'tiles')
MAX_IMAGE_BYTES = 32 << 20            # the server's limit for an inline image
MAX_PIXELS = 16_777_216               # the checkpoint's image processor: 4096 x 4096
MAX_SIDE = 4096
TESS_TIMEOUT = 120                    # seconds per Tesseract invocation, including start-up
MAX_TRANSCRIPT_BYTES = 16384          # one screenshot, not a document corpus
OUTPUT_LIMIT = 65536                  # maximum retained bytes of a Tesseract reading
REPLY_TOKENS = 1024                   # enough for the longest reply the suite asks for
MAX_TILES = 16
OVERLAP = 0.25                        # fraction of a tile shared with the next one
OUTCOME = ('PASS', 'FAIL', 'CANNOT RUN', 'UNCHECKED')

# ---- text scoring ----


def normalise(text):
    """Case-sensitive; collapse horizontal whitespace and ignore empty lines for the layout-tolerant CER."""
    return '\n'.join(' '.join(line.split()) for line in text.strip().splitlines() if line.strip())


def cer(hyp, ref):
    """Character error rate of hyp against ref: Levenshtein distance over normalised text, divided by the reference
    length (0.0 for two empty strings). Not clamped: a guess longer than its reference can exceed 1."""
    hyp, ref = normalise(hyp), normalise(ref)
    if not ref:
        return 0.0 if not hyp else 1.0
    if not hyp:
        return 1.0
    # Myers' bit-vector Levenshtein: one Python integer per column mask instead of a cell per character pair.
    if hyp == ref:
        return 0.0
    pattern, text = sorted((ref, hyp), key=len)
    masks = {}
    for i, c in enumerate(pattern):
        masks[c] = masks.get(c, 0) | (1 << i)
    distance = len(pattern)
    top = 1 << (distance - 1)
    positive, negative = -1, 0
    for c in text:
        match = masks.get(c, 0)
        vertical = match | negative
        horizontal = (((match & positive) + positive) ^ positive) | match
        plus = negative | ~(horizontal | positive)
        minus = positive & horizontal
        distance += bool(plus & top) - bool(minus & top)
        plus, minus = (plus << 1) | 1, minus << 1
        positive, negative = minus | ~(vertical | plus), plus & vertical
    return round(distance / len(ref), 4)


def score(hyp, ref):
    """CER tolerates horizontal layout; exact requires every non-blank line, including case and spacing."""
    return cer(hyp, ref), reference_of(hyp.splitlines()) == reference_of(ref.splitlines())


def reference_of(lines):
    """What a reading is compared with: the transcript's non-blank lines, in order."""
    return '\n'.join(line for line in lines if line.strip())


def parse_reply(content):
    """The transcript a reply carries, or None when it carries none. The instruction asks for JSON: a list of
    strings, or a single string. Plain prose (a refusal, a description, a Markdown table) is a parse failure, never
    a reading that is then scored as wrong characters."""
    if not isinstance(content, str) or not content.strip():
        return None
    text = content.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', text, re.S)
    try:
        value = json.loads(fenced.group(1) if fenced else text)
    except (ValueError, RecursionError):
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(line, str) for line in value):
        return '\n'.join(value)
    return None

# ---- pictures: DejaVu through Pillow ----

FONT_DIR = Path('/usr/share/fonts/truetype/dejavu')
FONTS = {'sans': 'DejaVuSans.ttf', 'mono': 'DejaVuSansMono.ttf', 'serif': 'DejaVuSerif.ttf'}
PAPER, INK = (255, 255, 255), (0, 0, 0)
Image = ImageChops = ImageDraw = None     # Pillow's modules, imported by pillow() on first use


def pillow():
    """PIL.Image when Pillow is installed, else None. Pillow is imported here, never at module import, so the
    scoring, tiling and client code below run without it."""
    global Image, ImageChops, ImageDraw
    if Image is None:
        try:
            from PIL import Image as image, ImageChops as chops, ImageDraw as draw
            Image, ImageChops, ImageDraw = image, chops, draw
        except ImportError:
            Image = ImageChops = ImageDraw = False
    return Image or None


@functools.lru_cache(maxsize=32)
def truetype(kind, size):
    """A cached DejaVu font of `size` px, or None when Pillow or the font file is missing."""
    if not pillow() or not (FONT_DIR / FONTS[kind]).is_file():
        return None
    try:
        from PIL import ImageFont
        return ImageFont.truetype(str(FONT_DIR / FONTS[kind]), size)
    except Exception:  # a font Pillow cannot load is the same as a missing one
        return None


def render(size, items, background=PAPER):
    """A page from (x, y, text, font kind, px, colour) items, drawn with DejaVu. Returns (image, png bytes).
    Needs Pillow and the fonts: build() refuses to run without them."""
    image = pillow().new('RGB', size, background)
    draw = ImageDraw.Draw(image)
    for x, y, text, kind, px, colour in items:
        draw.text((x, y), text, font=truetype(kind, px), fill=colour)
    return image, png_of(image)


def png_of(image):
    import io
    buffer = io.BytesIO()
    image.save(buffer, 'PNG')
    return buffer.getvalue()


def load_image(data):
    """A loaded RGB PIL image from image bytes, refusing oversized input before any pixel is produced."""
    import io
    if not isinstance(data, bytes) or not 8 <= len(data) <= MAX_IMAGE_BYTES:
        raise client.ApiError(f'the image must be between 8 bytes and {MAX_IMAGE_BYTES >> 20} MiB')
    if not pillow():
        raise client.ApiError('reading a picture needs Pillow (python3-pil); it is not installed')
    try:
        with Image.open(io.BytesIO(data)) as opened:   # reads the header only: no pixels yet
            if opened.width * opened.height > MAX_PIXELS or max(opened.size) > MAX_SIDE:
                raise client.ApiError(f'the image exceeds {MAX_SIDE} x {MAX_SIDE} pixels '
                                      f'({opened.width}x{opened.height})')
            opened.load()
            return opened.convert('RGB')
    except client.ApiError:
        raise
    except Exception:
        raise client.ApiError('the image cannot be decoded: supply a PNG or another format Pillow reads') from None


def crop(image, box):
    return image.crop(tuple(max(0, v) for v in box))


def enlarge(image, factor):
    """Nearest-neighbour enlargement by a whole factor: glyphs keep their edges, nothing is resampled."""
    return image.resize((image.width * factor, image.height * factor), Image.NEAREST)


def text_bounds(image):
    """(x0, y0, x1, y1) of the picture without its uniform borders: a screenshot's plain margin goes, its window
    chrome and text stay. One C-level difference per call, so a 4096 x 4096 picture costs milliseconds."""
    w, h = image.size
    changed = ImageChops.difference(image, Image.new('RGB', image.size, image.getpixel((0, 0)))).getbbox()
    if changed is None:
        return 0, 0, w, h                # one flat colour: there is no content to crop to
    return changed


def tiles(image, size=320, overlap=OVERLAP):
    """Full-width overlapping bands: never split the words or cells on a line across horizontal tiles."""
    import math
    w, h = image.size
    if not 0 <= overlap < 1 or size < 1:
        raise ValueError('invalid tile overlap or size')
    if h <= size:
        return [(0, 0, w, h)]
    step = max(1, int(size * (1 - overlap)))
    bands = min(MAX_TILES, 1 + math.ceil((h - size) / step))
    height = max(size, math.ceil(h / (1 + (bands - 1) * (1 - overlap))))
    # Inspect only rows near cuts; do not allocate a second image just to find the whitespace.
    def blank(y):
        return all(lo == hi for lo, hi in image.crop((0, y, w, y+1)).getextrema())
    result = []
    for i in range(bands):
        start = round(i * (h - height) / (bands - 1))
        end = start + height
        start = next((y for y in range(start, max(-1, start - 24), -1) if blank(y)), start)
        end = next((y for y in range(end, min(h, end + 24)) if blank(y)), end)
        result.append((0, start, w, end - start))
    return result


ASK = {
    'en': 'Transcribe every piece of text in this picture exactly as written, top to bottom, one line per line. '
          'Keep the characters, digits, punctuation and spelling. Do not translate, correct or explain. '
          'Separate table columns with one space. Include line numbers followed by one space, then any code indentation. '
          'Reply with JSON only: a list of strings, one per line of text.',
    'ru': 'Перепиши весь текст на этой картинке точно как написано, сверху вниз, по одной строке на строку. '
          'Сохрани буквы, цифры, знаки препинания и написание. Не переводи, не исправляй и не объясняй. '
          'Разделяй столбцы одним пробелом. После номера строки ставь пробел, затем сохраняй отступ кода. '
          'Ответь только JSON: список строк, по одной на каждую строку текста.'}
LANG = {'en': 'eng', 'ru': 'rus+eng'}


def message(png, language='en'):
    return [{'role': 'user', 'content': [visioncheck.image_part(png), {'type': 'text', 'text': ASK[language]}]}]


# ---- fixtures: generated bilingual pictures and their transcripts ----

CODE = (
    'def total(prices, rate):',
    '    return round(sum(prices) * rate, 2)',
    '',
    'class Depot:',
    '    def __init__(self, name, stock):',
    '        self.name = name',
    '        self.stock = stock',
    '',
    '    def take(self, count):',
    '        if count > self.stock:',
    '            raise ValueError("stock is empty")',
    '        self.stock -= count',
    '        return self.stock',
    '',
    'def report(depots, rate=1.2):',
    '    return {d.name: total([d.stock], rate) for d in depots}',
)
DOC_EN = (
    'NOTICE OF MAINTENANCE',
    'Harbor Line Railway, North Depot',
    '',
    'Service on the Meadow branch is suspended from 6:40 until 9:15 on Tuesday.',
    'Replacement buses leave from Quay Street every twelve minutes.',
    'Passengers holding a timed ticket may use it on any later train.',
    'We regret the delay and thank you for your patience.',
    '',
    'Reference: HLR-4417-EN',
)
DOC_RU = (
    'УВЕДОМЛЕНИЕ О РЕМОНТЕ',
    'Северная линия, депо Ясень',
    '',
    'Движение по ветке Полевая приостановлено с 6:40 до 9:15 во вторник.',
    'Автобусы отправляются от улицы Причальная каждые двенадцать минут.',
    'Пассажиры с билетом на время могут воспользоваться любым поздним поездом.',
    'Приносим извинения за задержку и благодарим за терпение.',
    '',
    'Номер для справок: СЛ-4417-RU',
)
SERIALS = ('SN 4T7K-9Q2M-81CX', 'SN 7H3P-5R8N-42KD', 'SN 2W9B-6X4L-07VF', 'SN 9C5Y-1Z6T-83MQ', 'SN 8K2R-4J7D-65UN')
TABLE_HEAD = ('Код', 'Наименование', 'Кол-во', 'Цена')
TABLE_ROWS = (('A-17', 'Болт M8', '240', '12.40'), ('B-04', 'Гайка M8', '500', '4.10'),
              ('C-91', 'Шайба 8', '1000', '1.05'), ('D-23', 'Винт M6x20', '120', '18.30'),
              ('E-55', 'Дюбель 8', '720', '6.75'))
COLUMNS = (60, 230, 620, 800, 1040)


def editor(language):
    """A synthetic code editor: a title bar, a line-number gutter and a syntax-coloured listing."""
    leading, top, left, width = 28, 68, 112, 980
    height = top + len(CODE) * leading + 24
    image = pillow().new('RGB', (width, height), (30, 31, 34))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, width, 42), fill=(43, 45, 48))
    for i, colour in enumerate(((255, 95, 87), (254, 188, 46), (40, 200, 64))):
        draw.ellipse((16 + 28 * i, 14, 34 + 28 * i, 32), fill=colour)
    title = 'depot.py — ' + language
    draw.text((104, 11), title, font=truetype('sans', 16), fill=(200, 200, 200))
    lines = [title]
    for i, source in enumerate(CODE):
        line = source.replace('stock is empty', 'нет товара') if language == 'ru' else source
        lines.append((str(i + 1) + ' ' + line).rstrip())
        draw.text((20, top + i * leading), str(i + 1), font=truetype('mono', 14), fill=(111, 115, 122))
        draw.text((left, top + i * leading), line, font=truetype('mono', 18), fill=(210, 214, 220))
    return (image, png_of(image)), lines


def document(language):
    lines = DOC_EN if language == 'en' else DOC_RU
    items = [(60, 40, lines[0], 'serif', 32, INK), (60, 96, lines[1], 'sans', 20, (60, 60, 60))]
    items += [(60, 160 + 40 * i, line, 'serif', 22, INK) for i, line in enumerate(lines[3:-1]) if line]
    items.append((60, 160 + 40 * (len(lines) - 3), lines[-1], 'mono', 18, (90, 90, 90)))
    return render((1180, 620), items)


def serials(language):
    """A sheet of device labels. The Russian one adds a Cyrillic model line, so the two pictures differ."""
    title = 'DEVICE LABELS — batch 41' if language == 'en' else 'ЭТИКЕТКИ УСТРОЙСТВ — партия 41'
    items = [(80, 30, title, 'sans', 18, (70, 70, 70))]
    items += [(80, 78 + 64 * i, s, 'mono', 32, INK) for i, s in enumerate(SERIALS)]
    return render((900, 78 + 64 * len(SERIALS) + 30), items), [title, *SERIALS]


def table():
    items = [(COLUMNS[i], 40, h, 'sans', 22, INK) for i, h in enumerate(TABLE_HEAD)]
    for r, row in enumerate(TABLE_ROWS):
        items += [(COLUMNS[i], 104 + 44 * r, cell, 'mono' if i != 1 else 'sans', 20, INK) for i, cell in enumerate(row)]
    image, png = render((1120, 104 + 44 * len(TABLE_ROWS) + 40), items)
    if image is not None:
        d = ImageDraw.Draw(image)
        d.line((60, 84, 1060, 84), fill=INK, width=2)
        for r in range(len(TABLE_ROWS) + 1):
            d.line((60, 84 + 44 * r, 1060, 84 + 44 * r), fill=(150, 150, 150), width=1)
        for x in COLUMNS[1:]:
            d.line((x - 14, 84, x - 14, 84 + 44 * len(TABLE_ROWS)), fill=(150, 150, 150), width=1)
        return image, png_of(image)
    return image, png


def build():
    """[(id, kind, language, (image, png), transcript lines)] in run order. Every picture is generated from fixed
    text, and the quality lab's own bitmap-font lines are the last entry (the existing OCR baseline)."""
    if pillow() is None or any(truetype(kind, 12) is None for kind in FONTS):
        raise client.ApiError('the built-in pictures need Pillow and the DejaVu fonts (python3-pil, fonts-dejavu)')
    bitmap = applied_cases.ocr_lines(random.Random('ac-ocr'))
    out = []
    for language in ('en', 'ru'):
        out.append((f'editor-{language}', 'editor', language, *editor(language)))
        out.append((f'document-{language}', 'document', language, document(language),
                    list(DOC_EN if language == 'en' else DOC_RU)))
        picture, lines = serials(language)
        out.append((f'serials-{language}', 'serials', language, picture, lines))
    out.append(('table-ru', 'table', 'ru', table(), [' '.join(r) for r in (TABLE_HEAD, *TABLE_ROWS)]))
    out.append(('baseline-bitmap', 'baseline', 'en', (None, applied_cases.ocr_canvas(bitmap).png()), bitmap))
    return out


# ---- Tesseract: a local, bounded subprocess ----

def tess_env():
    keep = ('PATH', 'LD_LIBRARY_PATH', 'TESSDATA_PREFIX', 'LANG', 'LC_ALL')
    return {k: os.environ[k] for k in keep if k in os.environ} | {'OMP_THREAD_LIMIT': '1'}


def tesseract(png, language, binary='tesseract'):
    """Only a generated or re-encoded PNG goes to the local reader; no credentials in its environment."""
    import tempfile
    from code_sandbox import read_bounded
    with tempfile.TemporaryDirectory(prefix='ocr-lab-') as folder:
        path = Path(folder, 'page.png')
        path.write_bytes(png)
        try:
            args = [binary, str(path), 'stdout', '--psm', '6', '-l', LANG[language]]
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  cwd=folder, env=tess_env()) as proc:
                result = read_bounded(proc, TESS_TIMEOUT, OUTPUT_LIMIT)
        except FileNotFoundError:
            raise client.ApiError('tesseract is not on PATH') from None
        except (OSError, subprocess.SubprocessError):
            raise client.ApiError('tesseract could not be run') from None
    if result is None:
        raise client.ApiError('tesseract failed, exceeded the output bound or timed out')
    return result.decode('utf-8', 'replace').replace('\x0c', '\n')


def read_local(image_bytes, language):
    """Extract a bounded transcript locally; send neither the image nor the expected text to a model."""
    return tesseract(png_of(load_image(image_bytes)), language)


def transcribe(image_bytes, method='whole', ask=None, *, language='en', max_tokens=REPLY_TOKENS):
    """The text a picture shows, as one string, or None when the reply carried no transcript.

    ask(messages, *, max_tokens, **extra) -> client.Reply is the caller's: it owns thinking, sampling and request
    logging. method is 'whole' (the picture as it is), 'crop' (the text band, enlarged) or 'tiles' (overlapping
    tiles read one after another and recombined). The reference text never enters a request."""
    if method not in METHODS:
        raise ValueError(f'method must be one of {", ".join(METHODS)}')
    def read(png):
        reply = (ask or client.chat)(message(png, language), max_tokens=max_tokens)
        if reply.finish_reason != 'stop' or reply.tool_calls:
            return None
        return parse_reply(reply.content)

    image = load_image(image_bytes)
    if method == 'whole':
        return read(image_bytes)
    if method == 'crop':
        band = crop(image, text_bounds(image))
        factor = 1
        while (factor < 4 and max(band.size) * (factor + 1) <= 2048
               and band.width * band.height * (factor + 1) ** 2 <= MAX_PIXELS):
            factor += 1
        if factor > 1:
            band = enlarge(band, factor)
        return read(png_of(band))
    texts = []
    for x, y, w, h in tiles(image):
        piece = crop(image, (x, y, x + w, y + h))
        text = read(png_of(piece))
        if text is None:
            return None
        texts.append(text)
    return recombine(texts)


def recombine(texts):
    """Join the transcripts of overlapping tiles: the last lines of one tile that repeat the first lines of the
    next are kept once."""
    out = []
    for text in texts:
        lines = [line for line in text.splitlines() if line.strip()]
        drop = 0
        for size in range(min(len(out), len(lines)), 0, -1):
            if out[-size:] == lines[:size]:
                drop = size
                break
        lines = lines[drop:]
        out.extend(lines)
    return '\n'.join(out)


# ---- measurement ----

SETTINGS = {'max_tokens': REPLY_TOKENS, 'seed': 4321, 'thinking': False, 'temperature': 0.0}


def sha(value) -> str:
    return hashlib.sha256(value if isinstance(value, bytes) else value.encode()).hexdigest()


def png_size(png):
    """(width, height) from a PNG header, without decoding the picture."""
    import struct
    if png[:8] != b'\x89PNG\r\n\x1a\n' or png[12:16] != b'IHDR':
        raise client.ApiError('a generated picture is not a PNG')
    return dict(zip(('width', 'height'), struct.unpack('>II', png[16:24])))


def scored(text, reference):
    """CER, exact flag and the size of a reading. None text is a parse failure: kept apart from wrong characters."""
    if text is None:
        return {'status': 'unparsed', 'parsed': False, 'cer': None, 'exact': None}
    got = normalise(text)
    rate, exact = score(text, reference)
    return {'status': 'parsed', 'parsed': True, 'cer': rate, 'exact': exact, 'chars': len(got),
            'lines': got.count('\n') + 1 if got else 0, 'out_sha256': sha(got)}


def verdict(row):
    """'pass', 'fail', 'parse' or 'error'. Parse failures and request errors are never wrong characters."""
    if row['status'] == 'error':
        return 'error'
    return 'parse' if not row['parsed'] else 'pass' if row['exact'] else 'fail'


def run_case(case_id, kind, language, png, transcript, methods, *, tess=False, size=None, settings=SETTINGS):
    """Rows for one picture: one per reading method, then Tesseract's own reading when asked for. A row holds
    numbers and hashes only: never the picture's text, the transcript or the reply."""
    reference = reference_of(transcript)
    base = dict(id=case_id, kind=kind, language=language, ref_lines=reference.count('\n') + 1,
                ref_chars=len(normalise(reference)), ref_sha256=sha(reference), image_sha256=sha(png), **(size or {}))
    rows = []
    for method in methods:
        row = {**base, 'method': method}
        sent = []
        def record(messages, **options):
            sent.append(sha(json.dumps(messages, sort_keys=True, ensure_ascii=False)))
            return client.chat(messages, **(settings | options))
        started = time.monotonic()
        try:
            text = transcribe(png, method, record, language=language, max_tokens=settings['max_tokens'])
        except client.ApiError as exc:
            # a refusal can quote the request back; only the HTTP status is kept
            status = re.search(r'answered HTTP (\d{3})', str(exc))
            row.update(status='error', reason=f'HTTP {status[1]}' if status else 'request-failed')
        else:
            row.update(scored(text, reference))
        row.update(requests=len(sent), request_sha256=sha(json.dumps(sent)), elapsed_s=time.monotonic() - started)
        rows.append(row)
    if tess:
        row = {**base, 'method': 'tesseract', 'requests': 0}
        started = time.monotonic()
        try:
            row.update(scored(read_local(png, language), reference))
        except client.ApiError:
            # Tesseract's own message can name a data path; the reason code is all the receipt keeps
            row.update(status='error', reason='tesseract-failed')
        row['elapsed_s'] = time.monotonic() - started
        rows.append(row)
    return rows


def suite(tess=False, methods=METHODS, settings=SETTINGS):
    """Every row of the built-in suite; each generated picture is read once per method."""
    rows = []
    for case_id, kind, language, (image, png), transcript in build():
        rows += run_case(case_id, kind, language, png, transcript, methods, tess=tess, size=png_size(png), settings=settings)
    return rows


def summarize(rows):
    """Per kind and method: how many readings were exact, how many could not be parsed, the mean CER of the ones
    that could, and the mean length ratio (reading over reference)."""
    groups = {}
    for r in rows:
        g = groups.setdefault(f"{r['kind']}/{r['method']}", dict(cases=0, exact=0, parse_failures=0, errors=0,
                                                                 cer=[], length_ratio=[], tiles=[]))
        g['cases'] += 1
        g['exact'] += verdict(r) == 'pass'
        g['parse_failures'] += verdict(r) == 'parse'
        g['errors'] += verdict(r) == 'error'
        if r['status'] != 'error' and r.get('cer') is not None:
            g['cer'].append(r['cer'])
            g['length_ratio'].append(round(r['chars'] / max(r['ref_chars'], 1), 3))
        if 'requests' in r and r.get('requests'):
            g['tiles'].append(r['requests'])
    out = {}
    for key, g in groups.items():
        mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
        out[key] = {'cases': g['cases'], 'exact': g['exact'], 'parse_failures': g['parse_failures'],
                    'errors': g['errors'], 'mean_cer': mean(g['cer']), 'mean_length_ratio': mean(g['length_ratio']),
                    'mean_requests': mean(g['tiles'])}
    return out


def exit_status(rows):
    """0 when every reading was exact, 1 when one was wrong or could not be parsed, 2 when a request failed, 3
    when nothing was measured."""
    if not rows:
        return client.UNCHECKED
    if any(verdict(r) == 'error' for r in rows):
        return client.CANNOT_RUN
    if any(verdict(r) in ('fail', 'parse') for r in rows):
        return client.FAIL
    return client.PASS


def external(image_path, transcript_path):
    """(png bytes, transcript lines) of an operator-supplied screenshot and its matching transcript. Both stay on
    this host: the transcript is compared here and never enters a request."""
    if not image_path.is_file() or not transcript_path.is_file():
        raise client.ApiError('--image and --transcript must be regular files')
    if image_path.stat().st_size > MAX_IMAGE_BYTES:
        raise client.ApiError(f'the image exceeds {MAX_IMAGE_BYTES >> 20} MiB')
    if transcript_path.stat().st_size > MAX_TRANSCRIPT_BYTES:
        raise client.ApiError(f'the transcript exceeds {MAX_TRANSCRIPT_BYTES >> 10} KiB')
    try:
        png, text = image_path.read_bytes(), transcript_path.read_text(encoding='utf-8')
    except (OSError, ValueError) as exc:
        raise client.ApiError(f'cannot read the image or the transcript ({type(exc).__name__})') from None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise client.ApiError('the transcript is empty')
    return png, lines


def tesseract_version():
    """The local Tesseract's version line, or None when it cannot be asked."""
    try:
        run = subprocess.run(['tesseract', '--version'], capture_output=True, timeout=20, check=False, env=tess_env())
    except (OSError, subprocess.SubprocessError):
        return None
    first = run.stdout.decode('utf-8', 'replace').splitlines()
    return client._one_line(first[0]) if first and first[0] else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    p.add_argument('--receipt', type=Path, required=True, help='where to write the receipt (no picture text)')
    p.add_argument('--tesseract', action='store_true', help='also read every picture with a local Tesseract')
    p.add_argument('--profile', choices=('instant', 'balanced'), default='instant')
    p.add_argument('--schema', action='store_true', help='require a native array of strings, without reference hints')
    p.add_argument('--image', type=Path, help='an external screenshot (PNG, up to 32 MiB and 4096x4096 pixels)')
    p.add_argument('--transcript', type=Path, help='the matching transcript, one line per line of text')
    p.add_argument('--lang', choices=('en', 'ru'), default='en', help='language of --image (default en)')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS),
                   help='which model readings to compare (default all three)')
    a = p.parse_args(argv)
    if (a.image is None) != (a.transcript is None):
        p.error('--image and --transcript go together')
    inputs = [x for x in (a.image, a.transcript) if x]
    if any(a.receipt.resolve() == x.resolve() for x in inputs):
        p.error('--receipt would overwrite an input')
    if urlsplit(client.API_URL).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise client.ApiError('use a dedicated loopback server')
    supplied = None
    if a.image is not None:
        png, transcript = external(a.image, a.transcript)
        load_image(png)   # the size and pixel limits are checked before the first request
        supplied = (png, transcript, png_size(png))
    settings = SETTINGS | reasoning(a.profile, REPLY_TOKENS)
    if a.schema:
        settings['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'lines', 'strict': True,
                                        'schema': {'type': 'array', 'items': {'type': 'string'}}}}
    doc = {'schema': SCHEMA, 'trial_id': uuid.uuid4().hex, 'model': client._one_line(client.model_id()),
           'engine_version': client.server_version(), 'settings': settings,
           'limits': {'image_bytes': MAX_IMAGE_BYTES, 'pixels': MAX_PIXELS, 'side': MAX_SIDE, 'tiles': MAX_TILES,
                      'overlap': OVERLAP, 'tesseract_timeout_s': TESS_TIMEOUT},
           'tesseract': tesseract_version() if a.tesseract else None, 'cases': []}
    if supplied is None:
        rows = suite(tess=a.tesseract, methods=tuple(a.methods), settings=settings)
    else:
        png, transcript, size = supplied
        rows = run_case('external', 'screenshot', a.lang, png, transcript, tuple(a.methods),
                        tess=a.tesseract, size=size, settings=settings)
    doc['cases'] = rows
    doc['summary'] = summarize(rows)
    status = exit_status([r for r in rows if r['method'] != 'tesseract'])
    doc['model_verdict'] = OUTCOME[status]
    if a.tesseract:
        local = exit_status([r for r in rows if r['method'] == 'tesseract'])
        doc['local_verdict'] = OUTCOME[local]
        if local == client.CANNOT_RUN:
            status = local
    doc['verdict'] = OUTCOME[status]
    for key, g in sorted(doc['summary'].items()):
        print(f"{key}: exact {g['exact']}/{g['cases']}, mean CER {g['mean_cer']}, "
              f"parse failures {g['parse_failures']}, request errors {g['errors']}")
    write_receipt(a.receipt, doc)
    print(f'ocr_lab: {OUTCOME[status]}; receipt {a.receipt}')
    return status


if __name__ == '__main__':
    client.run(main)
