"""Bounded in-memory PDF preparation. Call only from the restricted media worker."""
import base64
import codecs
from contextlib import closing
import ctypes as c
from io import BytesIO
import math
import re

if __package__:
    from .vision_budget import fit
else:
    from vision_budget import fit

MAX_BYTES = 32 << 20
MAX_PAYLOAD_BYTES = MAX_BYTES - 4096  # leave room for page metadata in the worker JSON
MAX_PAGES = 16
MAX_DOCUMENT_PAGES = 512
MAX_TEXT_CHARS = 65536
MAX_EDGE = 2048
AUTO_PIXELS = 1024 * 1024
VISUAL_PIXELS = 4_000_000
TOTAL_PIXELS = 12_000_000

_EOF = re.compile(rb'(?:^|[\r\n])%%EOF[\x00\t\n\f\r ]*\Z')
_COMPLEX_TEXT = re.compile(r'\ufffd|[\x00-\x09\x0b-\x1f]| {3,}|\|')


def preload():
    global pdfium, r, _system_fonts
    import pypdfium2 as pdfium
    import pypdfium2.raw as r
    from PIL import Image

    if pdfium.PYPDFIUM_INFO.api_tag != (5, 15, 2) or {'V8', 'XFA'}.intersection(pdfium.PDFIUM_INFO.flags):
        raise ValueError('requires pypdfium2 5.15.2 without V8 or XFA')
    # Disable lazy filesystem lookup. PDFium still uses embedded fonts and built-in substitutes.
    system_fonts = r.FPDF_SYSFONTINFO(version=1)
    r.FPDF_SetSystemFontInfo(system_fonts)
    _system_fonts = system_fonts
    Image.preinit()  # Pillow's first PNG save otherwise imports plugins inside the sandbox.
    codecs.lookup('utf-16-le')


def validate_request(data, pages, mode):
    if not isinstance(data, bytes) or not data.startswith(b'%PDF-') or len(data) > MAX_BYTES:
        raise ValueError('supply a local PDF of at most 32 MiB')
    if mode not in ('auto', 'text', 'visual'):
        raise ValueError('PDF mode must be auto, text or visual')
    if pages is not None and (not isinstance(pages, (list, tuple)) or not 1 <= len(pages) <= MAX_PAGES
                              or any(type(n) is not int or not 1 <= n <= MAX_DOCUMENT_PAGES for n in pages)
                              or len(set(pages)) != len(pages)):
        raise ValueError('select at most 16 distinct one-based PDF pages from 1 to 512')


def selected_pages(count, pages):
    if type(count) is not int or not 1 <= count <= MAX_DOCUMENT_PAGES:
        raise ValueError('PDF must have between 1 and 512 pages')
    if pages is None:
        if count > MAX_PAGES:
            raise ValueError('select up to 16 pages explicitly for PDFs with more than 16 pages')
        return range(1, count + 1)
    if max(pages) > count:
        raise ValueError('PDF page selection exceeds the document page count')
    return pages


def page_budget(mode, selected_count):
    if mode == 'text':
        return 0
    return min(VISUAL_PIXELS if mode == 'visual' else AUTO_PIXELS, TOTAL_PIXELS // selected_count)


def text_size(text):
    # Extracted text can contain newlines, but no other JSON-escaped control characters.
    if not 0 < len(text) <= MAX_TEXT_CHARS or _COMPLEX_TEXT.search(text):
        raise ValueError('invalid extracted text')
    utf8_size = len(text) if text.isascii() else len(text.encode('utf-8'))
    return utf8_size + text.count('\n') + text.count('"') + text.count('\\')


def _simple_text(page):
    """Only upright black text, one nonoverlapping object per line, without clipping or graphics."""
    count = r.FPDFPage_CountObjects(page)
    if (not 0 < count <= 2048 or r.FPDFPage_GetRotation(page) != 0
            or r.FPDFPage_GetAnnotCount(page) != 0 or r.FPDFPage_HasTransparency(page)):
        return None
    left, bottom, right, top = page.get_bbox()
    line_top = top
    matrix = r.FS_MATRIX()
    x, y, end, high = (c.c_float() for _ in range(4))
    red, green, blue, alpha = (c.c_uint() for _ in range(4))
    active = r.FPDF_BOOL()
    font_bytes = c.c_size_t()
    for i in range(count):
        obj = r.FPDFPage_GetObject(page, i)
        if (not obj or r.FPDFPageObj_GetType(obj) != r.FPDF_PAGEOBJ_TEXT
                or r.FPDFTextObj_GetTextRenderMode(obj) != r.FPDF_TEXTRENDERMODE_FILL
                or not r.FPDFPageObj_GetIsActive(obj, active) or not active.value
                or r.FPDFPageObj_CountMarks(obj) != 0 or r.FPDFPageObj_HasTransparency(obj)
                or r.FPDFClipPath_CountPaths(r.FPDFPageObj_GetClipPath(obj)) > 0):
            return None
        font = r.FPDFTextObj_GetFont(obj)
        # Type 3 character programs can paint arbitrary graphics despite a black text fill.
        if not font or not r.FPDFFont_GetFontData(font, None, 0, font_bytes) or not font_bytes.value:
            return None
        if (not r.FPDFPageObj_GetMatrix(obj, matrix) or not 0 < matrix.a < math.inf
                or not 0 < matrix.d < math.inf or matrix.b or matrix.c):
            return None
        if (not r.FPDFPageObj_GetBounds(obj, x, y, end, high)
                or not (left <= x.value < end.value <= right and bottom <= y.value < high.value <= line_top)
                or not r.FPDFPageObj_GetFillColor(obj, red, green, blue, alpha)
                or red.value or green.value or blue.value or alpha.value != 255):
            return None
        # An uncolored tiling pattern can report opaque black yet still change the glyphs.
        pattern = r.FPDFPageObj_GetRenderedFillPattern(page.pdf, obj)
        if pattern:
            r.FPDFBitmap_Destroy(pattern)
            return None
        line_top = y.value

    with closing(page.get_textpage()) as text_page:
        args = (text_page, left, top, right, bottom)
        length = r.FPDFText_GetBoundedText(*args, None, 0)
        if not 0 < length <= MAX_TEXT_CHARS:
            return None
        buffer = (c.c_ushort * length)()
        if r.FPDFText_GetBoundedText(*args, buffer, length) != length:
            return None
        text = codecs.decode(buffer, 'utf-16-le', 'replace').replace('\r\n', '\n').strip()
        if text and not _COMPLEX_TEXT.search(text) and text.count('\n') == count - 1:
            return text
    return None


def _render(page, width, height, pixel_budget, mode, remaining):
    scale = MAX_EDGE / max(width, height)
    w, h = fit(width, height, pixel_budget, max_scale=min(2.0, scale) if mode == 'auto' else scale)
    with closing(pdfium.PdfBitmap.new_native(w, h, r.FPDFBitmap_BGR, rev_byteorder=True)) as bitmap:
        bitmap.fill_rect((255, 255, 255, 255), 0, 0, w, h)
        args = (bitmap, page, 0, 0, w, h, 0,
                r.FPDF_ANNOT | r.FPDF_REVERSE_BYTE_ORDER | r.FPDF_RENDER_LIMITEDIMAGECACHE)
        r.FPDF_RenderPageBitmap(*args)
        if page.formenv:
            r.FPDF_FFLDraw(page.formenv, *args)
        with BytesIO() as output, closing(bitmap.to_pil()) as image:
            image.save(output, format='PNG', compress_level=3)
            if 4 * ((output.tell() + 2) // 3) > remaining:
                raise ValueError('PDF page output exceeds the 32 MiB limit')
            return base64.b64encode(output.getbuffer()).decode('ascii')


def process(data: bytes, *, pages=None, mode='auto') -> dict:
    validate_request(data, pages, mode)
    if not _EOF.search(data, max(0, len(data) - 1024)):
        raise ValueError('PDF is truncated or missing its end marker')
    # Own the native handle even when the page tree is empty; keep its source bytes in this frame.
    handle = r.FPDF_LoadMemDocument64(data, len(data), None)
    if not handle:
        if r.FPDF_GetLastError() in (r.FPDF_ERR_PASSWORD, r.FPDF_ERR_SECURITY):
            raise ValueError('encrypted PDFs are not supported')
        raise ValueError('PDF could not be opened')
    try:
        with pdfium.PdfDocument(handle) as doc:
            # No password is supplied. Also reject PDFs which open with the empty password.
            if r.FPDF_GetSecurityHandlerRevision(doc) != -1:
                raise ValueError('encrypted PDFs are not supported')
            if not r.FPDF_DocumentHasValidCrossReferenceTable(doc):
                raise ValueError('PDF has a damaged cross-reference table')
            formtype = doc.get_formtype()
            if formtype == r.FORMTYPE_ACRO_FORM:
                # Render widget appearances, not actions or JavaScript. All callbacks are null.
                doc.init_forms(r.FPDF_FORMFILLINFO(version=2, xfa_disabled=True))
            elif formtype != r.FORMTYPE_NONE:
                raise ValueError('unsupported PDF form type')
            count = len(doc)
            selection = selected_pages(count, pages)
            pixel_budget = page_budget(mode, len(selection))
            remaining = MAX_PAYLOAD_BYTES
            output = []
            for n in selection:
                with closing(doc.get_page(n - 1)) as page:
                    width, height = page.get_size()
                    if not (1 <= width <= 32768 and 1 <= height <= 32768):
                        raise ValueError('PDF page dimensions are out of bounds')
                    text = _simple_text(page) if mode != 'visual' else None
                    if text is not None:
                        remaining -= text_size(text)
                        if remaining < 0:
                            raise ValueError('PDF page output exceeds the 32 MiB limit')
                        output.append([n, 'text', text])
                    elif mode == 'text':
                        raise ValueError('selected PDF pages are not simple text')
                    else:
                        png = _render(page, width, height, pixel_budget, mode, remaining)
                        remaining -= len(png)
                        output.append([n, 'png', png])
            return {'count': count, 'pages': output}
    except pdfium.PdfiumError:
        raise ValueError('PDF could not be opened or rendered') from None
