"""Prepare PDF source parts in the offline media worker, with a caller-owned page cache."""
import base64
from collections import OrderedDict
import hashlib
import os
import re
import struct

if __package__:
    from . import client
    from .pdf_worker import (MAX_BYTES, MAX_EDGE, MAX_PAYLOAD_BYTES, TOTAL_PIXELS,
                             page_budget, selected_pages, text_size, validate_request)
else:
    import client
    from pdf_worker import (MAX_BYTES, MAX_EDGE, MAX_PAYLOAD_BYTES, TOTAL_PIXELS,
                            page_budget, selected_pages, text_size, validate_request)

_BAD_BASE64 = re.compile(r'[^A-Za-z0-9+/]')
_PNG_HEADER = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
_PNG_END = b'\x00\x00\x00\x00IEND\xaeB`\x82'


def _png_pixels(value, budget):
    # Check the full alphabet without allocating a second copy of the PNG on the client.
    end = len(value) - (2 if value.endswith('==') else int(value.endswith('=')))
    if len(value) < 60 or len(value) % 4 or _BAD_BASE64.search(value, 0, end):
        raise ValueError('invalid base64 PNG')
    header = base64.b64decode(value[:32], validate=True)
    tail = base64.b64decode(value[-20:], validate=True)
    if not header.startswith(_PNG_HEADER) or not tail.endswith(_PNG_END):
        raise ValueError('invalid PNG')
    width, height = struct.unpack_from('>II', header, 16)
    if not (1 <= width <= MAX_EDGE and 1 <= height <= MAX_EDGE and width * height <= budget):
        raise ValueError('PNG dimensions exceed PDF limits')
    return width * height


def _within_limits(entries):
    return (sum(entry[3] for entry in entries) <= MAX_PAYLOAD_BYTES
            and sum(entry[4] for entry in entries) <= TOTAL_PIXELS)


def _process(pdf, pages, mode):
    if __package__:
        from .media_input import run_worker
    else:
        from media_input import run_worker

    result = run_worker('pdf', pdf, pages=pages, mode=mode)
    try:
        if not isinstance(result, dict):
            raise ValueError
        count = result['count']
        expected = selected_pages(count, pages)
        budget = page_budget(mode, len(expected))
        if not isinstance(result['pages'], list):
            raise ValueError
        records = {}
        for want, row in zip(expected, result['pages'], strict=True):
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError
            number, kind, value = row
            if type(number) is not int or number != want or not isinstance(value, str) or not value:
                raise ValueError
            if kind == 'png' and mode != 'text' and len(value) <= MAX_PAYLOAD_BYTES:
                size, pixels = len(value), _png_pixels(value, budget)
            elif kind == 'text' and mode != 'visual':
                size, pixels = text_size(value), 0
            else:
                raise ValueError
            records[number] = (count, kind, value, size, pixels)
        if not _within_limits(records.values()):
            raise ValueError
        return count, records
    except (KeyError, ValueError, TypeError):
        raise client.ApiError('incomplete or invalid isolated PDF output') from None


class DocumentSession:
    """Single-caller, memory-only LRU. Never cache mutable messages or raw credentials."""
    def __init__(self, *, cache_bytes=MAX_BYTES):
        self._nonce = os.urandom(32)
        self._pages = OrderedDict()
        self._size = 0
        self._limit = cache_bytes
        self.hits = self.misses = 0

    def _key(self, pdf, mode):
        digest = hashlib.blake2b(key=self._nonce)
        for s in (client.API_URL, client.current_key(), mode):
            encoded = s.encode()
            digest.update(len(encoded).to_bytes(8, 'big'))
            digest.update(encoded)
        digest.update(pdf)
        return digest.digest()

    def parts(self, pdf, *, pages=None, mode='auto'):
        """Return source headings and content for up to 16 distinct one-based pages, in order."""
        try:
            validate_request(pdf, pages, mode)
            scope = self._key(pdf, mode) if self._limit else None
            count = next((entry[0] for (key, _, _), entry in self._pages.items() if key == scope), None)
            if count is not None:
                pages = list(selected_pages(count, pages))
            elif pages is not None:
                pages = list(pages)
        except ValueError as exc:
            raise client.ApiError(str(exc)) from None

        # Rendered resolution depends on the whole selection. Text is
        # independent of pixel budget and uses zero as its cache key.
        budget = page_budget(mode, len(pages)) if pages is not None else None
        cached = {n: entry for (key, n, cap), entry in self._pages.items() if key == scope and cap in (0, budget)}
        missing = [n for n in pages if n not in cached] if pages is not None else None
        fresh = {}
        if missing is None or missing:
            # Processing only missing pages can grant them a larger pixel
            # allowance than an uncached request. Re-render together in that case.
            if missing and page_budget(mode, len(missing)) != budget:
                missing = pages
            total, fresh = _process(pdf, missing, mode)
            if count is not None and count != total:
                raise client.ApiError('inconsistent PDF page count')
            count = total
            if pages is None:
                pages = list(fresh)
                budget = page_budget(mode, len(pages))

        entries = [fresh[n] if n in fresh else cached[n] for n in pages]
        if not _within_limits(entries):
            raise client.ApiError('combined PDF pages exceed the output budget')

        parts = []
        for n, entry in zip(pages, entries, strict=True):
            _, kind, value, size, _ = entry
            key = (scope, n, budget if kind == 'png' else 0)
            if n in fresh:
                self.misses += 1
                if key in self._pages:
                    self._size -= self._pages.pop(key)[3]
            else:
                self.hits += 1
            if key in self._pages:
                self._pages.move_to_end(key)
            elif size <= self._limit:
                while len(self._pages) >= 32 or self._size + size > self._limit:
                    self._size -= self._pages.popitem(last=False)[1][3]
                self._pages[key] = entry
                self._size += size
            heading = f'Document page {n} of {count} (source material):\n'
            parts.append({'type': 'text', 'text': heading + (value if kind == 'text' else '')})
            if kind == 'png':
                parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + value}})
        return parts

    def append(self, messages, pdf, question, *, pages=None, mode='auto'):
        parts = self.parts(pdf, pages=pages, mode=mode)
        parts.append({'type': 'text', 'text': '\n' + question})
        return [*messages, {'role': 'user', 'content': parts}]
