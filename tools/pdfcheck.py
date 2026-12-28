#!/usr/bin/env python3
"""Check two synthetic PDF pages on Hyperflare, converted locally or via the optional gateway.

Use --mode visual to exercise rasterization, or --gateway with API_URL pointed at the bridge.
"""
import argparse
import base64
import re
import sys
from urllib.parse import urlsplit

sys.dont_write_bytecode = True           # no tools/__pycache__ from importing client
import client  # noqa: E402

WORDS = ('AMBER', 'BIRCH', 'CEDAR', 'DUNE', 'ELDER', 'FROST', 'GROVE', 'HOLLY', 'IRIS', 'JUNIPER',
         'KELP', 'LARK', 'MAPLE', 'NETTLE', 'OAK', 'PINE', 'QUILL', 'REED', 'SYCAMORE', 'THISTLE')
SIZE = 48                                 # the code's font size in points
MARGIN, BASELINE = 72, 650                # letter page (612 x 792 pt): text at the left margin, 72 pt under the top


def code(i: int) -> str:
    """The only text on page i (counting from 1): CODE {word}-{40+i}."""
    return f'CODE {WORDS[(i - 1) % len(WORDS)]}-{40 + i}'


def missing_codes(text: str, pages: int) -> list[str]:
    """Check the values, independent of the model's choice of reply format."""
    values = set(re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*', text.lower()))
    expected = [code(i).split(' ', 1)[1] for i in range(1, pages + 1)]
    return [value for value in expected if value.lower() not in values]


def pdf(pages: int) -> bytes:
    """A valid PDF 1.4 document of `pages` independent pages, each holding only its code at 48 pt Helvetica.

    Objects in order: catalog, page tree, one Helvetica font, then a page and its content stream a pair. Every
    page has its own MediaBox, Resources and Contents. The xref table gives each object's byte offset.
    """
    return text_pdf([[code(i + 1)] for i in range(pages)], size=SIZE)


def text_pdf(page_lines, *, size):
    """Render the checks' fixed ASCII labels, one list of lines per page."""
    streams = []
    for lines in page_lines:
        if any(c in line for line in lines for c in '()\\\r\n'):
            raise ValueError('fixture labels cannot contain PDF delimiters or line breaks')
        text = ' 0 -56 Td '.join(f'({line}) Tj' for line in lines)
        streams.append(f'BT /F1 {size} Tf {MARGIN} {BASELINE} Td {text} ET'.encode('ascii'))
    return pdf_streams(streams)


def pdf_streams(streams):
    """Assemble the checks' ASCII labels or vector graphics, one content stream per page."""
    pages = len(streams)
    objects = [b'<< /Type /Catalog /Pages 2 0 R >>',
               f'<< /Type /Pages /Kids [{" ".join(f"{4 + 2 * i} 0 R" for i in range(pages))}] /Count {pages} >>'.encode(),
               b'<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
    for i, stream in enumerate(streams):
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
                       f'/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>'.encode())
        objects.append(b'<< /Length %d >>\nstream\n' % len(stream) + stream + b'\nendstream')
    out = bytearray(b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n')
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f'{n} 0 obj\n'.encode() + body + b'\nendobj\n'
    start = len(out)
    out += f'xref\n0 {len(objects) + 1}\n'.encode() + b'0000000000 65535 f \n'
    out += b''.join(b'%010d 00000 n \n' % offset for offset in offsets)
    out += (f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n').encode()
    return bytes(out)


def part(pages: int) -> dict:
    """The file content part of a `pages`-page document that `pdf(pages)` writes; reusable by mixed-media checks."""
    return {'type': 'file', 'file': {'filename': 't.pdf',
                                     'file_data': 'data:application/pdf;base64,'
                                                  + base64.b64encode(pdf(pages)).decode()}}


ASK = [{'type': 'text', 'text': 'List every CODE value in the document.'}]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gateway', action='store_true', help='send inline PDF to a running media gateway')
    p.add_argument('--mode', choices=('auto', 'text', 'visual'), default='auto')
    a = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        raise client.ApiError('use a loopback endpoint')
    if a.gateway:
        attachment = part(2)
        attachment['file']['mode'] = a.mode
        parts = [attachment]
    else:
        from document_input import DocumentSession
        parts = DocumentSession().parts(pdf(2), mode=a.mode)
    reply = client.chat([{'role': 'user', 'content': [*parts, *ASK]}], max_tokens=96,
                        temperature=.7, seed=4312, timeout=120)
    missing = missing_codes(reply.content, 2)
    if missing or reply.finish_reason != 'stop':
        print('pdfcheck: FAIL: missing code values or incomplete reply')
        return client.FAIL
    print(f'pdfcheck: PASS: recovered both page codes ({reply.prompt_tokens} prompt tokens)')
    return client.PASS


if __name__ == "__main__":
    client.run(main)
