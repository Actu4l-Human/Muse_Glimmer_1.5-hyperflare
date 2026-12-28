#!/usr/bin/env python3
"""Probe image input by sending a PNG with a red circle and a blue square.

Use a vision-enabled core. --tokens checks the native chat usage report.
Usage: tools/visioncheck.py [--tokens] (API_URL / PORT / MODEL as in client.py).
"""
import argparse
import base64
import struct
import sys
import zlib

sys.dont_write_bytecode = True
import client

W, H = 480, 240


def png(*, alternate=False, shape=None, width=W, height=H) -> bytes:
    """Synthetic RGB shapes, or white when shape is 'white'."""

    rows = []
    for y in range(height):
        row = bytearray([0])                          # filter: none
        for x in range(width):
            if alternate:
                if (x - 345) ** 2 + (y - 130) ** 2 <= 65 ** 2:
                    row += bytes((20, 150, 70))
                elif 75 <= x < 195 and 65 <= y < 185:
                    row += bytes((245, 125, 20))
                else:
                    row += bytes((255, 255, 255))
            elif shape in (None, 'circle') and (x - 120) ** 2 + (y - 120) ** 2 <= 80 ** 2:
                row += bytes((220, 30, 30))
            elif shape in (None, 'square') and 280 <= x < 440 and 40 <= y < 200:
                row += bytes((30, 60, 220))
            else:
                row += bytes((255, 255, 255))
        rows.append(bytes(row))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"".join(rows)))
            + chunk(b"IEND", b""))


def image_part(data):
    url = 'data:image/png;base64,' + base64.b64encode(data).decode()
    return {'type': 'image_url', 'image_url': {'url': url}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', action='store_true', help='verify the checkpoint’s 64-token image floor')
    args = parser.parse_args()
    if args.tokens:
        messages = [{'role': 'user', 'content': [image_part(png(shape='white', width=32, height=32)),
                                                 {'type': 'text', 'text': 'Describe.'}]}]
        reply = client.chat(messages, max_tokens=4, timeout=120)
        details = reply.usage.get('prompt_tokens_details') or {}
        count = (details.get('multimodal_tokens') or {}).get('image')
        if type(count) is not int:
            raise client.ApiError('the server did not report image token usage')
        print(f'visioncheck: 32×32 PNG occupied {count} image tokens (expected 64)')
        return client.PASS if count == 64 else client.FAIL

    messages = [{'role': 'user', 'content': [image_part(png()), {'type': 'text',
                 'text': 'Which shapes are in this image, and what colour is each? One sentence.'}]}]
    reply = client.chat(messages, max_tokens=200, timeout=600)
    text = reply.content.strip()
    print(f'reply ({reply.prompt_tokens} prompt tokens): {text}')
    ok = all(word in text.lower() for word in ('red', 'circle', 'blue', 'square'))
    print('visioncheck:', 'OK: the model sees the red circle and the blue square' if ok else 'FAILED')
    return client.PASS if ok else client.FAIL


if __name__ == "__main__":
    client.run(main)
