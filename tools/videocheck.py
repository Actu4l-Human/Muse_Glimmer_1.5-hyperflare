#!/usr/bin/env python3
"""Check temporal order: a red circle, then a blue square, in a four-second video.

The default fixture is encoded locally as VP8 WebM. --clip accepts another clip with
that content; --gateway tests inline video_url against the local media gateway.
"""
import base64
from io import BytesIO
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

sys.dont_write_bytecode = True
import client
import media_input
import visioncheck

MIME = {'.webm': 'video/webm', '.mp4': 'video/mp4', '.mov': 'video/quicktime', '.mkv': 'video/x-matroska'}
QUESTION = 'Which shape appears first and which appears later? Name colour and shape in order.'


def default_clip():
    try:
        import av
        from PIL import Image
    except ImportError:
        raise client.ApiError('install requirements/media.txt for the video probe') from None
    raw = BytesIO()
    with av.open(raw, mode='w', format='webm') as out:
        track = out.add_stream('libvpx', rate=2)
        codec = track.codec_context
        codec.width, codec.height, codec.pix_fmt = visioncheck.W, visioncheck.H, 'yuv420p'
        codec.thread_count = 1
        for shape in ('circle', 'square'):
            image = Image.open(BytesIO(visioncheck.png(shape=shape)))
            for _ in range(4):
                out.mux(track.encode(av.VideoFrame.from_image(image)))
        out.mux(track.encode())
    return raw.getvalue()


def main():
    p = client.ArgumentParser(description=__doc__)
    p.add_argument('--clip', type=Path)
    p.add_argument('--gateway', action='store_true')
    p.add_argument('--sampling', choices=media_input.SAMPLING, default='scene')
    a = p.parse_args()
    if not client._is_loopback(urlsplit(client.endpoint()).hostname):
        raise client.ApiError('use a loopback endpoint')
    video = media_input.read_local(a.clip, media_input.LIMITS['video']) if a.clip else default_clip()
    if a.gateway:
        mime = MIME.get(a.clip.suffix.lower()) if a.clip else 'video/webm'
        if not mime:
            p.error('expected a local MP4, MOV, WebM or MKV')
        url = f'data:{mime};base64,' + base64.b64encode(video).decode('ascii')
        parts = [{'type': 'video_url', 'video_url': {'url': url, 'sampling': a.sampling}}]
    else:
        parts = media_input.video_parts(video, sampling=a.sampling)
    parts.append({'type': 'text', 'text': QUESTION})
    r = client.chat([{'role': 'user', 'content': parts}], max_tokens=96, temperature=.7, seed=4312, timeout=120)
    ok = r.finish_reason == 'stop' and re.search(r'\bred\s+circle\b.*\bblue\s+square\b', r.content, re.I | re.S)
    print(f'videocheck: {"PASS" if ok else "FAIL"}: red circle before blue square ({r.prompt_tokens} prompt tokens)')
    return client.PASS if ok else client.FAIL


if __name__ == '__main__':
    client.run(main)
