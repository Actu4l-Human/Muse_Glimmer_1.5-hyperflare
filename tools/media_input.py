"""Turn local files or inline media into ordered user content supported by Hyperflare."""
import base64
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import select
import stat
import subprocess
import sys
from threading import Lock
from urllib.parse import urlsplit

if __package__:
    from . import client
    from .document_input import DocumentSession
    from .image_worker import validate_region
else:
    import client
    from document_input import DocumentSession
    from image_worker import validate_region

LIMITS = {'image': 16 << 20, 'pdf': 32 << 20, 'video': 64 << 20}
DETAIL = ('auto', 'low', 'high')
SAMPLING = ('scene', 'uniform')
MAX_INPUT = 64 << 20
MAX_PARTS = 8
MAX_OUTPUT = 32 << 20
MIME = {'image': ('image/jpeg', 'image/png', 'image/gif', 'image/webp'),
        'video': ('video/mp4', 'video/quicktime', 'video/x-matroska', 'video/webm'),
        'pdf': ('application/pdf',)}


class MediaUnavailable(client.ApiError):
    """The local decoder could not run; this does not indicate a malformed request."""


def read_local(path, limit):
    """Only explicitly selected regular files, not URLs, devices or blocking pipes."""
    try:
        with open(path, 'rb', opener=lambda p, flags: os.open(p, flags | os.O_NONBLOCK)) as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
                raise client.ApiError('empty, nonregular or oversized media input')
            data = f.read(limit + 1)
    except OSError as exc:
        raise client.ApiError(f'cannot read local media file: {exc.strerror}') from None
    if not data or len(data) > limit:
        raise client.ApiError('empty or oversized media input')
    return data


def run_worker(kind, data, **opts):
    """Decode once in a credential-free process. Only bounded JSON crosses back."""
    if kind not in LIMITS or not isinstance(data, bytes) or not 0 < len(data) <= LIMITS[kind]:
        raise client.ApiError('empty or oversized media input')
    if not sys.platform.startswith('linux'):
        raise client.ApiError('local media preparation requires Linux and libseccomp')
    cmd = [sys.executable, '-IB', str(Path(__file__).with_name('media_worker.py')),
           kind, json.dumps(opts, allow_nan=False)]
    try:
        # Anonymous files keep payloads out of argv, the filesystem and stderr.
        # A seekable output also enforces the child file-size limit. Waiting on
        # the pidfd avoids subprocess's polling backoff on short media jobs.
        with (os.fdopen(os.memfd_create('media-in'), 'w+b') as source,
              os.fdopen(os.memfd_create('media-out'), 'w+b') as output):
            source.write(data)
            source.seek(0)
            with subprocess.Popen(cmd, stdin=source, stdout=output, stderr=subprocess.DEVNULL,
                                  env={'LC_ALL': 'C.UTF-8', 'OPENBLAS_NUM_THREADS': '1',
                                       'OMP_NUM_THREADS': '1'}) as result:
                try:
                    pidfd = os.pidfd_open(result.pid)
                    try:
                        poll = select.poll()
                        poll.register(pidfd, select.POLLIN)
                        if not poll.poll(45_000):
                            raise MediaUnavailable(f'{kind} preparation timed out')
                    finally:
                        os.close(pidfd)
                except BaseException:
                    result.kill()
                    raise
            if result.returncode == 2:
                raise MediaUnavailable(f'install requirements/media.txt for {kind} input')
            if result.returncode == 3:
                raise MediaUnavailable('media decoder isolation unavailable; check Linux libseccomp')
            if result.returncode or not 0 < os.fstat(output.fileno()).st_size <= MAX_OUTPUT:
                raise client.ApiError(f'{kind} refused: check format, selection and media limits')
            output.seek(0)
            value = json.load(output)
            if not isinstance(value, dict):
                raise ValueError
            return value
    except OSError:
        raise MediaUnavailable(f'{kind} decoder is unavailable') from None
    except (ValueError, RecursionError):
        raise client.ApiError(f'cannot prepare {kind}: invalid decoder output') from None


def _image_bytes(result, *, require_png=False):
    if not isinstance(result, dict):
        raise client.ApiError('invalid media frame')
    mime, value = result.get('mime'), result.get('data')
    if (mime not in ('image/png', 'image/jpeg') or (require_png and mime != 'image/png') or
            not isinstance(value, str) or not value):
        raise client.ApiError('invalid media frame')
    try:
        raw = base64.b64decode(value, validate=True)
    except ValueError:
        raise client.ApiError('invalid media encoding') from None
    if not (raw.startswith(b'\x89PNG\r\n\x1a\n') if mime == 'image/png' else raw.startswith(b'\xff\xd8\xff')):
        raise client.ApiError('invalid media signature')
    return raw


def _image(result):
    _image_bytes(result)
    return {'type': 'image_url', 'image_url': {'url': f"data:{result['mime']};base64,{result['data']}"}}


def _region(value):
    try:
        return validate_region(value)
    except ValueError as error:
        raise client.ApiError(str(error)) from None


def image_part(data, *, detail='auto', mime=None, region=None):
    """Prepare a vision part, optionally cropping in oriented image coordinates."""
    if detail not in DETAIL:
        raise client.ApiError('image detail must be auto, low or high')
    if region is not None:
        region = _region(region)
    return _image(run_worker('image', data, detail=detail, mime=mime, region=region))


def region_png(data, region, *, mime=None):
    """Return a full-resolution crop as a PNG with transparency rendered on white."""
    return _image_bytes(run_worker('image', data, mime=mime, region=_region(region), crop_png=True), require_png=True)


def video_parts(data, *, frames=8, detail='auto', sampling='scene'):
    if type(frames) is not int or not 2 <= frames <= 16:
        raise client.ApiError('video requires 2–16 frames')
    if detail not in DETAIL or sampling not in SAMPLING:
        raise client.ApiError('video requires auto/low/high detail and scene/uniform sampling')
    result = run_worker('video', data, frames=frames, detail=detail, sampling=sampling)
    items = result.get('frames')
    if not isinstance(items, list) or not 1 <= len(items) <= frames:
        raise client.ApiError('invalid video frame count')
    duration = result.get('duration_ms')
    if duration is not None and (type(duration) is not int or not 0 <= duration <= 120_000):
        raise client.ApiError('invalid clip duration')
    parts = []
    last = -1
    for i, item in enumerate(items, 1):
        ms = item.get('ms') if isinstance(item, dict) else None
        if type(ms) is not int or not last < ms <= 120_000:
            raise client.ApiError('invalid video timestamps')
        last = ms
        intro = f'Video duration: {duration/1000:.3f} seconds. ' if i == 1 and duration else ''
        parts.append({'type': 'text', 'text': f'{intro}Video sample {i}/{len(items)} at {ms/1000:.3f} seconds:\n'})
        parts.append(_image(item))
    return parts


def _inline(value, kind, remaining):
    if not isinstance(value, str):
        raise client.ApiError('expected an inline base64 data URL')
    header, comma, payload = value.partition(',')
    if not comma or not payload or header.lower() not in (f'data:{m};base64' for m in MIME[kind]):
        raise client.ApiError(f'expected an inline {kind} data URL; paths and remote URLs are not accepted')
    limit = min(remaining, LIMITS[kind])
    if len(payload) > ((limit + 2) // 3) * 4:
        raise client.ApiError('media inputs exceed byte budget')
    try:
        decoded = base64.b64decode(payload, validate=True)
    except ValueError:
        raise client.ApiError('invalid media base64') from None
    if len(decoded) > limit:
        raise client.ApiError('media inputs exceed byte budget')
    return decoded, header[5:-7].lower()


def _convert(kind, data, mime, opts):
    if kind == 'pdf':
        if 'pages' in opts and not isinstance(opts['pages'], list):
            raise client.ApiError('file.pages must be a list of page numbers')
        return DocumentSession(cache_bytes=0).parts(data, **opts)
    if kind == 'video':
        return video_parts(data, **opts)
    return [image_part(data, mime=mime, **opts)]


class MediaCache:
    """One gateway's opt-in, bounded conversion cache. Never retain keys, inputs or chat history."""

    def __init__(self, limit):
        self._limit = limit
        self._bytes = 0
        self._entries = OrderedDict()
        self._lock = Lock()
        self._salt = os.urandom(32)

    def convert(self, scope, kind, data, mime, opts):
        digest = hashlib.blake2b(key=self._salt)
        # Scope is the gateway's validated ASCII Authorization value or empty.
        digest.update(scope.encode('ascii'))
        digest.update(b'\\0')
        digest.update(json.dumps([mime, opts], sort_keys=True, allow_nan=False).encode())
        digest.update(data)
        key = digest.digest()
        with self._lock:
            entry = self._entries.get(key)
            if entry:
                self._entries.move_to_end(key)
        if entry:
            # The shared cache owns only immutable strings, never request dictionaries.
            return [{'type': 'image_url', 'image_url': {'url': value}} if image
                    else {'type': 'text', 'text': value} for image, value in entry[1]]

        # Never serialize unrelated clients behind an expensive conversion.
        parts = _convert(kind, data, mime, opts)
        frozen = tuple((True, part['image_url']['url']) if part['type'] == 'image_url' else (False, part['text'])
                       for part in parts)
        size = sum(sys.getsizeof(text) for _, text in frozen)
        if size <= self._limit:
            with self._lock:
                if key not in self._entries:
                    while self._bytes + size > self._limit or len(self._entries) >= 64:
                        self._bytes -= self._entries.popitem(last=False)[1][0]
                    self._entries[key] = size, frozen
                    self._bytes += size
        return parts


def adapt_chat(body, *, cache=None, scope=''):
    """Translate only inline, user-supplied attachments, preserving all other request fields."""
    if not isinstance(body, dict) or not isinstance(body.get('messages'), list):
        raise client.ApiError('expected a chat messages array')
    messages, count, remaining, images, expanded = [], 0, MAX_INPUT, 0, 0
    for message in body['messages']:
        if not isinstance(message, dict):
            raise client.ApiError('invalid chat message')
        if not isinstance(message.get('content'), list):
            if message.get('content') is not None and not isinstance(message['content'], str):
                raise client.ApiError('expected text or an array of chat content parts')
            messages.append(message)
            continue
        content = []
        for item in message['content']:
            if not isinstance(item, dict):
                raise client.ApiError('invalid chat content part')
            typ = item.get('type')
            if typ == 'text' and set(item) == {'type', 'text'} and isinstance(item['text'], str):
                content.append(item)
                continue
            if typ not in ('file', 'video_url', 'image_url') or set(item) != {'type', typ}:
                raise client.ApiError('expected a text, image_url, video_url or file content part')
            count += 1
            if message.get('role') != 'user' or count > MAX_PARTS:
                raise client.ApiError('only user messages can contain media; at most eight attachments per request')
            options = item.get(typ)
            allowed = {'image_url': {'url', 'detail', 'region'}, 'video_url': {'url', 'detail', 'frames', 'sampling'},
                       'file': {'filename', 'file_data', 'mode', 'pages'}}
            if not isinstance(options, dict) or options.keys() - allowed[typ]:
                raise client.ApiError('invalid attachment options')
            kind = {'file': 'pdf', 'video_url': 'video', 'image_url': 'image'}[typ]
            opts = {k: v for k, v in options.items() if k not in ('file_data', 'url', 'filename')}
            if 'region' in opts:
                opts['region'] = _region(opts['region'])
            raw, mime = _inline(options.get('file_data' if kind == 'pdf' else 'url'), kind, remaining)
            remaining -= len(raw)
            converted = (_convert(kind, raw, mime, opts) if cache is None else
                         cache.convert(scope, kind, raw, mime, opts))
            for part in converted:
                if part['type'] == 'image_url':
                    images += 1
                    expanded += len(part['image_url']['url'])
                    if images > 32 or expanded > 64 << 20:
                        raise client.ApiError('media expansion exceeds the request budget')
            content.extend(converted)
        messages.append(dict(message, content=content))
    return dict(body, messages=messages)


def add_arguments(parser, group=None):
    group = group or parser.add_mutually_exclusive_group()
    group.add_argument('--image', action='append', type=Path, help='local still image (repeat up to eight times)')
    group.add_argument('--pdf', type=Path, help='local PDF')
    group.add_argument('--video', type=Path, help='local video (visual frames only, no audio)')
    parser.add_argument('--detail', choices=DETAIL, help='image or frame pixel budget (default: auto)')
    parser.add_argument('--region', metavar='REGION', help='still-image crop: top-quarter or normalized LEFT,TOP,RIGHT,BOTTOM')
    parser.add_argument('--frames', type=int, help='maximum sampled video frames (2–16, default: 8)')
    parser.add_argument('--sampling', choices=SAMPLING, help='video sampling strategy (default: scene)')
    parser.add_argument('--pages', help='comma-separated one-based PDF page numbers')
    parser.add_argument('--pdf-mode', choices=('auto', 'text', 'visual'), help='default: auto')


def validate_arguments(parser, args):
    if not args.video and (args.frames is not None or args.sampling):
        parser.error('--frames and --sampling require --video')
    if not (args.image or args.video) and args.detail:
        parser.error('--detail requires --image or --video')
    if args.region is not None:
        if not args.image:
            parser.error('--region requires --image')
        try:
            args.region = validate_region(args.region)
        except ValueError as error:
            parser.error(str(error))
    if not args.pdf and (args.pages is not None or args.pdf_mode):
        parser.error('--pages and --pdf-mode require --pdf')
    if args.image and len(args.image) > MAX_PARTS:
        parser.error('at most eight images may be supplied')
    if args.frames is not None and not 2 <= args.frames <= 16:
        parser.error('--frames must be 2–16')
    if args.image or args.pdf or args.video:
        if not client._is_loopback(urlsplit(client.endpoint()).hostname):
            raise client.ApiError('local media requires a loopback API_URL')
    if args.pages is not None:
        try:
            args.pages = [int(n) for n in args.pages.split(',')]
        except ValueError:
            parser.error('invalid PDF page list')


def local_content(args, question):
    if args.pdf:
        parts = DocumentSession(cache_bytes=0).parts(read_local(args.pdf, LIMITS['pdf']), pages=args.pages,
                                                     mode=args.pdf_mode or 'auto')
    elif args.video:
        parts = video_parts(read_local(args.video, LIMITS['video']), frames=args.frames or 8,
                            detail=args.detail or 'auto', sampling=args.sampling or 'scene')
    elif args.image:
        parts, remaining = [], MAX_INPUT
        for path in args.image:
            raw = read_local(path, min(remaining, LIMITS['image']))
            remaining -= len(raw)
            parts.append(image_part(raw, detail=args.detail or 'auto', region=args.region))
    else:
        return question
    return [*parts, {'type': 'text', 'text': '\n' + question}]
