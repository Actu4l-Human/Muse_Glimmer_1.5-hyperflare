"""Decode short, self-contained video clips into timestamped JPEG samples."""

from base64 import b64encode
from bisect import bisect_left
from heapq import heappush, heapreplace
from io import BytesIO

import av
from PIL import Image, ImageChops

from vision_budget import fit


_MAX_BYTES = 64 * 1024 * 1024
_MAX_TIME_US = 120 * 1_000_000
_MAX_FRAMES = 3_600
_MAX_PACKETS = 14_400
_MAX_EDGE = 4_096
_MAX_FRAME_PIXELS = 4_096 * 2_160
_MAX_DECODE_PIXELS = 4_000_000_000
# FFmpeg counts codec alignment/padding, not just the visible image.
_DECODER_OPTIONS = {'threads': '1', 'max_pixels': str(4_096 * 2_304), 'err_detect': 'explode'}
_CODECS = ('h264', 'hevc', 'vp8', 'vp9', 'av1', 'mpeg4', 'mjpeg')
_PROBE_OPTIONS = {**_DECODER_OPTIONS, 'codec_whitelist': ','.join((*_CODECS, 'libdav1d'))}
_DETAIL_PIXELS = {'low': 65_536, 'auto': 262_144, 'high': 1_048_576}
_MAX_OUTPUT_PIXELS = 8_000_000
_FRAME_CACHE_BYTES = 64 << 20
_MOV_BRANDS = frozenset((b'qt  ', b'isom', b'mp41', b'mp42', b'avc1', b'hvc1', b'hev1',
                         b'M4V ', b'M4VH', b'M4VP', b'MSNV', b'F4V ', b'dash', b'cmfc', b'cmfs',
                         *(b'iso' + bytes([n]) for n in range(ord('2'), ord('9') + 1))))
_MOV_START_BOXES = (b'free', b'skip', b'wide', b'ftyp', b'moov', b'mdat', b'pnot')
_EBML_HEADER = b'\x1a\x45\xdf\xa3'
_EBML_SEGMENT = b'\x18\x53\x80\x67'
_EBML_CLUSTER = 0x1F43B675
_PREVIEW_SIZE = (32, 24)
_SCENE_CHANGE = 18


def preload():
    """Initialize Pillow and swscale before the worker seals off file access."""
    av.logging.set_libav_level(av.logging.PANIC)
    image = _rgb(av.VideoFrame(16, 16, 'yuv420p'), (8, 8))
    _jpeg(image)


def _uint(data, start, size):
    return int.from_bytes(data[start:start + size], 'big')


def _vint(data, start, end, *, element_id=False):
    if start >= end or not (first := data[start]):
        raise ValueError('invalid Matroska/WebM header')
    width = 9 - first.bit_length()
    if start + width > end or (element_id and width > 4):
        raise ValueError('invalid Matroska/WebM header')
    value = _uint(data, start, width)
    if not element_id:
        mask = (1 << (7 * width)) - 1
        value &= mask
        if value == mask:  # unknown size is allowed for a live segment, not the header
            value = None
    return value, start + width


def _sniff_ebml(data):
    size, pos = _vint(data, 4, len(data))
    if size is None or size > 4096 or pos + size > len(data):
        raise ValueError('invalid Matroska/WebM header')
    end = pos + size
    doc_type = None
    while pos < end:
        element, pos = _vint(data, pos, end, element_id=True)
        size, pos = _vint(data, pos, end)
        if size is None or size > end - pos:
            raise ValueError('invalid Matroska/WebM header')
        if element == 0x4282:  # EBML DocType
            if doc_type is not None:
                raise ValueError('invalid Matroska/WebM document type')
            doc_type = data[pos:pos + size].split(b'\0', 1)[0]
        pos += size
    if doc_type not in (b'webm', b'matroska'):
        raise ValueError('unsupported Matroska/WebM document type')
    if data[end:end + 4] != _EBML_SEGMENT:
        raise ValueError('missing Matroska/WebM segment')
    size, pos = _vint(data, end + 4, len(data))
    end = len(data)
    if size is not None and size != end - pos:
        raise ValueError('expected exactly one complete Matroska/WebM segment')
    # libavformat can report clean EOF halfway into a cluster, especially
    # with an unknown-size live segment. Check element boundaries first.
    for _ in range(32_768):
        if pos == end:
            return 'matroska'
        element, pos = _vint(data, pos, end, element_id=True)
        size, pos = _vint(data, pos, end)
        if element in (0x1A45DFA3, 0x18538067):
            raise ValueError('expected exactly one Matroska/WebM segment')
        if size is None:
            if element != _EBML_CLUSTER:
                raise ValueError('invalid Matroska/WebM element size')
        else:
            if size > end - pos:
                raise ValueError('truncated Matroska/WebM element')
            pos += size
    raise ValueError('Matroska/WebM element count exceeds limit')


def _sniff_mov(data):
    pos = 0
    has_moov = has_mdat = False
    for _ in range(16_384):
        if len(data) - pos < 8:
            raise ValueError('truncated MP4/MOV box header')
        size = _uint(data, pos, 4)
        box = data[pos + 4:pos + 8]
        header = 8
        if size == 1 and len(data) - pos >= 16:
            size, header = _uint(data, pos + 8, 8), 16
        elif size == 0:
            size = len(data) - pos
        if not header <= size <= len(data) - pos:
            raise ValueError('invalid or truncated MP4/MOV box')
        if box == b'ftyp':
            # Parse both the major brand and aligned compatible brands, but not the minor version.
            start = pos + header
            end = pos + size
            if size - header < 8 or (size - header) % 4 or size - header > 4096:
                raise ValueError('invalid MP4/MOV file type box')
            if data[start:start + 4] not in _MOV_BRANDS and not any(
                data[i:i + 4] in _MOV_BRANDS for i in range(start + 8, end, 4)
            ):
                raise ValueError('unsupported MP4/MOV brand')
        elif box == b'moov':
            has_moov = True
        elif box == b'mdat':
            has_mdat = True
        pos += size
        if pos == len(data):
            if has_moov and has_mdat:
                return 'mov'
            raise ValueError('MP4/MOV must contain a movie and inline media data')
    raise ValueError('MP4/MOV box count exceeds limit')


def _sniff(data):
    if data.startswith(_EBML_HEADER):
        return _sniff_ebml(data)
    if data[4:8] in _MOV_START_BOXES:
        return _sniff_mov(data)
    raise ValueError('unsupported video container; expected MP4, MOV, WebM or MKV')


def _reject_external_io(_url, _flags, _options):
    raise ValueError('external video references are not allowed')


def _open(data, demuxer):
    options = {'protocol_whitelist': 'none', 'max_streams': '16', 'probesize': '1048576',
               'max_probe_packets': '64', 'analyzeduration': '2000000'}
    if demuxer == 'mov':
        options.update(enable_drefs='0', use_absolute_path='0')
    return av.open(BytesIO(data), 'r', format=demuxer, options=_PROBE_OPTIONS,
                   container_options=options, io_open=_reject_external_io)


def _check_dimensions(width, height):
    if (not 0 < width <= _MAX_EDGE or not 0 < height <= _MAX_EDGE
            or width * height > _MAX_FRAME_PIXELS):
        raise ValueError('video frame dimensions or pixels exceed limit')


def _microseconds(ticks, base):
    return ticks * base.numerator * 1_000_000 // base.denominator


def _check_duration(duration):
    if duration > _MAX_TIME_US:
        raise ValueError('video duration exceeds the 120 s limit')


def _video_stream(container):
    stream = next((s for s in container.streams.video
                   if not (s.disposition & av.stream.Disposition.attached_pic)), None)
    if stream is None:
        raise ValueError('video has no moving-image stream')
    ctx = stream.codec_context
    if ctx is None or ctx.codec.canonical_name not in _CODECS:
        raise ValueError('unsupported video codec')
    if ctx.width or ctx.height:
        _check_dimensions(ctx.width, ctx.height)
    if stream.frames > _MAX_FRAMES:
        raise ValueError('video frame count exceeds limit')
    ctx.thread_count = 1
    ctx.options = _DECODER_OPTIONS.copy()
    for other in container.streams:
        if other.index != stream.index:
            other.discard = av.stream.Discard.all
    return stream


def _decoded(container, stream):
    count = pixels = 0
    for packet_index, packet in enumerate(container.demux(stream)):
        if packet_index > _MAX_PACKETS:
            raise ValueError('video packet count exceeds limit')
        if packet.is_corrupt:
            raise ValueError('video contains a corrupt packet')
        for frame in packet.decode():
            if frame.is_corrupt:
                raise ValueError('video contains a corrupt frame')
            _check_dimensions(frame.width, frame.height)
            count += 1
            if count > _MAX_FRAMES:
                raise ValueError('video frame count exceeds limit')
            pixels += frame.width * frame.height
            if pixels > _MAX_DECODE_PIXELS:
                raise ValueError('video decoded pixel count exceeds limit')
            yield frame


def _rgb(frame, size):
    return frame.to_image(width=size[0], height=size[1], interpolation='AREA', threads=1)


def _difference(left, right):
    if left[0] != right[0]:  # rotation may change during a clip
        return 765
    cells = ImageChops.difference(left[1], right[1]).resize((4, 3), Image.Resampling.BOX).tobytes()
    local = max(map(sum, zip(cells[::3], cells[1::3], cells[2::3])))
    # A patch of motion should count even when most of the screen is static.
    return max(sum(cells) / 12, 0.65 * local)


class _Scenes:
    def __init__(self, limit):
        self.limit = limit
        self.candidates = []
        self.first = self.last = self.anchor = None
        self.frames = {}
        self.bytes = 0
        self.tail = None
        self.keep_all = False

    def _retain(self, index, frame):
        size = sum(plane.buffer_size for plane in frame.planes)
        if self.bytes + size <= _FRAME_CACHE_BYTES:
            self.frames[index] = frame, size
            self.bytes += size

    def add(self, index, frame):
        preview = (frame.rotation, _rgb(frame, _PREVIEW_SIZE))
        self.last = preview
        self.tail = frame
        if self.keep_all or self.first is None:
            self._retain(index, frame)
        if self.first is None:
            self.first = self.anchor = preview
            return
        score = _difference(self.anchor, preview)
        if score < _SCENE_CHANGE:
            return
        self.anchor = preview
        # Shortlist thumbnails independently of memory pressure. Retain the actual
        # frames opportunistically, so a few cuts in a long clip need only one pass.
        candidate = (score, -index, preview)
        if len(self.candidates) < 4 * self.limit:
            heappush(self.candidates, candidate)
        elif candidate > self.candidates[0]:
            _, removed, _ = heapreplace(self.candidates, candidate)
            if not self.keep_all and -removed in self.frames:
                self.bytes -= self.frames.pop(-removed)[1]
        else:
            return
        if not self.keep_all:
            self._retain(index, frame)

    def indices(self, times):
        if not self.candidates:
            return [0]
        last_index = len(times) - 1
        if len(self.candidates) > self.limit and self.limit > 2 and times[-1]:
            # Continuous motion can cluster the strongest changes in just one
            # part of the clip. Cover the timeline, preserving the onset of a
            # pronounced cut in each interval rather than its immediate return.
            selected = _uniform_indices(times, self.limit)
            last_slot = 0
            for score, neg_index, _ in sorted(self.candidates, key=lambda c: -c[1]):
                if score < 3 * _SCENE_CHANGE:
                    continue
                index = -neg_index
                nearest = round(times[index] * (self.limit - 1) / times[-1])
                slot = max(1, min(self.limit - 2, nearest))
                if slot > last_slot and selected[slot - 1] < index < selected[slot + 1]:
                    selected[slot] = index
                    last_slot = slot
            return selected
        keep_last = self.limit > 2 or _difference(self.first, self.last) >= _SCENE_CHANGE
        cuts = [(-neg_index, preview) for _, neg_index, preview in sorted(self.candidates, reverse=True)
                if not keep_last or -neg_index != last_index]
        n_cuts = self.limit - 1 - keep_last
        chosen = sorted(cuts[:n_cuts])
        if keep_last:
            chosen.append((last_index, self.last))
        selected = [0]
        previews = [self.first]
        # Rank cuts together before deduplicating, so a cycle whose two
        # intermediate shots are each redundant in isolation can survive.
        for index, preview in chosen:
            if _difference(previews[-1], preview) >= _SCENE_CHANGE:
                selected.append(index)
                previews.append(preview)
            elif index == last_index and len(selected) > 1:
                selected[-1], previews[-1] = index, preview
        # Fill any slots released by deduplication with distinctive cuts.
        for index, preview in cuts:
            if len(selected) == self.limit:
                break
            slot = bisect_left(selected, index)
            if slot < len(selected) and (_difference(preview, previews[slot]) < _SCENE_CHANGE
                                         or index == selected[slot]):
                continue
            if _difference(previews[slot - 1], preview) >= _SCENE_CHANGE:
                selected.insert(slot, index)
                previews.insert(slot, preview)
        return selected


def _scan(container, stream, scenes):
    time_base = stream.time_base
    declared = (_microseconds(stream.duration, time_base)
                if stream.duration and time_base else container.duration)
    _check_duration(declared or 0)
    rate = stream.average_rate
    interval = 1_000_000 * rate.denominator // rate.numerator if rate and rate > 0 else 0
    times = []
    # Frame counts are hints, never authority for input limits or selection.
    # Don't fill a cache with a prefix known to be useless for uniform sampling.
    expected = stream.frames * stream.codec_context.width * stream.codec_context.height
    keep_all = 0 < 2 * expected <= _FRAME_CACHE_BYTES
    if scenes is not None:
        scenes.keep_all = keep_all
    retained = {} if keep_all and scenes is None else None
    retained_bytes = 0
    origin = previous = span = 0
    have_origin = False
    for index, frame in enumerate(_decoded(container, stream)):
        moment = previous + span if index else 0
        pts = frame.pts if frame.pts is not None else frame.best_effort_timestamp
        base = frame.time_base or time_base
        if pts is not None and base:
            timestamp = _microseconds(pts, base)
            if not have_origin:
                origin = timestamp - moment
                have_origin = True
            moment = timestamp - origin
        if moment < previous:
            raise ValueError('video presentation timestamps are not chronological')
        span = _microseconds(frame.duration, base) if frame.duration > 0 and base else interval
        _check_duration(moment + span)
        times.append(moment)
        previous = moment
        if scenes is not None:
            scenes.add(index, frame)
        elif retained is not None:
            # A uniform timestamp grid is known only at EOF. Keep short clips,
            # but release the whole cache rather than holding an unusable prefix.
            retained_bytes += sum(plane.buffer_size for plane in frame.planes)
            if retained_bytes > _FRAME_CACHE_BYTES:
                retained = None
            else:
                retained[index] = frame
    if not times:
        raise ValueError('video has no decodable frames')
    duration = max(declared or 0, previous + span)
    if scenes is not None:
        retained = {index: pair[0] for index, pair in scenes.frames.items()}
        retained[len(times) - 1] = scenes.tail
    return times, duration // 1000 if duration else None, retained


def _uniform_indices(times, limit):
    limit = min(limit, len(times))
    if len(times) == limit:
        return range(limit)
    selected = [0]
    last = len(times) - 1
    for slot in range(1, limit - 1):
        low, high = selected[-1] + 1, last - (limit - slot - 1)
        if not times[-1]:
            selected.append(round(last * slot / (limit - 1)))
            continue
        target = times[-1] * slot / (limit - 1)
        index = bisect_left(times, target, low, high)
        if index > low and target - times[index - 1] <= times[index] - target:
            index -= 1
        selected.append(index)
    selected.append(last)
    return selected


def _jpeg(image):
    with BytesIO() as buffer:
        image.save(buffer, format='JPEG', quality=83)
        return b64encode(buffer.getbuffer()).decode('ascii')


def _render(frame, max_pixels, sample_aspect):
    angle = frame.rotation % 360
    width = max(1, round(frame.width * sample_aspect))
    size = fit(width, frame.height, max_pixels)
    image = _rgb(frame, size)
    if angle:
        turns = {90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
                 270: Image.Transpose.ROTATE_270}
        if angle in turns:
            image = image.transpose(turns[angle])
        else:
            image = image.rotate(angle, Image.Resampling.BILINEAR, expand=True)
            size = fit(*image.size, max_pixels)
            if image.size != size:
                image = image.resize(size, Image.Resampling.LANCZOS)
    return _jpeg(image)


def process(data: bytes, *, frames=8, detail='auto', sampling='scene') -> dict:
    if type(frames) is not int or not 2 <= frames <= 16:
        raise ValueError('video frames must be an integer from 2 to 16')
    if not isinstance(detail, str) or detail not in _DETAIL_PIXELS:
        raise ValueError('video detail must be low, auto or high')
    if sampling not in ('scene', 'uniform'):
        raise ValueError('video sampling must be scene or uniform')
    if len(data) > _MAX_BYTES:
        raise ValueError('video exceeds the 64 MiB input limit')
    demuxer = _sniff(data)
    scenes = _Scenes(frames) if sampling == 'scene' else None
    try:
        with _open(data, demuxer) as container:
            stream = _video_stream(container)
            times, duration, retained = _scan(container, stream, scenes)
            sample_aspect = stream.sample_aspect_ratio or stream.codec_context.sample_aspect_ratio or 1
        indices = scenes.indices(times) if scenes else _uniform_indices(times, frames)
        max_pixels = min(_DETAIL_PIXELS[detail], _MAX_OUTPUT_PIXELS // len(indices))

        def render(index, frame):
            return {'ms': times[index] // 1000, 'mime': 'image/jpeg',
                    'data': _render(frame, max_pixels, sample_aspect)}

        if retained is not None and all(i in retained for i in indices):
            result = [render(i, retained[i]) for i in indices]
        else:
            # Timing and selection are unchanged when a second pass is required.
            del retained, scenes
            result = []
            with _open(data, demuxer) as container:
                for index, frame in enumerate(_decoded(container, _video_stream(container))):
                    if index == indices[len(result)]:
                        result.append(render(index, frame))
                        if len(result) == len(indices):
                            break
            if len(result) != len(indices):
                raise ValueError('video ended before all requested frames could be decoded')
    except av.error.FFmpegError:
        raise ValueError('invalid video data or decoder limit exceeded') from None
    return {'frames': result, 'duration_ms': duration}
