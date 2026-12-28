import base64
from fractions import Fraction
from io import BytesIO
import unittest
from unittest.mock import patch

try:
    import av
    from PIL import Image
except ImportError:
    av = Image = None
else:
    import video_worker


RED = (240, 10, 10)
BLUE = (10, 10, 240)
GREEN = (10, 240, 10)


def clip(colors, *, fmt='mp4', codec='mpeg4', times=None, size=(96, 64), rotation=0,
         options=None, aspect=None):
    buffer = BytesIO()
    with av.open(buffer, 'w', format=fmt, options=options) as container:
        stream = container.add_stream(codec, rate=10, options={'threads': '1'})
        ctx = stream.codec_context
        ctx.width, ctx.height = size
        ctx.pix_fmt = 'yuv420p'
        if aspect:
            ctx.sample_aspect_ratio = aspect
        if rotation:
            stream.set_display_rotation(rotation)
        for index, color in enumerate(colors):
            image = Image.new('RGB', size, color or RED)
            if color is None:
                image.paste(BLUE, (size[0] // 2, 0, *size))
            frame = av.VideoFrame.from_image(image)
            if times is not None:
                frame.pts, frame.time_base = times[index], Fraction(1, 1000)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return buffer.getvalue()


def image_of(entry):
    return Image.open(BytesIO(base64.b64decode(entry['data'], validate=True)))


def dominant(entry):
    with image_of(entry) as image:
        rgb = image.getpixel((image.width // 2, image.height // 2))
    return rgb.index(max(rgb))


@unittest.skipUnless(av is not None, 'requires PyAV and Pillow')
class VideoWorkerTest(unittest.TestCase):
    def setUp(self):
        video_worker.preload()

    def test_brief_scene_and_return_survive_sampling(self):
        data = clip([RED] * 3 + [BLUE] + [RED] * 6)
        scene = video_worker.process(data, frames=3)['frames']
        self.assertEqual([(f['ms'], dominant(f)) for f in scene], [(0, 0), (300, 2), (900, 0)])
        two = video_worker.process(data, frames=2)['frames']
        self.assertEqual([dominant(f) for f in two], [0, 2])
        uniform = video_worker.process(data, frames=3, sampling='uniform')['frames']
        self.assertEqual([dominant(f) for f in uniform], [0, 0, 0])
        self.assertEqual([f['ms'] for f in uniform], [0, 400, 900])

    def test_bounded_frame_cache_fallback_produces_the_same_sampled_clip(self):
        data = clip([RED, RED, BLUE, BLUE, GREEN, RED, BLUE, RED])
        for mode in ('scene', 'uniform'):
            with self.subTest(mode=mode):
                usual = video_worker.process(data, frames=4, sampling=mode)
                with patch.object(video_worker, '_FRAME_CACHE_BYTES', 0):
                    uncached = video_worker.process(data, frames=4, sampling=mode)
                self.assertEqual(usual, uncached)
                self.assertEqual(usual['frames'][0]['ms'], 0)
                self.assertEqual(usual['frames'][-1]['ms'], 700)

    def test_scene_sampling_keeps_alternating_states_that_fill_the_budget(self):
        data = clip([RED, BLUE, RED, BLUE])
        scene = video_worker.process(data, frames=4)['frames']
        self.assertEqual([(f['ms'], dominant(f)) for f in scene],
                         [(0, 0), (100, 2), (200, 0), (300, 2)])

    def test_static_scene_collapses_but_uniform_keeps_endpoints_and_duplicates(self):
        data = clip([GREEN] * 7)
        scene = video_worker.process(data)
        self.assertEqual([f['ms'] for f in scene['frames']], [0])
        self.assertEqual(scene['duration_ms'], 700)
        uniform = video_worker.process(data, frames=4, sampling='uniform')
        self.assertEqual([f['ms'] for f in uniform['frames']], [0, 200, 400, 600])
        self.assertEqual([dominant(f) for f in uniform['frames']], [1] * 4)

    def test_continuous_motion_spreads_samples_but_keeps_a_brief_cut(self):
        ramp = [(15 + 5 * i, 20, 20) for i in range(48)]
        frames = video_worker.process(clip(ramp), frames=8)['frames']
        times = [f['ms'] for f in frames]
        self.assertEqual((times[0], times[-1]), (0, 4700))
        self.assertLessEqual(max(b - a for a, b in zip(times, times[1:])), 800)
        ramp[17] = BLUE
        frames = video_worker.process(clip(ramp), frames=8)['frames']
        self.assertIn((1700, 2), [(f['ms'], dominant(f)) for f in frames])

    def test_uniform_targets_use_pts_not_frame_index(self):
        data = clip([RED, RED, BLUE, GREEN, GREEN], times=[0, 100, 200, 1400, 1500])
        sample = video_worker.process(data, frames=3, sampling='uniform')['frames']
        self.assertEqual([(f['ms'], dominant(f)) for f in sample], [(0, 0), (200, 2), (1500, 1)])

    def test_supported_containers_and_display_rotation(self):
        for fmt, codec in [('mp4', 'libx264'), ('mov', 'libx264'), ('webm', 'libvpx'),
                           ('matroska', 'mpeg4')]:
            with self.subTest(fmt=fmt):
                data = clip([None], fmt=fmt, codec=codec, rotation=90)
                entry, = video_worker.process(data)['frames']
                self.assertEqual(entry['mime'], 'image/jpeg')
                with image_of(entry) as image:
                    self.assertEqual(image.size, (64, 96))
                    self.assertGreater(image.getpixel((32, 16))[2], 160)
                    self.assertGreater(image.getpixel((32, 80))[0], 160)

    def test_anamorphic_video_respects_display_dimensions_before_rotation(self):
        for angle, size in [(0, (853, 480)), (90, (480, 853))]:
            with self.subTest(rotation=angle):
                data = clip([None], size=(720, 480), aspect=Fraction(32, 27), rotation=angle)
                entry, = video_worker.process(data, detail='high')['frames']
                with image_of(entry) as image:
                    self.assertEqual(image.size, size)

    def test_webm_doctype_may_be_nul_padded(self):
        data = clip([RED, BLUE], fmt='webm', codec='libvpx')
        # Match webmmux's legal NUL-terminated DocType. Grow both the
        # DocType element and the EBML header; segment-relative offsets stand.
        webm = data.index(b'\x42\x82\x84webm')
        data = (data[:4] + bytes([data[4] + 1]) + data[5:webm] + b'\x42\x82\x85webm\0'
                + data[webm + 7:])
        self.assertEqual([dominant(f) for f in video_worker.process(data)['frames']], [0, 2])

    def test_refuses_multiple_webm_documents_in_one_input(self):
        data = clip([RED, BLUE], fmt='webm', codec='libvpx')
        with self.assertRaises(ValueError):
            video_worker.process(data + data)

    def test_detail_and_aggregate_pixel_ceilings(self):
        data = clip([RED] * 16, size=(1280, 832))
        for detail, count, ceiling in [('low', 2, 65_536), ('auto', 2, 262_144),
                                       ('high', 2, 1_048_576), ('high', 16, 500_000)]:
            with self.subTest(detail=detail, count=count):
                frames = video_worker.process(data, detail=detail, frames=count,
                                              sampling='uniform')['frames']
                self.assertEqual(len(frames), count)
                for entry in frames:
                    with image_of(entry) as image:
                        self.assertLessEqual(image.width * image.height, ceiling)
                        self.assertGreater(image.width * image.height, ceiling * 0.95)
                        if count == 2:
                            tokens = round(image.width / 32) * round(image.height / 32)
                            self.assertLessEqual(tokens, ceiling // 1024)
                        self.assertAlmostEqual(image.width / image.height, 1280 / 832, delta=0.02)

    def test_refuses_invalid_media_and_options(self):
        data = clip([RED, BLUE])
        for invalid in (b'', b'#EXTM3U\nhttp://invalid.example/test.ts',
                        b'\x1a\x45\xdf\xa3\x85junk!', data[:-1]):
            with self.subTest(invalid=invalid[:20]), self.assertRaises(ValueError):
                video_worker.process(invalid)
        for opts in ({'frames': True}, {'frames': 1}, {'frames': 17}, {'frames': 3.0},
                     {'detail': []}, {'sampling': 'random'}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                video_worker.process(data, **opts)

    def test_refuses_non_allowlisted_codec_and_excessive_input(self):
        with self.assertRaisesRegex(ValueError, 'codec'):
            video_worker.process(clip([RED], fmt='matroska', codec='ffv1'))
        with self.assertRaisesRegex(ValueError, '64 MiB'):
            video_worker.process(bytes(64 * 1024 * 1024 + 1))
        with self.assertRaisesRegex(ValueError, 'duration'):
            video_worker.process(clip([RED, BLUE], times=[0, 121_000]))
        with self.assertRaisesRegex(ValueError, 'dimensions|pixels'):
            video_worker.process(clip([RED], size=(4100, 16)))

    def test_rejects_live_webm_that_ends_inside_a_frame(self):
        data = clip([RED] * 4 + [BLUE], fmt='webm', codec='libvpx', options={'live': '1'})
        self.assertEqual(video_worker.process(data)['duration_ms'], 500)
        with self.assertRaises(ValueError):
            video_worker.process(data[:-5])

    def test_checks_limits_while_decoding_unknown_length_clip(self):
        data = clip([RED] * 5, fmt='webm', codec='libvpx', options={'live': '1'})
        with patch.object(video_worker, '_MAX_FRAMES', 4):
            with self.assertRaisesRegex(ValueError, 'frame.*limit'):
                video_worker.process(data)
        with patch.object(video_worker, '_MAX_DECODE_PIXELS', 4 * 96 * 64):
            with self.assertRaisesRegex(ValueError, 'pixel.*limit'):
                video_worker.process(data)
        data = clip([RED, BLUE], fmt='webm', codec='libvpx', options={'live': '1'},
                    times=[0, 121_000])
        with self.assertRaisesRegex(ValueError, 'duration'):
            video_worker.process(data)


if __name__ == '__main__':
    unittest.main()
