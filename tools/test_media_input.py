import argparse
import base64
import contextlib
import copy
import ctypes.util
from decimal import Decimal
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import client
import media_input as media
import pdfcheck
import visioncheck


HERE = Path(__file__).parent
FILTER = sys.platform.startswith('linux') and ctypes.util.find_library('seccomp')
HAS_IMAGES = FILTER and importlib.util.find_spec('PIL')


class InputChecks(unittest.TestCase):
    def test_text_only_and_tool_history_do_not_require_media_packages(self):
        body = {'messages': [{'role': 'assistant', 'content': None, 'tool_calls': []},
                             {'role': 'tool', 'content': 'answer'}, {'role': 'user', 'content': 'ok'}],
                'stream': True, 'seed': 123}
        self.assertEqual(media.adapt_chat(body), body)

    def test_rejects_paths_urls_and_malformed_inline_attachments(self):
        for part in [
            {'type': 'image_url', 'image_url': {'url': 'file:///etc/passwd'}},
            {'type': 'video_url', 'video_url': {'url': 'https://example.invalid/clip.mp4'}},
            {'type': 'file', 'file': {'file_url': 'file:///tmp/private.pdf'}},
            {'type': 'text', 'text': 'question', 'url': 'https://example.invalid'},
            {'type': 'input_file', 'file_data': 'file:///tmp/private.pdf'},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,AA==', 'unexpected': 1}},
            {'type': 'file', 'file': {'file_data': 'data:application/pdf;base64,AA==', 'pages': '1,2'}},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,@@'}},
            {'type': 'image_url', 'image_url': {'url': 'data:text/plain;base64,YQ=='}},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,YQ==', 'frames': True}},
            {'type': 'video_url', 'video_url': {'url': 'data:video/mp4;base64,YQ==', 'frames': 17}},
            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,YQ==', 'detail': ['low']}},
        ]:
            with self.subTest(part=part['type']), self.assertRaises(client.ApiError) as cm:
                media.adapt_chat({'messages': [{'role': 'user', 'content': [part]}]})
            self.assertNotIn('private.pdf', str(cm.exception))
            self.assertNotIn('base64,', str(cm.exception))

    def test_cache_keys_include_scope_bytes_and_options_and_do_not_share_mutations(self):
        def request(scope, detail, source):
            url = 'data:image/png;base64,' + base64.b64encode(source).decode()
            content = [{'type': 'image_url', 'image_url': {'url': url, 'detail': detail}}]
            body = {'messages': [{'role': 'user', 'content': content}]}
            out = media.adapt_chat(body, cache=cache, scope=scope)
            return out['messages'][0]['content'][0]['image_url']

        def convert(raw, *, mime, detail):
            return {'type': 'image_url', 'image_url': {'url': f'prepared-{detail}-{raw.hex()}'}}

        cache = media.MediaCache(1 << 20)
        with patch.object(media, 'image_part', side_effect=convert) as prepare:
            request('first', 'low', b'a')['url'] = 'modified'
            self.assertEqual(request('first', 'low', b'a')['url'], 'prepared-low-61')
            self.assertEqual(request('second', 'low', b'a')['url'], 'prepared-low-61')
            self.assertEqual(request('first', 'high', b'a')['url'], 'prepared-high-61')
            self.assertEqual(request('first', 'low', b'b')['url'], 'prepared-low-62')
            self.assertEqual(prepare.call_count, 4)
            cache = media.MediaCache(1)
            request('first', 'low', b'a')
            request('first', 'low', b'a')
            self.assertEqual(prepare.call_count, 6)

    def test_cli_rejects_remote_upload_before_opening_file(self):
        with patch.object(client, 'API_URL', 'https://example.invalid'), patch.object(
                sys, 'argv', ['client.py', '--image', '/does/not/exist', 'explain']):
            with self.assertRaisesRegex(client.ApiError, 'loopback'):
                client._cli()

    def test_cli_invalid_media_combinations(self):
        for args in (['--video', 'a', '--pdf', 'b'], ['--frames', '2'], ['--pages', '1'],
                     ['--image', 'a', '--sampling', 'scene'], ['--pdf', 'a', '--detail', 'high'],
                     ['--region', 'top-quarter'], ['--video', 'a', '--region', 'top-quarter'],
                     ['--pdf', 'a', '--region', 'top-quarter'], ['--image', 'a', '--region', '0,0,NaN,1']):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), patch.object(
                    sys, 'argv', ['client.py', *args, 'why?']), self.assertRaises(SystemExit) as cm:
                client._cli()
            self.assertEqual(cm.exception.code, client.CANNOT_RUN)

    def test_gateway_rejects_invalid_regions_before_decoding(self):
        invalid = (None, True, 'center', '0,0,NaN,1', [0, 0, float('inf'), 1], [0, 0, True, 1],
                   [0, 0, Decimal('NaN'), 1], [0, 0, Decimal('1.000000000000000000001'), 1],
                   [0, 0, '0.5', 1], [0, 0, 1], [-0.1, 0, 1, 1], [0, 0, 1, 1.1],
                   [0.5, 0, 0.5, 1], [0, 0.6, 1, 0.5], [0, 0, 1, 0.000001])
        cache = media.MediaCache(1 << 20)
        for region in invalid:
            part = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,@@', 'region': region}}
            with self.subTest(region=region), self.assertRaisesRegex(client.ApiError, 'region'):
                media.adapt_chat({'messages': [{'role': 'user', 'content': [part]}]}, cache=cache)
        for kind, options in [('video_url', {'url': 'data:video/mp4;base64,YQ=='}),
                              ('file', {'file_data': 'data:application/pdf;base64,YQ=='})]:
            with self.subTest(kind=kind), self.assertRaisesRegex(client.ApiError, 'attachment options'):
                media.adapt_chat({'messages': [{'role': 'user', 'content': [
                    {'type': kind, kind: dict(options, region='top-quarter')}]}]})

    def test_local_reads_are_bounded_and_do_not_open_a_fifo_for_input(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / 'x'
            p.write_bytes(b'a' * 17)
            with self.assertRaises(client.ApiError):
                media.read_local(p, 16)
            fifo = Path(folder) / 'fifo'
            os.mkfifo(fifo)
            with self.assertRaises(client.ApiError):
                media.read_local(fifo, 100)

    @unittest.skipUnless(FILTER, 'requires Linux libseccomp')
    def test_filter_denies_local_file_access_and_socket_creation(self):
        program = '''import errno, os, socket, sys
sys.path.insert(0,sys.argv[1]); import media_worker
media_worker.restrict()
for action in (lambda: open('/dev/null','rb'), socket.socket):
    try: action()
    except PermissionError as e: assert e.errno == errno.EPERM
    else: sys.exit(1)
print('restricted')'''
        proc = subprocess.run([sys.executable, '-IB', '-c', program, str(HERE.resolve())],
                              capture_output=True, timeout=5, env={'LC_ALL': 'C.UTF-8'})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout, b'restricted\n')


@unittest.skipUnless(HAS_IMAGES, 'requires media dependencies and Linux libseccomp')
class RealMedia(unittest.TestCase):
    @staticmethod
    def image(data):
        from PIL import Image
        return Image.open(io.BytesIO(base64.b64decode(data['image_url']['url'].split(',',1)[1],validate=True)))

    def test_budget_and_image_orientation_are_preserved(self):
        from PIL import Image, ImageDraw
        im = Image.new('RGB',(3200,1800),'red')
        ImageDraw.Draw(im).rectangle((1600,0,3199,1799),fill='blue')
        exif=Image.Exif();exif[274]=6
        data=io.BytesIO();im.save(data,format='JPEG',exif=exif)
        for detail,area in [('low',256*1024),('auto',1024*1024),('high',4*1024*1024)]:
            with self.subTest(detail=detail):
                new=self.image(media.image_part(data.getvalue(), detail=detail))
                self.assertLessEqual(new.width*new.height,area)
                self.assertGreater(new.width*new.height,area*.75)
                self.assertGreater(new.height,new.width)
                self.assertGreater(new.getpixel((20,20))[0],200)
                self.assertGreater(new.getpixel((20,new.height-20))[2],200)

    def test_top_quarter_crops_after_exif_orientation_and_rounds_height_up(self):
        from PIL import Image

        im = Image.new('RGB', (11, 7))
        for x in range(im.width):
            for y in range(im.height):
                im.putpixel((x, y), (x * 20, y * 30, 42))
        exif = Image.Exif()
        exif[274] = 6
        raw = io.BytesIO()
        im.save(raw, 'PNG', exif=exif)
        png = media.region_png(raw.getvalue(), 'top-quarter')
        with (self.image(media.image_part(raw.getvalue(), region='top-quarter')) as visual,
              Image.open(io.BytesIO(png)) as ocr):
            for result in (visual, ocr):
                self.assertEqual(result.size, (7, 3))
                self.assertEqual(result.getpixel((0, 0)), (0, 180, 42))
                self.assertEqual(result.getpixel((6, 2)), (40, 0, 42))
                self.assertNotIn(274, result.getexif())

    def test_local_rectangle_keeps_exact_pixels_and_image_order(self):
        from PIL import Image

        parser = argparse.ArgumentParser()
        media.add_arguments(parser)
        with tempfile.TemporaryDirectory() as tmp, patch.object(client, 'API_URL', 'http://127.0.0.1:8888'):
            a, b = Path(tmp) / 'a.png', Path(tmp) / 'b.png'
            im = Image.new('RGB', (100, 100), 'red')
            im.paste('blue', (58, 7, 92, 30))
            im.save(a)
            Image.new('RGB', (100, 100), 'lime').save(b)
            args = parser.parse_args(['--image', str(a), '--image', str(b), '--region', '0.58,0.071,0.919,0.3'])
            media.validate_arguments(parser, args)
            left, right, question = media.local_content(args, 'Which colors?')
        with self.image(left) as first, self.image(right) as second:
            self.assertEqual((first.size, second.size), ((34, 23), (34, 23)))
            self.assertEqual(first.getcolors(), [(782, (0, 0, 255))])
            self.assertEqual(second.getcolors(), [(782, (0, 255, 0))])
        self.assertEqual(question, {'type': 'text', 'text': '\nWhich colors?'})

    def test_detail_budget_is_applied_after_crop_only_when_selected(self):
        from PIL import Image

        raw = io.BytesIO()
        Image.new('RGB', (1792, 1603), 'red').save(raw, 'PNG')
        with (self.image(media.image_part(raw.getvalue(), region='top-quarter')) as auto,
              self.image(media.image_part(raw.getvalue(), region='top-quarter', detail='low')) as low):
            self.assertEqual(auto.size, (1792, 401))
            self.assertGreater(round(auto.width / 32) * round(auto.height / 32), 256)
            self.assertLessEqual(round(low.width / 32) * round(low.height / 32), 256)

    def test_gateway_region_cache_separates_crops_full_images_and_authorization(self):
        from PIL import Image

        data = io.BytesIO()
        im = Image.new('RGB', (8, 8), 'red')
        im.paste('blue', (4, 0, 8, 8))
        im.save(data, 'PNG')
        url = 'data:image/png;base64,' + base64.b64encode(data.getvalue()).decode('ascii')
        cache = media.MediaCache(1 << 20)

        def prepare(scope, **opts):
            part = {'type': 'image_url', 'image_url': dict(opts, url=url)}
            return media.adapt_chat({'messages': [{'role': 'user', 'content': [part]}]}, cache=cache,
                                    scope=scope)['messages'][0]['content'][0]

        with patch.object(media, 'run_worker', wraps=media.run_worker) as convert:
            with self.image(prepare('Bearer first', region='top-quarter')) as top:
                self.assertEqual(top.size, (8, 2))
            # The HTTP gateway parses JSON fractional numbers as Decimal.
            right = prepare('Bearer first', region=[Decimal('0.5'), 0, 1, 1])
            with self.image(right) as crop:
                self.assertEqual(crop.size, (4, 8))
                self.assertEqual(crop.getcolors(), [(32, (0, 0, 255))])
            with self.image(prepare('Bearer first')) as full:
                self.assertEqual(full.size, (8, 8))
                self.assertEqual(full.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(prepare('Bearer first', region='0.5,0,1,1'), right)
            self.assertEqual(convert.call_count, 3)
            self.assertEqual(prepare('Bearer second', region=[0.5, 0, 1, 1]), right)
            self.assertEqual(convert.call_count, 4)

    def test_worker_rejects_invalid_regions_and_subpixel_or_extreme_crops(self):
        from PIL import Image

        data = io.BytesIO()
        Image.new('L', (1024, 16)).save(data, 'PNG')
        raw = data.getvalue()
        with self.assertRaises(client.ApiError):
            media.run_worker('image', raw, region=[0, False, 1, 1])
        for region in ([0, 0, 0.0001, 1], [0, 0, 1, 0.125]):
            with self.subTest(region=region), self.assertRaises(client.ApiError):
                media.image_part(raw, region=region)

    def test_region_png_renders_transparency_without_resampling(self):
        from PIL import Image

        raw = io.BytesIO()
        im = Image.new('RGBA', (8, 4), (0, 0, 0, 0))
        im.putpixel((3, 1), (255, 0, 0, 128))
        im.save(raw, 'PNG')
        with Image.open(io.BytesIO(media.region_png(raw.getvalue(), [0.25, 0, 0.75, 0.5]))) as crop:
            self.assertEqual(crop.size, (4, 2))
            self.assertEqual(crop.getpixel((0, 1)), (255, 255, 255))
            self.assertEqual(crop.getpixel((1, 1)), (255, 127, 127))

    def test_region_png_retains_jpeg_crop_above_vision_budget(self):
        from PIL import Image

        raw = io.BytesIO()
        im = Image.new('RGB', (2400, 2401), 'black')
        im.paste('white', (0, 600, 2400, 601))
        im.save(raw, 'JPEG')
        with Image.open(io.BytesIO(media.region_png(raw.getvalue(), 'top-quarter', mime='image/jpeg'))) as crop:
            self.assertEqual(crop.format, 'PNG')
            self.assertEqual(crop.size, (2400, 601))
            self.assertLess(crop.getpixel((1234, 599))[0], 32)
            self.assertGreater(crop.getpixel((1234, 600))[0], 223)

    def test_crops_do_not_bypass_animation_or_source_dimensions(self):
        from PIL import Image

        gif, wide = io.BytesIO(), io.BytesIO()
        Image.new('RGB', (64, 64), 'red').save(gif, 'GIF', save_all=True,
                                                  append_images=[Image.new('RGB', (64, 64), 'blue')])
        Image.new('L', (16385, 200)).save(wide, 'PNG')
        for raw in (gif.getvalue(), wide.getvalue()):
            for prepare in (media.image_part, lambda data, *, region: media.region_png(data, region)):
                with self.subTest(raw=raw[:8], prepare=prepare), self.assertRaises(client.ApiError):
                    prepare(raw, region=[0, 0, 0.25, 1])

    def test_still_codecs_preserve_content_and_composite_transparency(self):
        from PIL import Image
        for kind in ('JPEG', 'GIF', 'PNG', 'WEBP'):
            with self.subTest(kind=kind):
                im = Image.new('RGB', (200, 150), 'red')
                raw = io.BytesIO()
                im.save(raw, format=kind)
                new = self.image(media.image_part(raw.getvalue()))
                r, g, b = new.getpixel((20, 20))
                self.assertTrue(r > 200 and g < 40 and b < 40)
        data = io.BytesIO()
        Image.new('RGBA', (40, 50), (0, 0, 0, 0)).save(data, format='PNG')
        self.assertEqual(self.image(media.image_part(data.getvalue())).getpixel((10, 10)), (255, 255, 255))

    def test_png_gray16_keeps_midtones_and_exact_transparency(self):
        import struct
        import zlib
        from PIL import Image

        def chunk(kind, data):
            return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))

        # Construct the exact 16-bit samples, independent of the host PNG encoder.
        header = struct.pack('>IIBBBBB', 6, 4, 16, 0, 0, 0, 0)
        line = b'\0' + struct.pack('>6H', 0, 999, 1000, 1001, 32768, 65535)
        for transparency in (b'', chunk(b'tRNS', struct.pack('>H', 1000))):
            raw = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + transparency
                   + chunk(b'IDAT', zlib.compress(line * 4)) + chunk(b'IEND', b''))
            expected = [0, 4, 255 if transparency else 4, 4, 128, 255]
            with self.image(media.image_part(raw)) as result:
                self.assertEqual([result.getpixel((x, 1)) for x in range(6)], [(v, v, v) for v in expected])
            with Image.open(io.BytesIO(media.region_png(raw, 'top-quarter'))) as crop:
                self.assertEqual(crop.size, (6, 1))
                self.assertEqual([crop.getpixel((x, 0)) for x in range(6)], [(v, v, v) for v in expected])

    def test_multipicture_camera_jpeg_uses_primary_not_preview(self):
        from PIL import Image
        raw = io.BytesIO()
        Image.new('RGB', (1200, 600), 'red').save(raw, 'MPO', save_all=True,
                                                   append_images=[Image.new('RGB', (150, 75), 'blue')])
        with self.image(media.image_part(raw.getvalue(), mime='image/jpeg')) as primary:
            self.assertEqual(primary.size, (1200, 600))
            self.assertGreater(primary.getpixel((32, 32))[0], 200)

    def test_animated_and_corrupt_images_are_not_silently_accepted(self):
        from PIL import Image
        data=io.BytesIO()
        Image.new('RGB',(64,64),'red').save(data,format='GIF',save_all=True,
                                            append_images=[Image.new('RGB',(64,64),'blue')])
        for raw in (data.getvalue(),b'not an image',visioncheck.png()[:100]):
            with self.assertRaises(client.ApiError):
                media.image_part(raw)

    def test_image_history_stays_ordered_and_private(self):
        first=visioncheck.image_part(visioncheck.png(shape='circle'))
        last=visioncheck.image_part(visioncheck.png(shape='square'))
        request={'messages':[{'role':'system','content':'brief'}, {'role':'user','content':[
            first,{'type':'text','text':'left to right'},last]}], 'max_tokens':77,'stream':True}
        before=copy.deepcopy(request);out=media.adapt_chat(request)
        self.assertEqual(request,before)
        self.assertEqual(out['messages'][0],request['messages'][0]);self.assertEqual(out['max_tokens'],77)
        parts=out['messages'][1]['content'];self.assertEqual(parts[1]['text'],'left to right')
        self.assertEqual(self.image(parts[0]).getpixel((120,120)),(220,30,30))
        self.assertEqual(self.image(parts[2]).getpixel((340,100)),(30,60,220))

    @unittest.skipUnless(importlib.util.find_spec('pypdfium2'), 'requires PDFium')
    def test_pdf_conversion_keeps_selected_order_and_question(self):
        part=pdfcheck.part(3);part['file'].update(pages=[3,1],mode='text')
        out=media.adapt_chat({'messages':[{'role':'user','content':[part,*pdfcheck.ASK]}]})
        a,b,ask=out['messages'][0]['content']
        self.assertIn('CEDAR-43',a['text']);self.assertIn('AMBER-41',b['text'])
        self.assertEqual(ask,pdfcheck.ASK[0])
