"""Local still-image conversion inside media_worker with pixel ceilings for vision graphs."""
import base64
from decimal import Decimal
import io
from math import ceil, floor, ulp

if __package__:
    from .vision_budget import fit
else:
    from vision_budget import fit


PIXELS = {'low': 256 * 1024, 'auto': 1024 * 1024, 'high': 4 * 1024 * 1024}
FORMATS = ('PNG', 'JPEG', 'WEBP', 'GIF')
MAX_EDGE = 16384
MAX_ASPECT = 100


def validate_region(region):
    """Normalize a named region or a four-number rectangle without loading Pillow."""
    if isinstance(region, str):
        if region == 'top-quarter':
            return region
        try:
            region = tuple(map(float, region.split(',', 4)))
        except ValueError:
            raise ValueError('image region must be top-quarter or LEFT,TOP,RIGHT,BOTTOM') from None
    # The gateway preserves JSON decimals. Check exact bounds before rounding
    # to the shared worker/cache representation, so 1 + epsilon cannot pass.
    if (not isinstance(region, (list, tuple)) or len(region) != 4 or
            not all((type(v) in (int, float) or isinstance(v, Decimal) and v.is_finite())
                    and 0 <= v <= 1 for v in region)):
        raise ValueError('image region must be top-quarter or four coordinates in [0,1]')
    rectangle = tuple(float(v) if v else 0.0 for v in region)
    left, top, right, bottom = rectangle
    minimum = 1 / MAX_EDGE  # smaller spans cannot cover a pixel of any supported image
    if right < left + minimum or bottom < top + minimum:
        raise ValueError('image region must have positive width and height of at least 1/16384')
    return rectangle


def _pixel(edge, fraction):
    value = edge * fraction
    # Avoid an extra edge pixel when a decimal boundary lands one ULP off an integer.
    nearest = round(value)
    return nearest if abs(value - nearest) <= ulp(value) else value


def _crop_box(size, region):
    w, h = size
    if region == 'top-quarter':
        box = (0, 0, w, (h + 3) // 4)
    else:
        left, top, right, bottom = region
        x0, y0, x1, y1 = _pixel(w, left), _pixel(h, top), _pixel(w, right), _pixel(h, bottom)
        if x1 - x0 < 1 - 2 * ulp(x1) or y1 - y0 < 1 - 2 * ulp(y1):
            raise ValueError('image region must span at least one source pixel per axis')
        box = (floor(x0), floor(y0), ceil(x1), ceil(y1))
    cw, ch = box[2] - box[0], box[3] - box[1]
    if max(cw, ch) > MAX_ASPECT * min(cw, ch):
        raise ValueError('image region exceeds the still-image aspect ratio limit')
    return box


def preload():
    global Image, ImageChops, ImageOps
    from PIL import Image, ImageChops, ImageOps

    # Register just the supported codecs before the worker drops file access.
    # Pillow loads copy on the first GIF frame and TIFF for EXIF orientation.
    import copy  # noqa: F401
    from PIL import (GifImagePlugin, JpegImagePlugin, MpoImagePlugin, PngImagePlugin,
                     TiffImagePlugin, WebPImagePlugin)  # noqa: F401
    Image.MAX_IMAGE_PIXELS = 40_000_000
    # EXIF and palette conversion may load these codecs lazily.
    for encoding in ('latin-1', 'utf-16-be', 'utf-16-le'):
        ''.encode(encoding)


def _gray16(image):
    # A direct RGB conversion would saturate all samples above 255. Apply a
    # PNG transparency key before reducing depth: nearby samples can coalesce.
    samples = image.convert('I')
    key = image.info.get('transparency')
    if isinstance(key, int):
        above = samples.point(lambda v: v - key).convert('L')
        below = samples.point(lambda v: key - v).convert('L')
        matches = ImageChops.add(above, below).point([255] + [0] * 255)
        samples.paste(65535, mask=matches)
    gray = samples.point(lambda v: (v + 128) / 257).convert('L')
    gray.info.clear()
    return gray


def process(data, *, detail='auto', mime=None, region=None, crop_png=False):
    if region is not None or crop_png:
        region = validate_region(region)
    with Image.open(io.BytesIO(data), formats=FORMATS) as source:
        w, h = source.size
        # Multi-picture camera JPEGs can include a preview or gain map. Send
        # their primary still, not the auxiliary images or an animation.
        kind = 'JPEG' if source.format == 'MPO' else source.format
        if (kind not in FORMATS or (mime and mime != Image.MIME[kind]) or
                (kind != 'JPEG' and getattr(source, 'is_animated', False)) or w * h > Image.MAX_IMAGE_PIXELS or
                max(w, h) > MAX_EDGE or max(w, h) > MAX_ASPECT * min(w, h)):
            raise ValueError('unsupported image')
        if region is None:
            target = fit(w, h, PIXELS[detail], align=True)
            if kind == 'JPEG':
                source.draft('RGB', target)
            unoriented = source.size
            ImageOps.exif_transpose(source, in_place=True)
            size = target if source.size == unoriented else target[::-1]
            image = source
        else:
            # JPEG draft would downsample before the requested crop, losing OCR detail.
            ImageOps.exif_transpose(source, in_place=True)
            box = _crop_box(source.size, region)
            image = source if box == (0, 0, *source.size) else source.crop(box)
            size = image.size if crop_png else fit(*image.size, PIXELS[detail], align=True)
        if image.mode in ('I', 'I;16', 'I;16L', 'I;16B'):
            image = _gray16(image)
        if image.has_transparency_data:
            rgba = image.convert('RGBA')
            image = Image.new('RGB', image.size, 'white')
            image.paste(rgba, mask=rgba.getchannel('A'))
        elif image.mode != 'RGB':
            image = image.convert('RGB')
        if image.size != size:
            image = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0)
        elif image is source:
            # Saving an ImageFile consults the working directory even for a
            # BytesIO target. Detach only if no conversion already did so.
            image = image.copy()
        image.info.clear()
        output = io.BytesIO()
        if kind == 'JPEG' and not crop_png:
            mime = 'image/jpeg'
            image.save(output, 'JPEG', quality=92)
        else:
            mime = 'image/png'
            image.save(output, 'PNG', compress_level=2)
        return {'mime': mime, 'data': base64.b64encode(output.getbuffer()).decode('ascii')}
