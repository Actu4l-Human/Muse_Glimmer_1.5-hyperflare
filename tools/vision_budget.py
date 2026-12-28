"""Fit images within a pixel ceiling and its corresponding vision graph."""
from math import sqrt


def fit(width, height, pixels, *, max_scale=1.0, align=False):
    # Flare rounds each axis to the nearest 32 (ties to even). A page that
    # fits one megapixel can still round to 28 × 37 = 1,036 merged tokens,
    # requiring the next larger graph rather than the 1,024-token graph.
    scale = min(max_scale, sqrt(pixels / (width * height)))
    w, h = max(1, int(width * scale)), max(1, int(height * scale))
    cols, rows = max(1, round(w / 32)), max(1, round(h / 32))
    ceiling = next(n for n in (64, 256, 1024, 4096) if n * 1024 >= pixels)
    if cols * rows > ceiling:
        # Reduce either axis to the last integer before the rounding midpoint,
        # choosing the smaller proportional reduction and preserving aspect.
        sx = (32 * (ceiling // rows) + 15) / width if rows <= ceiling else 0
        sy = (32 * (ceiling // cols) + 15) / height if cols <= ceiling else 0
        scale = max(sx, sy)
        w, h = max(1, int(width * scale)), max(1, int(height * scale))
    if max(w, h) > 200 * min(w, h):
        raise ValueError('image aspect ratio exceeds the model limit')
    if align and scale < 1:
        # When resizing stills anyway, let Pillow perform the only downsample.
        return max(1, round(w / 32)) * 32, max(1, round(h / 32)) * 32
    return w, h
