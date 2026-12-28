#!/usr/bin/env python3
"""Read locally with Tesseract, then verify uncertain bands with the loopback vision model.

Use --receipt FILE for the built-in bilingual suite, optionally --image PNG --transcript TXT --lang ru
for a new screenshot. A receipt contains scores, counts and hashes, never transcripts or model answers.
"""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
import time
from urllib.parse import urlsplit

import client
import ocr_lab as lab
from code_sandbox import read_bounded
from receipts import write_receipt

MAX_REGIONS = 8
IDENTIFIER = re.compile(r'[-+−]?[\w]+(?:[-./:,_][\w]+)*')


@dataclass(frozen=True)
class Flag:
    line: int
    reason: str


@dataclass(frozen=True)
class Reading:
    text: str = field(repr=False)
    requests: int
    flags: tuple
    local: str = field(repr=False)
    local_s: float
    fallback: str

    @property
    def uncertain(self):
        return len(self.flags)


@dataclass
class Line:
    text: str
    top: int
    bottom: int
    confidence: float
    numeric_confidence: float
    gutter: str
    indent: str


def identifiers(text):
    return [token for token in IDENTIFIER.findall(text) if any(c.isdigit() for c in token)]


def tesseract_tsv(png, language):
    with tempfile.TemporaryDirectory(prefix='hybrid-ocr-') as folder:
        path = Path(folder, 'page.png')
        path.write_bytes(png)
        try:
            args = ['tesseract', str(path), 'stdout', '--psm', '6', '-l', lab.LANG[language], 'tsv']
            with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  cwd=folder, env=lab.tess_env()) as proc:
                result = read_bounded(proc, lab.TESS_TIMEOUT, 1 << 20)
        except (OSError, subprocess.SubprocessError):
            raise client.ApiError('could not run local Tesseract') from None
    if result is None:
        raise client.ApiError('Tesseract failed, exceeded the output bound or timed out')
    return result


def _lines_of(table):
    """Use Tesseract reading order, including line numbers but measuring indentation after the gutter."""
    rows = {}
    for row in table.decode('utf-8', 'replace').splitlines():
        cell = row.split('\t', 11)
        if len(cell) < 12 or cell[0] != '5' or not cell[11].strip():
            continue
        try:
            x, y, w, h = map(int, cell[6:10])
            conf = float(cell[10])
        except ValueError:
            continue
        if not 0 <= conf <= 100 or min(x, y) < 0 or min(w, h) < 1 or max(x+w, y+h) > lab.MAX_SIDE:
            continue
        rows.setdefault(tuple(cell[2:5]), []).append((cell[11].strip(), x, y, w, h, conf))
    if not rows:
        return []
    numbered = [(i, int(words[0][0])) for i, words in enumerate(rows.values())
                if len(words) > 1 and re.fullmatch('[0-9]{1,6}', words[0][0])]
    gutter = {i for i,n in numbered} if len(numbered) >= 2 and all(
        a < b for (_,a),(_,b) in zip(numbered, numbered[1:])) else set()
    bodies = [words[int(i in gutter):] for i, words in enumerate(rows.values())]
    # Use advances between adjacent words where possible: boxes omit side bearings.
    advances = [(b[1]-a[1])/(len(a[0])+1) for body in bodies for a,b in zip(body, body[1:])
                if 0 <= b[1]-a[1]-a[3] <= a[4]]
    step = median(advances or [w[3]/len(w[0]) for body in bodies for w in body])
    margin = min(body[0][1] for body in bodies)
    lines = []
    for i, (words, body) in enumerate(zip(rows.values(), bodies)):
        head = words[0][0]+' ' if i in gutter else ''
        indent = ' '*min(32, round((body[0][1]-margin)/step))
        text = head + indent + ' '.join(w[0] for w in body)
        lines.append(Line(text, min(w[2] for w in words), max(w[2]+w[4] for w in words),
                          min(w[5] for w in words), min((w[5] for w in words if identifiers(w[0])), default=100),
                          head, indent))
    return lines


def skew(binary):
    """Choose the small rotation giving the sharpest horizontal ink projection."""
    image = binary.copy()
    image.thumbnail((768, 384))
    def score(angle):
        rotated = image.rotate(angle, fillcolor=255) if angle else image
        projection = rotated.resize((1, image.height), lab.pillow().Resampling.BOX).tobytes()
        return sum((b-a)**2 for a,b in zip(projection, projection[1:]))
    base = score(0)
    best, angle = max((score(i/2), i/2) for i in range(-10, 11) if i)
    return angle if best > base*1.05 else 0


def enhance(image, scale=1):
    """Contrast, polarity, Otsu threshold, deskew and scale. The returned pixels own the new word boxes."""
    from PIL import ImageOps
    grey = ImageOps.autocontrast(image.convert('L'))
    hist = grey.histogram()
    n = sum(hist)
    if sum(hist[:128]) > n/2:
        grey = ImageOps.invert(grey)
        hist = grey.histogram()
    total = sum(level*count for level,count in enumerate(hist))
    weight = ahead = best = cut = 0
    for level,count in enumerate(hist):
        weight += count
        ahead += level*count
        if not weight or weight == n:
            continue
        score = (n*ahead - weight*total)**2/(weight*(n-weight))
        if score > best:
            best, cut = score, level
    if not best:
        return None
    binary = grey.point(lambda v: 255 if v > cut else 0)
    angle = skew(binary)
    if angle:
        binary = binary.rotate(angle, expand=True, fillcolor=255)
    factor = min(scale, lab.MAX_SIDE/max(binary.size))
    if factor != 1:
        binary = binary.resize(tuple(max(1, round(d*factor)) for d in binary.size), lab.pillow().Resampling.NEAREST)
    return binary


def _local(image, language):
    lines = _lines_of(tesseract_tsv(lab.png_of(image), language))
    heights = [line.bottom-line.top for line in lines]
    small = heights and median(heights) < 12
    if not lines or small or median(l.confidence for l in lines) < 70:
        clean = enhance(image, 2 if small else 1)
        if clean is not None:
            other = _lines_of(tesseract_tsv(lab.png_of(clean), language))
            def score(rows):
                return sum(len(line.text.strip()) * line.confidence for line in rows)
            if other and (not lines or score(other) > score(lines)):
                return other, clean
    return lines, image


def _band(image, lines, first, last):
    top = min(l.top for l in lines[first:last+1])
    bottom = max(l.bottom for l in lines[first:last+1])
    pad = min(32, max(4, (bottom-top)//2))
    above = lines[first-1].bottom if first else 0
    below = lines[last+1].top if last+1 < len(lines) else image.height
    y0 = max(0, top-pad, min(top, (above+top)//2))
    y1 = min(image.height, bottom+pad, max(bottom, (below+bottom)//2))
    if y0 >= y1:
        raise client.ApiError('invalid OCR band coordinates')
    band = image.crop((0, y0, image.width, y1))
    factor = min(4, 2048//max(band.size))
    return lab.enlarge(band, factor) if factor > 1 else band


def read(png, language, ask=None, *, threshold=85):
    """Return a transcript and unresolved flags. A disagreement about a number never overwrites it."""
    if language not in lab.LANG or type(threshold) is not int or not 0 <= threshold <= 100:
        raise client.ApiError('use en or ru and an integer confidence from 0 to 100')
    start = time.monotonic()
    lines, image = _local(lab.load_image(png), language)
    local_s = time.monotonic()-start
    local = '\n'.join(line.text for line in lines)
    def transcribe(picture):
        return lab.transcribe(lab.png_of(picture), 'whole', ask, language=language)
    if not lines:
        text = transcribe(image)
        if not text or not text.strip():
            raise client.ApiError('neither reader produced a transcript')
        flags = tuple(Flag(i, 'unconfirmed-identifier') for i,s in enumerate(text.splitlines(), 1) if identifiers(s))
        return Reading(text, 1, flags, local, local_s, 'vision')
    runs = []
    flags = []
    for i,line in enumerate(lines):
        if line.confidence >= threshold and line.numeric_confidence >= min(100,threshold+10):
            continue
        if runs and runs[-1][1] == i-1:
            runs[-1][1] = i
        elif len(runs) < MAX_REGIONS:
            runs.append([i,i])
        else:
            flags.append(Flag(i+1, 'region-limit'))
    for first,last in runs:
        text = transcribe(_band(image, lines, first, last))
        result = [s.strip() for s in (text or '').splitlines() if s.strip()]
        if len(result) != last-first+1:
            flags.extend(Flag(i+1, 'unmatched') for i in range(first,last+1))
            continue
        for i, proposal in enumerate(result, first):
            line = lines[i]
            if identifiers(proposal) != identifiers(line.text):
                flags.append(Flag(i+1, 'identifier-mismatch'))
            elif lab.normalise(proposal) != lab.normalise(line.text):
                line.text = line.gutter + line.indent + proposal.removeprefix(line.gutter).lstrip()
    return Reading('\n'.join(line.text for line in lines), len(runs), tuple(flags), local, local_s,
                   'regions' if runs else 'none')


def run_case(case_id, kind, language, png, transcript, *, threshold=85):
    reference = lab.reference_of(transcript)
    base = dict(id=case_id, kind=kind, language=language, ref_chars=len(lab.normalise(reference)),
                ref_sha256=lab.sha(reference), image_sha256=lab.sha(png), **lab.png_size(png))
    sent = []
    def ask(messages, **options):
        sent.append(lab.sha(json.dumps(messages, sort_keys=True)))
        schema = {'type':'array', 'items':{'type':'string'}}
        return client.chat(messages, **(lab.SETTINGS | options), response_format={'type':'json_schema',
                           'json_schema':{'name':'lines', 'strict':True, 'schema':schema}})
    start = time.monotonic()
    r = read(png, language, ask, threshold=threshold)
    rows = []
    for method, text, elapsed in [('layout',r.local,r.local_s),('hybrid',r.text,time.monotonic()-start)]:
        missing = Counter(identifiers(reference)) - Counter(identifiers(text))
        rows.append(dict(base, method=method, elapsed_s=elapsed, requests=0, identifiers_missing=sum(missing.values()),
                         **lab.scored(text or None, reference)))
    rows[-1].update(flags=dict(Counter(f.reason for f in r.flags)), fallback=r.fallback, local_s=r.local_s,
                    requests=r.requests, request_sha256=lab.sha(json.dumps(sent)))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--image', type=Path)
    p.add_argument('--transcript', type=Path)
    p.add_argument('--lang', choices=lab.LANG, default='en')
    p.add_argument('--threshold', type=int, default=85, choices=range(101), metavar='0-100')
    a = p.parse_args(argv)
    if urlsplit(client.API_URL).hostname not in ('localhost','127.0.0.1','::1'):
        p.error('use a loopback API_URL')
    if bool(a.image) != bool(a.transcript) or a.receipt.resolve() in [x.resolve() for x in (a.image,a.transcript) if x]:
        p.error('supply image and transcript together, and a distinct receipt')
    cases = [('external','screenshot',a.lang,*lab.external(a.image,a.transcript))] if a.image else [
        (title,kind,language,png,lines) for title,kind,language,(_,png),lines in lab.build()]
    rows = [r for case in cases for r in run_case(*case, threshold=a.threshold)]
    summary = lab.summarize(rows)
    write_receipt(a.receipt, dict(schema='hybrid-ocr-v1', threshold=a.threshold, rows=rows, summary=summary))
    print(json.dumps(summary))
    return lab.exit_status(rows)


if __name__ == '__main__':
    client.run(main)
