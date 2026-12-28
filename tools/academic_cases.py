#!/usr/bin/env python3
"""Held-out cases from three public benchmark test sets (Python standard library only).

  python3 -B tools/academic_cases.py download work/academic     the only step that uses the network (an explicit choice)
  academic_cases.cases(pathlib.Path('work/academic'))           36 qc.Case objects, after checking the pinned bytes

Importing this file, cases() and grading never open a connection. download() fetches three files over HTTPS with no
credentials (an API_KEY is never sent), through the environment's own proxy settings if it has any, follows a
redirect only to the same origin, checks the raw bytes against the pinned SHA-256 and keeps them under the gitignored
work/ directory, where they are never committed or redistributed:

  family    file                      source                                                      SHA-256
  gsm8k     gsm8k.jsonl               openai/grade-school-math at 3101c7d5, grade_school_math/
                                      data/test.jsonl (1,319 problems)                            3730d312...b3c39d14
  math-500  math-500.jsonl            HuggingFaceH4/MATH-500 at 6e4ed1a2, test.jsonl (500 problems)
                                                                                                  35dc4108...a06132
  ifeval    ifeval.jsonl              google-research/google-research at 4f8b1d34, instruction_following_eval/
                                      data/input_data.jsonl (541 prompts)                        67ffeee0...4b53d49

Selection is fixed by the files, in file order: the first 8 problems of each math family whose published final answer
is an integer (GSM8K: the text after ####, thousands separators removed; MATH-500: its answer field, and no [asy]
figure, because the drawing is not sent), and for IFEval the first prompt of each of the 20 instruction types whose
official checker is a regular-expression, string or JSON rule, taking single-instruction prompts only. Prompts are
the dataset text unchanged; a math problem gets one added sentence fixing its last line as "ANSWER: <integer>".

A grader returns None or one reason code. Math: the last line must be that answer line with the right integer
(tools/quality_cases.integer_answer). IFEval: the official checker's rule for the type, written out here in CHECKS
with the same patterns; a reply that breaks it is 'wrong-value'.

These are small deterministic subsets of public test sets, not the official benchmarks, and their pass counts are not
comparable with published scores. IFEval here omits the five types whose official checkers need a language detector or
NLTK tokenizers (language:response_language, length_constraints:number_sentences, change_case:capital_word_frequency,
change_case:english_capital, change_case:english_lowercase) and every prompt that combines several instructions.
"""
import argparse
import collections
import hashlib
import http.client
import json
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import client
import quality_cases as qc

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRECTORY = ROOT / 'work' / 'academic'
MATH_CASES = 8
FAILED = 'wrong-value'                  # an IFEval reply that breaks its instruction


def _opener():
    """Public downloads may use environment proxies. Only _fetch may approve a redirect."""
    return urllib.request.build_opener(client._NoRedirect)


_OPENER = _opener()


@dataclass(frozen=True)
class Source:
    url: str
    sha256: str
    size: int


SOURCES = {
    'gsm8k': Source(
        'https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/'
        'grade_school_math/data/test.jsonl',
        '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14', 749738),
    'math-500': Source(
        'https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/'
        '6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl',
        '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132', 446564),
    'ifeval': Source(
        'https://raw.githubusercontent.com/google-research/google-research/'
        '4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/instruction_following_eval/data/input_data.jsonl',
        '67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49', 207111),
}

# ---- IFEval: the official rule of each supported instruction type ----

UNSUPPORTED = frozenset(('language:response_language', 'length_constraints:number_sentences',
                         'change_case:capital_word_frequency', 'change_case:english_capital',
                         'change_case:english_lowercase'))
_OPTIONS = ('My answer is yes.', 'My answer is no.', 'My answer is maybe.')
_PUNCTUATION = frozenset(".,?!'\"")


def _bound(actual, relation, limit):
    return actual < limit if relation == 'less than' else actual >= limit


def _json(value, kwargs):
    value = value.strip().removeprefix('```json').removeprefix('```Json').removeprefix('```JSON')
    value = value.removeprefix('```').removesuffix('```').strip()
    try:
        json.loads(value)
    except (ValueError, RecursionError):
        return False
    return True


def _paragraphs(value, kwargs):
    pieces = re.split(r'\s?\*\*\*\s?', value)
    count = len(pieces)
    for i, piece in enumerate(pieces):
        if not piece.strip():
            if i in (0, len(pieces) - 1):
                count -= 1
            else:
                return False
    return count == kwargs['num_paragraphs']


def _two_responses(value, kwargs):
    pieces = value.split('******')
    valid = []
    for i, piece in enumerate(pieces):
        if piece.strip():
            valid.append(piece)
        elif i not in (0, len(pieces) - 1):          # an empty piece that is not at an end
            return False
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _postscript(value, kwargs):
    marker = kwargs['postscript_marker'].strip()
    if marker == 'P.P.S':
        pattern = r'\s*p\.\s?p\.\s?s.*$'
    elif marker == 'P.S.':
        pattern = r'\s*p\.\s?s\..*$'
    else:
        pattern = r'\s*' + marker.lower() + r'.*$'
    return bool(re.findall(pattern, value.lower(), flags=re.MULTILINE))


def _highlights(value, kwargs):
    count = 0
    for highlight in re.findall(r'\*[^\n\*]*\*', value):
        if highlight.strip('*').strip():
            count += 1
    for highlight in re.findall(r'\*\*[^\n\*]*\*\*', value):
        if highlight.removeprefix('**').removesuffix('**').strip():
            count += 1
    return count >= kwargs['num_highlights']


def _first_word(value, kwargs):
    paragraphs = re.split(r'\n\n', value)
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    nth = kwargs['nth_paragraph']
    if nth > count or not paragraphs[nth - 1].strip():
        return False
    word = paragraphs[nth - 1].strip().split()[0].lstrip("'").lstrip('"')
    first = ''
    for letter in word:
        if letter in _PUNCTUATION:
            break
        first += letter.lower()
    return count == kwargs['num_paragraphs'] and first == kwargs['first_word'].lower()


CHECKS = {
    'punctuation:no_comma': lambda v, k: ',' not in v,
    'detectable_content:number_placeholders': lambda v, k: len(re.findall(r'\[.*?\]', v)) >= k['num_placeholders'],
    'detectable_format:number_bullet_lists':
        lambda v, k: len(re.findall(r'^\s*\*[^\*].*$', v, flags=re.M)) + len(re.findall(r'^\s*-.*$', v, flags=re.M))
        == k['num_bullets'],
    'length_constraints:number_words': lambda v, k: _bound(len(re.findall(r'\w+', v)), k['relation'], k['num_words']),
    'detectable_format:json_format': _json,
    'length_constraints:number_paragraphs': _paragraphs,
    'combination:two_responses': _two_responses,
    'startend:end_checker': lambda v, k: v.strip().strip('"').lower().endswith(k['end_phrase'].strip().lower()),
    'keywords:letter_frequency':
        lambda v, k: _bound(collections.Counter(v.lower())[k['letter'].lower()], k['let_relation'], k['let_frequency']),
    'detectable_format:multiple_sections':
        lambda v, k: len(re.split(r'\s?' + k['section_spliter'].strip() + r'\s?\d+\s?', v)) - 1 >= k['num_sections'],
    'keywords:forbidden_words':
        lambda v, k: not any(re.search(r'\b' + word + r'\b', v, flags=re.I) for word in k['forbidden_words']),
    'startend:quotation': lambda v, k: len(v.strip()) > 1 and v.strip().startswith('"') and v.strip().endswith('"'),
    'detectable_content:postscript': _postscript,
    'detectable_format:number_highlighted_sections': _highlights,
    'detectable_format:title': lambda v, k: any(t.strip('<>').strip() for t in re.findall(r'<<[^\n]+>>', v)),
    'keywords:frequency': lambda v, k: _bound(len(re.findall(k['keyword'].strip(), v, flags=re.I)), k['relation'],
                                              k['frequency']),
    'combination:repeat_prompt': lambda v, k: v.strip().lower().startswith(k['prompt_to_repeat'].strip().lower()),
    'keywords:existence': lambda v, k: all(re.search(word, v, flags=re.I) for word in k['keywords']),
    'length_constraints:nth_paragraph_first_word': _first_word,
    'detectable_format:constrained_response': lambda v, k: any(option in v.strip() for option in _OPTIONS),
}

# A reply that satisfies each rule: the graders' own reference and the tests' starting point.
CONFORMING = {
    'punctuation:no_comma': lambda k, p: 'No commas in this reply.',
    'detectable_content:number_placeholders': lambda k, p: ' '.join(f'[slot {i}]' for i in range(k['num_placeholders'])),
    'detectable_format:number_bullet_lists': lambda k, p: '\n'.join(f'* Point {i + 1}.' for i in range(k['num_bullets'])),
    'length_constraints:number_words': lambda k, p: ' '.join(['word'] * k['num_words'] if k['relation'] == 'at least'
                                                             else ['word'] * (k['num_words'] - 1)),
    'detectable_format:json_format': lambda k, p: '{"reply": "done"}',
    'length_constraints:number_paragraphs':
        lambda k, p: '\n\n***\n\n'.join(f'Paragraph {i + 1}.' for i in range(k['num_paragraphs'])),
    'combination:two_responses': lambda k, p: 'First answer.\n\n******\n\nSecond answer.',
    'startend:end_checker': lambda k, p: f'Here is the reply. {k["end_phrase"]}',
    'keywords:letter_frequency': lambda k, p: k['letter'] * k['let_frequency'] if k['let_relation'] == 'at least' else '0',
    'detectable_format:multiple_sections':
        lambda k, p: '\n\n'.join(f'{k["section_spliter"]} {i + 1}\nText.' for i in range(k['num_sections'])),
    'keywords:forbidden_words': lambda k, p: '0',
    'startend:quotation': lambda k, p: '"A quoted reply."',
    'detectable_content:postscript': lambda k, p: 'Body.\n\n' + k['postscript_marker'] + ' A note.',
    'detectable_format:number_highlighted_sections':
        lambda k, p: ' '.join(f'*section {i + 1}*' for i in range(k['num_highlights'])),
    'detectable_format:title': lambda k, p: '<<A Title>>\nBody.',
    'keywords:frequency':
        lambda k, p: ' '.join([k['keyword']] * k['frequency']) if k['relation'] == 'at least' else '0',
    'combination:repeat_prompt': lambda k, p: k['prompt_to_repeat'] + ' Then the answer.',
    'keywords:existence': lambda k, p: ' '.join(k['keywords']),
    'length_constraints:nth_paragraph_first_word':
        lambda k, p: '\n\n'.join((k['first_word'].capitalize() if i + 1 == k['nth_paragraph'] else 'Later') + ' text.'
                                for i in range(k['num_paragraphs'])),
    'detectable_format:constrained_response': lambda k, p: _OPTIONS[0],
}


def instruction_grader(kind, kwargs):
    def grade(content, calls):
        return None if CHECKS[kind](content, kwargs) else FAILED
    return grade


# ---- selection ----

_INTEGER = re.compile(r'-?\d{1,3}(?:,\d{3})+|-?\d+')
ANSWER_RULE = ('\n\nSolve it. The last line of your reply must be exactly "ANSWER: <integer>": the final answer as a '
               'whole number, without units or thousands separators.')


def _math_case(case_id, family, problem, want, max_tokens):
    return qc.Case(case_id, family, [{'role': 'user', 'content': problem + ANSWER_RULE}], max_tokens, None,
                   qc.integer_answer(want), (f'ANSWER: {want}', []))


def gsm8k_cases(rows):
    out = []
    for index, row in enumerate(rows):
        _, separator, final = row['answer'].rpartition('####')
        final = final.strip()
        if separator and _INTEGER.fullmatch(final):
            out.append(_math_case(f'gsm8k-{index}', 'gsm8k', row['question'], int(final.replace(',', '')), 1024))
            if len(out) == MATH_CASES:
                break
    return out


def math500_cases(rows):
    """The first integer-answer problems that need no figure: one with an [asy] diagram asks about a drawing the
    model is not given, so its answer cannot be earned from the text."""
    out = []
    for row in rows:
        if re.fullmatch(r'-?\d+', row['answer'].strip()) and '[asy]' not in row['problem']:
            uid = re.sub(r'[^a-z0-9]+', '-', row['unique_id'].lower()).strip('-')
            out.append(_math_case(f'math500-{uid}', 'math-500', row['problem'], int(row['answer']), 3072))
            if len(out) == MATH_CASES:
                break
    return out


def ifeval_cases(rows):
    out, seen = [], set()
    for row in rows:
        kinds, kwargs = row['instruction_id_list'], row['kwargs']
        if len(kinds) != 1 or kinds[0] not in CHECKS or kinds[0] in seen:
            continue
        seen.add(kinds[0])
        out.append(qc.Case(f"ifeval-{row['key']}-{re.sub(r'[^a-z0-9]+', '-', kinds[0])}", 'ifeval',
                           [{'role': 'user', 'content': row['prompt']}], 1024, None,
                           instruction_grader(kinds[0], kwargs[0]), (CONFORMING[kinds[0]](kwargs[0], row['prompt']), [])))
    return out


def build(rows):
    """The cases of parsed rows keyed by family, in the order they run."""
    return gsm8k_cases(rows['gsm8k']) + math500_cases(rows['math-500']) + ifeval_cases(rows['ifeval'])


def _matches(raw, source):
    return len(raw) == source.size and hashlib.sha256(raw).hexdigest() == source.sha256


def _pinned(path, source):
    """The file's bytes when they are the pinned ones; ApiError otherwise. The message names neither content nor hash."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise client.ApiError(f'{path.name} is not available ({exc.strerror}): download it with '
                              '"tools/academic_cases.py download work/academic"') from None
    if not _matches(raw, source):
        raise client.ApiError(f'{path.name} differs from the pinned revision (SHA-256): download it again')
    return raw


def verified_rows(directory: Path) -> dict:
    """Parse the pinned local files for both suite selections. Never fetch on a miss."""
    directory = Path(directory)
    rows = {}
    for name, source in SOURCES.items():
        raw = _pinned(directory / f'{name}.jsonl', source)
        try:
            rows[name] = [json.loads(line) for line in raw.decode('utf-8').split('\n') if line.strip()]
        except (ValueError, UnicodeDecodeError) as exc:
            raise client.ApiError(f'{name}.jsonl has a malformed line ({type(exc).__name__})') from None
    return rows


def cases(directory: Path) -> list[qc.Case]:
    return build(verified_rows(directory))


# ---- the explicit download ----

_TIMEOUT, _HOPS = 60, 4


def _next(url, location):
    """The target of a redirect only when it stays on the same HTTPS origin; None when there is no usable target."""
    if not location:
        return None
    target = urllib.parse.urljoin(url, location)
    a, b = urllib.parse.urlsplit(url), urllib.parse.urlsplit(target)
    return target if a.scheme == b.scheme == 'https' and a.netloc == b.netloc else None


def _fetch(name, source):
    """The bytes at the pinned URL: no credentials, a timeout on every request, at most the pinned size, and a
    redirect followed only when it stays on the same HTTPS host."""
    url = source.url
    for _ in range(_HOPS):
        if urllib.parse.urlsplit(url).scheme != 'https':
            raise client.ApiError(f'{name}: refusing a non-HTTPS address')
        try:
            request = urllib.request.Request(url, headers={'Accept': 'text/plain'})
            with _OPENER.open(request, timeout=_TIMEOUT) as response:
                return response.read(source.size + 1)
        except urllib.error.HTTPError as exc:
            with exc:
                target = _next(url, exc.headers.get('Location')) if exc.code in (301, 302, 303, 307, 308) else None
            if target is None:
                raise client.ApiError(f'{name}: the server answered HTTP {exc.code}') from None
            url = target
        except (OSError, http.client.HTTPException) as exc:
            raise client.ApiError(f'{name}: cannot download ({client._one_line(getattr(exc, "reason", exc))})') from None
    raise client.ApiError(f'{name}: too many redirects')


def _verified(name, source, raw):
    """`raw` when it is exactly the pinned bytes; ApiError otherwise. One check at the write boundary, whatever
    fetched them."""
    if not _matches(raw, source):
        raise client.ApiError(f'{name}: the bytes do not match the pinned revision; nothing was written')
    return raw


def _write(path, raw):
    name = None
    try:
        with tempfile.NamedTemporaryFile('wb', dir=path.parent, prefix='.academic-', delete=False) as f:
            name = f.name
            f.write(raw)
        os.replace(name, path)
        name = None
    except OSError as exc:
        raise client.ApiError(f'cannot write {path.name}: {exc.strerror}') from None
    finally:
        if name:
            os.unlink(name)


def download(directory: Path = DEFAULT_DIRECTORY) -> dict:
    """Opt-in: put the three pinned files in `directory`, which must be under the gitignored work/. A file is
    fetched only when it is absent or differs from its pin, and written only after its bytes match. Returns
    {family: 'fetched' | 'present'}."""
    root = (ROOT / 'work').resolve()
    directory = Path(directory).resolve()
    if not directory.is_relative_to(root):
        raise client.ApiError(f'dataset files stay under the gitignored {root}; {directory} is outside it')
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    status = {}
    for name, source in SOURCES.items():
        path = directory / f'{name}.jsonl'
        present = path.exists()
        if present and _matches(path.read_bytes(), source):
            status[name] = 'present'
            continue
        _write(path, _verified(name, source, _fetch(name, source)))
        status[name] = 'fetched'
    return status


def main() -> int:
    p = argparse.ArgumentParser(description='Fetch or list the held-out GSM8K, MATH-500 and IFEval subsets.')
    p.add_argument('action', choices=('download', 'cases'))
    p.add_argument('directory', type=Path, nargs='?', default=DEFAULT_DIRECTORY,
                   help=f'under work/ (default: {DEFAULT_DIRECTORY.relative_to(ROOT)})')
    a = p.parse_args()
    if a.action == 'download':
        for name, state in download(a.directory).items():
            print(f'{name}.jsonl: {state}, sha256 {SOURCES[name].sha256}')
    else:
        made = cases(a.directory)
        for family in SOURCES:
            print(f'{family}: {sum(c.category == family for c in made)} cases')
        print(f'{len(made)} cases; ids: ' + ' '.join(c.id for c in made))
    return client.PASS


if __name__ == '__main__':
    client.run(main)
