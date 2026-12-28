"""Coding cases for tools/quality_lab.py (Python standard library only): inputs of EvalPlus HumanEval+ v0.1.10 and
MBPP+ v0.2.0, two of those tasks asked again in Russian, and two repairs of bugs this repository had.

  quality_lab.py fetch --group code     downloads the two release files into work/evaluation (git-ignored)
  quality_lab.py skills --group code    sends the cases; each reply is graded in the operator's sandbox

The sources are EvalPlus's official release assets over HTTPS, pinned by SHA-256 (RELEASES). An English case is the
release's own prompt text; its inputs are the release's base_input and plus_input. Nothing else is taken from a
release: the expected results come from the trusted functions below, never from its canonical_solution, test,
contract or assertion strings, and no release code is run. A Russian case is the same task: the release's own header,
signature and examples around a Russian sentence.

A reply is the complete function. Its only fenced block is taken when it has exactly one, and nothing in it is
interpreted on this host: grade() hands (source, function_name, args, expected) to the sandbox callback and returns
None or one reason code of REASONS, so a receipt holds no generated code. Case.reference is the source of the trusted
function, for the operator to check the sandbox before any reply is sent. No prompt, reply or server text is printed.
"""
import gzip
import hashlib
import http.client
import inspect
import io
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import client
import quality_cases as qc

__all__ = ('cases', 'download')

LAB = (Path(__file__).resolve().parent.parent / 'work').resolve()   # git-ignored: where a release file may go
RELEASES = (                                                         # file, official asset, SHA-256 of the asset
    ('HumanEvalPlus-V0.1.10.jsonl.gz',
     'https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz',
     '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101'),
    ('MbppPlus-V0.2.0.jsonl.gz',
     'https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz',
     'af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63'),
)
SUITES = ('humaneval', 'mbpp')
TIMEOUT, MAX_BYTES = 120, 8 << 20    # seconds per socket operation of a fetch; a release file is under 1 MiB
ASSET_HOSTS = frozenset(('github.com', 'release-assets.githubusercontent.com', 'objects.githubusercontent.com'))
MAX_TOKENS = 1024
FENCE = re.compile(r'^```[^\n`]*\n(.*?)^```[ \t]*$', re.M | re.S)   # fenced blocks as Markdown opens and closes them
DEFINITION = re.compile(r'(?m)^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+\w')
REASONS = frozenset(('unexpected-call', 'empty', 'bad-format', 'wrong-code'))


# ---- the release files ----

class _AssetRedirect(urllib.request.HTTPRedirectHandler):
    """GitHub answers a release asset with a redirect to its signed asset host: follow only such a redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != 'https' or target.hostname not in ASSET_HOSTS or target.username is not None:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(_AssetRedirect)


def _fetch(url):
    """The bytes of one release asset. No credential is sent; a failure names the asset and the status, never what the
    server said (a Location or an error page can hold anything)."""
    asset = url.rsplit('/', 1)[-1]
    request = urllib.request.Request(url, headers={'Accept': 'application/octet-stream'})
    try:
        with OPENER.open(request, timeout=TIMEOUT) as response:
            status, data = response.status, response.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise client.ApiError(f'{asset}: HTTP {exc.code} from {urlsplit(url).hostname}') from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise client.ApiError(f'{asset}: cannot download ({type(exc).__name__})') from None
    if status != 200:
        raise client.ApiError(f'{asset}: HTTP {status}, not the whole asset')
    if len(data) > MAX_BYTES:
        raise client.ApiError(f'{asset}: larger than {MAX_BYTES} bytes')
    return data


def _store(path, data):
    """Replace `path` by `data` in one step: the file is private and no partial file is left behind."""
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.release-', delete=False) as f:
            name = f.name
            f.write(data)
        os.replace(name, path)
        name = None
    except OSError as exc:
        raise client.ApiError(f'cannot store {path.name}: {exc.strerror}') from None
    finally:
        if name:
            Path(name).unlink(missing_ok=True)


def download(directory):
    """Put both release files into `directory` under work/. A file whose SHA-256 is the pinned one is kept; anything
    else is fetched again and stored only when its SHA-256 matches."""
    directory = Path(directory).resolve()
    if not directory.is_relative_to(LAB):
        raise client.ApiError(f'the releases are downloaded under {LAB} only')
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    except OSError as exc:
        raise client.ApiError(f'cannot create {directory}: {exc.strerror}') from None
    for name, url, digest in RELEASES:
        path = directory / name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        data = _fetch(url)
        if hashlib.sha256(data).hexdigest() != digest:
            raise client.ApiError(f'{name}: SHA-256 differs from the pinned release; nothing was stored')
        _store(path, data)


def _pinned(path, digest):
    """The bytes of `path`, only when their SHA-256 is the pin: a file is checked again on every use."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise client.ApiError(f'{path.name} is missing ({exc.strerror}); run quality_lab.py fetch --group code') from None
    if hashlib.sha256(data).hexdigest() != digest:
        raise client.ApiError(f'{path.name}: SHA-256 differs from the pinned release; run quality_lab.py fetch --group code')
    return data


def _records(path, digest, wanted=None):
    """{task_id: record} of one release file, read only after its SHA-256 matched the pin. A release holds other tasks
    too, some with inputs that are not JSON (NaN); _case refuses those it is given."""
    if wanted is None:
        wanted = {task_id for _, task_id, *_ in TASKS}
    try:
        with gzip.open(io.BytesIO(_pinned(path, digest)), 'rt', encoding='utf-8') as stream:
            return {record['task_id']: record for record in map(json.loads, stream) if record['task_id'] in wanted}
    except (OSError, ValueError, EOFError, TypeError, KeyError) as exc:
        raise client.ApiError(f'{path.name}: not the pinned release records ({type(exc).__name__})') from None


def _json_exact(value):
    """True when `value` survives strict JSON unchanged: inputs and expected results cross the sandbox boundary as
    JSON, so a tuple, NaN or an Infinity has no business in a case."""
    try:
        return qc.same(qc.parse_json(json.dumps(value, allow_nan=False)), value)
    except (ValueError, TypeError, RecursionError):
        return False


# ---- trusted functions: the expected results, and (their source) the reference replies ----
# Each uses builtins only, so its source runs on its own in the sandbox.

def intersperse(numbers, delimeter):
    """HumanEval/5."""
    out = []
    for i, number in enumerate(numbers):
        if i:
            out.append(delimeter)
        out.append(number)
    return out


def below_zero(operations):
    """HumanEval/3: does the balance, which starts at zero, ever fall below zero?"""
    balance = 0
    for operation in operations:
        balance += operation
        if balance < 0:
            return True
    return False


def correct_bracketing(brackets):
    """HumanEval/56: "<" opens and ">" closes; every opener is closed and none closes early."""
    depth = 0
    for bracket in brackets:
        depth += 1 if bracket == "<" else -1 if bracket == ">" else 0
        if depth < 0:
            return False
    return depth == 0


def square_nums(nums):
    """MBPP+/8."""
    return [number * number for number in nums]


def opposite_Signs(x, y):
    """MBPP+/58."""
    return (x < 0) != (y < 0)


def remove_dirty_chars(string, second_string):
    """MBPP+/18: `string` without any character that occurs in `second_string`."""
    return "".join(char for char in string if char not in second_string)


def one_line(text, key, limit=300):
    """The corrected tools/client.py helper: collapse, redact, then cut."""
    text = " ".join(str(text).split())
    if key:
        text = text.replace(key, "[API_KEY]")
    return text if len(text) <= limit else text[:limit] + "..."


def prompt_cache_state(row, max_shared=256):
    """The corrected tools/bench.py check for one result row."""
    prompt, cached = row.get("prompt_tokens"), row.get("cached")
    if type(prompt) is not int or prompt <= 0 or type(cached) is not int or not 0 <= cached <= prompt:
        return "invalid"
    return "reused" if cached > max_shared else "fresh"


# ---- what the model is asked ----

RULE = ('Reply with the complete function in one Python code block and nothing else. It must be named `{name}` and '
        'take the arguments in the order the task gives them. Your code is run on its own, so import from the standard '
        'library whatever it uses. Return values of the types the task shows (True or False, not 1 or 0). Do not '
        'print, read input or add tests.')
RULE_RU = ('Ответьте полной функцией в одном блоке кода Python и ничем другим. Функция должна называться `{name}` '
           'и принимать аргументы в том порядке, в каком их даёт задача. Ваш код выполняется отдельно, поэтому '
           'импортируйте из стандартной библиотеки всё, что он использует. Типы возвращаемых значений должны быть '
           'как в задаче (True или False, а не 1 или 0). Ничего не печатайте, не читайте ввод и не добавляйте тесты.')

TASKS = (   # suite, release task, function, trusted function, the task's sentence in Russian (None: English only)
    ('humaneval', 'HumanEval/5', 'intersperse', intersperse,
     "Вставлять число 'delimeter' между каждыми двумя соседними элементами входного списка `numbers`."),
    ('humaneval', 'HumanEval/3', 'below_zero', below_zero, None),
    ('humaneval', 'HumanEval/56', 'correct_bracketing', correct_bracketing, None),
    ('mbpp', 'Mbpp/8', 'square_nums', square_nums,
     'Напишите функцию, которая возвращает квадраты отдельных элементов списка.'),
    ('mbpp', 'Mbpp/58', 'opposite_Signs', opposite_Signs, None),
    ('mbpp', 'Mbpp/18', 'remove_dirty_chars', remove_dirty_chars, None),
)

CLIENT_BUG = '''An earlier revision of tools/client.py shortened server text before printing it with an error:

    def _one_line(text: str, limit: int = 300) -> str:
        text = " ".join(str(text).split())
        return text if len(text) <= limit else text[:limit] + "..."

    # in _open(), for an HTTP error:
    raise ApiError(f"{path} answered HTTP {exc.code}: {_one_line(_error_text(exc.read()))}") from None

tools/bench.py shortens an error body itself: `exc.read().decode(errors='replace')[:300]`.

Fault reported: an error page can repeat the headers of the request it refuses, so the bearer token (the value of
API_KEY) reaches the terminal. The helper never removed it. Redacting is not enough unless it happens before the
cut: a token that crosses the 300-character boundary would otherwise leave its first characters on screen.

Write the corrected helper as one function `one_line(text, key, limit=300)` that returns a string:
1. Take `str(text)` with every run of whitespace collapsed to one space and no leading or trailing space.
2. When `key` is a non-empty string, replace every occurrence of `key` in that text with `[API_KEY]`.
3. Only then return the text when it has at most `limit` characters, otherwise its first `limit` characters followed
   by `...`.'''

BENCH_BUG = '''tools/bench.py measures prefill only for prompts the server prefilled in full, not resumed from its prompt cache.
Each result row `r` of a request is a dict with the server's counts `prompt_tokens` and `cached`. An earlier revision
refused a resumed prompt like this:

    assert all(r["cached"] == 0 for r in rs), "prompt cache hit: prompts are not fresh"

tools/bench_streams.py has its own loop with the same kind of guard, `assert r["cached"] == 0, "prompt cache hit"`,
and before it no check that the row carries a count at all.

Two faults were reported:
1. Every prompt starts with the same 44 tokens of the chat template, which the server resumes for each new
   conversation. The guard `cached == 0` therefore stopped the prefill pass on the first row, and nothing was
   measured. A prompt is fresh while it reuses at most 256 tokens.
2. Both guards are `assert` statements. `python -O` removes them, so nothing is checked any more: in
   tools/bench_streams.py a row whose `cached` is missing (`None`) then passes, and the rate is printed from it.

Write `prompt_cache_state(row, max_shared=256)` for one result row. Return one word:
- "invalid" when `prompt_tokens` is not an int or is not positive, or `cached` is not an int, or `cached` is outside
  0 to `prompt_tokens` inclusive. A missing count is invalid, and `True` or `False` is not an int here.
- "reused" when `cached` is greater than `max_shared`.
- otherwise "fresh".'''

ONE_LINE = [
    ['line one\nline two\ttabbed  end', '', 300],
    ['Bearer s3cret-123 refused', 's3cret-123', 300],
    ['error at token s3cret-123 end', 's3cret-123', 18],      # the token crosses the cut
    ['s3cret-123 and s3cret-123 again', 's3cret-123', 300],
    ['xs3cret-123y', 's3cret-123', 300],
    ['nothing to hide', None, 300],
    ['abcdef', '', 6], ['abcdefg', '', 6], ['ab s3cret-123 cd', 's3cret-123', 3],
    [404, '', 300], ['  ', 's3cret-123', 300],
]
STATE = [
    [{'prompt_tokens': 8000, 'cached': 44}], [{'prompt_tokens': 8000, 'cached': 0}], [{'prompt_tokens': 8000, 'cached': 256}],
    [{'prompt_tokens': 8000, 'cached': 257}], [{'prompt_tokens': 1000, 'cached': 1000}],
    [{'prompt_tokens': 1000}], [{'prompt_tokens': 1000, 'cached': None}], [{'prompt_tokens': 0, 'cached': 0}],
    [{'prompt_tokens': -5, 'cached': 0}], [{'prompt_tokens': 100, 'cached': 101}], [{'prompt_tokens': 100, 'cached': -1}],
    [{'prompt_tokens': True, 'cached': 0}], [{'prompt_tokens': 100, 'cached': False}],
    [{'prompt_tokens': 100.0, 'cached': 0}], [{'prompt_tokens': 100, 'cached': 2.0}], [{'prompt_tokens': '8000', 'cached': 0}], [{}],
    [{'prompt_tokens': 8000, 'cached': 44}, 0], [{'prompt_tokens': 8000, 'cached': 900}, 1000],
    [{'prompt_tokens': 8000, 'cached': 300}, 300], [{'prompt_tokens': 8000, 'cached': 301}, 300],
]
REPAIRS = (   # case id, function, the task, trusted function, the edge-case inputs
    ('repo-client-one-line', 'one_line', CLIENT_BUG, one_line, ONE_LINE),
    ('repo-bench-fresh', 'prompt_cache_state', BENCH_BUG, prompt_cache_state, STATE),
)


def _case(case_id, text, name, args, oracle, evaluate):
    """A case for one function: `args` are the inputs, the expected results are the trusted function's answers, and
    grade() only hands a reply's code to the sandbox `evaluate`."""
    expected = [oracle(*values) for values in args]
    if not _json_exact(args) or not _json_exact(expected):
        raise client.ApiError(f'{case_id}: inputs or expected results are not JSON-exact')
    reference = inspect.getsource(oracle).strip()

    def grade(content, calls):
        if calls:
            return 'unexpected-call'
        blocks = FENCE.findall(content)
        if len(blocks) > 1 or (blocks and DEFINITION.search(FENCE.sub('', content))):
            return 'bad-format'          # code in two places: the block to take would be a guess
        code = blocks[0].strip() if blocks else content.strip()
        if not code:
            return 'empty'
        return None if evaluate(code, name, args, expected) else 'wrong-code'
    return qc.Case(case_id, 'coding', [{'role': 'user', 'content': text}], MAX_TOKENS, None, grade, (reference, []))


def _russian(prompt, statement):
    """The same task in Russian: the release's own header, signature and examples around a Russian sentence."""
    if '>>>' in prompt:                                   # a HumanEval starter: header, def line, docstring
        lines = prompt.rstrip().splitlines()
        first = next(i for i, line in enumerate(lines) if line.lstrip().startswith('"""'))   # prose starts here
        example = next(i for i in range(first, len(lines)) if '>>>' in lines[i])           # first example line
        last = max(i for i, line in enumerate(lines) if line.strip() == '"""')              # docstring ends here
        # The prose (one or more lines) goes and one Russian sentence takes its place; header, def line and the
        # examples stay byte for byte.
        return '\n'.join([*lines[:first], f'    """ {statement}', *lines[example:last], lines[last]])
    examples = '\n'.join(line for line in prompt.splitlines() if line.startswith('assert '))
    return f'"""\n{statement}\n{examples}\n"""'


def cases(directory, evaluate):
    """The live sweep's ten cases. `evaluate` is the operator's sandbox: (source, name, args, expected) -> bool."""
    releases = {suite: _records(Path(directory) / file, digest)
                for suite, (file, _, digest) in zip(SUITES, RELEASES)}
    out = []
    for suite, task_id, name, oracle, russian in TASKS:
        record = releases[suite][task_id]
        base = f'{suite}-{task_id.partition("/")[2]}-{name}'
        rule, text = RULE.format(name=name), record['prompt'].rstrip()
        out.append(_case(base, text + '\n\n' + rule, name, record['base_input'] + record['plus_input'], oracle, evaluate))
        if russian:
            out.append(_case(base + '-ru', _russian(text, russian) + '\n\n' + RULE_RU.format(name=name), name,
                             record['base_input'] + record['plus_input'], oracle, evaluate))
    for case_id, name, task, oracle, args in REPAIRS:
        out.append(_case(case_id, task + '\n\n' + RULE.format(name=name), name, args, oracle, evaluate))
    return out
