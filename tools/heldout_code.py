"""Held-out coding cases for tools/quality_lab.py (Python standard library only): seven harder EvalPlus tasks the
live sweep never sent, and two repository-style repairs that span two files.

The single-function cases take the release's own prompt and its base and plus inputs, never its canonical_solution,
test, assertion or contract strings: each expected value comes from the trusted function written here, and no release
code is run. cases() reads the pinned release files through tools/code_cases.py (_pinned) and refuses a task the live
sweep already asks (code_cases.TASKS).

A repair hands the sandbox a dict of two files, {'helper.py': ..., 'solution.py': ...}: the reply holds the complete
corrected helper.py in its first code block and the entry function, which imports helper, in its second.

Nothing here interprets a reply on the host: grade() only hands source to the sandbox callback and returns None or one
fixed reason code of REASONS, so a receipt holds no generated code. Case.reference is the trusted source, for the
operator to check the sandbox before any reply is sent.
"""
from dataclasses import replace
from pathlib import Path

import client
import code_cases as cc
import quality_cases as qc

__all__ = ('cases',)

MAX_TOKENS = 1536
REASONS = cc.REASONS | frozenset(('bad-files',))
REPLY = ('Reply with exactly two Python code blocks and nothing else: first the complete corrected `helper.py`, then '
         '`solution.py`, which starts with `import helper` and defines `{name}` with the arguments in the order the task '
         'gives them. Do not print, read input or add tests.')


# ---- trusted functions: the expected results, and (their source) the reference replies ----
# Each is named as the release's entry point and uses builtins only, so its source runs on its own in the sandbox.

def minPath(grid, k):
    """HumanEval/129: the least list of values a path of k edge-neighbour steps can go through."""
    size = len(grid)
    cells = {(row, column) for row in range(size) for column in range(size)}
    reached = cells                                   # a path may start on any cell
    out = []
    for _ in range(k):
        least = min(grid[row][column] for row, column in reached)
        out.append(least)
        reached = {(r, c) for row, column in reached if grid[row][column] == least
                   for r, c in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1))} & cells
    return out


def is_nested(string):
    """Every valid nested subsequence contains [ [ ] ] in that order, not necessarily adjacent."""
    chars = iter(string)
    return all(bracket in chars for bracket in '[[]]')


def valid_date(date):
    """HumanEval/124: mm-dd-yyyy, 1..12 and the month's day count (February 29; no leap-year rule)."""
    days = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    if len(date) != 10 or not date.isascii() or date[2] != '-' or date[5] != '-':
        return False
    month, day, year = date[:2], date[3:5], date[6:]
    if not (month.isdigit() and day.isdigit() and year.isdigit()):
        return False
    return 1 <= int(month) <= 12 and 1 <= int(day) <= days[int(month) - 1]


def order_by_points(nums):
    """HumanEval/145: ascending by digit sum, a leading minus counted on its first digit; ties keep their order."""
    def weight(x):
        return sum(int(digit) * (-1 if position == 0 and x < 0 else 1)
                   for position, digit in enumerate(str(abs(x))))
    return sorted(nums, key=weight)


def next_smallest_palindrome(num):
    """MBPP+/100: the smallest palindrome above `num`."""
    candidate = num + 1
    while str(candidate) != str(candidate)[::-1]:
        candidate += 1
    return candidate


def max_sum(arr):
    """MBPP+/245: the largest sum of a bitonic subsequence (strictly increasing, then strictly decreasing)."""
    up, down = list(arr), list(arr)
    for i in range(len(arr)):
        up[i] = max([up[i]] + [up[j] + arr[i] for j in range(i) if arr[j] < arr[i]])
    for i in range(len(arr) - 1, -1, -1):
        down[i] = max([down[i]] + [down[j] + arr[i] for j in range(i + 1, len(arr)) if arr[j] < arr[i]])
    return max(rising + falling - value for rising, falling, value in zip(up, down, arr))


def lps(text):
    """MBPP+/247: the length of the longest palindromic subsequence."""
    row = [0] * len(text)
    for i in range(len(text) - 1, -1, -1):
        row[i], diagonal = 1, 0
        for j in range(i + 1, len(text)):
            row[j], diagonal = (diagonal + 2 if text[i] == text[j] else max(row[j], row[j - 1])), row[j]
    return row[-1] if text else 0


# ---- the two-file repairs: what was wrong, the trusted fixes, and the edge inputs ----

GUARD_TASK = '''Repair this two-file extract based on the repository's fresh-prompt benchmark.

helper.py:

    def _number(row, name):
        return row.get(name)


    def fresh(rows, shared):
        """True when every row is a fresh prompt: nothing reused beyond `shared` tokens."""
        return all(row["cached"] <= shared for row in rows)


    def prefilled(row):
        """The prompt tokens the server prefilled."""
        return row["prompt_tokens"] - row["cached"]

solution.py:

    import statistics
    import helper


    def prefill_rate(rows, shared):
        if not helper.fresh(rows, shared):
            return None
        return statistics.median(helper.prefilled(row) / row["prefill_s"] for row in rows)

Each result row is a dict with the server's counts `prompt_tokens` and `cached` and its prefill seconds `prefill_s`.
Faults reported:

1. A row can lack a count, or carry None, a float, a bool, a negative number or a `cached` above `prompt_tokens`.
   The guard then stops with a TypeError or KeyError, or accepts the row: a missing `cached` must never pass as 0.
2. A row without a positive `prefill_s` (absent, None, zero, negative, a string or a bool) divides by zero or gives a
   meaningless rate, and an empty `rows` has no median.

Repair both files. helper.py keeps its three functions and fixes the first fault:
- `_number(row, name)` returns the value of `name` only when it is an int (True and 1.0 are not), otherwise None.
- `fresh(rows, shared)` is True only when every row has a positive int `prompt_tokens` and an int `cached` with
  0 <= cached <= prompt_tokens, and no row reuses more than `shared` tokens.
- `prefilled(row)` returns `prompt_tokens - cached` for a well formed row, otherwise None.
solution.py defines `prefill_rate(rows, shared)`, which returns None when `rows` is empty, when
`helper.fresh(rows, shared)` is False, or when any row's `prefill_s` is not a positive int or float (a bool is not a
number here); otherwise the median of `helper.prefilled(row) / row["prefill_s"]` over the rows (the mean of the two
middle values for an even count). Delegate count checks and subtraction to helper.fresh and helper.prefilled.'''

GUARD_HELPER = '''def _number(row, name):
    value = row.get(name)
    return value if type(value) is int else None


def fresh(rows, shared):
    """True when every row is well formed and reuses at most `shared` tokens."""
    for row in rows:
        prompt, cached = _number(row, "prompt_tokens"), _number(row, "cached")
        if prompt is None or prompt <= 0 or cached is None or not 0 <= cached <= prompt or cached > shared:
            return False
    return True


def prefilled(row):
    """The prompt tokens the server prefilled, or None for a row that is not well formed."""
    prompt, cached = _number(row, "prompt_tokens"), _number(row, "cached")
    if prompt is None or prompt <= 0 or cached is None or not 0 <= cached <= prompt:
        return None
    return prompt - cached
'''

GUARD_SOLUTION = '''import helper
import statistics


def prefill_rate(rows, shared):
    if not rows or not helper.fresh(rows, shared):
        return None
    seconds = [row.get("prefill_s") for row in rows]
    if any(type(value) not in (int, float) or value <= 0 for value in seconds):
        return None
    return statistics.median(helper.prefilled(row) / value for row, value in zip(rows, seconds))
'''

PLAIN = {'prompt_tokens': 8000, 'cached': 44, 'prefill_s': 2.0}
GUARD_ROWS = [   # rows, shared
    [[PLAIN], 256],
    [[PLAIN, {'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 0.5}], 256],
    [[{'prompt_tokens': 1000, 'cached': 257, 'prefill_s': 1.0}], 256],               # more than shared is reused
    [[{'prompt_tokens': 1000, 'cached': 44, 'prefill_s': 2.0}], 0],
    [[{'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 0.5}, {'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 1.0},
      {'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 2.0}], 256],
    [[{'prompt_tokens': 2000, 'cached': 200, 'prefill_s': 0.25}], 256],
    [[{'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 1}], 256],                    # whole seconds
    [[{'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 0.5}, {'prompt_tokens': 1000, 'cached': 0, 'prefill_s': 1.0}],
     256],
    [[], 256],                                                                         # nothing measured
    *[[[PLAIN, dict(PLAIN, **bad)], 256] for bad in (
        {'cached': None}, {'cached': 0.0}, {'cached': False}, {'prompt_tokens': True, 'cached': 0},
        {'prompt_tokens': '1000'}, {'prompt_tokens': 0, 'cached': 0}, {'prompt_tokens': -5},
        {'cached': -1}, {'prompt_tokens': 20}, {'prefill_s': 0}, {'prefill_s': -1.0},
        {'prefill_s': None}, {'prefill_s': '2'}, {'prefill_s': True})],
    [[{'prompt_tokens': 1000, 'prefill_s': 2.0}], 256],
    [[{'prompt_tokens': 1000, 'cached': 0}], 256],
]


def guard_oracle(rows, shared):
    """What prefill_rate(rows, shared) returns: None unless every row is well formed and fresh, else the median rate."""
    def whole(row, name):
        return row.get(name) if type(row.get(name)) is int else None
    rates = []
    for row in rows:
        prompt, cached, seconds = whole(row, 'prompt_tokens'), whole(row, 'cached'), row.get('prefill_s')
        if (prompt is None or prompt <= 0 or cached is None or not 0 <= cached <= prompt or cached > shared
                or type(seconds) not in (int, float) or seconds <= 0):
            return None
        rates.append((prompt - cached) / seconds)
    if not rates:
        return None
    rates.sort()
    middle = len(rates) // 2
    return rates[middle] if len(rates) % 2 else (rates[middle - 1] + rates[middle]) / 2


REDIRECT_TASK = '''Repair this two-file extract based on the repository's handling of refused HTTP replies.

helper.py:

    REDIRECTS = (301, 302, 303, 307, 308)


    def redirect_text(exc):
        """'redirected (HTTP 302) to URL' for a refused redirect, else None."""
        if exc.code not in REDIRECTS:
            return None
        return "redirected (HTTP %d) to %s" % (exc.code, exc.headers.get("Location") or "an unnamed location")


    def error_text(text, limit=300):
        """The body of an HTTP error, cut to `limit` characters."""
        return text[:limit]

solution.py:

    import helper


    def describe(code, text, location, key, limit=300):
        return "%s: %s" % (code, helper.error_text(text, limit))

`describe(code, text, location, key, limit)` words the reply of status `code` whose body is `text` and whose Location
header is `location` (None when the reply has none); `key` is the value of API_KEY. `exc` is an object with `code` and
`read()` (the body). Faults reported:

1. The Location header is the server's text: a server can repeat anything in it, the caller's bearer token included.
   It must not be repeated: a redirect is reported by its status alone, as "redirected (HTTP <code>)".
2. An error page can repeat the headers of the request it refuses, so the key reaches the terminal. The key must be
   removed from the body before the text is cut: a key crossing the cut would otherwise leave its first characters on
   screen. The helper has no way to know the key: add `set_key(key)`, which stores a str as API_KEY and an empty
   string for anything else; until a key is stored nothing is removed.
3. describe() never reports a redirect: every status is printed with its body, and nothing passes the key on.

Repair both files. helper.py keeps `REDIRECTS`, `redirect_text` and `error_text` and gains `set_key(key)`:
- `redirect_text(exc)` returns "redirected (HTTP <code>)" when `exc.code` is in REDIRECTS, otherwise None; it does not
  read the Location header.
- `error_text(text, limit=300)` collapses every run of whitespace of `text` to one space with no leading or trailing
  space, replaces every occurrence of API_KEY with "[API_KEY]" when API_KEY is not empty, and only then returns the
  text when it has at most `limit` characters, otherwise its first `limit` characters followed by "...".
solution.py defines `describe(code, text, location, key, limit=300)`: it first calls `helper.set_key(key)`, then
returns what `helper.redirect_text(exc)` gives when that is not None, otherwise "<code>: " followed by
`helper.error_text(exc.read(), limit)`, for an `exc` of its own with `code` and `read()`. Delegate formatting and
redaction to helper; do not repeat the body or header on redirects.'''

REDIRECT_HELPER = '''REDIRECTS = (301, 302, 303, 307, 308)
API_KEY = ""


def set_key(key):
    global API_KEY
    API_KEY = key if isinstance(key, str) else ""


def redirect_text(exc):
    """'redirected (HTTP 302)' for a refused redirect, else None. The Location is the server's text and is not
    repeated: a server can put anything in it, the caller's own token included."""
    return "redirected (HTTP %d)" % exc.code if exc.code in REDIRECTS else None


def error_text(text, limit=300):
    """The body of an HTTP error: whitespace collapsed, the key removed, then cut to `limit` characters."""
    flat = " ".join(text.split())
    if API_KEY:
        flat = flat.replace(API_KEY, "[API_KEY]")
    return flat if len(flat) <= limit else flat[:limit] + "..."
'''

REDIRECT_SOLUTION = '''import helper


class _Refused:
    """What the helper sees of an HTTP reply: its status and its body."""

    def __init__(self, code, text):
        self.code, self._text = code, text

    def read(self):
        return self._text


def describe(code, text, location, key, limit=300):
    helper.set_key(key)
    exc = _Refused(code, text)
    moved = helper.redirect_text(exc)
    return moved if moved is not None else "%s: %s" % (code, helper.error_text(exc.read(), limit))
'''

KEY = 'k3y-token'
REDIRECT_ROWS = [   # code, body, Location, key[, limit]
    [302, 'moved', 'https://other.example/x', KEY],
    [301, 'moved permanently', 'https://other.example/' + KEY, KEY],       # the Location repeats the key
    [303, 'see other', None, KEY],                                         # no Location header
    [307, '', '', ''],
    [308, 'x', 'https://other.example/y', None],
    [401, 'Bearer ' + KEY + ' refused', 'https://x.example', KEY],
    [404, 'no such route', None, KEY],
    [500, 'error at ' + KEY + ' end', None, KEY, 18],                      # the key crosses the cut
    [400, '', None, KEY],
    [418, '  spaced \n out\ttext  ', None, KEY],
    [502, 'Bearer\n ' + KEY + '\t refused ', None, KEY],
    [403, KEY + ' and ' + KEY + ' again', None, KEY],
    [403, 'x' + KEY + 'y', None, KEY],
    [403, KEY, None, ''],                                                  # no key set: nothing removed
    [403, KEY, None, None],
    [500, 'error at ' + KEY + ' end', None, 'other', 12],                  # another key: the token is plain text
    [404, 'nothing to hide', None, KEY, 6],
    [404, 'abcdef', None, KEY, 6],                                         # at the limit: no ellipsis
    [410, 'ab ' + KEY + ' cd', None, KEY, 3],                              # redacted, then cut
    [401, 'bad key ' + KEY, None, 7],                                      # not a str: no key
]


def redirect_oracle(code, text, location, key, limit=300):
    """What describe(code, text, location, key, limit) returns once the key is set."""
    if code in (301, 302, 303, 307, 308):
        return 'redirected (HTTP %d)' % code
    flat = ' '.join(text.split())
    if isinstance(key, str) and key:
        flat = flat.replace(key, '[API_KEY]')
    return '%s: %s' % (code, flat if len(flat) <= limit else flat[:limit] + '...')


# ---- the cases ----

TASKS = (   # suite, release task, function, trusted function: none of them asked by code_cases.TASKS
    ('humaneval', 'HumanEval/129', 'minPath', minPath),
    ('humaneval', 'HumanEval/132', 'is_nested', is_nested),
    ('humaneval', 'HumanEval/124', 'valid_date', valid_date),
    ('humaneval', 'HumanEval/145', 'order_by_points', order_by_points),
    ('mbpp', 'Mbpp/100', 'next_smallest_palindrome', next_smallest_palindrome),
    ('mbpp', 'Mbpp/245', 'max_sum', max_sum),
    ('mbpp', 'Mbpp/247', 'lps', lps),
)

# Exercise the public helper interfaces independently, in the same container as the entry point. The
# runner gets the calls but not their expected outputs. Avoid judging generated code by source substrings.
GUARD_PROBE = '''
def check(kind, *args):
    if kind == 'entry':
        return prefill_rate(*args)
    if kind == 'number':
        return helper._number(*args)
    if kind == 'fresh':
        return helper.fresh(*args)
    return helper.prefilled(*args)
'''
REDIRECT_PROBE = '''
def check(kind, *args):
    if kind == 'entry':
        return describe(*args)
    if kind == 'redirect':
        from types import SimpleNamespace
        return helper.redirect_text(SimpleNamespace(code=args[0]))
    key, text, limit = args
    helper.set_key(key)
    return helper.error_text(text, limit)
'''


def _repair(slug, name, task, rows, oracle, helper, solution, probe, checks, evaluate):
    args = [['entry', *row] for row in rows] + [args for args, _ in checks]
    expected = [oracle(*row) for row in rows] + [value for _, value in checks]
    reference = f'```python\n{helper.strip()}\n```\n\n```python\n{solution.strip()}\n```'

    def grade(content, calls):
        if calls:
            return 'unexpected-call'
        blocks = cc.FENCE.findall(content)
        if len(blocks) != 2 or cc.DEFINITION.search(cc.FENCE.sub('', content)):
            return 'bad-format'
        fixed, entry = blocks
        if not fixed.strip() or not entry.strip():
            return 'bad-files'
        files = {'helper.py': fixed, 'solution.py': entry + '\n' + probe}
        return None if evaluate(files, 'check', args, expected) else 'wrong-code'

    return qc.Case('heldout-repo-' + slug, 'coding', [{'role': 'user', 'content': task + '\n\n' + REPLY.format(name=name)}],
                   MAX_TOKENS, None, grade, (reference, []))


def cases(directory: Path, evaluate):
    """Use the same pinned inputs and one-function grading as skills, but a disjoint task selection."""
    ids = {task_id for _, task_id, *_ in TASKS}
    if ids & {task_id for _, task_id, *_ in cc.TASKS}:
        raise client.ApiError('a held-out task is already asked by the skills suite')
    releases = {suite: cc._records(Path(directory) / filename, digest, ids)
                for suite, (filename, _, digest) in zip(cc.SUITES, cc.RELEASES)}
    out = []
    for suite, task_id, name, oracle in TASKS:
        record = releases[suite].get(task_id)
        if not record or record.get('entry_point') != name:
            raise client.ApiError(f'{task_id}: expected task or entry point missing')
        case_id = f'heldout-{task_id.replace("/", "-").lower()}-{name.lower().replace("_", "-")}'
        text = record['prompt'].rstrip() + '\n\n' + cc.RULE.format(name=name)
        case = cc._case(case_id, text, name, record['base_input'] + record['plus_input'], oracle, evaluate)
        out.append(replace(case, max_tokens=MAX_TOKENS))
    out.append(_repair('bench-row-guard', 'prefill_rate', GUARD_TASK, GUARD_ROWS, guard_oracle,
                       GUARD_HELPER, GUARD_SOLUTION, GUARD_PROBE, [
                           (['number', PLAIN, 'cached'], 44), (['number', {'cached': True}, 'cached'], None),
                           (['number', {}, 'cached'], None), (['fresh', [PLAIN], 44], True),
                           (['fresh', [PLAIN], 43], False), (['prefilled', PLAIN], 7956),
                           (['prefilled', dict(PLAIN, cached=-1)], None),
                           (['prefilled', dict(PLAIN, cached=8001)], None)], evaluate))
    out.append(_repair('client-redirect-text', 'describe', REDIRECT_TASK, REDIRECT_ROWS, redirect_oracle,
                       REDIRECT_HELPER, REDIRECT_SOLUTION, REDIRECT_PROBE, [
                           (['redirect', 301], 'redirected (HTTP 301)'), (['redirect', 404], None),
                           (['body', KEY, 'x ' + KEY, 4], 'x [A...'), (['body', None, ' a\tb ', 3], 'a b')], evaluate))
    return out
