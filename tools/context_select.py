#!/usr/bin/env python3
"""Rank explicitly supplied code, prose and document pages locally. Never execute or fetch sources."""
from collections import Counter
from dataclasses import dataclass, field
import errno
import math
import os
import re
import stat

import client

MAX_FILE_BYTES = 4 << 20
MAX_FOCUS_LINES = 120
MAX_FOCUS_CHARS = 8000
# Use whole Unicode identifiers and numbers: A-709, A-709B and 1709 are not aliases.
TOKEN = re.compile(r'\w+(?:[./-]\w+)*')
DEFINITION = re.compile(r'^[ \t]*(?:(?:async|export|pub|public|static|private)[ \t]+)*'
                        r'(?:(?:class|def|function|fn|func|struct|enum|interface|const|let|var)[ \t]+(\w+)'
                        r'|(\w+)[ \t]*[:=])')
PAGE = re.compile(r'^\s*\[?(?:document )?page\s+(\d+)\b', re.I)
FOCUS_RANGE = re.compile(r'([0-9]{1,16})-([0-9]{1,16})')
FOCUS_LAYOUT = re.compile(r"\\.|'''|\"\"\"|['\"`()\[\]{}#]")
QUOTES = frozenset(('"', "'", '`', '"""', "'''"))
CLOSERS = {'(': ')', '[': ']', '{': '}'}
STOP = frozenset(('a an the of and or in at on for to from is its as are about i you it how what where does do '
                  'file files name show give only fields json return reply integer string key using which that '
                  'в во на из по о к для это или и с как только ответьте поле полями').split())

SECRET_NAME = re.compile(r'(?:^|[._-])(?:env|secret|credentials?|creds?|tokens?|passwd|password|id_rsa|id_dsa|id_ecdsa|'
                         r'id_ed25519|netrc|npmrc|pypirc|htpasswd|kubeconfig|htaccess)(?:$|[._-])'
                         r'|\.(?:pem|key|p12|pfx|jks|keystore|kdbx)$', re.I)
SECRET_DIRS = {'.ssh', '.aws', '.gnupg', '.kube', '.docker', '.password-store'}
SECRET_CONTENT = tuple(map(re.compile, (
    r'-----BEGIN [A-Z ]*PRIVATE KEY-----', r'\bAKIA[0-9A-Z]{16}\b', r'\bgh[pousr]_[A-Za-z0-9]{30,}',
    r'\bxox[baprs]-[A-Za-z0-9-]{16,}', r'\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}', r'\bAIza[0-9A-Za-z_-]{35}',
    r'\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}')))


@dataclass(frozen=True)
class Block:
    name: str
    first: int
    last: int
    page: str
    text: str = field(repr=False)

    @property
    def citation(self):
        suffix = f' (page {self.page})' if self.page else ''
        return f'{self.name}:{self.first}-{self.last}{suffix}'

    def render(self):
        return f'[{self.citation}]\n{self.text}'


@dataclass(frozen=True)
class Selection:
    text: str = field(repr=False)
    citations: tuple
    fallback: bool
    ranges: tuple


def _blocks(name, lines):
    """Break at definitions, headings, pages and paragraphs; never cut a source line."""
    start = length = 0
    page = ''
    for i,line in enumerate(lines):
        marker = PAGE.match(line)
        boundary = (marker or line.startswith('#') or DEFINITION.match(line)
                    or len(line)+length > 1400 or not line.strip())
        if i > start and boundary:
            yield Block(name, start+1, i, page, '\n'.join(lines[start:i]))
            start, length = i, 0
        if not line.strip():
            start = i+1
            continue
        if marker:
            page = marker[1]
        length += len(line)+1
    if start < len(lines):
        yield Block(name, start+1, len(lines), page, '\n'.join(lines[start:]))


def _semantic(embed, question, blocks):
    """Bound temporary vectors even if an input consists of many short definitions."""
    def unit(values, size=None):
        if (not values or size is not None and len(values) != size
                or any(type(x) not in (float,int) or not math.isfinite(x) for x in values)):
            raise client.ApiError('invalid local embedding')
        norm = math.hypot(*values)
        if not norm or not math.isfinite(norm):
            raise client.ApiError('invalid embedding norm')
        return [x/norm for x in values]
    query, = embed([question])
    query = unit(query)
    for i in range(0, len(blocks), 32):
        batch = [b.text[:2000] for b in blocks[i:i+32]]
        vectors = embed(batch)
        if len(vectors) != len(batch):
            raise client.ApiError('local encoder returned the wrong number of vectors')
        for vector in vectors:
            yield sum(x*y for x,y in zip(query, unit(vector, len(query))))


# ---- local files ----

def _io_error(exc):
    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
        return client.ApiError('refused: a symbolic link or a non-directory is in the path')
    return client.ApiError(f'cannot read local file: {exc.strerror}')


def _read(name):
    parts = [p for p in name.split(os.sep) if p and p != '.']
    if not parts or '..' in parts or '\x00' in name:
        raise client.ApiError('refused: not a plain file')
    if any(part in SECRET_DIRS or SECRET_NAME.search(part) for part in parts):
        raise client.ApiError('refused: credential-like file name')
    here = getattr(os, 'O_CLOEXEC', 0) | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(os.sep if os.path.isabs(name) else '.', os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | here)
    except OSError as exc:
        raise _io_error(exc) from None
    try:
        for part in parts[:-1]:
            try:
                following = os.open(part, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | here, dir_fd=fd)
            except OSError as exc:
                raise _io_error(exc) from None
            os.close(fd)
            fd = following
        try:
            last = os.open(parts[-1], os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0) | here, dir_fd=fd)
        except OSError as exc:
            raise _io_error(exc) from None
    finally:
        os.close(fd)
    try:
        info = os.fstat(last)
        if not stat.S_ISREG(info.st_mode):
            raise client.ApiError('refused: not a regular file')
        if info.st_size > MAX_FILE_BYTES:
            raise client.ApiError('refused: file is oversized')
        with os.fdopen(last, 'rb', closefd=False) as f:
            data = f.read(MAX_FILE_BYTES + 1)
    except OSError as exc:
        raise _io_error(exc) from None
    finally:
        os.close(last)
    if len(data) > MAX_FILE_BYTES:
        raise client.ApiError('refused: file is oversized')
    if b'\x00' in data:
        raise client.ApiError('refused: binary file')
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise client.ApiError('refused: binary or non-UTF-8 file') from None
    if not text.strip():
        raise client.ApiError('refused: empty file')
    if any(pattern.search(text) for pattern in SECRET_CONTENT):
        raise client.ApiError('refused: the file holds credential-like content')
    return text


def files(paths):
    """Text of explicitly chosen local files, keyed by the path as given. Refused: one path instead of a sequence,
    symbolic links anywhere in a path, directories and special files, binary, empty and oversized content, and
    credential-like names or content. Nothing is searched for: only these paths are opened."""
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise client.ApiError('files takes a sequence of explicitly chosen paths, not one path')
    try:
        items = list(paths)
    except TypeError:
        raise client.ApiError('files takes a sequence of explicitly chosen paths') from None
    out = {}
    for item in items:
        if not isinstance(item, (str, os.PathLike)):
            raise client.ApiError('files takes file paths')
        name = os.fspath(item)
        if not isinstance(name, str) or not name.strip():
            raise client.ApiError('files takes file paths')
        if name in out or len(out) >= 512:
            raise client.ApiError('supply at most 512 distinct source paths')
        out[name] = _read(name)
    return out


# ---- selection ----

def verify(selection, sources):
    """Check every cited line against the caller's unmodified source text."""
    lines = {name: text.splitlines() for name,text in sources.items()}
    excerpts = []
    for name,first,last,page in selection.ranges:
        if name not in lines or not 1 <= first <= last <= len(lines[name]):
            raise client.ApiError('citation outside the source')
        excerpts.append(Block(name, first, last, page, '\n'.join(lines[name][first-1:last])))
    if (tuple(b.citation for b in excerpts) != selection.citations or
            '\n\n'.join(b.render() for b in excerpts) != selection.text):
        raise client.ApiError('citation does not match its source')


def _selection(blocks, fallback):
    return Selection('\n\n'.join(b.render() for b in blocks), tuple(b.citation for b in blocks), fallback,
                     tuple((b.name,b.first,b.last,b.page) for b in blocks))


def _check_sources(sources):
    if not isinstance(sources, dict) or not sources or any(
            not isinstance(k,str) or not k.strip() or not k.isprintable() or
            not isinstance(v,str) or not v.strip() for k,v in sources.items()):
        raise client.ApiError('use nonempty text sources with single-line names')


def _query(question):
    return set(TOKEN.findall(question.casefold())) - STOP


def _explicit_range(sources, focus):
    name, _, span = focus.rpartition(':') if isinstance(focus, str) else ('', '', '')
    match = FOCUS_RANGE.fullmatch(span) if name else None
    if not match:
        raise client.ApiError('use focus auto or NAME:FIRST-LAST (1-based inclusive lines)')
    if name not in sources:
        raise client.ApiError('focus NAME must exactly match a supplied source name')
    return name, *map(int, match.groups())


def _span(name, lines, first, last, page=''):
    return Block(name, first, last, page, '\n'.join(lines[first-1:last]))


def _focus_block(name, lines, first, last):
    if not 1 <= first <= last <= len(lines):
        raise client.ApiError('focus line range is outside the supplied source')
    if (last-first+1 > MAX_FOCUS_LINES or
            sum(len(lines[i]) for i in range(first-1, last)) + last-first > MAX_FOCUS_CHARS):
        raise client.ApiError(f'choose a smaller focus range (at most {MAX_FOCUS_LINES} lines and '
                              f'{MAX_FOCUS_CHARS} characters)')
    page = ''
    for i in range(first-1, -1, -1):
        marker = PAGE.match(lines[i])
        if marker:
            page = marker[1]
            break
    if page and any((m := PAGE.match(lines[i])) and m[1] != page for i in range(first, last)):
        page = ''
    return _span(name, lines, first, last, page)


def _auto_end(lines, start, indented_body):
    """Bounded layout heuristic: keep indented bodies and delimited continuations intact."""
    depth = len(lines[start]) - len(lines[start].lstrip(' \t'))
    close = []
    quote = ''
    continued = False
    end = start
    size = 0
    for i in range(start, len(lines)):
        line = lines[i]
        size += len(line) + (i != start)
        if i != start and not (close or quote or continued):
            if not indented_body:
                break
            body = line.lstrip(' \t')
            if not body:
                continue
            indent = len(line) - len(body)
            if indent == depth and body.rstrip() == 'end':
                return i if i - start < MAX_FOCUS_LINES and size <= MAX_FOCUS_CHARS else None
            # Allman-style declarations put the opening brace *after* the header.
            if indent < depth or (indent == depth and not (end == start and body.startswith('{'))):
                break
        if i-start >= MAX_FOCUS_LINES or size > MAX_FOCUS_CHARS:
            return None
        for match in FOCUS_LAYOUT.finditer(line):
            token = match[0]
            if quote:
                if token == quote:
                    quote = ''
            elif token in QUOTES:
                quote = token
            elif token == '#':
                break
            elif token in CLOSERS:
                close.append(CLOSERS[token])
            elif token in (')', ']', '}') and (not close or close.pop() != token):
                return None
        continued = line.endswith('\\')
        if quote in ('"', "'") and not continued:
            return None
        end = i
    return None if close or quote or continued else end


def _auto_focus(docs, query):
    candidate = None
    for name, lines in docs.items():
        for i, line in enumerate(lines):
            match = DEFINITION.match(line)
            if match and not line.startswith('=', match.end()) and (match[1] or match[2]).casefold() in query:
                if candidate is not None:
                    return None
                keyword = line[:match.start(1)].split()[-1] if match[1] else None
                candidate = name, i, keyword not in (None, 'const', 'let', 'var')
    if candidate is not None:
        name, start, indented_body = candidate
        lines = docs[name]
        end = _auto_end(lines, start, indented_body)
        if end is not None:
            return _focus_block(name, lines, start+1, end+1)


def focused_excerpt(sources, question, focus):
    """Return only a bounded cited range from the current explicitly supplied sources."""
    _check_sources(sources)
    if not isinstance(question, str) or not question.strip():
        raise client.ApiError('give a question')
    if focus != 'auto':
        name, first, last = _explicit_range(sources, focus)
        block = _focus_block(name, sources[name].splitlines(), first, last)
    else:
        block = _auto_focus({name: text.splitlines() for name,text in sources.items()}, _query(question))
        if block is None:
            raise client.ApiError('auto focus needs one unambiguous small definition; use explicit NAME:FIRST-LAST')
    return _selection((block,), False)


def _subtract(first, last, focus):
    if first < focus.first:
        yield first, min(last, focus.first-1)
    if last > focus.last:
        yield max(first, focus.last+1), last


def select(sources, question, *, budget=12000, embed=None, focus=None):
    """Select cited evidence, optionally ending with an exact range or an unambiguous auto focus.

    Fall back to all input rather than drop exact evidence. Unresolved auto focus leaves normal selection intact.
    """
    _check_sources(sources)
    if not isinstance(question,str) or not question.strip() or type(budget) is not int or budget < 1:
        raise client.ApiError('give a question and a positive character target')
    docs = {name:text.splitlines() for name,text in sources.items()}
    target = None
    query = None
    if focus == 'auto':
        query = _query(question)
        target = _auto_focus(docs, query)
    elif focus is not None:
        name, first, last = _explicit_range(sources, focus)
        target = _focus_block(name, docs[name], first, last)

    def whole(fallback=True):
        complete = []
        for name, lines in docs.items():
            ranges = _subtract(1, len(lines), target) if target and name == target.name else ((1, len(lines)),)
            complete.extend(_span(name, lines, first, last) for first,last in ranges)
        if target:
            complete.append(target)
        return _selection(complete, fallback)

    if sum(map(len, sources.values())) <= budget:
        full = whole(False)
        if len(full.text) <= budget:
            return full
    blocks = [b for n,lines in docs.items() for b in _blocks(n, lines)]
    if query is None:
        query = _query(question)
    ids = {word for word in query if '_' in word or any(c.isdigit() for c in word)}
    names = {n for n in docs if n.casefold() in query or os.path.basename(n).casefold() in query}
    # Score definitions first, retain exact references and all conflicting revisions together.
    terms, definitions, frequencies = [], [], Counter()
    for block in blocks:
        overlap = query.intersection(TOKEN.findall(block.text.casefold()))
        terms.append(overlap)
        frequencies.update(overlap)
        match = DEFINITION.match(block.text)
        definitions.append(bool(match and (match[1] or match[2]).casefold() in query))
    named_hits = {b.name for b,hits in zip(blocks,terms) if b.name in names and hits}
    semantic = [0.0]*len(blocks)
    if embed is not None:
        if not callable(embed):
            raise client.ApiError('supply a callable local encoder')
        try:
            semantic = list(_semantic(embed, question, blocks))
        except (ValueError, TypeError, OverflowError):
            raise client.ApiError('invalid local embeddings') from None
    ranked = []
    for i,block in enumerate(blocks):
        named = block.name in names
        required = bool(definitions[i] or ids & terms[i] or named and block.name not in named_hits)
        similarity = semantic[i] if semantic[i] >= .4 else 0
        if required or terms[i] or similarity:
            score = sum(math.log1p(len(blocks)/frequencies[t]) for t in sorted(terms[i]))
            ranked.append((not required, -(score + 3*similarity + 4*named + 6*definitions[i]), i))
    chosen = {}
    if target:
        budget -= len(target.citation)+3+len(target.text)
        if budget < 0:
            return whole()
    for optional,_,i in sorted(ranked):
        block = blocks[i]
        pieces = (block,)
        if target and block.name == target.name and block.first <= target.last and block.last >= target.first:
            pieces = tuple(_span(block.name, docs[block.name], first, last, block.page)
                           for first,last in _subtract(block.first, block.last, target))
        cost = sum(len(b.citation)+5+len(b.text) for b in pieces) - (2 if pieces and not (target or chosen) else 0)
        if cost > budget:
            if not optional:
                return whole()
            continue
        chosen[i] = pieces
        budget -= cost
    selected_names = {blocks[i].name for i in chosen}
    if target:
        selected_names.add(target.name)
    if not ranked or (not chosen and not target) or not names.issubset(selected_names):
        return whole()
    selected = [b for i in sorted(chosen) for b in chosen[i]]
    if target:
        selected.append(target)
    return _selection(selected, False)
