"""Manage the copy of the shared core in a model checkout."""

import argparse
from contextlib import contextmanager
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(root, *args):
    return subprocess.check_output(['git', '-C', root, *args]).decode()


def tracked(root):
    return set(git(root, 'ls-files', '-z').split('\0')) - {''}


def core_paths(config, names):
    return {name for name in names if any(fnmatchcase(name, p) for p in config['core'])}


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def write_lock(root, config, revision, files):
    lock = {'schema': 1, 'template': config['repository'], 'version': config['version'],
            'commit': revision, 'files': {name: digest(root / name) for name in sorted(files)}}
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        staged = Path(tmp) / 'template.lock'
        staged.write_text(json.dumps(lock, indent=2) + '\n')
        staged.replace(root / 'template.lock')


RESERVED = {'model', 'README.md', 'AGENTS.md', 'BENCHMARKS.md', '.env.example', 'template.lock',
            '.env', 'work', 'examples', 'template', 'docs'}


def check_path(root, name):
    parts = name.split('/')
    if parts[0] in RESERVED or any(part in ('', '.', '..', '.git') for part in parts):
        raise ValueError(f'unsafe core path: {name}')
    path = root
    for part in parts:
        path /= part
        if path.is_symlink() or (path.exists() and path != root / name and not path.is_dir()):
            raise ValueError(f'unsafe core path: {name}')
    return path


def manifest(raw):
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get('schema') != 1 or not isinstance(data.get('core'), list)
            or not all(isinstance(p, str) and p and not p.startswith(':') for p in data['core'])
            or 'template.json' not in data['core'] or not isinstance(data.get('version'), str)
            or not isinstance(data.get('repository'), str)):
        raise ValueError('invalid template.json')
    return data


def verify():
    record = ROOT / 'template.lock'
    if record.is_symlink():
        raise ValueError('template.lock must be a regular file')
    lock = json.loads(record.read_text())
    if (not isinstance(lock, dict) or lock.get('schema') != 1 or not isinstance(lock.get('files'), dict)
            or 'template.json' not in lock['files'] or not isinstance(lock.get('commit'), str)
            or not re.fullmatch('[0-9a-f]{40}', lock['commit'])):
        raise ValueError('invalid template.lock')
    problems = []
    for name, expected in lock['files'].items():
        path = check_path(ROOT, name)
        if not path.is_file():
            problems.append(f'missing: {name}')
        elif digest(path) != expected:
            problems.append(f'changed: {name}')
    if problems:
        raise ValueError('\n'.join(problems))
    config = manifest((ROOT / 'template.json').read_text())
    if lock.get('template') != config['repository'] or lock.get('version') != config['version']:
        raise ValueError('template.lock does not match template.json')
    locked = set(lock['files'])
    names = tracked(ROOT)
    for name in sorted(locked - core_paths(config, locked)):
        problems.append(f'not core: {name}')
    for name in sorted(core_paths(config, names) - locked):
        problems.append(f'unlocked: {name}')
    if problems:
        raise ValueError('\n'.join(problems))
    return config, lock['files'], names


@contextmanager
def archive(source, ref):
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(source)
        if not repo.is_dir():
            repo = Path(tmp) / 'source'
            subprocess.run(['git', 'clone', '--quiet', '--no-checkout', '--depth', '1', '--branch', ref,
                            '--', source, repo], check=True)
            ref = 'HEAD'
        revision = git(repo, 'rev-parse', '--verify', '--end-of-options', ref + '^{commit}').strip()
        file = Path(tmp) / 'source.tar'
        git(repo, 'archive', '--format=tar', f'--output={file}', revision)
        with tarfile.open(file, 'r:') as tree:
            yield tree, revision


def update(source, ref, config, old, names):
    if git(ROOT, 'status', '--porcelain', '--', *config['core'], 'template.lock') or old.keys() - names:
        raise ValueError('commit or revert local core and template.lock changes before updating')
    with archive(source, ref) as (tree, revision), tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        entry = tree.getmember('template.json')
        if not entry.isfile():
            raise ValueError('template.json must be a regular file')
        incoming = manifest(tree.extractfile(entry).read())
        if incoming['repository'] != config['repository']:
            raise ValueError('different template repository')
        members = {item.name: item for item in tree if not item.isdir()}
        files = core_paths(incoming, members)
        added, removed = files - old.keys(), old.keys() - files
        changed = set()
        # Preflight the entire archive before replacing any file. Never extract links.
        for name in sorted(files):
            dest = check_path(ROOT, name)
            item = members[name]
            if not item.isfile():
                raise ValueError(f'not a regular core file: {name}')
            if name in added and (dest.exists() or name in names):
                raise ValueError(f'refusing to overwrite local file: {name}')
            staged = Path(tmp) / name
            staged.parent.mkdir(parents=True, exist_ok=True)
            with tree.extractfile(item) as src, staged.open('wb') as out:
                shutil.copyfileobj(src, out)
            mode = 0o755 if item.mode & 0o111 else 0o644
            staged.chmod(mode)
            if name in old and (digest(staged) != old[name] or (dest.stat().st_mode ^ mode) & 0o100):
                changed.add(name)
        for name in sorted(added | changed):
            dest = ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name in added:
                os.link(Path(tmp) / name, dest)
            else:
                (Path(tmp) / name).replace(dest)
        for name in removed:
            (ROOT / name).unlink()
        write_lock(ROOT, incoming, revision, files)
    print(f'{len(added)} added, {len(changed)} changed, {len(removed)} removed; review with git diff, then commit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('verify')
    sync = commands.add_parser('update')
    sync.add_argument('--from', dest='source', required=True)
    sync.add_argument('--ref', default='main')
    args = parser.parse_args()
    try:
        config, files, names = verify()
        if args.command == 'verify':
            print(f"Verified {len(files)} core files from {config['repository']} {config['version']}")
        else:
            update(args.source, args.ref, config, files, names)
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == '__main__':
    main()
