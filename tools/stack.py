"""Read the model's pinned Hyperflare stack and derive installation names."""

import argparse
from functools import cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = set('schema name title latest releases sources exporter_python tools_dir max_parallel '
               'default_context runtime exporter inputs'.split())
OPTIONAL = {'lab', 'deferred_inputs', 'tensorfold_control', 'bench', 'recipe_family'}
MAX_PARALLEL = 16


class LaunchError(Exception):
    pass


def require(condition, field):
    if not condition:
        raise ValueError(f'invalid model/stack.json field: {field}')


def matches(value, pattern):
    return isinstance(value, str) and re.fullmatch(pattern, value)


def relative(path):
    return (matches(path, r'[^\x00-\x1f\\]+') and not path.startswith('/')
            and not {'', '..', '.'}.intersection(path.split('/')))


def load(path=ROOT / 'model/stack.json') -> dict:
    data = json.loads(Path(path).read_text())
    require(isinstance(data, dict), 'root')
    invalid = (REQUIRED - data.keys()) | (data.keys() - REQUIRED - OPTIONAL)
    require(not invalid, ', '.join(sorted(invalid)))
    require(type(data['schema']) is int and data['schema'] == 1, 'schema')
    require(matches(data['name'], r'[a-z0-9][a-z0-9.-]{0,39}'), 'name')
    require(matches(data['title'], r'[^\x00-\x1f]+') and data['title'].isprintable(), 'title')
    require(matches(data['exporter_python'], r'[\w.-]+'), 'exporter_python')
    require(relative(data['tools_dir']) and data['tools_dir'].startswith('work/'), 'tools_dir')
    for field, limit in [('max_parallel', MAX_PARALLEL), ('default_context', 1048576)]:
        require(type(data[field]) is int and 1 <= data[field] <= limit, field)
    for key in ('releases', 'sources', 'inputs', 'runtime', 'exporter'):
        require(isinstance(data[key], dict), key)
    for name, pins in data['releases'].items():
        require(matches(name, r'\d+\.\d+\.\d+') and isinstance(pins, dict), f'releases.{name}')
        for key in ('engine', 'recipes'):
            require(matches(pins.get(key), r'[a-f0-9]{40}'), f'releases.{name}.{key}')
    require(isinstance(data['latest'], str) and data['latest'] in data['releases'], 'latest')
    for key in ('engine', 'recipes'):
        require(matches(data['sources'].get(key), r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+'), f'sources.{key}')
    for name, digest in data['inputs'].items():
        require(relative(name) and matches(digest, r'[a-f0-9]{64}'), f'inputs.{name}')

    def patches(paths, field):
        require(isinstance(paths, list), field)
        for p in paths:
            require(relative(p) and p.startswith(('patches/', 'model/patches/')) and p in data['inputs'],
                    f'{field}: {p}')

    runtime = data['runtime']
    require(matches(runtime.get('label'), r'[\w.-]+'), 'runtime.label')
    require(isinstance(runtime.get('build_note'), str), 'runtime.build_note')
    flags = runtime.get('required_flags')
    require(isinstance(flags, list) and all(matches(f, r'--[\w-]+') for f in flags), 'runtime.required_flags')
    patches(runtime.get('patches'), 'runtime.patches')
    exporter = data['exporter']
    require(relative(exporter.get('lock')) and exporter['lock'] in data['inputs'], 'exporter.lock')
    imports = exporter.get('import_check')
    require(isinstance(imports, list) and imports and all(matches(i, r'[a-zA-Z_]\w*(?:\.\w+)*') for i in imports),
            'exporter.import_check')
    patches(exporter.get('engine_patches'), 'exporter.engine_patches')
    lab = data.get('lab', {})
    require(isinstance(lab, dict), 'lab')
    for field, group in [('exporter.variants', exporter.get('variants')), ('lab.runtime', lab.get('runtime', {})),
                         ('lab.recipes', lab.get('recipes', {}))]:
        require(isinstance(group, dict), field)
        for name, paths in group.items():
            require(matches(name, r'[\w.-]+'), field)
            patches(paths, f'{field}.{name}')
    patches(data.get('deferred_inputs', []), 'deferred_inputs')
    return data


@cache
def get():
    return load()


def releases():
    return {name: (pins['engine'], pins['recipes']) for name, pins in get()['releases'].items()}


def inputs():
    return get()['inputs']


def runtime_patches() -> list[tuple[str, str]]:
    return [(path, inputs()[path]) for path in get()['runtime']['patches']]


def patch_set():
    rows = ''.join(f'{Path(p).name} {digest}\n' for p, digest in runtime_patches())
    return hashlib.sha256(rows.encode()).hexdigest()[:12]


def runtime_dir(release):
    return f"flare-{release}-{get()['runtime']['label']}-{patch_set()}"


def runtime_component(release):
    return f"runtime-{release}-{get()['runtime']['label']}"


def exporters() -> dict[str, tuple[str, tuple[str, ...]]]:
    return {f'exporter-{release}-{variant}': (release, tuple(paths)) for release in releases()
            for variant, paths in get()['exporter']['variants'].items()}


@cache
def hooks():
    path = ROOT / 'model/launch.py'
    if not path.exists():
        return SimpleNamespace()
    spec = importlib.util.spec_from_file_location('model_launch', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('config')
    commands.add_parser('validate').add_argument('--digests', action='store_true')
    args = parser.parse_args()
    try:
        data = get()
        if args.command == 'config':
            print(data['name'], data['title'], data['latest'], ' '.join(releases()), data['tools_dir'],
                  data['max_parallel'], data['default_context'], sep='\n')
        elif args.digests:
            for path, digest in inputs().items():
                with (ROOT / path).open('rb') as file:
                    if hashlib.file_digest(file, 'sha256').hexdigest() != digest:
                        raise ValueError(f'inputs.{path}: SHA-256 mismatch')
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
