import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import stack


class StackTests(unittest.TestCase):
    def test_invalid_manifests(self):
        base = stack.get()
        for key, value in [
            ('schema', 2), ('unknown', 1), ('name', 'A'), ('name', 'a' * 41),
            ('title', 'a\nb'), ('latest', 'missing'), ('releases', {'1': {}}),
            ('sources', {'engine': 'bad org/name', 'recipes': 'a/b'}),
            ('tools_dir', '/work/bin'), ('tools_dir', 'work/../bin'), ('tools_dir', 'other/bin'),
            ('max_parallel', 0), ('max_parallel', 17), ('max_parallel', True),
            ('default_context', 0), ('default_context', 1048577),
            ('inputs', {'patches/bad': 'not a digest'}),
            ('runtime', dict(base['runtime'], patches=['patches/not-pinned.patch'])),
            ('exporter', dict(base['exporter'], lock='requirements/unpinned')),
        ]:
            with self.subTest(key=key, value=value):
                self.reject(base | {key: value}, key)
        for path in ('/patches/file', 'patches/../file', 'outside/file'):
            data = copy.deepcopy(base)
            data['runtime']['patches'] = [path]
            data['inputs'][path] = 'a' * 64
            self.reject(data, 'inputs|runtime')
        for field in ('engine', 'recipes'):
            data = copy.deepcopy(base)
            data['releases'][data['latest']][field] = 'A' * 40
            self.reject(data, field)

    def test_max_parallel_allows_sixteen_lanes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stack.json'
            path.write_text(json.dumps(stack.get() | {'max_parallel': 16}))
            self.assertEqual(stack.load(path)['max_parallel'], 16)

    def reject(self, data, field):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'stack.json'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, field):
                stack.load(path)

    def test_runtime_identity(self):
        def identity(*rows):
            with patch.object(stack, 'runtime_patches', return_value=rows):
                return stack.patch_set()
        a = ('patches/a.patch', 'a' * 64)
        b = ('patches/b.patch', 'b' * 64)
        self.assertEqual(identity(a, b), identity(('model/' + a[0], a[1]), b))
        self.assertNotEqual(identity(a, b), identity(b, a))
        self.assertNotEqual(identity(a, b), identity((a[0], b[1]), b))
