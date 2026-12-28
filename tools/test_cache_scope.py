import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import client


class CacheScopeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'scope'
        self.enterContext(patch.object(client, 'model_id', return_value='model'))
        self.enterContext(patch.object(client, 'endpoint', return_value='http://127.0.0.1:8888'))
        self.enterContext(client.using_key('only-for-the-fixture'))

    def test_resume_without_persisting_credentials_or_reusing_another_identity(self):
        from cache_scope import namespace
        with self.assertRaises(client.ApiError):
            namespace(self.path, create=False)
        first = namespace(self.path)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        data = self.path.read_bytes()
        self.assertNotIn(b'only-for-the-fixture', data)
        self.assertNotIn(first.encode(), data)
        self.assertEqual(first, namespace(self.path, create=False))
        self.assertNotEqual(first, namespace(self.root / 'other'))
        with client.using_key('other-fixture'):
            self.assertNotEqual(first, namespace(self.path))
        with patch.object(client, 'model_id', return_value='different'):
            self.assertNotEqual(first, namespace(self.path))
        with patch.object(client, 'endpoint', return_value='http://127.0.0.1:8889'):
            self.assertNotEqual(first, namespace(self.path))
        self.assertEqual(self.path.read_bytes(), data)

    def test_foreign_or_unsafe_session_file_is_not_used_or_rewritten(self):
        from cache_scope import namespace
        target = self.root / 'private'
        namespace(target)
        before = target.read_bytes()
        self.path.symlink_to(target)
        with self.assertRaises(client.ApiError):
            namespace(self.path)
        self.path.unlink()
        target.chmod(0o644)
        with self.assertRaises(client.ApiError):
            namespace(target)
        self.assertEqual(target.read_bytes(), before)
        target.chmod(0o600)
        os.link(target, self.path)
        with self.assertRaises(client.ApiError):
            namespace(self.path)
        self.path.unlink()
        self.path.write_bytes(b'x' * 32)
        self.path.chmod(0o600)
        with self.assertRaises(client.ApiError):
            namespace(self.path)
        self.assertEqual(self.path.read_bytes(), b'x' * 32)
        self.path.unlink()
        os.mkfifo(self.path, mode=0o600)
        with self.assertRaises(client.ApiError):
            namespace(self.path)
        self.root.chmod(0o755)
        with self.assertRaises(client.ApiError):
            namespace(self.root / 'new')
        self.assertFalse((self.root / 'new').exists())

    def test_warm_gpu_hits_partial_prefixes_or_missing_evidence_are_not_disk_restores(self):
        from bench_prefix_store import classify
        row = dict(prompt_tokens=8192, cached_tokens=8180,
                   counters=dict(host_cache_hits_total=1, host_cache_reused_tokens_total=8180,
                                 host_cache_bytes_in_total=4096))
        self.assertEqual(classify(row), 'restored')
        for counters in ({}, dict(host_cache_hits_total=0, host_cache_reused_tokens_total=0),
                         dict(host_cache_hits_total=1, host_cache_reused_tokens_total=13, host_cache_bytes_in_total=4096)):
            self.assertNotEqual(classify(dict(row, counters=counters)), 'restored')
        self.assertNotEqual(classify(dict(row, cached_tokens=13)), 'restored')
        self.assertEqual(classify(dict(row, cached_tokens=0, counters={'host_cache_hits_total': 0})), 'cold')
