"""SGLang launch safety and failure paths without Docker or checkpoint downloads."""
from contextlib import redirect_stdout
from hashlib import sha256
import io
import os
from pathlib import Path
import shlex
import signal
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from glimmer_checkpoint import Snapshot
import sglang


class VerifiedMountTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = root / 'state'
        self.hub = root / 'hf/hub'
        self.credentials = self.state / 'service.key'
        self.target = Snapshot('test/uncensored', 'a' * 40, {'model.safetensors': sha256(b'target').hexdigest()})
        self.draft = Snapshot('test/assistant', 'b' * 40, {'config.json': sha256(b'draft').hexdigest()})
        self.target_view = self.state / 'verified-target'
        self.draft_view = self.draft.directory(self.state / 'verified-hub')
        self.target_file = self.snapshot(self.target, self.target_view, 'model.safetensors', b'target', blob=True)
        self.draft_file = self.snapshot(self.draft, self.draft_view, 'config.json', b'draft')
        self.credentials.write_bytes(b'target')  # Even identical bytes must not be read from an unrelated path.
        self.enterContext(patch.multiple(sglang, TARGET=self.target, ASSISTANT=self.draft, MODEL_ID='verified-target'))

    def snapshot(self, snapshot, view, name, payload, blob=False):
        source = snapshot.directory(self.hub)
        source.mkdir(parents=True)
        view.mkdir(parents=True)
        file = source / name
        (view / name).symlink_to(file)
        if blob:
            blobs = source.parents[1] / 'blobs'
            blobs.mkdir()
            resolved = blobs / snapshot.files[name]
            file.symlink_to(Path('../../blobs') / resolved.name)
            file = resolved
        file.write_bytes(payload)
        return file

    def test_mounts_resolved_regular_files_on_both_sides_of_hub_links(self):
        self.assertEqual(list(sglang.mount_args(self.state, self.hub)), [
            '--mount', f'type=bind,src={self.target_file},dst=/models/target/model.safetensors,readonly',
            '--mount', f'type=bind,src={self.draft_file},dst=/models/draft/config.json,readonly',
        ])

    def test_accepts_sharded_hub_blob_but_still_checks_its_bytes_and_location(self):
        blob = self.hub / 'blobs' / 'a7' / ('a7' * 32)
        blob.parent.mkdir(parents=True)
        self.target_file.rename(blob)
        self.target_file.symlink_to(blob)
        args = list(sglang.mount_args(self.state, self.hub))
        self.assertIn(f'type=bind,src={blob},dst=/models/target/model.safetensors,readonly', args)
        blob.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            list(sglang.mount_args(self.state, self.hub))
        wrong_bucket = blob.parent.parent / 'b4' / blob.name
        wrong_bucket.parent.mkdir()
        wrong_bucket.write_bytes(b'target')
        blob.unlink()
        blob.symlink_to(wrong_bucket)
        with self.assertRaisesRegex(sglang.LaunchError, 'escapes its pinned snapshot'):
            list(sglang.mount_args(self.state, self.hub))
    def test_rejects_resolved_link_to_unrelated_file_even_if_hash_matches(self):
        self.target_file.unlink()
        self.target_file.symlink_to(self.credentials)
        with self.assertRaisesRegex(sglang.LaunchError, 'escapes its pinned snapshot'):
            list(sglang.mount_args(self.state, self.hub))

    def test_refuses_tampered_or_extra_files(self):
        self.draft_file.write_bytes(b'changed after verification')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            list(sglang.mount_args(self.state, self.hub))
        (self.target_view / 'unpinned.py').touch()
        with self.assertRaisesRegex(sglang.LaunchError, 'unexpected verified view'):
            list(sglang.mount_args(self.state, self.hub))

    def test_dry_run_without_prepared_state_does_not_touch_docker_or_disk(self):
        missing = self.state / 'unprepared'
        options = {'STATE_DIR': str(missing), 'HF_CACHE': str(self.hub.parent), 'SERVED_NAME': 'benchmark-name'}
        with patch.dict(os.environ, options, clear=True), patch.object(sglang, 'docker_run') as docker:
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(sglang.main(['--dry-run', '--profile', 'C4', '--port', '8890']), 0)
            docker.assert_not_called()
            args = shlex.split(output.getvalue())
        self.assertFalse(missing.exists())
        self.assertIn('127.0.0.1:8890:30000', args)
        self.assertEqual(args[args.index('--max-running-requests') + 1], '4')
        self.assertEqual(args[args.index('--served-model-name') + 1], 'benchmark-name')

    def test_cutlass_changes_only_gemm_not_attention_or_draft_settings(self):
        def preview(*options):
            with (patch.dict(os.environ, {'STATE_DIR': str(self.state), 'HF_CACHE': str(self.hub.parent)}, clear=True),
                  redirect_stdout(io.StringIO()) as output):
                self.assertEqual(sglang.main(['--dry-run', *options]), 0)
                return shlex.split(output.getvalue())

        original = preview()
        index = original.index('--fp4-gemm-backend') + 1
        self.assertEqual(original[index], 'auto')
        for backend in ('flashinfer_cutlass', 'marlin'):
            expected = original.copy()
            expected[index] = backend
            self.assertEqual(preview('--fp4-gemm-backend', backend), expected)


class ContainerLifecycleTests(unittest.TestCase):
    def test_create_failure_cannot_remove_unrelated_container(self):
        run = Mock(return_value='a' * 64 + ' someone-else')
        with self.assertRaisesRegex(sglang.LaunchError, 'cannot confirm ownership'):
            sglang.remove_container(run, 'name', 'this-launch', None)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[:2], ('container', 'inspect'))

    def test_partial_create_cleanup_uses_confirmed_id_not_name(self):
        container_id = 'a' * 64
        run = Mock(return_value=f'{container_id} this-launch')
        sglang.remove_container(run, 'name', 'this-launch', None)
        run.assert_called_with('container', 'rm', '--force', '--volumes', container_id)

    def test_health_failure_removes_owned_container(self):
        container_id = 'b' * 64
        args = SimpleNamespace(port=8888, context=65536, profile='c1', model='benchmark-name', gpu_mode='cdi',
                               fp4_gemm_backend='auto')
        with (patch.object(sglang, 'check_host'), patch.object(sglang, 'docker_run', return_value=container_id) as run,
              patch.object(sglang.subprocess, 'Popen') as attach,
              patch.object(sglang, 'wait_ready', side_effect=sglang.LaunchError('health/model check timed out'))):
            with self.assertRaisesRegex(sglang.LaunchError, 'timed out'):
                sglang.run_server(['docker'], args, [])
        run.assert_called_with(['docker'], 'container', 'rm', '--force', '--volumes', container_id)
        attach.return_value.wait.assert_called_once_with(timeout=2)

    def test_sigterm_during_create_cleans_container_without_starting_it(self):
        container_id = 'c' * 64
        args = SimpleNamespace(port=8888, context=65536, profile='c1', model='benchmark-name', gpu_mode='cdi',
                               fp4_gemm_backend='auto')

        def docker(_options, *command, **_kwargs):
            if command[:2] == ('container', 'create'):
                signal.raise_signal(signal.SIGTERM)
            return container_id

        with (patch.object(sglang, 'check_host'), patch.object(sglang, 'docker_run', side_effect=docker) as run,
              patch.object(sglang.subprocess, 'Popen') as attach):
            self.assertEqual(sglang.run_server(['docker'], args, []), 128 + signal.SIGTERM)
        attach.assert_not_called()
        run.assert_called_with(['docker'], 'container', 'rm', '--force', '--volumes', container_id)

    def test_startup_raises_immediately_if_server_exited(self):
        process = Mock()
        process.poll.return_value = 17
        with patch.object(sglang, 'probe') as probe:
            with self.assertRaisesRegex(sglang.LaunchError, 'exited before readiness.*17'):
                sglang.wait_ready(process, SimpleNamespace(port=8888, wait_timeout=1))
        probe.assert_not_called()
