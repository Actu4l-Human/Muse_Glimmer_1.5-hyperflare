"""Offline Spark prerequisite checks; no subprocess reaches the host."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import spark_prereqs


NATIVE = (
    'git', 'ca-certificates', 'build-essential', 'cmake', 'ninja-build', 'pkg-config',
    'protobuf-compiler', 'libssl-dev', 'python3-dev', 'liburing-dev', 'nasm',
)


class SparkPrerequisiteTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cuda = root / 'cuda'
        self.env = self.enterContext(patch.dict(os.environ, {'UNRELATED_TOKEN': 'not-for-children'}, clear=True))
        self.enterContext(patch.object(spark_prereqs, '_DEFAULT_CUDA', self.cuda))
        self.run = self.enterContext(patch('spark_prereqs.subprocess.run', side_effect=self.run_command))
        self.status = {name: 'arm64\tinstalled\tok' for name in NATIVE}
        self.status['ca-certificates'] = 'all\tinstalled\tok'
        self.driver_result = (0, 'NVIDIA GB10\n')
        self.nvcc_version = '13.2'
        self.add_toolkit(self.cuda / 'targets' / 'sbsa-linux', self.cuda)

    def add_toolkit(self, layout, root, *, cupti=True):
        nvcc = root / 'bin' / 'nvcc'
        nvcc.parent.mkdir(parents=True, exist_ok=True)
        nvcc.touch()
        nvcc.chmod(0o700)
        if cupti:
            for name in ('include/cupti.h', 'lib64/libcupti.so'):
                p = layout / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.touch()

    def run_command(self, args, **kwargs):
        self.assertNotIn('UNRELATED_TOKEN', kwargs['env'])
        program = Path(args[0]).name
        if program == 'dpkg-query':
            requested = args[args.index('--') + 1:]
            out = ''.join(f'{name}\t{self.status[name]}\n' for name in requested if name in self.status)
            return subprocess.CompletedProcess(args, int(any(name not in self.status for name in requested)), out)
        if program == 'nvidia-smi':
            rc, output = self.driver_result
            return subprocess.CompletedProcess(args, rc, output)
        if program == 'nvcc':
            self.assertEqual(Path(args[0]), Path(self.env.get('CUDA_HOME', self.cuda)) / 'bin' / 'nvcc')
            return subprocess.CompletedProcess(args, 0, f'Cuda compilation tools, release {self.nvcc_version}, V{self.nvcc_version}.67\n')
        self.fail(f'unexpected subprocess: {args}')

    def test_missing_packages_are_reported_without_installing(self):
        del self.status['liburing-dev']
        with self.assertRaisesRegex(RuntimeError, 'liburing-dev'):
            spark_prereqs.ensure_prerequisites()

    def test_non_gb10_or_failed_driver_never_enters_installer(self):
        del self.status['nasm']
        for result in ((0, 'NVIDIA RTX 5090\n'), (0, ''), (9, 'NVIDIA GB10\n')):
            with self.subTest(result=result):
                self.driver_result = result
                with self.assertRaisesRegex(RuntimeError, 'GB10|nvidia-smi'):
                    spark_prereqs.ensure_prerequisites()

    def test_custom_cuda_home_with_legacy_cupti_layout_is_supported(self):
        custom = self.cuda.parent / 'custom cuda'
        self.env['CUDA_HOME'] = str(custom)
        self.add_toolkit(custom / 'extras' / 'CUPTI', custom)
        spark_prereqs.ensure_prerequisites()

    def test_custom_cuda_home_is_not_replaced_when_cuda_is_wrong_major(self):
        self.env['CUDA_HOME'] = str(self.cuda)
        self.nvcc_version = '12.9'
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME.*13\\.x'):
            spark_prereqs.ensure_prerequisites()

    def test_broken_selected_toolkit_needs_cupti_not_a_different_driver(self):
        (self.cuda / 'targets/sbsa-linux/lib64/libcupti.so').unlink()
        with self.assertRaisesRegex(RuntimeError, 'CUPTI'):
            spark_prereqs.ensure_prerequisites()

    def test_installed_toolkit_without_default_symlink_is_not_reinstalled(self):
        self.cuda.rename(self.cuda.parent / 'cuda-13.0')
        self.status['cuda-toolkit-13-0'] = 'arm64\tinstalled\tok'
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME'):
            spark_prereqs.ensure_prerequisites()

    def test_versioned_toolkit_without_default_symlink_does_not_trigger_downgrade(self):
        self.cuda.rename(self.cuda.parent / 'cuda-13.2')
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME.*cuda-13\\.2'):
            spark_prereqs.ensure_prerequisites()


if __name__ == '__main__':
    unittest.main()
