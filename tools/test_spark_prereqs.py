"""Offline Spark prerequisite checks; no subprocess reaches the host."""
import io
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

import spark_prereqs


NATIVE = (
    'git', 'ca-certificates', 'build-essential', 'cmake', 'ninja-build', 'pkg-config',
    'protobuf-compiler', 'libssl-dev', 'python3-dev', 'liburing-dev', 'nasm',
)


class Terminal(io.StringIO):
    def isatty(self):
        return True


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
        self.install = Mock()
        self.output = self.enterContext(patch('sys.stderr', Terminal()))
        self.consent('yes\n')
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

    def consent(self, text, *, tty=True):
        return self.enterContext(patch('sys.stdin', (Terminal if tty else io.StringIO)(text)))

    def run_command(self, args, **kwargs):
        self.assertNotIn('UNRELATED_TOKEN', kwargs['env'])
        program = Path(args[0]).name
        if program == 'sudo':
            self.assertEqual(args[0], '/usr/bin/sudo')
            self.assertEqual(args[args.index('--') + 1], '/usr/bin/apt-get')
            self.assertEqual(kwargs['cwd'], '/')
            self.assertTrue(kwargs['check'])
            self.assertIn(shlex.join(args), self.output.getvalue())
            self.install(*args[args.index('--') + 2:])
            return subprocess.CompletedProcess(args, 0)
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

    def test_complete_toolkit_and_packages_never_prompt_or_install(self):
        stdin = self.consent('yes\n')
        spark_prereqs.ensure_prerequisites()
        self.assertEqual(stdin.tell(), 0)
        self.install.assert_not_called()

    def test_noninteractive_yes_cannot_authorize_missing_package(self):
        stdin = self.consent('yes\n', tty=False)
        self.env.update({'STACK_APT_ASSUME_YES': '1', 'SUDO_ASKPASS': '/untrusted'})
        del self.status['liburing-dev']
        with self.assertRaisesRegex(RuntimeError, 'liburing-dev'):
            spark_prereqs.ensure_prerequisites()
        self.assertEqual(stdin.tell(), 0)
        self.install.assert_not_called()

    def test_enter_is_not_consent(self):
        self.consent('\n')
        self.status['nasm'] = 'arm64\tconfig-files\tok'
        with self.assertRaisesRegex(RuntimeError, 'nasm'):
            spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()

    def test_consent_installs_only_missing_native_packages_without_removal(self):
        self.status['liburing-dev'] = 'amd64\tinstalled\tok'
        del self.status['nasm']

        def apt(*args):
            if 'install' in args:
                self.assertIn('--no-remove', args)
                self.assertIn('--no-install-recommends', args)
                self.assertEqual(list(args[args.index('install') + 1:]), ['liburing-dev', 'nasm'])
                self.status['nasm'] = self.status['liburing-dev'] = 'arm64\tinstalled\tok'

        self.install.side_effect = apt
        spark_prereqs.ensure_prerequisites()
        self.assertTrue(any('install' in call.args for call in self.install.call_args_list))

    def test_installer_success_does_not_hide_a_package_still_missing(self):
        del self.status['nasm']
        with self.assertRaisesRegex(RuntimeError, 'nasm'):
            spark_prereqs.ensure_prerequisites()
        self.assertTrue(any('install' in call.args for call in self.install.call_args_list))

    def test_non_gb10_or_failed_driver_never_enters_installer(self):
        del self.status['nasm']
        for result in ((0, 'NVIDIA RTX 5090\n'), (0, ''), (9, 'NVIDIA GB10\n')):
            with self.subTest(result=result):
                self.driver_result = result
                with self.assertRaisesRegex(RuntimeError, 'GB10|nvidia-smi'):
                    spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()

    def test_custom_cuda_home_with_legacy_cupti_layout_is_supported(self):
        custom = self.cuda.parent / 'custom cuda'
        self.env['CUDA_HOME'] = str(custom)
        self.add_toolkit(custom / 'extras' / 'CUPTI', custom)
        stdin = self.consent('yes\n')
        spark_prereqs.ensure_prerequisites()
        self.assertEqual(stdin.tell(), 0)
        self.install.assert_not_called()

    def test_custom_cuda_home_is_not_replaced_when_cuda_is_wrong_major(self):
        self.env['CUDA_HOME'] = str(self.cuda)
        self.nvcc_version = '12.9'
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME.*13\\.x'):
            spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()

    def test_broken_selected_toolkit_needs_cupti_not_a_different_driver(self):
        (self.cuda / 'targets/sbsa-linux/lib64/libcupti.so').unlink()
        with self.assertRaisesRegex(RuntimeError, 'CUPTI'):
            spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()

    def test_absent_toolkit_offers_only_the_toolkit_and_checks_install_layout(self):
        self.cuda.rename(self.cuda.parent / 'unused')

        def apt(*args):
            if 'install' in args:
                self.assertEqual(args[args.index('install') + 1:], ('cuda-toolkit-13-0',))
                self.status['cuda-toolkit-13-0'] = 'arm64\tinstalled\tok'
                self.add_toolkit(self.cuda, self.cuda)

        self.install.side_effect = apt
        spark_prereqs.ensure_prerequisites()
        self.assertTrue(any('install' in call.args for call in self.install.call_args_list))

    def test_installed_toolkit_without_default_symlink_is_not_reinstalled(self):
        self.cuda.rename(self.cuda.parent / 'cuda-13.0')
        self.status['cuda-toolkit-13-0'] = 'arm64\tinstalled\tok'
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME'):
            spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()

    def test_versioned_toolkit_without_default_symlink_does_not_trigger_downgrade(self):
        self.cuda.rename(self.cuda.parent / 'cuda-13.2')
        with self.assertRaisesRegex(RuntimeError, 'CUDA_HOME.*cuda-13\\.2'):
            spark_prereqs.ensure_prerequisites()
        self.install.assert_not_called()


if __name__ == '__main__':
    unittest.main()
