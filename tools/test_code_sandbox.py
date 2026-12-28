"""Offline verdicts at the container boundary. Never interpret a candidate on the host."""
import sys
import unittest
from unittest.mock import patch

import client
import code_sandbox as sandbox


class SandboxTest(unittest.TestCase):
    def test_only_exact_complete_results_pass(self):
        marker = 'private-reference'
        image = 'sha256:' + '1' * 64
        for output, ok in ((b'[1,"private-reference"]', True), (b'[true,"private-reference"]', False),
                           (b'[1]', False), (b'', False), (b'[] []', False), (b'NaN', False), (None, False)):
            with self.subTest(output=output), patch.object(sandbox, 'run_isolated', return_value=output) as run:
                self.assertEqual(sandbox.evaluate(image, 'not Python', 'solve', [[1], [2]], [1, marker]), ok)
                self.assertNotIn(marker.encode(), run.call_args.args[1])

    def test_no_container_for_missing_tests_or_oversized_code(self):
        with patch.object(sandbox, 'run_isolated', side_effect=AssertionError('should not launch')):
            self.assertFalse(sandbox.evaluate('sha256:' + '0' * 64, 'x', 'solve', [], []))
            self.assertFalse(sandbox.evaluate('sha256:' + '0' * 64, 'a' * 100000, 'solve', [[]], [0]))
        with self.assertRaises(client.ApiError):
            sandbox.evaluate('untrusted:latest', 'x', 'solve', [[]], [0])

    def test_multifile_repairs_require_a_closed_module_set(self):
        with patch.object(sandbox, 'run_isolated', side_effect=AssertionError('invalid file reached container')):
            for source in ({'solution.py': 'pass'}, {'solution.py': 'pass', '../helper.py': 'pass'},
                           {'solution.py': 'pass', 'helper.py': 'x' * 65536},
                           {'solution.py': 'pass', 'helper.py': None}):
                self.assertFalse(sandbox.evaluate('sha256:' + '1' * 64, source, 'solve', [[]], [0]))

    def test_reader_limits_untrusted_stdout(self):
        # Fixed local byte producers, not benchmark code or dataset input.
        import subprocess
        for count, ok in ((100, True), (sandbox.OUTPUT_LIMIT + 1, False)):
            with subprocess.Popen([sys.executable, '-I', '-c', f'import os;os.write(1,b"a"*{count})'],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as process:
                result = sandbox.read_bounded(process, 5)
                self.assertEqual(result, b'a' * count if ok else None)
