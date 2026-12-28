"""Exercise Glimmer studies against the same private service fixture as start.sh."""
import json
import os
from unittest.mock import patch

import glimmer_stack as bootstrap
from glimmer_checkpoint import TARGET
import matrix
from glimmer_prepare import marker
from profiles import PROFILES
from study_service import locked_state
from test_service import ServiceFixture


class MatrixTests(ServiceFixture):
    def control_export(self):
        core = self.core('control')
        report = json.loads(core.read_text())
        report['model']['prefill_chunk_size'] = 2048
        report['speculation'] = {'fixed_width': 16, 'token_capacity': 16}
        core.write_text(json.dumps(report))
        marker(self.state, PROFILES['control']).write_text(str(core))
        return core

    def test_matrix_does_not_replace_a_running_service(self):
        pid = self.start()
        result = self.launch('model/scripts/benchmark-matrix', '--profiles', 'control', '--output', str(self.tmp / 'bench'),
                             FLARE_CORE='')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already running', result.stderr)
        self.assertEqual(self.start(), pid)

    def test_comparison_cannot_compete_with_managed_service(self):
        pid = self.start()
        result = self.launch('model/scripts/sglang', '--profile', 'c4')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already running', result.stderr)
        self.assertEqual(self.start(), pid)

    def test_matrix_releases_listener_on_interrupted_measurement(self):
        core = self.control_export()
        env = self.env | dict(FLARE_CORE='', STACK_RELEASE=bootstrap.VERSION, STACK_TOOLS=str(bootstrap.TOOLS),
                              PINNED_MODEL=TARGET.repo, PINNED_REVISION=TARGET.revision,
                              PREFIX_CACHE_DISK_GIB='1', STOP_TIMEOUT='8')
        with patch.dict(os.environ, env, clear=True), locked_state(self.state) as lock:
            plan = matrix.launch_plan('control', 1)
            with self.assertRaises(KeyboardInterrupt):
                with matrix.session(plan, self.state, lock, cache=self.tmp) as (_, launched):
                    self.assertEqual(launched, core)
                    command = json.loads((self.state / 'service.json').read_text())['command']
                    self.assertEqual(command[command.index('--prefix-cache-disk') + 1], str(self.tmp / 'store'))
                    self.assertNotEqual(self.launch('stop').returncode, 0)
                    self.assertEqual(self.health(), (200, {'status': 'ok'}))
                    raise KeyboardInterrupt
        self.assertFalse((self.state / 'service.json').exists())
        with self.assertRaises(ConnectionRefusedError):
            self.health()

    def test_matrix_keeps_failed_workload_when_next_profile_cannot_launch(self):
        self.control_export()
        output = self.tmp / 'study'
        # The fixture doesn't advertise a sampling policy, so decode cannot write a receipt.
        result = self.launch('model/scripts/benchmark-matrix', '--profiles', 'control,fixed32', '--clients', '1',
                             '--output', str(output), FLARE_CORE='', PREFIX_CACHE_DISK_GIB='1', STOP_TIMEOUT='8')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('no prepared core', result.stderr)
        study = json.loads((output / 'index.json').read_text())
        self.assertFalse(study['complete'])
        row, = study['results']
        self.assertEqual((row['profile'], row['workload'], row['receipt']), ('control', 'decode-c1', None))
        self.assertNotEqual(row['status'], 0)
        self.assertFalse(list(self.state.glob('matrix-cache-*')))
        self.assertFalse((self.state / 'service.json').exists())
        with self.assertRaises(ConnectionRefusedError):
            self.health()

    def test_matrix_uses_lowest_selected_capacity_only_when_parallel_unset(self):
        args = ('model/scripts/benchmark-matrix', '--dry-run', '--profiles', 'control,solo', '--clients', '1')
        result = self.launch(*args, FLARE_CORE='', SCHEDULER_COST_CACHE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('PARALLEL', result.stderr)
        self.env.pop('PARALLEL', None)
        result = self.launch(*args, FLARE_CORE='', SCHEDULER_COST_CACHE='1')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('parallel=1'), 2)
        self.assertEqual(result.stdout.count('cost_cache=True'), 2)
        self.assertFalse((self.state / 'service.json').exists())
