import subprocess
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gpu_telemetry as gpu


def completed(out, code=0):
    return SimpleNamespace(stdout=out, returncode=code)


class QueryTest(unittest.TestCase):
    def read(self, out, code=0, exe='/usr/bin/nvidia-smi'):
        with patch.object(gpu.shutil, 'which', return_value=exe), \
                patch.object(gpu.subprocess, 'run', return_value=completed(out, code)):
            return gpu.query()

    def test_one_gpu_reads_three_sensors_and_unsupported_ones_are_none_not_zero(self):
        self.assertEqual(self.read('208, 50, 4.74\n'), (208.0, 50.0, 4.74))
        self.assertEqual(self.read('208, 50, [N/A]\n'), (208.0, 50.0, None))

    def test_unusable_readings_name_a_reason_instead_of_a_value(self):
        for out, code, reason in (('1, 2, 3\n4, 5, 6\n', 0, 'multiple-gpus'),
                                  ('[N/A], [N/A], [N/A]\n', 0, 'sensor-unavailable'),
                                  ('1, 2\n', 0, 'query-failed'), ('', 0, 'query-failed'), ('1, 2, 3\n', 9, 'query-failed')):
            with self.subTest(out=out, code=code), self.assertRaises(gpu.Unavailable) as caught:
                self.read(out, code)
            self.assertEqual(caught.exception.reason, reason)
        with self.assertRaises(gpu.Unavailable) as caught:
            self.read('1, 2, 3', exe=None)
        self.assertEqual(caught.exception.reason, 'nvidia-smi-missing')
        with patch.object(gpu.shutil, 'which', return_value='/x'), \
                patch.object(gpu.subprocess, 'run', side_effect=subprocess.TimeoutExpired('x', 1)), \
                self.assertRaises(gpu.Unavailable) as caught:
            gpu.query()
        self.assertEqual(caught.exception.reason, 'query-failed')


class SamplerTest(unittest.TestCase):
    def test_remote_servers_are_never_attributed_a_local_gpu(self):
        def read():
            raise AssertionError('a remote server must not query the local GPU')
        for url in ('http://example.com:8888', 'http://10.0.0.5:8888', 'http://localhost.evil.test'):
            sampler = gpu.Sampler(url, read=read)
            with sampler.window() as w:
                pass
            self.assertEqual(w['gpu'], gpu.unavailable('remote-server'), url)

    def test_probe_failure_is_reported_for_every_window(self):
        def read():
            raise gpu.Unavailable('multiple-gpus')
        sampler = gpu.Sampler('http://127.0.0.1:8888', read=read)
        with sampler.window() as w:
            pass
        self.assertEqual(w['gpu'], {'source': 'nvidia-smi', 'available': False, 'reason': 'multiple-gpus'})

    def test_windows_summarize_only_their_own_readings(self):
        calls = []

        def read():
            calls.append(1)
            return (1000.0, 40.0, 10.0) if len(calls) == 1 else (2000.0 + len(calls), 60.0, 20.0)
        sampler = gpu.Sampler('http://[::1]:8888', interval=0.01, read=read)  # the probe consumed the first reading
        try:
            with sampler.window() as first:
                time.sleep(0.15)
            time.sleep(0.05)  # between windows nothing is sampled
            idle = len(calls)
            time.sleep(0.05)
            self.assertEqual(len(calls), idle)
            with sampler.window() as second:
                pass
        finally:
            sampler.close()
        g = first['gpu']
        self.assertTrue(g['available'])
        self.assertGreaterEqual(g['samples'], 2)
        self.assertGreater(g['clock_mhz']['min'], 2000.0)  # never the probe's 1000
        self.assertEqual(g['power_w'], {'count': g['samples'], 'min': 20.0, 'max': 20.0, 'mean': 20.0})
        self.assertEqual(second['gpu'], gpu.unavailable('no-samples'))  # an instant window has nothing: no fake zeros

    def test_a_slow_sensor_never_delays_the_window_end(self):
        release, entered = threading.Event(), threading.Event()
        calls = []

        def read():
            calls.append(1)
            if len(calls) > 1:
                entered.set()
                release.wait(5)
            return (1.0, 2.0, 3.0)
        sampler = gpu.Sampler('http://127.0.0.1:8888', interval=0.01, read=read)
        try:
            with sampler.window():
                self.assertTrue(entered.wait(2))
                started = time.monotonic()
            with sampler.window() as w:
                pass
            self.assertLess(time.monotonic() - started, 1)
            self.assertFalse(w['gpu']['available'])
        finally:
            release.set()
            sampler.close()


class SummaryTest(unittest.TestCase):
    def row(self, clock, count=3):
        f = lambda lo, hi: {'count': count, 'min': lo, 'max': hi, 'mean': (lo + hi) / 2}
        return {'source': 'nvidia-smi', 'available': True, 'samples': count, 'interval_s': .5,
                'clock_mhz': f(*clock), 'temperature_c': f(50, 60), 'power_w': f(10, 20)}

    def test_merge_reports_coverage_and_ignores_legacy_unavailable_and_malformed_rows(self):
        bad = self.row((1, 2))
        bad['power_w']['mean'] = 99  # outside min..max
        merged = gpu.merge([self.row((1000, 2000)), self.row((3000, 3000), 1), gpu.unavailable('remote-server'), None, bad])
        self.assertEqual((merged['rows'], merged['rows_with_samples'], merged['samples']), (5, 2, 4))
        self.assertEqual(merged['clock_mhz'], {'count': 4, 'min': 1000, 'max': 3000, 'mean': 1875.0})
        empty = gpu.merge([None, None])
        self.assertEqual((empty['rows_with_samples'], empty['clock_mhz']['count'], empty['clock_mhz']['mean']), (0, 0, None))

    def test_alternating_sensor_gaps_count_both_readings_and_reject_impossible_coverage(self):
        row = gpu.summarize([(2000, None, None), (None, 60, 19.5)], None)
        merged = gpu.merge([row, dict(row, samples=0)])
        self.assertEqual((merged['samples'], merged['rows_with_samples']), (2, 1))
        self.assertEqual(merged['power_w']['count'], 1)

    def test_comparable_range_is_the_overlap_or_none(self):
        a, b = gpu.merge([self.row((1000, 2000))]), gpu.merge([self.row((1500, 2500))])
        self.assertEqual(gpu.comparable(a, b)['clock_mhz'], {'min': 1500, 'max': 2000})
        self.assertIsNone(gpu.comparable(a, gpu.merge([self.row((2100, 2500))]))['clock_mhz'])
        self.assertIsNone(gpu.comparable(a, gpu.merge([None]))['power_w'])


if __name__ == '__main__':
    unittest.main()
