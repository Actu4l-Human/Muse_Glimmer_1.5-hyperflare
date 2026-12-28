import unittest
import restore_bench as check
import client


class DiskTest(unittest.TestCase):
    def test_warm_ram_or_missing_telemetry_cannot_prove_disk_restore(self):
        state = {'ram_tokens':0,'disk_tokens':1999,'tokens':2000,'resume_from':'disk'}
        restored = {'cached':1999,'prompt':2000,'sha':'aa','answer':'bb'}
        cold = dict(restored, cached=0)
        self.assertEqual(check.grade(state, cold, restored), client.PASS)
        self.assertEqual(check.grade(state | {'ram_tokens':1999},cold,restored),client.UNCHECKED)
        self.assertEqual(check.grade(state | {'resume_from':'ram'},cold,restored),client.UNCHECKED)
        self.assertEqual(check.grade(state,cold,restored|{'cached':0}),client.FAIL)
        self.assertEqual(check.grade(state,cold,restored|{'sha':'different'}),client.FAIL)
        self.assertEqual(check.grade(state,cold,restored|{'sha':None}),client.UNCHECKED)
        for change in ({'disk_tokens':2001}, {'ram_tokens':-1}, {'disk_tokens':True}):
            self.assertEqual(check.grade(state | change, cold, restored), client.UNCHECKED)
        self.assertEqual(check.grade(state, cold, restored | {'cached':2000}), client.FAIL)
