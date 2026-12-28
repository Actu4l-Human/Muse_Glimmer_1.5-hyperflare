"""Single-client diagnostic and experimental profile failure cases; no GPU needed."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest

import draft_study
import graph_trace
import single_user


class StudyTests(unittest.TestCase):
    def test_rejections_do_not_count_unreachable_drafts(self):
        def row(accepted, overlap):
            return dict(accepted=accepted, overlap=[overlap] * 15, shortlist_mass=[1.] * 15, survival=[.5] * 15)

        rounds = [row(0, .1), row(1, .4), row(15, .8)]
        stats = draft_study.summarize(rounds)
        self.assertEqual(stats['accepted'], 16)
        self.assertEqual(stats['all_accepted'], 1)
        self.assertEqual(stats['depth'][0]['conditional_acceptance'], 2 / 3)
        second = stats['depth'][1]
        self.assertEqual((second['reached'], second['first_rejections']), (2, 1))
        self.assertAlmostEqual(second['overlap'], .6)
        self.assertEqual(stats['depth'][-1]['conditional_acceptance'], 1.)
        last = draft_study.summarize(rounds[:2])['depth'][-1]
        self.assertIsNone(last['conditional_acceptance'])
        self.assertIsNone(last['overlap'])
        for invalid in ([], [row(16, 0)], [row(-1, 0)]):
            with self.assertRaises(ValueError):
                draft_study.summarize(invalid)

    def test_shorter_round_counts_bonus_token_and_excludes_unreached_confidence(self):
        costs = draft_study.proposal_costs([
            dict(accepted=0, confidence=[1.] + [.33] * 14, overlap=[.3] * 15),
            dict(accepted=5, confidence=[.98] * 5 + [.5] * 10, overlap=[.8] * 15),
            dict(accepted=15, confidence=[.9] * 15, overlap=[.7] * 15),
        ])
        short, medium, full = costs['prefix_cuts']
        self.assertEqual(short['mean_emitted'], (1 + 4 + 4) / 3)
        self.assertEqual(medium['break_even_round_cost_fraction'], (1 + 6 + 8) / (1 + 6 + 16))
        self.assertEqual(full['mean_emitted'], 23 / 3)
        lower, upper = costs['top_probability_bins']
        self.assertEqual((lower['lower_tenth'], lower['reached'], lower['acceptance']), (5, 1, 0.))
        self.assertEqual((upper['lower_tenth'], upper['reached'], upper['acceptance']), (9, 21, 20 / 21))

    def test_proposals_follow_committed_recipient_changes(self):
        class Decoder:
            def decode(self, ids, **kwargs):
                return {7: ' to=self', 8: 'assistant', 9: ' to=user'}[ids[0]]

        phases = draft_study.phase_at_positions(Decoder(), [7, 200023, 42, 200007, 200022, 8, 9, 200023, 43])
        self.assertEqual(phases, ['header', 'reasoning', 'reasoning', 'header', 'header', 'header',
                                  'header', 'answer', 'answer'])

    def test_round_crossing_header_counts_only_reached_decisions_in_each_phase(self):
        stats = draft_study.proposal_phases([
            dict(accepted=2, proposal_phases=['reasoning', 'header', 'answer']),
            dict(accepted=15, proposal_phases=['answer'] * 15),
        ])
        self.assertEqual(stats['reasoning']['accepted'], 1)
        self.assertEqual(stats['header']['reached'], 1)
        self.assertEqual(stats['answer'], dict(reached=16, accepted=15, acceptance=15 / 16))

    def test_cross_checkpoint_or_invalid_selector_fails_before_patching(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / 'adapter.json'
        valid = dict(target=single_user.TARGET.revision, assistant=single_user.ASSISTANT.revision,
                     temperature=.95, successor_gain=[1.] * 256)
        for bad in (dict(target='another'), dict(assistant='wrong'), dict(temperature=True),
                    dict(temperature=0.), dict(successor_gain=[1.] * 255),
                    dict(successor_gain=[1.] * 255 + [float('nan')])):
            path.write_text(json.dumps(valid | bad))
            with self.subTest(field=next(iter(bad))), self.assertRaises(ValueError):
                single_user.adapter(path)


class TraceTests(unittest.TestCase):
    def test_concurrent_nodes_do_not_add_negative_idle_time(self):
        values = graph_trace.launch([(1, 0, 10, graph_trace.WALK, 1), (2, 8, 18, 'DenseGemmKernel', 1),
                                     (3, 12, 14, 'reduce_kernel', 1), (4, 20, 21, graph_trace.TARGET, 16),
                                     (5, 21, 27, graph_trace.COMMIT, 1)])
        self.assertEqual(values['no_kernel'], 2)
        self.assertEqual(values['span'], 27)
        self.assertEqual(values['proposal'] + values['target'] + values['verification'] + values['tail'], 27)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            graph_trace.launch([(1, 0, 10, graph_trace.WALK, 1)])

    def test_mixed_replay_does_not_credit_stock_dense_time_to_compact_kernel(self):
        nodes = [(1, 0, 2, graph_trace.WALK, 1), (2, 2, 7, 'kernel_DenseGemmKernel_object', 1),
                 (3, 7, 10, 'kernel_GlimmerK512DenseGemmKernel_object', 1),
                 (4, 10, 12, graph_trace.TARGET, 1), (5, 12, 13, graph_trace.COMMIT, 1)]
        values = graph_trace.launch(nodes)
        self.assertEqual((values['dense_gemm'], values['compact_k512'], values['target']), (5, 3, 8))

    def test_projection_grid_separates_identical_widths_before_and_after_walk(self):
        nodes = [(1, 0, 3, 'NVFP4MultiRow', 104, 4, 1), (2, 3, 4, graph_trace.WALK, 1, 1, 1),
                 (3, 4, 6, 'NVFP4MultiRow', 104, 4, 1), (4, 6, 9, 'NVFP4MultiRow', 104, 4, 1),
                 (5, 9, 17, 'GlimmerMlpPipelineDenseGemmKernel', 624, 1, 1),
                 (6, 17, 22, 'GlimmerScaleLayoutDenseGemmKernel', 104, 1, 1),
                 (7, 22, 23, graph_trace.TARGET, 1, 1, 1), (8, 23, 24, 'NVFP4MultiRow', 104, 2, 1)]
        self.assertEqual(graph_trace.projection_grids(nodes), {
            ('draft', 'nvfp4_multirow', 104, 4, 1, 1): 3, ('target', 'nvfp4_multirow', 104, 4, 1, 2): 5,
            ('target', 'mlp_pipeline', 624, 1, 1, 1): 8, ('target', 'scale_layout', 104, 1, 1, 1): 5})

    def test_graph_only_trace_cannot_be_reported_as_kernel_timings(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.execute('CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE(start INTEGER, end INTEGER)')
        db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES(0, 1000000)')
        with self.assertRaisesRegex(ValueError, 'missing CUDA kernel activity'):
            graph_trace.summarize(db)

    def test_nsight_process_local_ids_do_not_conflate_graphs(self):
        db = sqlite3.connect(':memory:')
        self.addCleanup(db.close)
        db.executescript('''CREATE TABLE StringIds(id INTEGER, value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid INTEGER, contextId INTEGER, correlationId INTEGER,
                graphNodeId INTEGER, start INTEGER, end INTEGER, shortName INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER);''')
        db.executemany('INSERT INTO StringIds VALUES(?,?)', enumerate(
            (graph_trace.WALK, 'NVFP4MultiRow', graph_trace.TARGET, graph_trace.COMMIT)))
        for pid, duration in ((1, 1000000), (2, 2000000)):
            # The tuned control and heuristic one-slot graph use different N tiles.
            grid = 3157 if pid == 1 else 6314
            db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,1,42,?,?,?,?,?,1,1)',
                           [(pid, i + 1, i * duration, (i + 1) * duration, i, grid) for i in range(4)])
        runs = graph_trace.summarize(db)
        self.assertEqual(sorted(r['median_span_ms'] for r in runs), [4., 8.])
        self.assertEqual(sorted(r['mean_ms']['vocabulary_gemv'] for r in runs), [1., 2.])
        self.assertEqual([r['kernel_counts']['vocabulary_gemv'] for r in runs], [1, 1])


class ProfileTests(unittest.TestCase):
    def test_matrix_uses_one_runtime_limit_even_for_a_four_slot_control(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        # Exercise the unset case independently of any real checkout .env.
        # scripts/config.sh supplies the release, tools and core record, as for an operator.
        command = [single_user.TOOLS.parents[1] / 'model/scripts/benchmark-matrix.sh', '--dry-run',
                   '--clients', '1', '--profiles', 'control,solo,control']
        env = dict(PATH=os.pathsep.join((str(Path(sys.executable).parent), os.defpath)), HOME=home,
                   STATE_DIR=home, DRY_RUN='1', FLARE_PROFILE='control')
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count('parallel=1 '), 3)
        for bad in (dict(PARALLEL='4'), dict(PARALLEL='0')):
            result = subprocess.run(command, env=env | bad, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('PARALLEL', result.stderr)
