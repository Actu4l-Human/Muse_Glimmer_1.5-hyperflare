"""Exercise matched projection declarations and worker dispatch without a GPU."""
from dataclasses import replace
from multiprocessing import Array
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import matched_projection as matched


def worker():
    import torch
    from b12x._lib.compile_pool import _initialize_worker, describe_compilation
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.gemm.blockscaled import BlockscaledQuery, plan
    from b12x.preparation.device import detect_device
    from b12x.preparation.types import plan_compile_jobs
    from hyperflare_recipes.components.linear import _matched_draft_config
    from hyperflare_recipes.recipes.muse_glimmer.attention import _verify_projection
    from unittest.mock import patch

    _initialize_worker(0, (12, 1), 'offline-test', 'NVIDIA GB10', 48, 101376, 102400, Array('i', 2))
    device = detect_device(0)
    test = unittest.TestCase()
    stock = 'gemm.blockscaled.nvfp4_tc_gemv'

    def program(declaration):
        jobs = plan_compile_jobs(declaration, declaration.override, device)
        job, = jobs
        key, = describe_compilation(job).programs
        return key.name

    class Matrix:
        ndim = 2
        is_cuda = True
        device = torch.device('cuda', 0)

        def __init__(self, rows, columns, address=16):
            self.shape = rows, columns
            self.address = address

        def is_contiguous(self):
            return True

        def data_ptr(self):
            return self.address

    def query(rows, k, n):
        return BlockscaledQuery(recipe='nvfp4', num_tokens=rows, expected_m=rows, in_features=k,
                                padded_in_features=k, out_features=n, activation_mode='a16',
                                output_mode='provided', workspace_form='provided')

    from b12x.gemm.blockscaled import BlockscaledConfig, NVFP4LinearWeight

    def weight(k, n):
        return NVFP4LinearWeight(torch.empty((1, k // 2), dtype=torch.uint8), None, None, 'multiplier', k, n)

    def capture(source, _, output, *, plan_override, plan_invocation=None, **kwargs):
        m, k = source.shape
        n = output.shape[1]
        options = {} if plan_invocation is None else {'invocation': plan_invocation}
        return plan(query(m, k, n), override=BlockscaledConfig.from_config(plan_override), **options)

    with PreparationProgramCache().activate():
        for name, rows, k, n, split in (
            ('layer0.attention.qkv', 16, 6656, 6144, 2),
            ('layer4.attention.output', 16, 4096, 6656, 4),
            ('layer2.mlp.gate_up', 16, 6656, 39936, 1),
            ('layer1.mlp.down', 16, 19968, 6656, 2),
            ('head.projection', 15, 6656, 202048, 1),
        ):
            scoped = f'speculative1x16-tokens16.draft.{name}'
            source, output, packed = Matrix(rows, k), Matrix(rows, n), weight(k, n)
            tactic = _matched_draft_config(source, packed, output, scoped, 'a16')
            draft = plan(query(rows, k, n), override=BlockscaledConfig.from_config(tactic))
            expected = BlockscaledConfig(mode='a16', a16_backend='tc_gemv', tile_m=16,
                                         tile_n=64, tile_k=64, mma_warps=4, split_k=split)
            test.assertEqual(draft.override, expected)
            test.assertEqual(program(draft), stock)
            test.assertIsNone(_matched_draft_config(source, packed, output, scoped.replace('.draft.', '.target.'), 'a16'))
            with test.assertRaisesRegex(ValueError, 'geometry or precision'):
                _matched_draft_config(Matrix(rows, k, 8), packed, output, scoped, 'a16')

        with patch('hyperflare_recipes.components.linear.QuantizedProjection', capture):
            for k, n, split in ((6656, 8704, 1), (4096, 6656, 4)):
                packed = weight(k, n)
                target = _verify_projection(Matrix(16, k), packed, Matrix(16, n), mode='verify')
                test.assertEqual(target.override.split_k, split)
                if sys.argv[3] == 'matched-stream':
                    test.assertEqual(program(target), matched.stream.PROGRAM)
                    bad = plan(target.query, invocation=target.invocation,
                               override=replace(target.override, split_k=2))
                    with test.assertRaisesRegex(ValueError, 'unsupported matched stream target'):
                        program(bad)
                    # Same exact query and tactic, but without target ownership, must use stock.
                    test.assertEqual(program(plan(target.query, override=target.override)), stock)
                else:
                    test.assertEqual(program(target), stock)
                with test.assertRaisesRegex(ValueError, 'aligned contiguous CUDA'):
                    _verify_projection(Matrix(16, k, 8), packed, Matrix(16, n), mode='verify')
    test.assertFalse(torch.cuda.is_initialized())


class MatchedProjectionTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('GB10_MATCHED_OFFLINE_PLAN') == '1', 'requires managed Python')
    def test_worker_routes_same_assistant_and_distinct_target_programs(self):
        site = Path(sys.prefix) / 'lib/python3.12/site-packages'
        for kind in ('matched', 'matched-stream'):
            with self.subTest(kind=kind), TemporaryDirectory(dir=Path.cwd()) as temporary:
                stage = Path(temporary)
                matched.build(kind, site, stage)
                cache = stage / 'cache'
                cache.mkdir()
                paths = dict.fromkeys(('HOME', 'XDG_CACHE_HOME', 'TMPDIR', 'TORCHINDUCTOR_CACHE_DIR',
                                       'TRITON_CACHE_DIR', 'B12X_COMPILE_CACHE_DIR'), str(cache))
                subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', temporary, kind],
                               env=os.environ | paths | {'CUDA_VISIBLE_DEVICES': '', 'B12X_NVFP4_TC_GEMV_PDL': '0'},
                               check=True, timeout=20)


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == '--worker':
        sys.path.insert(0, sys.argv[2])
        worker()
    else:
        unittest.main()
