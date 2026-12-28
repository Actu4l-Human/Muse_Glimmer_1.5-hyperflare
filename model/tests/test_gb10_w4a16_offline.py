"""Optional managed-Python b12x compiler-worker smoke (CUDA stays hidden)."""
from multiprocessing import Array
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import gb10_w4a16 as gb10


class OfflineCompilerTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('GB10_W4A16_OFFLINE_COMPILE') == '1', 'requires managed Python')
    def test_native_programs_and_stock_fallback_compile_without_cuda(self):
        site = Path(sys.prefix) / 'lib/python3.12/site-packages'
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            stage = Path(temporary)
            gb10.build(site, stage)
            cache = stage / 'cache'
            cache.mkdir()
            paths = dict.fromkeys(('HOME', 'XDG_CACHE_HOME', 'TMPDIR', 'TORCHINDUCTOR_CACHE_DIR',
                                   'TRITON_CACHE_DIR', 'B12X_COMPILE_CACHE_DIR'), str(cache))
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', temporary],
                           env=os.environ | paths | {'CUDA_VISIBLE_DEVICES': '', 'B12X_NVFP4_TC_GEMV_PDL': '0'},
                           check=True, timeout=30)

    def _compile(self):
        import torch
        from b12x._lib.compile_plan import compiled_program_available, program_keys, serialized_compilations
        from b12x._lib.compile_pool import _initialize_worker
        from b12x._lib.program_cache import PreparationProgramCache
        from b12x.gemm.blockscaled._preparation import compile_packed
        from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery, TUNING

        activity = Array('i', 2)
        _initialize_worker(0, (12, 1), '', 'NVIDIA GB10', 48, 101376, 102400, activity)
        stock = 'gemm.blockscaled.nvfp4_tc_gemv'
        seen = set()
        with PreparationProgramCache().activate(), serialized_compilations():
            for shape in gb10.SPLITS:
                k, n = shape
                query = dict(recipe='nvfp4', num_tokens=16, expected_m=16, in_features=k,
                             padded_in_features=k, out_features=n, activation_mode='a16',
                             output_mode='provided', workspace_form='provided')
                config = BlockscaledConfig(**gb10.config(shape)).to_dict()
                for changes, name in (({}, gb10.PROGRAM), ({'expected_m': None}, stock),
                                      ({'source_contiguous': False}, stock)):
                    with self.subTest(shape=shape, changes=changes):
                        q = BlockscaledQuery(**(query | changes))
                        launch = compile_packed(TUNING.encode_query(q), config, None, None, 0, 48, (12, 1))
                        key, = program_keys(launch)
                        self.assertEqual((key.dialect, key.name), ('cute', name))
                        self.assertTrue(compiled_program_available(key))
                        if 'source_contiguous' not in changes:
                            self.assertNotIn(key.key, seen)
                            seen.add(key.key)
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        sys.path.insert(0, sys.argv[2])
        OfflineCompilerTests()._compile()
    else:
        unittest.main()
