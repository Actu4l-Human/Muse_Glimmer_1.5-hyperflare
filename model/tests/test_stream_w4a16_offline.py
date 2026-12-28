"""Compile both stream tactics and stock fallbacks without a CUDA device."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from gb10_w4a16_study import _rotation_layers
import stream_w4a16 as stream


STOCK = 'gemm.blockscaled.nvfp4_tc_gemv'


def compile_worker():
    from multiprocessing import Array
    import torch
    from b12x._lib.compile_plan import compiled_program_available, program_keys, serialized_compilations
    from b12x._lib.compile_pool import _initialize_worker
    from b12x._lib.program_cache import PreparationProgramCache
    from b12x.gemm.blockscaled._preparation import compile_packed
    from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery, TUNING

    _initialize_worker(0, (12, 1), '', 'NVIDIA GB10', 48, 101376, 102400, Array('i', 2))
    seen = set()
    with PreparationProgramCache().activate(), serialized_compilations():
        for k, n in stream.SPLITS:
            query = dict(recipe='nvfp4', num_tokens=16, expected_m=16, in_features=k,
                         padded_in_features=k, out_features=n, activation_mode='a16',
                         output_mode='provided', workspace_form='provided')
            config = BlockscaledConfig(**stream.config((k, n))).to_dict()
            cases = (({}, False, stream.PROGRAM), ({'expected_m': None}, False, STOCK),
                     ({'source_contiguous': False}, False, STOCK), ({'source_aligned': False}, False, STOCK),
                     ({'num_tokens': 15, 'expected_m': 15}, False, STOCK),
                     ({'global_scale_kind': 'reciprocal'}, False, stream.PROGRAM), ({}, True, STOCK))
            for changes, pdl, name in cases:
                os.environ['B12X_NVFP4_TC_GEMV_PDL'] = '1' if pdl else '0'
                q = BlockscaledQuery(**(query | changes))
                launch = compile_packed(TUNING.encode_query(q), config, None, None, 0, 48, (12, 1))
                key, = program_keys(launch)
                assert (key.dialect, key.name) == ('cute', name), (changes, pdl, key)
                assert compiled_program_available(key), key
                if name == stream.PROGRAM:
                    assert key.key not in seen, key
                    seen.add(key.key)
    assert not torch.cuda.is_initialized()


class StreamOfflineTests(unittest.TestCase):
    def test_rotation_values_alone_exceed_three_l2_capacities(self):
        for k, n in stream.SPLITS:
            packed = k * n // 2
            for l2_bytes in (24 << 20, 32 << 20, packed):
                with self.subTest(shape=(k, n), l2_bytes=l2_bytes):
                    layers = _rotation_layers(packed, l2_bytes)
                    self.assertGreater(layers * packed, 3 * l2_bytes)
                    self.assertTrue(layers == 3 or (layers - 1) * packed <= 3 * l2_bytes)
        with self.assertRaisesRegex(RuntimeError, 'L2 capacity'):
            _rotation_layers(1, 0)

    @unittest.skipUnless(os.getenv('GB10_STREAM_OFFLINE_COMPILE') == '1', 'requires managed Python')
    def test_stream_and_stock_compile(self):
        site = Path(sys.prefix) / 'lib/python3.12/site-packages'
        with TemporaryDirectory(dir=Path.cwd()) as temporary:
            stage = Path(temporary)
            stream.build(site, stage)
            cache = stage / 'cache'
            cache.mkdir()
            paths = dict.fromkeys(('HOME', 'XDG_CACHE_HOME', 'TMPDIR', 'TORCHINDUCTOR_CACHE_DIR',
                                   'TRITON_CACHE_DIR', 'B12X_COMPILE_CACHE_DIR', 'CUTE_DSL_DUMP_DIR'), str(cache))
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', temporary],
                           env=os.environ | paths | {'CUDA_VISIBLE_DEVICES': '', 'B12X_NVFP4_TC_GEMV_PDL': '0'},
                           check=True, timeout=45)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        sys.path.insert(0, sys.argv[2])
        compile_worker()
    else:
        unittest.main()
