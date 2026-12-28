"""CPU tests of independent NVFP4 numerical boundaries and attribution."""
from fractions import Fraction
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from precision_study_math import (
    Activation, activation_differences, bf16_rne, dequantize, fp64_dots, independent_linear,
    native_activation, quantize,
)


@unittest.skipUnless(find_spec('torch'), 'requires CPU PyTorch')
class PrecisionStudyTests(unittest.TestCase):
    @unittest.skipUnless(find_spec('hyperflare_recipes') and find_spec('ignition'), 'requires pinned exporter')
    def test_study_is_text_only_with_bf16_target_kv(self):
        from hyperflare_recipes.recipes.muse_glimmer.bootstrap import PreparationConfig
        from numerical import study_parameters

        with TemporaryDirectory() as temp:
            options = PreparationConfig(parameters=study_parameters(prefill_chunk=128), context=65536,
                                        snapshot_budget_bytes=256 << 20, kernel_cache=Path(temp), headroom_bytes=10 << 30)
            self.assertEqual(options.kv_cache_dtype, 'bf16')
            self.assertFalse(options.vision)
            self.assertFalse(options.dflash)

    def test_e2m1_midpoints_signs_and_neighboring_values(self):
        import torch

        values = torch.tensor([6, .25, -.25, .75, -.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5,
                               5, -5, .251953125], dtype=torch.bfloat16)
        actual = quantize(values, torch.tensor(1.))
        self.assertEqual(actual.scales.tolist(), [0x38])
        self.assertEqual(actual.packed.tolist(), [0x07, 0x20, 0x2A, 0x4A, 0x4C, 0x6C, 0x6E, 0x1E])
        self.assertEqual(dequantize(actual).tolist(), [6, 0, 0, 1, -1, 1, -1, 2, -2, 2, -2, 4, -4, 4, -4, .5])

    def test_e4m3_subnormal_ties_exponent_boundary_and_saturation(self):
        import torch

        maxima = [0, 6 / 1024, 18 / 1024, 6 * 15 / 1024, 6 * 17 / 16, 6 * 19 / 16, 3072]
        values = torch.zeros(len(maxima), 16, dtype=torch.bfloat16)
        values[:, 0] = -torch.tensor(maxima)
        actual = quantize(values, torch.tensor(1.))
        self.assertEqual(actual.scales.tolist(), [[0], [0], [2], [8], [0x38], [0x3A], [0x7E]])
        self.assertEqual(actual.packed[:2].count_nonzero(), 0)
        self.assertEqual(dequantize(actual)[-1, 0].item(), -2688)

    def test_staged_fp32_rounding_can_change_the_pack_without_native_ops(self):
        import torch

        values = torch.tensor([9 / 1024, 9 / 8192] + [0.] * 14, dtype=torch.bfloat16)
        # At exact d=1/10, the maximum would land on E4M3's 0x07/0x08
        # midpoint. The stored FP32 d is slightly above 1/10, but staged
        # operations round back to the midpoint and select even code 0x08.
        scale = torch.tensor(.1, dtype=torch.float32)
        ideal = quantize(values, scale)
        staged = quantize(values, scale, staged=True)
        self.assertEqual(ideal.scales.tolist(), [7])
        self.assertEqual(staged.scales.tolist(), [8])
        self.assertEqual(ideal.packed[0].item(), 0x27)
        self.assertEqual(staged.packed[0].item(), 0x17)

    def test_staged_mlp_recomputes_scale_and_pack_without_observed_buffers(self):
        import torch
        from precision_study_math import staged_mlp

        # Only the second lane contributes. At this scale boundary the staged
        # pack selects 0.5 × 8/512, while the ideal pack selects 1 × 7/512.
        values = torch.tensor([9 / 1024, 9 / 8192] + [0.] * 14, dtype=torch.bfloat16).view(1, 1, -1)
        part = SimpleNamespace(packed=torch.tensor([[0x20] + [0] * 7], dtype=torch.uint8),
                               scales=torch.tensor([[0x38]], dtype=torch.uint8),
                               weight_scale_2=torch.tensor([10.]), input_scale=torch.tensor([.1]))
        self.assertEqual(staged_mlp(values, part).tolist(), [[[4 / 512]]])
        self.assertEqual(independent_linear(values, part).tolist(), [[[7 / 512]]])

    def test_native_capture_reads_only_row_zero_and_counts_nibbles(self):
        import torch

        workspace = torch.full((128 + 1024,), 0x7F, dtype=torch.uint8)
        workspace[:40].fill_(0xD2)
        workspace[128:132] = torch.tensor([0x38, 0x40, 0x00, 0x30], dtype=torch.uint8)
        workspace[640] = 0x48
        row = native_activation(workspace, 128, 80, 128)
        self.assertEqual(dequantize(row).tolist(), [1, -3] * 8 + [2, -6] * 8 + [0, 0] * 8
                         + [.5, -1.5] * 8 + [4, -12] * 8)
        changed_pack = row.packed.clone()
        changed_pack[:2] ^= torch.tensor([0x01, 0x11], dtype=torch.uint8)
        changed_scales = row.scales.clone()
        changed_scales[3] ^= 1
        self.assertEqual(activation_differences(Activation(changed_pack, changed_scales), row),
                         {'different_e2m1_values': 3, 'e2m1_values': 80,
                          'different_e4m3_blocks': 1, 'e4m3_blocks': 5})

    def test_fp64_dots_preserve_small_residual_across_scaled_blocks(self):
        import torch

        weights = Activation(torch.full((1, 24), 0x77, dtype=torch.uint8),
                             torch.tensor([[0x7E, 1, 0x7E]], dtype=torch.uint8))
        activation = Activation(torch.tensor([0x77] * 16 + [0xFF] * 8, dtype=torch.uint8),
                                torch.tensor([0x7E, 1, 0x7E], dtype=torch.uint8))
        actual = fp64_dots(dequantize(activation)[None], weights.packed, weights.scales).item()
        exact = sum(Fraction(16) * (6 * a) * (6 * w) for a, w in (
            (448, 448), (Fraction(1, 512), Fraction(1, 512)), (-448, 448)))
        self.assertEqual(actual, exact)
        self.assertNotEqual(actual, 0)

    def test_fp64_dots_keep_rows_and_last_output_tile_in_checkpoint_order(self):
        import torch

        from precision_study_math import OUTPUT_TILE

        weights = torch.zeros(OUTPUT_TILE + 1, 8, dtype=torch.uint8)
        weights[0, 0], weights[-1, 0] = 0x12, 0xA3
        scales = torch.full((OUTPUT_TILE + 1, 1), 0x38, dtype=torch.uint8)
        rows = torch.zeros(2, 16, dtype=torch.float64)
        rows[:, :2] = torch.tensor([[3., -1.], [-2., 4.]])
        result = fp64_dots(rows, weights, scales)
        self.assertEqual(result[:, [0, -1]].tolist(), [[2.5, 5.5], [0, -7]])
        self.assertEqual(result[:, 1:-1].count_nonzero().item(), 0)

    def test_bf16_rounds_once_and_keeps_subnormal_ties_to_even(self):
        import torch

        midpoint = 1 + 2 ** -8
        values = torch.tensor([midpoint, midpoint + 2 ** -34, -midpoint - 2 ** -34,
                               2 ** -134, 3 * 2 ** -134], dtype=torch.float64)
        self.assertEqual(bf16_rne(values).tolist(), [1, 1 + 2 ** -7, -1 - 2 ** -7, 0, 2 ** -132])

    def test_paired_projection_counters_do_not_charge_pack_error_to_accumulation(self):
        import torch

        from precision_study import _paired_projection_metrics

        def row(value):
            return torch.tensor([value], dtype=torch.float64)

        metrics = _paired_projection_metrics({
            'native': row(1.).bfloat16(),
            'pinned': row(1.5).float(),
            'fp64_native_pack_native_alpha': row(1.),
            'fp64_native_pack_fp32_epilogue': row(1.).float(),
            'fp64_pinned_pack_pinned_alpha': row(1.5),
            'fp64_ideal_pack_ideal_alpha': row(3.),
            'fp64_ideal_pack_native_alpha': row(2.),
            'fp64_staged_pack_native_alpha': row(1.),
            'staged_pack_fp32_epilogue': row(1.125).float(),
            'fp64_pinned_pack_native_alpha': row(1.5),
        })
        self.assertEqual(metrics['native_bf16_vs_rounded_fp64_same_pack_and_alpha']['different_values'], 0)
        self.assertEqual(metrics['fp64_same_native_alpha_pack_error']['ideal']['max_absolute_error'], 1.)
        self.assertEqual(metrics['fp64_same_native_alpha_pack_error']['pinned']['max_absolute_error'], .5)
        self.assertEqual(metrics['fp64_same_ideal_pack_alpha_error']['max_absolute_error'], 1.)
        self.assertEqual(metrics['native_bf16_vs_staged_pack_fp32_epilogue']['max_absolute_error'], .125)

    def test_projection_distinguishes_activation_quantization_from_w4a16(self):
        import torch

        values = torch.tensor([6, .375, -.375, -.375] + [0] * 12, dtype=torch.bfloat16).view(1, 1, -1)
        projection = SimpleNamespace(packed=torch.tensor([[0x22, 0x22] + [0] * 6], dtype=torch.uint8),
                                     scales=torch.tensor([[0x40]], dtype=torch.uint8),
                                     weight_scale_2=torch.tensor(.25), input_scale=torch.tensor(1.))
        self.assertEqual(independent_linear(values, projection).tolist(), [[[2.75]]])
        projection.input_scale = None
        self.assertEqual(independent_linear(values, projection).tolist(), [[[2.8125]]])


@unittest.skipUnless(find_spec('torch') and find_spec('triton'), 'requires CPU PyTorch and pinned Triton')
class W4A16ReferenceTests(unittest.TestCase):
    def test_all_finite_checkpoint_weights_fit_bf16_exactly(self):
        import torch
        from w4a16_reference import _decode_lut

        packed = (torch.arange(0, 16, 2, dtype=torch.uint8)
                  | (torch.arange(1, 16, 2, dtype=torch.uint8) << 4)).expand(256, -1)
        scales = torch.arange(256).to(torch.uint8)[:, None]
        expected = dequantize(Activation(packed, scales))
        actual = _decode_lut(torch.device('cpu')).view(256, 16).double()
        finite = torch.isfinite(expected)
        self.assertTrue(torch.equal(actual[finite], expected[finite]))
        self.assertTrue(torch.equal(torch.signbit(actual[finite]), torch.signbit(expected[finite])))
        self.assertTrue(actual[~finite].isnan().all())

    def test_split_epilogue_scales_dense_partials_and_gemv_total(self):
        import torch
        from w4a16_reference import finish_projection

        # The known FP32 gain placement lands on opposite sides of a BF16 midpoint.
        part = torch.tensor([float.fromhex('0x1.fffff8p-1'), float.fromhex('0x1.2c5558p+1')])
        partials = part.view(1, 2, 1, 1)
        gain = torch.tensor(.3)
        self.assertEqual(finish_projection(partials, gain, gemv=False).item(), 1.)
        self.assertEqual(finish_projection(partials, gain, gemv=True).item(), 1 + 2 ** -7)
        # An order change within each CTA or across CTA splits loses the unit.
        cancellation = torch.tensor([2 ** 26, -2 ** 26, 1]).float()
        for shape in ((1, 1, 3, 1), (1, 3, 1, 1)):
            self.assertEqual(finish_projection(cancellation.view(shape), torch.tensor(1.), gemv=True).item(), 1.)

    def test_same_input_attribution_separates_fixed_from_introduced(self):
        import torch
        from precision_study import _paired_projection_metrics, _w4a16_summary
        from w4a16_reference import HYPOTHESES, MODEL

        native = torch.tensor([1., 1., 1.], dtype=torch.bfloat16)
        baseline = torch.tensor([0., 0., 1.])
        candidate = torch.tensor([1., .5, 0.], dtype=torch.bfloat16)
        rows = {
            'native': native, 'pinned': baseline,
            'fp64_native_pack_native_alpha': baseline.double(), 'fp64_native_pack_fp32_epilogue': baseline,
            'fp64_pinned_pack_pinned_alpha': baseline.double(), 'fp64_ideal_pack_ideal_alpha': baseline.double(),
            **dict.fromkeys(HYPOTHESES, candidate),
        }
        result = _paired_projection_metrics(rows)
        self.assertEqual(result['changes_vs_old_fp64_dot_fp32_epilogue'][MODEL], {'fixed': 1, 'introduced': 1})
        self.assertEqual(result[f'native_bf16_vs_{MODEL}']['different_values'], 2)
        self.assertEqual(result[f'fp64_dot_fp32_epilogue_vs_{MODEL}']['different_values'], 3)
        site = dict(result, output_values=3, layer_index_0_based=0, component='test')
        key = f'native_bf16_vs_{MODEL}'
        pooled = _w4a16_summary([site, site], {key: (key,)}, HYPOTHESES)
        self.assertEqual(pooled['metrics'][key]['different_values'], 4)
        self.assertEqual(pooled['changes_vs_old_fp64_dot_fp32_epilogue'][MODEL],
                         {'comparable_sites': 2, 'fixed': 2, 'introduced': 2})

    def test_recurrence_and_mapping_in_triton_cpu_interpreter(self):
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--interpret-w4a16'],
                       env=os.environ | {'CUDA_VISIBLE_DEVICES': '', 'TRITON_INTERPRET': '1'},
                       check=True, timeout=20)

    def _exercise_interpreter(self):
        import torch
        from w4a16_reference import Geometry, HYPOTHESES, projection

        def run(impulses, geometry, *, one_and_a_half=()):
            source = torch.zeros(geometry.logical_k, dtype=torch.bfloat16)
            for index, value in impulses.items():
                source[index] = value
            packed = torch.full((1, geometry.logical_k // 2), 0x22, dtype=torch.uint8)
            for index in one_and_a_half:
                packed[0, index // 2] |= 1 << (index % 2 * 4)
            scales = torch.full((1, geometry.logical_k // 16), 0x38, dtype=torch.uint8)
            result = projection(source, packed, scales, torch.tensor(1.), geometry, compare=True)
            return [result[name].item() for name in HYPOTHESES]

        dense = Geometry('gemm.dense', 128, 64, 64, 1, 128, 128, 64, 1, 1, False)
        head = Geometry('gemm.blockscaled.nvfp4_tc_gemv', 1, 64, 64, 1, 8, 32, 64, 1, 1, True)
        # In dense, the three operands fall in successive MMAs. GEMV puts
        # them in one interleaved MMA, whose alignment truncates the 1.
        impulses = {0: 2 ** 26, 16: 1, 32: -2 ** 26}
        self.assertEqual(run(impulses, dense), [1., 0., 0., 0.])
        self.assertEqual(run(impulses, head), [1., 1., 1., 0.])
        # A large cancelling pair in the next instruction truncates the carried
        # unit too, not just the two new products.
        self.assertEqual(run({0: 1, 16: 2 ** 26, 17: -2 ** 26}, dense), [1., 1., 1., 0.])
        # Each half-unit is truncated toward zero on alignment, before the sum.
        self.assertEqual(run({0: 2 ** 25, 16: -.5, 17: -.5, 32: -2 ** 25}, head), [-1., -1., -1., 0.])
        # 1.5 * (1.5 * 2**25) has normalized exponent 26 but operand-exponent
        # sum 25. Using the latter keeps the unit when the big products cancel.
        self.assertEqual(run({0: 1.5 * 2 ** 25, 16: 1, 32: -1.5 * 2 ** 25}, head,
                             one_and_a_half=(0, 32)), [1.] * 4)

        # At the second MMA, a near-ULP residual rounds up under RNE but is
        # discarded by RTZ. Cancel the large accumulator in the third MMA.
        self.assertEqual(run({0: 2 ** 24, 16: 1.5, 32: -2 ** 24}, dense), [1.5, 2., 0., 0.])
        # Three dense K32 tiles split into 1 + 2 tiles. The missing physical
        # tail of the second split is zero, not data from another weight row.
        ragged = Geometry('gemm.dense', 128, 80, 80, 1, 128, 128, 32, 2, 1, False)
        self.assertEqual(run({0: 2 ** 26, 32: -2 ** 26, 79: 1}, ragged), [0., 0., 4., 0.])
        self.assertEqual(run({79: 1}, ragged), [1.] * 4)
        # With two K-warps, each has a disjoint contiguous span of chunks.
        kwarp = Geometry('gemm.blockscaled.nvfp4_tc_gemv', 1, 256, 256, 1, 8, 32, 64, 2, 2, True)
        self.assertEqual(run({0: 2 ** 26, 64: -2 ** 26, 128: 1}, kwarp), [1.] * 4)

        # Replay routes identical logical operands to different dense/head K
        # schedules using checkpoint identity, never a captured projection row.
        from precision_study import _TacticReplay

        component = 'self_attn.o_proj'
        record = SimpleNamespace(layer=0, names=(component,), geometry=dense)
        records = [record, SimpleNamespace(layer=None, geometry=head)]
        checkpoint = SimpleNamespace(packed=torch.full((1, 32), 0x22, dtype=torch.uint8),
                                     scales=torch.full((1, 4), 0x38, dtype=torch.uint8),
                                     weight_scale_2=torch.tensor(1.), input_scale=None)
        replay = _TacticReplay(records, lambda reader, key: reader[key])
        path = f'model.language_model.layers.0.{component}'
        loaded = replay.read_projection({path: checkpoint}, path)
        with self.assertRaises(RuntimeError):
            replay.check_coverage()
        source = torch.zeros((1, 1, 64), dtype=torch.bfloat16)
        source[0, 0, [0, 16, 32]] = torch.tensor([2 ** 24, 1, -2 ** 24], dtype=torch.bfloat16)
        self.assertEqual(replay.linear(source, loaded).item(), 0.)
        self.assertEqual(replay.linear(source.view(1, 64), checkpoint).item(), 1.)
        replay.check_coverage()
        self.assertFalse(torch.cuda.is_initialized())

    @unittest.skipUnless(os.getenv('GLIMMER_W4A16_OFFLINE_COMPILE') == '1', 'requires pinned Triton ptxas')
    def test_dense_and_gemv_simt_reference_compile_for_sm121_without_cuda(self):
        import torch
        import triton
        from b12x._lib.compile_plan import ProgramKey
        from b12x.gemm.blockscaled._tuning import BlockscaledQuery, _default_config
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource
        from unittest.mock import patch
        from w4a16_reference import Geometry, _BLOCK_N, _KERNEL_OPTIONS, _partial_dots

        device = SimpleNamespace(compute_capability=(12, 1), sm_count=48)
        cases = []
        for m, k, n, program, expected in (
            (128, 6656, 8704, 'gemm.dense', (128, 128, 64, 1, 1, False)),
            (128, 4096, 6656, 'gemm.dense', (128, 128, 64, 1, 1, False)),
            (1, 6656, 202048, 'gemm.blockscaled.nvfp4_tc_gemv', (8, 32, 128, 1, 4, True)),
        ):
            query = BlockscaledQuery(recipe='nvfp4', num_tokens=m, expected_m=m, in_features=k, padded_in_features=k,
                                     out_features=n, activation_mode='a16', output_mode='provided',
                                     workspace_form='provided', codegen={})
            launch = SimpleNamespace(__b12x_programs__=(ProgramKey('cute', '', program),))
            g = Geometry.from_prepared(SimpleNamespace(query=query, config=_default_config(query, device),
                                                      programs={'gemm': launch}))
            self.assertEqual((g.tile_m, g.tile_n, g.tile_k, g.split_k, g.k_warps, g.gemv), expected)
            cases.append(g)
        sig = dict(X='*bf16', Packed='*u8', Scales='*u8', Lut='*bf16', Partial='*fp32', N='i32')
        with TemporaryDirectory(dir=Path.cwd()) as cache, patch.dict(os.environ, {'TRITON_CACHE_DIR': cache}):
            for g, compare in [*((g, True) for g in cases), (cases[0], False)]:
                with self.subTest(k=g.logical_k, gemv=g.gemv, compare=compare):
                    constants = dict(K=g.logical_k, PADDED_K=g.padded_k, TILE_K=g.tile_k, SPLITS=g.split_k,
                                     K_WARPS=g.k_warps, GEMV=g.gemv, COMPARE=compare, BLOCK_N=_BLOCK_N)
                    kernel = triton.compile(ASTSource(_partial_dots, sig, constants),
                                            target=GPUTarget('cuda', 121, 32), options=_KERNEL_OPTIONS)
                    self.assertTrue(kernel.asm['cubin'])
                    self.assertNotIn('mma.sync', kernel.asm['ptx'])
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    if sys.argv[1:] == ['--interpret-w4a16']:
        W4A16ReferenceTests()._exercise_interpreter()
    else:
        unittest.main()
