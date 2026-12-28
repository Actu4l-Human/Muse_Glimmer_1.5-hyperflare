"""SM121 Glimmer M16 W4A4 trial. Specialize the pinned b12x compact K1024 path for K512."""
from pathlib import Path

from single_user import _replace


# Only these two target MLPs have integral numbers of K512 tiles, but odd K512
# counts (13 and 39), so the stock K1024 compact path isn't eligible.
GATE = (6656, 39936)
DOWN = (19968, 6656)
OCCUPANCY = {GATE: 1, DOWN: 1}


def config(shape, occupancy):
    """None selects the measured control tactic; 1..4 select compact TMA with streaming B."""
    if shape not in OCCUPANCY or (occupancy is not None and occupancy not in (1, 2, 3, 4)):
        raise ValueError('unsupported GB10 projection or occupancy')
    swapped = occupancy is None and shape == DOWN
    return dict(backend='cutedsl', tile_m=64 if swapped else 16, tile_n=32 if swapped else 64,
                tile_k=512, load_path='tma', swap_ab=swapped, split_k_slices=None,
                large_m_unroll=None, target_occupancy=occupancy or (1 if swapped else 4),
                programmatic_serialization=False, evict_first=occupancy is not None,
                preserve_raster=None, prefill_variant=None)


def patch_decoder(text):
    # Keep prefill and ordinary decode under the original chooser. A pinned
    # BlockscaledConfig also retains the checkpoint's activation multiplier.
    plans = {shape: config(shape, occupancy) for shape, occupancy in OCCUPANCY.items()}
    text = _replace(text, 'class PreparedFeedForward(torch.nn.Module):', f'''def _mlp_projection(source, weight, output, **kwargs):
    if source.shape[0] != 16:
        return prepare_projection(source, weight, output, **kwargs)
    from b12x.gemm.blockscaled import BlockscaledConfig
    from hyperflare_recipes.components.linear import QuantizedProjection
    configs = {plans!r}
    dense = configs[source.shape[1], output.shape[1]]
    plan = BlockscaledConfig(mode="quantized", dense_config=dense)
    return QuantizedProjection(source, weight, output, plan_override=plan.to_dict(), **kwargs)


class PreparedFeedForward(torch.nn.Module):''')
    for name in ('gate_up', 'down_proj'):
        text = _replace(text, f'self.{name} = prepare_projection(', f'self.{name} = _mlp_projection(')
    return text


def _dispatch(text):
    # Do not patch the canonical launch class or its compile key. Those are
    # fingerprinted in the control's tuning records even for unrelated shapes.
    anchor = '            gemm = _get_compiled_dense_gemm(\n'
    return _replace(text, anchor, f'''            build = _get_compiled_dense_gemm
            if (
                p.sm_count == 48 and p.m == 16 and p.l == 1 and (p.k, p.n) in {(GATE, DOWN)!r}
                and p.sf_vec_size == 16 and p.mma_tiler_mn == (16, 64) and p.tile_k == 512
                and p.evict_first and p.load_path == "tma" and not p.swap_ab and not p.b_tile_major
                and not split and not p.programmatic_serialization and not p.quantize_c
            ):
                from b12x._lib.dense_gemm.glimmer_compile import _get_compiled_dense_gemm as build
            gemm = build(
''')


def _compiler(text, kernel):
    # CuTe hashes the launch file but resolves its b12x imports only under the
    # installed root. Include the private device implementation in that same file.
    text = _replace(text, 'from b12x._lib.dense_gemm.kernel import DenseGemmKernel',
                    _kernel(kernel) + '\nDenseGemmKernel = GlimmerK512DenseGemmKernel')
    return _replace(text, '            self._evict_first,\n        )',
                    '            self._evict_first,\n            "glimmer_compact_k512",\n        )')


def _kernel(text):
    # The 128x4 global interleave stays unchanged. Each MMA K64 group consumes
    # four E4M3 scales per row. Stage only 16 A rows and 64 B rows, not 128+128.
    for old, new in (
        ('class DenseGemmKernel:', 'class GlimmerK512DenseGemmKernel:'),
        ('and self.tile_shape_mnk in ((16, 32, 1024), (16, 64, 1024))',
         'and self.tile_shape_mnk == (16, 64, 512)'),
        ('self._compact_scale_layouts(1, self.tile_shape_mnk[1])',
         'self._compact_scale_layouts(1, self.tile_shape_mnk[1], self.tile_shape_mnk[2] // 64)'),
        ('DenseGemmKernel._compact_scale_layouts(ab_stage, tile_shape_mnk[1])',
         'GlimmerK512DenseGemmKernel._compact_scale_layouts(ab_stage, tile_shape_mnk[1], tile_shape_mnk[2] // 64)'),
        ('def _compact_scale_layouts(stages, tile_n):', 'def _compact_scale_layouts(stages, tile_n, groups):'),
        ('((16, 1), ((16, 4), 1, 16), stages),\n                stride=((4, 64), ((0, 1), 4, 64), 1024)',
         '((16, 1), ((16, 4), 1, groups), stages),\n                stride=((4, 64), ((0, 1), 4, 64), groups * 64)'),
        ('((32, tile_n // 32), ((16, 4), 1, 16), stages),\n'
         '                stride=((tile_n // 8, 4), ((0, 1), 4, tile_n * 4), tile_n * 64)',
         '((32, tile_n // 32), ((16, 4), 1, groups), stages),\n'
         '                stride=((tile_n // 8, 4), ((0, 1), 4, tile_n * 4), tile_n * 4 * groups)'),
        ('scale_subtiles = 128 // self.tile_shape_mnk[1]',
         'scale_groups = self.tile_shape_mnk[2] // 64\n                        scale_subtiles = 128 // self.tile_shape_mnk[1]'),
        ('cute.make_layout((256, self.ab_stage), stride=(1, 256))',
         'cute.make_layout((scale_groups * 16, self.ab_stage), stride=(1, scale_groups * 16))'),
        ('cute.make_layout((512, self.ab_stage), stride=(1, 512))',
         'cute.make_layout((scale_groups * 32, self.ab_stage), stride=(1, scale_groups * 32))'),
        ('for scale_group in cutlass.range_constexpr(16):\n'
         '                            scale_k = k_tile_global * Int32(16) + Int32(scale_group)',
         'for scale_group in cutlass.range_constexpr(scale_groups):\n'
         '                            scale_k = k_tile_global * Int32(scale_groups) + Int32(scale_group)'),
    ):
        text = _replace(text, old, new)
    return text


def stage_kernel(site, stage):
    # Keep the canonical b12x shim and FlashInfer aliases in spawned workers.
    # Only preparation is interposed; stock compile.py and kernel.py stay on the original path.
    source = site / 'flashinfer/experimental/b12x'
    overlay = stage / 'b12x'
    overlay.mkdir()
    shim = (site / 'b12x/__init__.py').read_text()
    (overlay / '__init__.py').write_text(_replace(shim, 'submodule_search_locations=[str(_root)]',
        'submodule_search_locations=[str(Path(__file__).resolve().parent), str(_root)]'))
    dense = Path('_lib/dense_gemm')
    for package in (dense.parent, dense):
        original = source / package
        (overlay / package).mkdir()
        (overlay / package / '__init__.py').write_text((original / '__init__.py').read_text()
                                                     + f'\n__path__.append({str(original)!r})\n')
    original, target = source / dense, overlay / dense
    (target / 'preparation.py').write_text(_dispatch((original / 'preparation.py').read_text()))
    (target / 'glimmer_compile.py').write_text(_compiler((original / 'compile.py').read_text(),
                                                         (original / 'kernel.py').read_text()))
