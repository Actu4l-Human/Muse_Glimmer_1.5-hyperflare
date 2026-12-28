"""Private SM121 CuTe W4A16 attention specialization for Glimmer verification."""
import hashlib
from pathlib import Path

import single_user
from single_user import _replace


INPUTS = ('gb10_w4a16.py',)
ROWS = 16
PROGRAM = 'gemm.blockscaled.glimmer_gb10_w4a16'
BLOCKSCALED = Path('gemm/blockscaled')
# (Logical K, N) -> signed control split-K. Keep its N64/4-warp mapping,
# K256 chunks, FP32 accumulation/split order, and BF16 output rounding.
SPLITS = {(6656, 8704): 1, (4096, 6656): 4}


def config(shape):
    return dict(mode='a16', a16_backend='tc_gemv', tile_m=ROWS, tile_n=64,
                tile_k=64, split_k=SPLITS[shape], mma_warps=4)


def _patch_attention(text):
    # Explicitly keep the signed control geometry even if a private export has
    # no tuning records. None of the other attention regimes are overridden.
    plans = {shape: config(shape) for shape in SPLITS}
    text = _replace(text, 'class PreparedAttention(torch.nn.Module):', f'''def _verify_projection(source, weight, output, *, mode, **kwargs):
    plans = {plans!r}
    if mode == "verify" and source.ndim == 2 and source.shape[0] == {ROWS}:
        options = plans.get((source.shape[1], output.shape[-1]))
        if options is not None and source.is_cuda and source.is_contiguous() and source.data_ptr() % 16 == 0:
            from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
            from b12x.gemm.blockscaled import BlockscaledConfig, NVFP4LinearWeight
            from hyperflare_recipes.components.linear import QuantizedProjection

            device = torch.cuda.get_device_properties(source.device)
            if ((device.major, device.minor, device.multi_processor_count) == (12, 1, 48)
                and isinstance(weight, NVFP4LinearWeight)
                and weight.in_features == weight.padded_in_features == source.shape[1]
                and weight.out_features == output.shape[-1]
                and not sm120_consumer_pdl_enabled(source.device, env_var="B12X_NVFP4_TC_GEMV_PDL")):
                plan = BlockscaledConfig(**options)
                return QuantizedProjection(source, weight, output, plan_override=plan.to_dict(), **kwargs)
    return prepare_projection(source, weight, output, **kwargs)


class PreparedAttention(torch.nn.Module):''')
    for name in ('projection', 'output_projection'):
        text = _replace(text, f'self.{name} = prepare_projection(', f'self.{name} = _verify_projection(')
    for buffer in ('projected', 'partial'):
        text = _replace(text, f'            scratch.{buffer},\n            session=session,',
                        f'            scratch.{buffer},\n            mode=mode,\n            session=session,')
    return text


def _dispatch_source():
    return f'''def _use_glimmer_gb10_w4a16(query, config, sm_count, capability):
    return (
        capability == (12, 1) and sm_count == 48
        and query.recipe == "nvfp4" and query.activation_mode == "a16"
        and query.source_activation == "identity" and query.source_contiguous and query.source_aligned
        and query.num_tokens == query.expected_m == {ROWS}
        and query.in_features == query.padded_in_features
        and config.mode == "a16" and config.a16_backend == "tc_gemv"
        and config.tile_m == {ROWS} and config.tile_n == 64 and config.tile_k == 64 and config.mma_warps == 4
        and config.split_k == {SPLITS!r}.get((query.in_features, query.out_features), 0)
    )


'''


def _patch_preparation(text):
    anchor = '@program_cache(scope="preparation", context_key=_packed_pdl_key)\ndef compile_packed('
    text = _replace(text, anchor, _dispatch_source() + anchor)
    anchor = '                    from ._nvfp4_tc_gemv import compile_nvfp4_tc_gemv\n'
    return _replace(text, anchor, '''                    if (
                        _use_glimmer_gb10_w4a16(query, config, sm_count, capability)
                        and not sm120_consumer_pdl_enabled(ordinal, env_var="B12X_NVFP4_TC_GEMV_PDL")
                    ):
                        from ._glimmer_gb10_w4a16 import compile_nvfp4_tc_gemv
                    else:
                        from ._nvfp4_tc_gemv import compile_nvfp4_tc_gemv
''')


def _activation_stage():
    # Each warp issues a full contiguous BF16 row (32 x 16B). Within each
    # contiguous 128B producer transaction, q sweeps all 8 bank quartets.
    # Each 128B consumer transaction reads four vectors per row from two rows:
    # for fixed q the XOR masks are precisely 0..7. No padding or extra storage.
    return '''@cute.jit
def _gb10_activation_offset(row: Int32, quad: Int32, q: Int32) -> Uint32:
    swizzle = q ^ (quad + (row & Int32(1)) * Int32(4))
    return Uint32(((row * Int32(4) + quad) * Int32(8) + swizzle) * Int32(16))


@cute.jit
def _gb10_copy_activation(stage_ptr: Uint32, x_base: Int64, x_row_stride_bytes: Int64,
                          tid: Int32, k_base: Int32):
    vec = tid % Int32(32)
    quad = vec // Int32(8)
    q = vec % Int32(8)
    for batch in cutlass.range_constexpr(4):
        row = tid // Int32(32) + Int32(4 * batch)
        offset = _gb10_activation_offset(row, quad, q)
        src = x_base + Int64(row) * x_row_stride_bytes + Int64(k_base + vec * Int32(8)) * Int64(2)
        _cp_async_cg_l2_256b(stage_ptr + offset, src)
    cute.arch.cp_async_commit_group()


'''


def _replace_section(text, start, end, replacement):
    if text.count(start) != 1 or text.count(end) != 1:
        raise RuntimeError('GB10 W4A16 async loop does not match pinned b12x')
    prefix, remainder = text.split(start)
    _, suffix = remainder.split(end)
    return prefix + replacement + end + suffix


def _patch_kernel(text):
    anchor = 'class NVFP4MultiRowTCGemvKernel:'
    text = _replace(text, anchor, _activation_stage() + 'class GlimmerGB10W4A16Kernel:')
    text = _replace(text, '    kernel = NVFP4MultiRowTCGemvKernel(', '    kernel = GlimmerGB10W4A16Kernel(')
    # Reuse stock's double-buffer scheduling and exact weight/accumulator code.
    # Unlike its default synchronous LDG + STS path, the next activation tile
    # goes directly into shared while the current tile executes BF16 MMA.
    text = _replace(text, '    resolved_pipeline_x = False if pipeline_x is None else bool(pipeline_x)', f'''    if (
        max_rows != {ROWS} or in_features != padded_k or n_per_cta != 64 or warps != 4
        or split_k != {SPLITS!r}.get((in_features, n), 0) or resolved_pdl
    ):
        raise ValueError("unsupported GB10 W4A16 kernel specialization")
    resolved_pipeline_x = True''')
    text = _replace_section(text, '            k_base0 = split_chunk_base * Int32(self.chunk_k)\n',
                            '            k_col0 = k_base0 + quad * Int32(self.chunk_k // 4)\n', '''            k_base0 = split_chunk_base * Int32(256)
            _gb10_copy_activation(x_smem_ptr, x_base, x_row_stride_bytes, Int32(tid), k_base0)

''')
    text = _replace_section(text, '                    next_k_base = (split_chunk_base + next_step) * Int32(self.chunk_k)\n',
                            '\n                for q in cutlass.range_constexpr(self.quarters):\n                    wa0, wa1, wa2, wa3 = _e2m1x8_scaled_to_bf16x2x4_sm120(\n                        pa_buf[q]', '''                    next_k_base = (split_chunk_base + next_step) * Int32(256)
                    _gb10_copy_activation(next_stage_ptr, x_base, x_row_stride_bytes, Int32(tid), next_k_base)
''')
    anchor = '''                            sm_off = Uint32(
                                ((Int32(q) * Int32(self.max_m) + xr) * Int32(4) + quad)
                                * Int32(16)
                            )
'''
    # The same original address is also used by the no-pipeline branch. Patch
    # only the async consumer; don't touch the unreachable reference branch.
    async_mma = '                        if next_step < Int32(self.chunks_per_warp):\n                            next_chunk ='
    epilogue = '                    cute.arch.cp_async_wait_group(0)\n'
    if text.count(async_mma) != 1 or text.count(epilogue) != 1:
        raise RuntimeError('GB10 W4A16 async MMA does not match pinned b12x')
    prefix, suffix = text.split(async_mma)
    consumer, rest = suffix.split(epilogue)
    consumer = _replace(consumer, anchor, '                            sm_off = _gb10_activation_offset(xr, quad, Int32(q))\n')
    text = prefix + async_mma + consumer + epilogue + rest
    # The pinned compiler traces local imports under the installed b12x root.
    # Explicitly hash staged content so future edits cannot hit a stale binary.
    source_hash = hashlib.sha256(text.encode()).hexdigest()
    return _replace(text, '"gemm.blockscaled.nvfp4_tc_gemv", 12, key',
                    f'{PROGRAM!r}, 1, (*key, {source_hash!r})')


def build(site: Path, stage: Path):
    """Stage the optional recipe and b12x compiler in an empty private directory."""
    recipes, staged_recipes = site / 'hyperflare_recipes', stage / 'hyperflare_recipes'
    single_user.build('solo', recipes, staged_recipes)
    attention = single_user.GLIMMER / 'attention.py'
    (staged_recipes / attention).write_text(_patch_attention((recipes / attention).read_text()))

    # Preserve b12x's FlashInfer compatibility aliases and all stock sibling
    # implementations. The same overlay is importable in spawned workers.
    source = site / 'flashinfer/experimental/b12x'
    target = stage / 'b12x'
    target.mkdir()
    shim = (site / 'b12x/__init__.py').read_text()
    (target / '__init__.py').write_text(_replace(shim, 'submodule_search_locations=[str(_root)]',
        'submodule_search_locations=[str(Path(__file__).resolve().parent), str(_root)]'))
    for package in (BLOCKSCALED.parent, BLOCKSCALED):
        original = source / package
        (target / package).mkdir()
        (target / package / '__init__.py').write_text((original / '__init__.py').read_text()
                                                     + f'\n__path__.append({str(original)!r})\n')
    source, target = source / BLOCKSCALED, target / BLOCKSCALED
    (target / '_preparation.py').write_text(_patch_preparation((source / '_preparation.py').read_text()))
    (target / '_glimmer_gb10_w4a16.py').write_text(_patch_kernel((source / '_nvfp4_tc_gemv.py').read_text()))
