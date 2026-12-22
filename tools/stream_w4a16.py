"""GB10 W4A16 overlay for DRAM-resident Glimmer attention weights."""
import hashlib
from pathlib import Path

import gb10_w4a16 as gb10
from single_user import _replace


INPUTS = ('stream_w4a16.py', 'single_user.py', *gb10.INPUTS)
ROWS, SPLITS, config = gb10.ROWS, gb10.SPLITS, gb10.config
PROGRAM = 'gemm.blockscaled.glimmer_gb10_stream_w4a16'


def _patch_kernel(text):
    text = _replace(text, 'class GlimmerGB10W4A16Kernel:', 'class GlimmerGB10StreamW4A16Kernel:')
    text = _replace(text, 'kernel = GlimmerGB10W4A16Kernel(', 'kernel = GlimmerGB10StreamW4A16Kernel(')
    # Weight sectors have no reuse in a projection. Bypass L1 and place them
    # in L2's evict-first class for both shapes; stock does that only for large
    # matrices, without bypassing L1. Leave the traced scale loads L1-cacheable.
    text = _replace(text, 'ld.global.L2::evict_first.v8.b32',
                    'ld.global.cg.L2::evict_first.v8.b32')
    text = _replace(text, 'ld.global.L2::cache_hint.v4.u32',
                    'ld.global.cg.L2::cache_hint.v4.u32')
    anchor = '@cute.jit\ndef _load_weight_chunk('
    text = _replace(text, anchor, '''@cute.jit
def _stream_load_weight(addr: Int64, aligned: cutlass.Boolean, policy: Uint64):
    p0 = Uint32(0)
    p1 = Uint32(0)
    p2 = Uint32(0)
    p3 = Uint32(0)
    p4 = Uint32(0)
    p5 = Uint32(0)
    p6 = Uint32(0)
    p7 = Uint32(0)
    if aligned:
        p0, p1, p2, p3, p4, p5, p6, p7 = _ld_global_evict_v8_u32(addr)
    else:
        p0, p1, p2, p3 = _ld_global_evict_v4_u32(addr, policy)
        p4, p5, p6, p7 = _ld_global_evict_v4_u32(addr + Int64(16), policy)
    return (p0, p1, p2, p3, p4, p5, p6, p7)


''' + anchor)
    # Each producer warp already copies an entire contiguous 512-byte row of
    # the tile. No extra L2 prefetch is needed to get its neighboring sectors.
    text = text.replace('_cp_async_cg_l2_256b', '_cp_async_cg')
    text = _replace(text, 'cp.async.cg.shared.global.L2::256B [$0], [$1], 16;',
                    'cp.async.cg.shared.global [$0], [$1], 16;')
    prologue = '            k_col0 = k_base0 + quad * Int32(self.chunk_k // 4)\n'
    scale_load = '''            sa0 = _load_scale_chunk(
                s_base, row_a, g0_0, self.k_blocks4, self.chunk_k, self.use_pdl
'''
    text = gb10._replace_section(text, prologue, scale_load, '''            aligned = (w_base & Int64(31)) == Int64(0)
            policy = create_l2_evict_first_policy()
            w_a = w_base + row_a_off
            w_b = w_base + row_b_off
            w_off = Int64(split_chunk_base * Int32(128) + quad * Int32(32))
            g0_0 = split_chunk_base * Int32(16) + quad * Int32(4)
            pa0 = _stream_load_weight(w_a + w_off, aligned, policy)
            pb0 = _stream_load_weight(w_b + w_off, aligned, policy)
''')
    loop = '''                chunk = split_chunk_base + step
                k_col = chunk * Int32(self.chunk_k) + quad * Int32(self.chunk_k // 4)
                next_step = step + Int32(1)
'''
    text = _replace(text, loop, '''                next_step = step + Int32(1)
                next_chunk = split_chunk_base + next_step
                next_w_off = Int64(next_chunk * Int32(128) + quad * Int32(32))
                next_g0 = next_chunk * Int32(16) + quad * Int32(4)
''')
    # Start A's next reads four MMA quarters earlier. Its low half is already
    # consumed at q=3, so only the upper half needs extra registers until q=7.
    anchor = '            # Prologue: async-load x[0]'
    text = _replace(text, anchor, '''            pa_high = cute.make_rmem_tensor((4,), Uint32)
            sa_high = cute.make_rmem_tensor((2,), Uint32)

''' + anchor)
    start = '''                    if cutlass.const_expr(self.in_features < self.k):
                        k_q = k_col + Int32(q * 8)
'''
    end = '''                    for mt_local in cutlass.range_constexpr(self.m_tiles_per_warp):
                        mt = (
'''
    anchor = '            for step in cutlass.range(self.chunks_per_warp, unroll=1):\n'
    # The synchronous kernel has an identical consumer; replace only the
    # async body selected by our compiler.
    prefix, first, remainder = text.partition(anchor)
    body, second, tail = remainder.partition(anchor)
    if not (first and second):
        raise RuntimeError('GB10 stream pipeline does not match the pinned loop')
    body = gb10._replace_section(body, start, end, '''                    if cutlass.const_expr(q == 3):
                        if next_step < Int32(self.chunks_per_warp):
                            pa_next = _stream_load_weight(w_a + next_w_off, aligned, policy)
                            sa_next = _load_scale_chunk(s_base, row_a, next_g0, self.k_blocks4, 256)
                            for qi in cutlass.range_constexpr(4):
                                pa_buf[qi] = pa_next[qi]
                                pa_high[qi] = pa_next[qi + 4]
                            for si in cutlass.range_constexpr(2):
                                sa_buf[si] = sa_next[si]
                                sa_high[si] = sa_next[si + 2]
                    if cutlass.const_expr(q == 7):
                        if next_step < Int32(self.chunks_per_warp):
                            pb_next = _stream_load_weight(w_b + next_w_off, aligned, policy)
                            sb_next = _load_scale_chunk(s_base, row_b, next_g0, self.k_blocks4, 256)
                            for qi in cutlass.range_constexpr(4):
                                pa_buf[qi + 4] = pa_high[qi]
                            for qi in cutlass.range_constexpr(8):
                                pb_buf[qi] = pb_next[qi]
                            for si in cutlass.range_constexpr(2):
                                sa_buf[si + 2] = sa_high[si]
                            for si in cutlass.range_constexpr(4):
                                sb_buf[si] = sb_next[si]
''')
    text = prefix + first + body + second + tail
    # Re-key the final staged module, not just the inherited W4A16 baseline.
    anchor = f'{gb10.PROGRAM!r}, 1, (*key, '
    if text.count(anchor) != 1:
        raise RuntimeError('GB10 stream compiler does not match the W4A16 overlay')
    prefix, suffix = text.split(anchor)
    _, tail = suffix.split(')', 1)
    source_hash = hashlib.sha256(text.encode()).hexdigest()
    return f'{prefix}{PROGRAM!r}, 1, (*key, {source_hash!r}){tail}'


def build(site: Path, stage: Path):
    """Stage the exact attention dispatch and a separately keyed CuTe worker."""
    gb10.build(site, stage)
    blockscaled = stage / 'b12x' / gb10.BLOCKSCALED
    kernel = blockscaled / '_glimmer_gb10_w4a16.py'
    kernel.write_text(_patch_kernel(kernel.read_text()))
    kernel.rename(blockscaled / '_glimmer_gb10_stream_w4a16.py')
    preparation = blockscaled / '_preparation.py'
    preparation.write_text(_replace(preparation.read_text(), 'from ._glimmer_gb10_w4a16 import',
                                    'from ._glimmer_gb10_stream_w4a16 import'))
