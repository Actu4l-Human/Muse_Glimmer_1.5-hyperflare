"""Collect and summarize Nsight Systems node traces of signed Glimmer cores."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
import os
from pathlib import Path
import signal
import sqlite3
from statistics import mean, median
import subprocess
import sys

import matrix
from profiles import PROFILES
from receipts import write_receipt
import service


# Boundaries in the pinned, single-request sparse DFlash2 pipeline. These are
# elapsed regions around the kernels, not time attributed solely to their names.
WALK = '_fused_selector_draft_walk'
TARGET = '_topk_target_stage1'
COMMIT = '_fused_speculative_commit_kernel'
# b12x NVFP4MultiRowTCGemvKernel launches ceil(output_width / n_per_cta)
# blocks. Both Glimmer heads have 202,048 outputs; other projections do not.
VOCABULARY_GRIDS = frozenset((202048 + tile - 1) // tile for tile in (16, 32, 64, 128))


def region(name, grid_x):
    if 'GlimmerGB10StreamW4A16Kernel' in name:
        return 'stream_w4a16'
    if 'GlimmerGB10W4A16Kernel' in name:
        return 'gb10_w4a16'
    if 'GlimmerScaleLayoutDenseGemmKernel' in name:
        return 'scale_layout'
    if 'GlimmerMlpPipelineDenseGemmKernel' in name:
        return 'mlp_pipeline'
    if 'GlimmerK512DenseGemmKernel' in name:
        return 'compact_k512'
    if 'DenseGemmKernel' in name:
        return 'dense_gemm'
    if 'NVFP4MultiRow' in name:
        return 'vocabulary_gemv' if grid_x in VOCABULARY_GRIDS else 'nvfp4_multirow'
    if 'PagedDecode' in name:
        return 'paged_decode'
    if 'PagedKVWrite' in name:
        return 'paged_kv_write'
    if name in ('_tree_attention', '_merge_tree_partials'):
        return 'tree_attention'
    if name in ('_verify_norm_rope_stage', '_verify_norm_paged_write'):
        return 'fused_attention_kv'
    if name in ('_plan', '_route'):
        return 'tree_sampling'
    if name == '_stage_pair':
        return 'live_window'
    if 'window_stage' in name:
        return 'window_stage'
    if name == '_qk_norm_rope_kernel':
        return 'qk_norm_rope'
    if name == '_centered_norm_residual_kernel':
        return 'centered_norm_residual'
    if 'rsqrt' in name:
        return 'norm_fusions'
    if name.startswith('triton_poi_fused_add_arange_as_strided_') and '_index_' in name:
        return 'indexed_fusions'
    if name == 'reduce_kernel':
        return 'reductions'
    if 'silu' in name or 'swiglu' in name:
        return 'activation_fusions'
    if name == '_quantize':
        return 'packing'
    return 'other'


def launch(nodes):
    markers = {row[3]: row[1:3] for row in nodes if row[3] in (WALK, TARGET, COMMIT)}
    if WALK not in markers:
        return None
    if len(markers) != 3:
        raise ValueError('incomplete selector/target/commit trace')
    start = nodes[0][1]
    end = start
    gaps = 0
    groups = Counter()
    for row in nodes:
        _, a, b, name, grid_x = row[:5]
        gaps += max(0, a - end)
        end = max(end, b)
        groups[region(name, grid_x)] += b - a
    proposal, target, commit = markers[WALK][1], markers[TARGET][0], markers[COMMIT][1]
    if not start < proposal < target < commit <= end:
        raise ValueError('unexpected speculative kernel ordering')
    return dict(span=end - start, proposal=proposal - start, target=target - proposal,
                verification=commit - target, tail=end - commit, no_kernel=gaps, **groups)


def projection_grids(nodes):
    # The draft and target can share shape and kernel. The selector walk and
    # target softmax delimit the two stages; exclude post-commit projections.
    phase = 'draft'
    totals = defaultdict(list)
    for _, start, end, name, x, y, z in nodes:
        if name == WALK:
            phase = 'target'
        if name == TARGET:
            break
        kernel = region(name, x)
        if kernel in ('nvfp4_multirow', 'vocabulary_gemv', 'stream_w4a16', 'gb10_w4a16',
                      'dense_gemm', 'compact_k512', 'mlp_pipeline', 'scale_layout'):
            totals[phase, kernel, x, y, z].append(end - start)
    return {(*key, len(times)): sum(times) for key, times in totals.items()}


def summarize(db):
    # Correlation IDs are process-local, and graph IDs can vary across launches of Flare.
    sql = '''SELECT globalPid, contextId, correlationId, graphNodeId, start, end, s.value, gridX, gridY, gridZ
             FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
             WHERE graphNodeId != 0 ORDER BY globalPid,contextId,correlationId,start'''
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_KERNEL'").fetchone():
        raise ValueError('missing CUDA kernel activity; use scripts/profile.sh for node-level tracing')
    graphs = defaultdict(list)
    grids = defaultdict(lambda: defaultdict(list))
    counts = {}
    for (pid, context, _), items in groupby(db.execute(sql), key=lambda row: row[:3]):
        nodes = [row[3:] for row in items]
        values = launch(nodes)
        if values:
            key = pid, context, min(row[0] for row in nodes), len(nodes)
            if key not in counts:
                counts[key] = Counter(region(row[3], row[4]) for row in nodes)
            for grid, ns in projection_grids(nodes).items():
                grids[key][grid].append(ns)
            graphs[key].append(values)
    if not graphs:
        raise ValueError('no speculative node activity; use --trace=cuda --cuda-graph-trace=node')
    result = []
    for key, runs in sorted(graphs.items(), key=lambda pair: -len(pair[1])):
        _, _, node, size = key
        keys = set().union(*(run.keys() for run in runs))
        result.append(dict(first_node_id=node, kernels_per_launch=size, launches=len(runs),
                           kernel_counts=counts[key],
                           projection_grids=[dict(phase=phase, kernel=kernel, grid=[x, y, z], count=count,
                                                  launches=len(samples), median_sum_us=median(samples) / 1000)
                                             for (phase, kernel, x, y, z, count), samples in grids[key].items()],
                           median_span_ms=median(row['span'] for row in runs) / 1e6,
                           mean_ms={key: mean(row.get(key, 0) for row in runs) / 1e6 for key in keys}))
    return result


def collect(directory, profile):
    state = Path(os.environ['STATE_DIR'])
    plan = service.options('start', ['--profile', profile])
    if (plan.auto or not plan.managed or plan.host != '127.0.0.1' or plan.core or plan.key_file
            or plan.parallel != 1 or plan.disk != '0' or plan.memory != '0' or not plan.profile.drafts):
        raise ValueError('run scripts/profile.sh with a prebuilt speculative profile')
    # Only the instrumented Flare process needs the profiler injection. All
    # ordinary service starts still use the original filtered environment.
    with service.locked_state(state) as lock, matrix.session(plan, state, lock, trace=True):
        subprocess.run([sys.executable, '-EBs', str(Path(__file__).with_name('benchmark.py')),
                        '--clients', '1', '--tokens', '32', '--reps', '1', '--seed', '9187',
                        '--receipt', str(directory / 'instrumented.json')],
                       env=dict(os.environ, FLARE_PROFILE=profile), check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('collect', 'summarize'))
    p.add_argument('directory', type=Path)
    p.add_argument('--profile', choices=PROFILES, default='control')
    args = p.parse_args()
    if args.action == 'collect':
        collect(args.directory, args.profile)
        return
    path = args.directory / 'trace.sqlite'
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        graphs = summarize(db)
    except ValueError as error:
        sys.exit(f'Nsight: {error}')
    finally:
        db.close()
    run = json.loads((args.directory / 'instrumented.json').read_text())
    write_receipt(args.directory / 'graphs.json', dict(graphs=graphs, includes_startup_and_warmup=True,
                                                        requested_profile=run['requested_profile'], settings=run['settings']))
    for row in graphs:
        print(f"{row['launches']} launches × {row['kernels_per_launch']} kernels: "
              f"{row['median_span_ms']:.3f} ms median")


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    main()
