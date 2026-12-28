"""Compare signed-control and specialized M16 projections, with streaming layer rotation for stream."""
import argparse
import os
from pathlib import Path
import random
from statistics import median
import sys

import glimmer_stack as bootstrap
from glimmer_checkpoint import MODEL_ID, TARGET, verified_view
import gb10_projection as gb10
from gpu_diagnostic import gpu_config
from glimmer_receipts import write_receipt
from study_service import locked_state, service


def capture(weight, source, occupancy):
    import torch
    from b12x.gemm import blockscaled
    from b12x.preparation import prepare_default, PreparedCall

    shape = (weight.in_features, weight.out_features)
    options = gb10.config(shape, occupancy)
    out = source.new_empty((16, shape[1]))
    scale = weight.activation_global_scale
    query = blockscaled.query_from_call(source, weight, out=out, activation_mode='quantized',
                                       expected_m=16, activation_global_scale=scale)
    config = blockscaled.BlockscaledConfig(mode='quantized', dense_config=options)
    plan = blockscaled.plan(query, override=config)
    values, scales, gain, _ = blockscaled.weight_parts(weight)

    def prepare(state):
        return PreparedCall(run=lambda: state.run(source, values, scales, gain, out=out, activation_scale=scale))

    prepared = prepare_default(plan.request(name='glimmer.mlp', prepare_call=prepare))
    if plan.selection.config != config:
        raise RuntimeError('b12x did not bind the requested tactic')
    run = prepare(prepared.state).run
    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Retain graph inputs and plan-owned packed activation workspace for all replays.
    return graph, out, plan


def race(weight, seed):
    import torch
    rng = torch.Generator(device='cuda').manual_seed(seed)
    source = torch.randn((16, weight.in_features), dtype=torch.bfloat16, device='cuda', generator=rng)
    candidates = {str(i or 'control'): capture(weight, source, i) for i in (None, 1, 2, 3, 4)}
    torch.cuda.synchronize()
    errors = {key: 0 for key in candidates}
    for magnitude in (.03125, 1., 4.):
        source.normal_(generator=rng).mul_(magnitude)
        for graph, _, _ in candidates.values():
            graph.replay()
        reference = candidates['control'][1]
        if not torch.isfinite(reference).all() or not reference.count_nonzero():
            raise RuntimeError('nonfinite or degenerate control projection')
        for key, (_, out, _) in candidates.items():
            errors[key] += int((out.view(torch.int16) != reference.view(torch.int16)).sum())
    # Each weight alone exceeds L2. Evict the tail before every sample too, outside the events.
    flush = torch.empty(128 << 20, device='cuda', dtype=torch.uint8)
    order = list(candidates)
    shuffle = random.Random(seed)
    samples = {key: [] for key in candidates}
    for rep in range(25):
        shuffle.shuffle(order)
        for key in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            flush.zero_()
            start.record()
            candidates[key][0].replay()
            end.record()
            if rep >= 4:
                samples[key].append((start, end))
    torch.cuda.synchronize()
    report = {}
    for key, pairs in samples.items():
        times = [start.elapsed_time(end) * 1000 for start, end in pairs]
        report[key] = dict(median_us=median(times), times_us=times, different_bf16=errors[key])
        print(f'K={weight.in_features} N={weight.out_features} {key}: {median(times):.2f} us, '
              f'{errors[key]} mismatched BF16 values', flush=True)
    return report


def study(snapshot):
    import torch
    from b12x._lib.dense_gemm import preparation
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.recipes.muse_glimmer.weights import GlimmerLoader, ModelConfig, PREFIX
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    if preparation.__file__ is None or '.diagnostic-' not in preparation.__file__:
        raise RuntimeError('private b12x projection overlay was not imported')
    manifest = inspect_indexed_checkpoint(snapshot)
    model = ModelConfig.load(manifest.metadata_path)
    with torch.inference_mode(), GlimmerLoader(manifest, torch.device('cuda', 0),
                                               prefixes=(PREFIX + '.', 'lm_head.')) as loader:
        layer = loader.load_layer(0, model, TensorParallelShard(0, 1))
        results = {name: race(weight, seed) for seed, (name, weight) in enumerate(
            (('gate_up', layer.mlp_gate_up), ('down', layer.mlp_down)), 9187)}
        if 'b12x._lib.dense_gemm.glimmer_compile' not in sys.modules:
            raise RuntimeError('no projection reached the compact K512 compiler')
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', required=True, type=Path)
    mlp_profiles = ('mlp-pipeline', 'scale-layout')
    parser.add_argument('--profile', choices=('projection', 'w4a16', 'stream', *mlp_profiles), default='projection')
    args = parser.parse_args()
    if os.environ.get('HF_HUB_OFFLINE') != '1':
        parser.error('use model/scripts/projections.sh for managed offline execution')
    state = Path(os.environ['STATE_DIR'])
    with locked_state(state), service.owned_process(state / 'service.json') as active:
        if active:
            parser.error('stop the managed service first')
        snapshot = state / MODEL_ID
        verified_view(TARGET, Path(os.environ['HF_CACHE']) / 'hub', snapshot, bootstrap.EXPORTER / 'venv/bin/ignition')
        with gpu_config(state, args.profile):
            if args.profile in mlp_profiles:
                if args.profile == 'scale-layout':
                    import scale_layout as mlp
                else:
                    import mlp_pipeline as mlp
                results = mlp.study(snapshot)
                passed = results['passed']
            elif args.profile in ('w4a16', 'stream'):
                import gb10_w4a16_study
                results = gb10_w4a16_study.study(snapshot, profile=args.profile)
                passed = all(row['passed'] for group in results.values() for row in group.values())
            else:
                results = study(snapshot)
                passed = not any(row['different_bf16'] for group in results.values() for row in group.values())
    report = dict(target=TARGET.revision, recipes=bootstrap.RECIPES, rows=16,
                  profile=args.profile, passed=passed, measurements=results)
    if args.profile not in mlp_profiles:
        report['layer'] = 0
    write_receipt(args.receipt, report)
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
