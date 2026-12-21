# SPDX-License-Identifier: Apache-2.0
# Adapted from recipes/qualify/glimmer_text.py at bootstrap.RECIPES.
"""Offline target-only Glimmer logits probes with a checkpoint-native reference."""
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import bootstrap
from checkpoint import MODEL_ID, TARGET, verified_view
from prepare import configure
from receipts import write_receipt


MIN_COSINE = 0.99
EXECUTION_MODE = 'target_only_tp1_bf16_kv_uncompiled_forwards'


def launch(mode, receipt):
    exporter = bootstrap.TOOLS / 'exporter'
    python = exporter / 'venv/bin/python'
    if (not python.is_file() or not os.access(python, os.X_OK)
            or not (exporter / 'recipes/qualify/glimmer_text.py').is_file()):
        raise RuntimeError('numerical qualification requires the pinned project-local exporter; nothing installed')
    state = Path(os.environ['STATE_DIR'])
    if not state.is_absolute():
        raise ValueError('STATE_DIR must be absolute')
    from service import LaunchError, locked_state, owned_process
    cuda = os.getenv('CUDA_HOME') or '/usr/local/cuda'
    env = dict(HOME=str(state), PATH=f'{python.parent}:{cuda}/bin:/usr/bin:/bin', CUDA_HOME=cuda,
               HF_HOME=str(state / 'hf'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1', LC_ALL='C.UTF-8',
               HF_CACHE=os.environ['HF_CACHE'], STATE_DIR=str(state))
    command = [python, '-EBs', Path(__file__).resolve(), mode]
    if receipt:
        command.extend(('--receipt', receipt))
    try:
        with locked_state(state) as lock, owned_process(state / 'service.json') as active:
            if active:
                raise RuntimeError('run ./stop.sh first to stop the managed Flare service')
            status = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, pass_fds=(lock.fileno(),)).returncode
    except LaunchError as error:
        raise RuntimeError(str(error)) from None
    return status if status >= 0 else 128 - status


def reference(snapshot, tokens, positions, device):
    """Layer-streamed Transformers reference, projecting only the observed positions."""
    import torch
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerRMSNorm, MuseGlimmerTextDecoderLayer, MuseGlimmerTextRotaryEmbedding,
    )
    from ignition.preparation.checkpoint import inspect_indexed_checkpoint
    from hyperflare_recipes.reference.muse_spark import CheckpointReader
    from hyperflare_recipes.reference.qwen38_quant import (
        decode_nvfp4, nvfp4_linear_reference, read_nvfp4_projection, Nvfp4Projection,
    )

    reader = CheckpointReader(inspect_indexed_checkpoint(snapshot), device)
    cfg = MuseGlimmerConfig.from_dict(json.loads((snapshot / 'config.json').read_text())).text_config
    cfg._attn_implementation = 'eager'
    prefix = 'model.language_model'
    base = prefix + '.embed_tokens'
    scale = reader.read(base + '.weight_scale_2')
    rows = {}
    for token in dict.fromkeys(tokens):
        extent = slice(token, token + 1)
        rows[token] = decode_nvfp4(reader.read(base + '.weight', extent),
                                  reader.read(base + '.weight_scale', extent), scale).bfloat16()
    embeddings = torch.cat([rows[token] for token in tokens])[None]
    hidden = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(embeddings)
    pos = torch.arange(len(tokens), device=device)[None]
    rotary = MuseGlimmerTextRotaryEmbedding(cfg).to(device)(hidden, pos)
    kwargs = dict(config=cfg, inputs_embeds=hidden, attention_mask=None, past_key_values=None, position_ids=pos)
    masks = {'full_attention': create_causal_mask(**kwargs),
             'sliding_attention': create_sliding_window_causal_mask(**kwargs)}

    class Projection(torch.nn.Module):
        def __init__(self, name):
            super().__init__()
            self.data = read_nvfp4_projection(reader, name)

        def forward(self, values):
            return nvfp4_linear_reference(values, self.data).bfloat16()

    for i in range(cfg.num_hidden_layers):
        with torch.device('meta'):
            layer = MuseGlimmerTextDecoderLayer(cfg, i)
        root = f'{prefix}.layers.{i}'
        for path, module in list(layer.named_modules()):
            if isinstance(module, torch.nn.Linear):
                owner, _, key = path.rpartition('.')
                setattr(layer.get_submodule(owner), key, Projection(f'{root}.{path}'))
        reader.install(layer, root)
        hidden = layer.eval()(hidden, attention_mask=masks[cfg.layer_types[i]], position_ids=pos,
                              position_embeddings=rotary if cfg.layer_rope_theta[i] else None)
        del layer
        if i % 8 == 7:
            print('Reference layers', i + 1, file=sys.stderr, flush=True)
    norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight = torch.nn.Parameter(reader.read(prefix + '.norm.weight'), requires_grad=False)
    hidden = norm(hidden[0, [p - 1 for p in positions]])
    logits = []
    gain = reader.read('lm_head.weight_scale_2')
    for start in range(0, cfg.vocab_size, 4096):
        extent = slice(start, min(start + 4096, cfg.vocab_size))
        weights = Nvfp4Projection(reader.read('lm_head.weight', extent),
                                  reader.read('lm_head.weight_scale', extent), gain, None)
        values = nvfp4_linear_reference(hidden, weights).bfloat16() * cfg.output_multiplier
        logits.append((torch.tanh(values / cfg.final_logit_softcapping) * cfg.final_logit_softcapping).float().cpu())
    return dict(zip(positions, torch.cat(logits, dim=-1).unbind(0)))


def forward_plans(token_count, *, long):
    if long:
        return ('prefill4096', 0, token_count), (
            ('prefill2048', 0, 2048), ('prefill2048', 2048, token_count))
    return ('prefill128', 0, token_count), (('prefill128', 0, 1), *(
        ('decode2' if end % 2 == 0 else 'decode1', end - 1, end) for end in range(2, token_count + 1)))


def observe(model, tokens, single, steps):
    """Observe the last-position logit row for each real target-only forward."""
    import torch
    from ignition.components.sampling import RequestAdmission, RUNNING
    from hyperflare_recipes.recipes.muse_glimmer.config import PAGE_TOKENS

    if any(sig.kind == 'speculative' or sig.speculation_enabled is True for sig in model.signatures.values()):
        raise RuntimeError('unexpected speculative graph in target-only qualification')
    forwards = next(v for v in model.resources if isinstance(v, dict) and 'decode1' in v)
    buffers = model.buffers
    pool = forwards['decode1'].decoder.pool
    requests = forwards['decode1'].batch.requests

    def reset():
        pool.clear_for_preparation()
        requests.generation.zero_()
        requests.status.zero_()
        requests.error_code.zero_()
        requests.pending_token.fill_(-1)
        requests.admit(0, RequestAdmission(generation=1, seed=17, max_new_tokens=8192), tokens)
        for key in ('row_generations', 'request_state_rows', 'query_lengths', 'token_ids', 'frame_index',
                    'logprob_requested', 'logprob_token_id_counts'):
            buffers[key].zero_()
        buffers['row_slot_ids'].fill_(-1)
        buffers['row_slot_ids'][0] = 0
        buffers['row_generations'][0] = 1
        buffers['request_state_rows'][0, 0] = 1
        buffers['live_rows'].fill_(1)
        buffers['sample_enabled'].fill_(1)
        buffers['page_tables'].fill_(-1)
        n = (len(tokens) + PAGE_TOKENS - 1) // PAGE_TOKENS
        buffers['page_tables'][0, :n].copy_(torch.arange(n, device='cuda', dtype=torch.int32))

    def run(name, start, end):
        ids = tokens[start:end]
        buffers['query_lengths'][0] = len(ids)
        buffers['submission_sequence'].fill_(end)
        if name.startswith('prefill'):
            buffers['token_ids'][:len(ids)].copy_(torch.tensor(ids, device='cuda'))
        else:
            requests.pending_token[0] = ids[0]
        result = forwards[name].observe()
        torch.cuda.synchronize()
        if (result['target.token_ids'][:len(ids)].tolist() != ids
                or result['target.positions'][:len(ids)].tolist() != list(range(start, end))
                or int(requests.status[0]) != RUNNING or int(requests.consumed_tokens[0]) != end):
            raise RuntimeError(f'{name} did not consume expected target tokens at input positions {start + 1}–{end}')
        return result['target.logits'][0].float().cpu()

    reset()
    whole = run(*single)
    reset()
    observed = {}
    for i, (name, start, end) in enumerate(steps):
        # No pending output token may be sampled before the next prefill chunk.
        next_is_prefill = i + 1 < len(steps) and steps[i + 1][0].startswith('prefill')
        buffers['sample_enabled'].fill_(int(not next_is_prefill))
        observed[end] = run(name, start, end)
    return whole, observed


def compare_logits(name, position, candidate, baseline):
    import torch

    row = {'comparison': name, 'input_position_1_based': position, 'passed': False}
    if candidate.shape != baseline.shape or candidate.ndim != 1:
        return row | {'error': 'unexpected_logits_shape'}
    row['finite'] = bool(torch.isfinite(candidate).all() and torch.isfinite(baseline).all())
    if not row['finite']:
        return row
    delta = (candidate - baseline).abs()
    cosine = torch.nn.functional.cosine_similarity(candidate, baseline, dim=0).item()
    best = candidate.topk(2)
    truth = baseline.topk(2)
    row.update(candidate_top1=int(candidate.argmax()), baseline_top1=int(baseline.argmax()),
               candidate_top1_margin=(best.values[0] - best.values[1]).item(),
               baseline_top1_margin=(truth.values[0] - truth.values[1]).item(),
               cosine=cosine, mean_absolute_error=delta.mean().item(), max_absolute_error=delta.max().item())
    if not all(math.isfinite(row[key]) for key in ('cosine', 'mean_absolute_error', 'max_absolute_error',
                                                  'candidate_top1_margin', 'baseline_top1_margin')):
        return {'comparison': name, 'input_position_1_based': position, 'passed': False,
                'error': 'nonfinite_difference'}
    row['top1_match'] = row['candidate_top1'] == row['baseline_top1']
    row['passed'] = row['top1_match'] and cosine >= MIN_COSINE
    return row


def run_mode(snapshot, config, tokenizer, mode):
    import torch
    from hyperflare_recipes.recipes.muse_glimmer.bootstrap import prepare, PreparationConfig, RECIPE

    long = mode == 'long'
    tokens = tokenizer.encode('The capital of France is', add_special_tokens=False).ids
    if long:
        pattern = tokenizer.encode('A train travels from London to Paris. ', add_special_tokens=False).ids
        repeat = 4096 - len(tokens)
        tokens = (pattern * (repeat // len(pattern) + 1))[:repeat] + tokens
    single, steps = forward_plans(len(tokens), long=long)
    positions = tuple(end for _, _, end in steps)
    with torch.no_grad():
        expected = reference(snapshot, tokens, positions, torch.device('cuda'))
        torch.cuda.empty_cache()
        params = replace(RECIPE.parameters, speculation=None, max_concurrency=2, prefill_chunk=4096 if long else 128,
                         autotune_effort='off', compiled_forwards=False, compile_workers=2)
        opts = PreparationConfig(parameters=params, context=65536, snapshot_budget_bytes=256 << 20,
                                 kernel_cache=config.directory('kernel_cache'), headroom_bytes=10 << 30,
                                 kv_cache_dtype='bf16')
        with prepare(snapshot, opts) as model:
            whole, observed = observe(model, tokens, single, steps)
    step_path = 'chunked_prefill' if long else 'incremental_decode'
    final = len(tokens)
    differences = [compare_logits('single_prefill/reference', final, whole, expected[final]),
                   *(compare_logits(f'{step_path}/reference', i, observed[i], expected[i]) for i in positions),
                   compare_logits(f'single_prefill/{step_path}', final, whole, observed[final])]
    paths = {'single_prefill': (single,), step_path: steps}
    return {'mode': mode, 'execution_mode': EXECUTION_MODE, 'prompt_tokens': final,
            'reference_positions_1_based': list(positions), 'differences': differences,
            'observed_forwards': {path: [{'graph': graph, 'first_position_1_based': start + 1,
                                          'last_position_1_based': end} for graph, start, end in runs]
                                  for path, runs in paths.items()},
            'passed': all(row['passed'] for row in differences)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('short', 'long', 'both'))
    p.add_argument('--receipt', type=Path)
    args = p.parse_args(argv)
    if (Path(sys.prefix).resolve() != (bootstrap.TOOLS / 'exporter/venv').resolve()
            or os.getenv('HF_HUB_OFFLINE') != '1' or os.getenv('TRANSFORMERS_OFFLINE') != '1'):
        p.error('run scripts/qualify.sh --numerical to use the pinned offline exporter')
    state = Path(os.environ['STATE_DIR'])
    report = {'suite': 'glimmer-numerical-v1', 'requested_mode': args.mode, 'checkpoint': TARGET.repo,
              'checkpoint_revision': TARGET.revision, 'recipes_revision': bootstrap.RECIPES,
              'reference': 'transformers_eager_checkpoint_nvfp4', 'checkpoint_verified': False,
              'criteria': {'minimum_logit_cosine': MIN_COSINE, 'top1_agreement': 'all_observed_positions',
                           'require_finite': True}, 'runs': [], 'passed': False}
    # Ignition uses a separate hierarchy for typed preparation/configuration failures.
    stage = 'exporter_import'
    handled = (ImportError, OSError, RuntimeError, ValueError)
    try:
        from ignition.errors import FlareError

        handled += (FlareError,)
        stage = 'snapshot_verification'
        snapshot = state / MODEL_ID
        # This checks all hashes and rejects any view containing unpinned files.
        # The child environment sets offline mode before anything is imported.
        ignition = bootstrap.TOOLS / 'exporter/venv/bin/ignition'
        verified_view(TARGET, Path(os.environ['HF_CACHE']) / 'hub', snapshot, ignition)
        report['checkpoint_verified'] = True
        stage = 'exporter_gpu_initialization'
        configure(state)
        from ignition.cli.config import Configuration
        from ignition.cli import environment
        from ignition.planning import discover_gpus

        config = Configuration.load(state / 'glimmer.toml')
        gpu = next((gpu for gpu in discover_gpus() if gpu.index == 0 and gpu.capability == (12, 1)), None)
        if gpu is None:
            raise RuntimeError('GPU 0 must be the project SM121 device')
        environment.apply(config, (gpu,))
        import torch
        from tokenizers import Tokenizer

        report['cuda_compute_capability'] = list(torch.cuda.get_device_capability(0))
        tokenizer = Tokenizer.from_file(str(snapshot / 'tokenizer.json'))
        for mode in ('short', 'long') if args.mode == 'both' else (args.mode,):
            stage = mode
            print(f'Running {mode} numerical qualification on GPU 0 ({EXECUTION_MODE})', file=sys.stderr, flush=True)
            try:
                report['runs'].append(run_mode(snapshot, config, tokenizer, mode))
            except handled as error:
                report['runs'].append({'mode': mode, 'passed': False, 'error': type(error).__name__})
                print(f'numerical qualification ({stage}): {error}', file=sys.stderr)
            torch.cuda.empty_cache()
        report['passed'] = all(run['passed'] for run in report['runs'])
    except handled as error:
        report['error'] = {'stage': stage, 'type': type(error).__name__}
        print(f'numerical qualification ({stage}): {error}', file=sys.stderr)
    if args.receipt:
        write_receipt(args.receipt, report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
