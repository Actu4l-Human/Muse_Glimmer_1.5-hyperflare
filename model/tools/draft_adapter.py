"""Fit a foldable update to Glimmer DFlash2's BF16 selector hidden projection."""
from __future__ import annotations

from array import array
import base64
import binascii
import json
import math
import os
from pathlib import Path
import stat
import sys
from typing import NamedTuple, TYPE_CHECKING

from glimmer_stack import RECIPES
from glimmer_checkpoint import ASSISTANT, TARGET
from distillation import ANSWER_WEIGHT, adapter_recipe, filtered

if TYPE_CHECKING:
    from torch import Tensor


SCHEMA = 'glimmer-dflash2-hidden-projection-low-rank-v1'
HIDDEN = 6656
WIDTH = 256
SHORTLIST = 16
BLOCK = 128
RANK = 4
FIXED_POINT = 1 << 16
MAX_COEFFICIENT = FIXED_POINT // 8
MAX_FACTOR = MAX_COEFFICIENT / FIXED_POINT
SEED = 43317
BATCH = 128
EPOCHS = 8
LEARNING_RATE = .001
FACTOR_L2 = 2.
FEATURE_L2 = .05
MAX_MEAN_Q_TV = .0002
MAX_POSITION_Q_TV = .06
MAX_FEATURE_RELATIVE_RMSE = .002


class Positions(NamedTuple):
    hidden: Tensor
    features: Tensor
    predecessor: Tensor
    successors: Tensor
    unary: Tensor
    target: Tensor
    proposal: Tensor
    answer: Tensor

    def take(self, index):
        return Positions(*(value[index] for value in self))


class Examples:
    """Copy reached rows out of the forward; do not retain the model's weight pools."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.prompt_ends = []
        self.projection = self.data = None

    def record(self, weights, hidden, features, previous, unary, ids, target, proposal):
        import torch

        n = len(hidden)
        end = self.size + n
        base = weights['projection']
        if n == 0 or end > self.capacity:
            raise ValueError('hidden adapter observations exceed the position limit or have no reached decisions')
        if (base.shape != (WIDTH, HIDDEN) or hidden.shape != (n, HIDDEN) or features.shape != (n, WIDTH)
                or previous.shape != (n,) or previous.dtype != torch.long or ids.dtype != torch.long
                or any(x.dtype != torch.bfloat16 for x in (base, hidden, features))
                or any(x.shape != (n, SHORTLIST) for x in (unary, ids, target, proposal))
                or any(x.dtype != torch.float32 for x in (unary, target, proposal))):
            raise ValueError('invalid shapes or dtypes for pinned hidden selector observations')
        with torch.no_grad():
            if self.data is None:
                self.projection = base.detach().clone()
                self.data = Positions(hidden.new_empty((self.capacity, HIDDEN)),
                                      features.new_empty((self.capacity, WIDTH)),
                                      features.new_empty((self.capacity, WIDTH)),
                                      features.new_empty((self.capacity, SHORTLIST, WIDTH)),
                                      *(x.new_empty((self.capacity, SHORTLIST)) for x in (unary, target, proposal)),
                                      hidden.new_empty((self.capacity,), dtype=torch.bool))
            rows = self.data.take(slice(self.size, end))
            rows.hidden.copy_(hidden)
            rows.features.copy_(features)
            torch.index_select(weights['predecessor'], 0, previous, out=rows.predecessor)
            torch.index_select(weights['successor'], 0, ids.flatten(), out=rows.successors.flatten(0, 1))
            rows.unary.copy_(unary)
            rows.target.copy_(target)
            rows.proposal.copy_(proposal)
        self.size = end

    def finish_prompt(self, answer_positions):
        import torch

        start = self.prompt_ends[-1] if self.prompt_ends else 0
        if self.size == start or len(answer_positions) != self.size - start:
            raise ValueError('visible-answer flags must cover the complete prompt')
        self.data.answer[start:self.size] = torch.as_tensor(answer_positions, device=self.data.answer.device)
        self.prompt_ends.append(self.size)

    def split(self, train_prompts):
        if not 0 < train_prompts < len(self.prompt_ends) or self.prompt_ends[-1] != self.size:
            raise ValueError('hidden adaptation requires two nonempty splits of completed prompts')
        boundary = self.prompt_ends[train_prompts - 1]
        return self.data.take(slice(0, boundary)), self.data.take(slice(boundary, self.size))


def _round_bf16(value):
    import torch

    rounded = value.to(torch.bfloat16).float()
    return rounded.detach() + (value - value.detach()) if value.requires_grad else rounded


def _linear(hidden, weight):
    from torch.nn.functional import linear

    return linear(hidden.float(), weight)


def _scores(predecessor, successors, unary, features):
    coded = _round_bf16(predecessor * features)
    # Match the pinned fused walk: accumulate each 128-channel block, then
    # round the correction to BF16 before adding the FP32 head shortlist logit.
    blocks = (successors * coded[:, None]).unflatten(-1, (-1, BLOCK)).sum(-1)
    return unary + _round_bf16(blocks.sum(-1))


def _fold(base, left, right):
    return base.float().addmm_(left, right).to(base.dtype)


def _overlap(q, target):
    return q.minimum(target).sum(-1)


def _report(overlap, answer):
    answer_overlap = overlap[answer]
    extra = ANSWER_WEIGHT - 1
    return dict(overlap=overlap.mean().item(), answer_overlap=answer_overlap.mean().item(),
                answer_weighted_overlap=((overlap.sum() + extra * answer_overlap.sum())
                                         / (len(overlap) + extra * len(answer_overlap))).item())


def _evaluate(weight, data, *, replay=False, projected=None):
    """Use the actual folded BF16 matrix for checkpoint selection, not the training surrogate."""
    import torch

    overlap = data.target.new_empty(len(data.hidden))
    if replay:
        variation = torch.empty_like(overlap)
        error, energy = overlap.new_zeros((2,))
    weight = weight.float()
    for start in range(0, len(overlap), BATCH):
        window = slice(start, start + BATCH)
        rows = data.take(window)
        raw = _linear(rows.hidden, weight)
        if projected is not None:
            projected[window].copy_(raw)
        features = _round_bf16(raw)
        q = filtered(_scores(rows.predecessor, rows.successors, rows.unary, features))
        overlap[window] = _overlap(q, rows.target)
        if replay:
            variation[window] = (q - rows.proposal).abs().sum(-1) * .5
            error.add_((features - rows.features).square().sum())
            energy.add_(rows.features.float().square().sum())
    metrics = _report(overlap, data.answer)
    if replay:
        metrics.update(mean_total_variation_from_captured_proposal=variation.mean().item(),
                       max_total_variation_from_captured_proposal=variation.amax().item(),
                       relative_feature_rmse=(error / energy.clamp_min(1e-12)).sqrt().item())
    return metrics


def _baseline(base, data, name, prompts, projected):
    labeled = data.target.sum(-1)
    if (not data.answer.any() or not (labeled > 0).any()
            or not ((data.target >= 0) & (data.target <= 1)).all() or not (labeled <= 1.0001).all()
            or not ((data.proposal >= 0) & (data.proposal <= 1)).all()
            or not ((data.proposal.sum(-1) - 1.).abs() <= .0001).all()):
        raise ValueError(f'{name} needs valid proposal probabilities, target mass and visible-answer positions')
    replay = _evaluate(base, data, replay=True, projected=projected)
    mean = replay['mean_total_variation_from_captured_proposal']
    maximum = replay['max_total_variation_from_captured_proposal']
    features = replay['relative_feature_rmse']
    if not (mean <= MAX_MEAN_Q_TV and maximum <= MAX_POSITION_Q_TV and features <= MAX_FEATURE_RELATIVE_RMSE):
        raise ValueError(f'{name} hidden selector replay disagrees with captured proposal or features '
                         f'(mean q TV {mean:.6g}, max q TV {maximum:.6g}, relative feature RMSE {features:.6g})')
    return dict(prompts=prompts, positions=len(data.hidden), answer_positions=int(data.answer.sum()),
                positions_with_target_mass=int((labeled > 0).sum()),
                base=_report(_overlap(data.proposal, data.target), data.answer), base_replay=replay)


def _quantize(tensor):
    import torch

    return (tensor * FIXED_POINT).round_().to(torch.int16)


def _serialize(factors):
    import torch

    values = torch.cat([_quantize(factor).flatten() for factor in factors]).cpu().tolist()
    packed = array('h', values)
    if sys.byteorder != 'little':
        packed.byteswap()
    return dict(schema=SCHEMA, target=TARGET.revision, assistant=ASSISTANT.revision, recipes=RECIPES,
                hidden_width=HIDDEN, selector_width=WIDTH, rank=RANK,
                factors_i16le=base64.b64encode(packed).decode('ascii'))


def fit(examples, train_prompts):
    """Train rank-four residuals on one prompt split and select a folded BF16 challenger on the other."""
    import torch

    train, validation = examples.split(train_prompts)
    base = examples.projection
    metrics = dict(seed=SEED, rank=RANK, hidden_width=HIDDEN, selector_width=WIDTH,
                   parameters=RANK * (HIDDEN + WIDTH), max_epochs=EPOCHS, batch_positions=BATCH,
                   answer_weight=ANSWER_WEIGHT, learning_rate=LEARNING_RATE, factor_l2=FACTOR_L2,
                   feature_l2=FEATURE_L2)
    projected = train.features.new_empty(train.features.shape, dtype=torch.float32)
    with torch.no_grad():
        metrics['training'] = _baseline(base, train, 'training', train_prompts, projected)
        metrics['validation'] = _baseline(base, validation, 'validation', len(examples.prompt_ends) - train_prompts, None)

    rng = torch.Generator(device=base.device).manual_seed(SEED)
    left = projected.new_zeros((WIDTH, RANK), requires_grad=True)
    right = (torch.randn((RANK, HIDDEN), dtype=torch.float32, device=base.device, generator=rng)
             * (.4 / math.sqrt(HIDDEN))).clamp_(-MAX_FACTOR, MAX_FACTOR).requires_grad_()
    optimizer = torch.optim.Adam((left, right), lr=LEARNING_RATE)
    best_score, best, best_epoch = -1., None, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        for indices in torch.randperm(len(projected), device=base.device, generator=rng).split(BATCH):
            labels = train.target[indices] * torch.where(train.answer[indices], ANSWER_WEIGHT, 1.)[:, None]
            residual = _linear(_linear(train.hidden[indices], right), left)
            features = _round_bf16(projected[indices] + residual)
            logits = _scores(train.predecessor[indices], train.successors[indices], train.unary[indices], features)
            loss = -(labels * logits.log_softmax(-1)).sum() / labels.sum().clamp_min(1e-6)
            loss = loss + FACTOR_L2 * (left.square().mean() + right.square().mean()) + FEATURE_L2 * residual.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for factor in (left, right):
                    factor.clamp_(-MAX_FACTOR, MAX_FACTOR)
        with torch.no_grad():
            if not (left.isfinite().all() & right.isfinite().all()):
                raise ValueError('hidden adapter training produced nonfinite factors')
            # Round the factors to their on-disk precision before folding to BF16.
            factors = tuple(_quantize(x).float().div_(FIXED_POINT) for x in (left, right))
            folded = _fold(base, *factors)
            candidate = _evaluate(folded, validation)
            changed = int((folded != base).sum())
        score = candidate['answer_weighted_overlap']
        if not 0. <= score <= 1.0001:
            raise ValueError('nonfinite or invalid hidden adapter validation overlap')
        history.append(dict(epoch=epoch, changed_weight_values=changed, **candidate))
        if changed and score > best_score:
            best_score, best, best_epoch = score, factors, epoch
    if best is None:
        raise ValueError('training did not change any folded BF16 projection weights')
    with torch.no_grad():
        metrics['training']['selected'] = _evaluate(_fold(base, *best), train)
    metrics['validation']['selected'] = history[best_epoch - 1]
    # Compare both matrices under identical replay arithmetic, not live vs replay.
    metrics['validation']['improved_over_base'] = best_score > metrics['validation']['base_replay']['answer_weighted_overlap']
    metrics['validation']['by_epoch'] = history
    return _serialize(best), metrics


def _read_adapter(path):
    def distinct(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate hidden adapter key')
        return result

    # Bounded even for special files or concurrently growing input. Do not
    # import Torch or execute anything in an adapter during export validation.
    factor_bytes = 2 * RANK * (HIDDEN + WIDTH)
    encoded_size = 4 * ((factor_bytes + 2) // 3)
    max_bytes = encoded_size + 4096
    with os.fdopen(os.open(Path(path), os.O_RDONLY | os.O_NONBLOCK), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('expected a regular hidden adapter file')
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError('hidden adapter file exceeds size limit')
    try:
        adapter = json.loads(raw.decode('utf-8'), object_pairs_hook=distinct)
    except (UnicodeError, RecursionError) as exc:
        raise ValueError('invalid hidden adapter JSON') from exc
    pinned = dict(schema=SCHEMA, target=TARGET.revision, assistant=ASSISTANT.revision, recipes=adapter_recipe(raw, RECIPES))
    if not isinstance(adapter, dict) or any(adapter.get(key) != value for key, value in pinned.items()):
        raise ValueError('hidden adapter is not for the pinned Glimmer checkpoint pair and recipe')
    dimensions = dict(hidden_width=HIDDEN, selector_width=WIDTH, rank=RANK)
    if any(type(adapter.get(key)) is not int or adapter[key] != value for key, value in dimensions.items()):
        raise ValueError('invalid hidden adapter dimensions')
    encoded = adapter.get('factors_i16le')
    if adapter.keys() != pinned.keys() | dimensions.keys() | {'factors_i16le'}:
        raise ValueError('invalid hidden adapter fields')
    if not isinstance(encoded, str) or len(encoded) != encoded_size or not encoded.isascii():
        raise ValueError('invalid hidden adapter factor encoding')
    try:
        decoded = base64.b64decode(encoded, validate=True)
    except binascii.Error as exc:
        raise ValueError('invalid hidden adapter factor encoding') from exc
    if len(decoded) != factor_bytes or base64.b64encode(decoded).decode('ascii') != encoded:
        raise ValueError('invalid hidden adapter factor encoding')
    values = array('h')
    values.frombytes(decoded)
    if sys.byteorder != 'little':
        values.byteswap()
    if min(values) < -MAX_COEFFICIENT or max(values) > MAX_COEFFICIENT:
        raise ValueError('hidden adapter coefficient is outside the allowed range')
    return encoded


_WEIGHT = 'candidate_selector.hidden_projection.weight'
_ANCHOR = f'''        values = loader.load_tensors((
            "{_WEIGHT}",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        ))'''


def patch_weights(text, path):
    """Build an opt-in loader overlay for eager preparation or signed export."""
    encoded = _read_adapter(path)
    if text.count(_ANCHOR) != 1:
        raise RuntimeError('hidden adapter patch does not uniquely match the pinned draft weights')
    replacement = f'''        from array import array as _hidden_adapter_array
        from base64 import b64decode as _hidden_adapter_decode
        from sys import byteorder as _hidden_adapter_byteorder

        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        selector_base = loader.load_tensor({_WEIGHT!r}, temporary=True)
        if selector_base.shape != ({WIDTH}, {HIDDEN}) or selector_base.dtype != torch.bfloat16:
            raise ValueError("hidden adapter expects the pinned BF16 selector projection")
        encoded_factors = _hidden_adapter_array("h")
        encoded_factors.frombytes(_hidden_adapter_decode({encoded!r}, validate=True))
        if _hidden_adapter_byteorder != "little":
            encoded_factors.byteswap()
        factors = torch.frombuffer(encoded_factors, dtype=torch.int16).to(
            device=selector_base.device, dtype=torch.float32).div_({FIXED_POINT})
        left = factors[:{WIDTH * RANK}].reshape({WIDTH}, {RANK})
        right = factors[{WIDTH * RANK}:].reshape({RANK}, {HIDDEN})
        selector_projection = persistent_empty(selector_base.shape, dtype=selector_base.dtype, device=selector_base.device)
        selector_projection.copy_(selector_base.float().addmm_(left, right))
        record_numeric_tensor(selector_projection)
        values = (selector_projection, *loader.load_tensors((
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        )))'''
    return text.replace(_ANCHOR, replacement, 1)
