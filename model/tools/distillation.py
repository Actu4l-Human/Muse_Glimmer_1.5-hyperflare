"""Fit and deploy a low-rank update to the pinned Glimmer DFlash2 successor codebook."""
from __future__ import annotations

import hashlib
import json
from typing import NamedTuple, TYPE_CHECKING

from glimmer_stack import RECIPES
from glimmer_checkpoint import ASSISTANT, TARGET

if TYPE_CHECKING:
    from torch import Tensor


SCHEMA = 'glimmer-dflash2-successor-low-rank-v1'
DIM = 256
RANK = 8
MAX_FACTOR = .25
SEED = 52721
ANSWER_WEIGHT = 4.
BATCH = 256
EPOCHS = 12
LEARNING_RATE = .003
L2 = 2.

# Whole tasks, not variants of a few templates. Neither split uses benchmark or qualification items.
TRAIN_CODE = (
    'Write a Python tool that groups files by inode and reports hard-link aliases without following symlinks.',
    'Implement TypeScript utilities for resizing a spreadsheet selection while preserving its anchor cell.',
    'Write a Rust iterator that decodes signed delta values from zigzag-encoded bytes. Handle incomplete input.',
    'Implement a Kotlin priority inbox with a stable dequeue order and cancellation by message ID.',
    'Write a C99 fixed-capacity ring buffer of signed samples. Include an overwrite mode and an example.',
    'Build a Ruby formatter for nested bullet lists that wraps long lines and aligns continuation text.',
    'Implement a Go simulator for turn-taking at a four-way stop with a deterministic tie-breaking rule.',
    'Write SQL to find repeat customers whose first and second purchases came from different shop branches.',
    'Implement a Swift function that converts fractional layout positions to pixels without changing the total width.',
    'Write a Lua script to apply undo and redo to a sequence of pixel edits on a small canvas.',
    'Implement a Java comparator for natural ordering of equipment labels with optional leading zeros.',
    'Write a Bash script that safely renames numbered photos using a two-pass plan. Explain dry-run behavior afterward.',
    'Implement an OCaml zipper for editing a document tree one node at a time. Include simple examples of navigation.',
    'Write a C++ routine to find islands in a sparse grid keyed by coordinates, allowing diagonal connectivity.',
    'Implement an Elixir process that collects votes until a quorum or timeout and reports how it ended.',
    'Write JavaScript to interpolate a gradient at arbitrary positions, including repeated color stops.',
    'Write a Python generator that yields tiles for overlapping image crops and pads partial edge tiles.',
    'Implement a Go encoder for publishing line-oriented logs with embedded tabs and newlines escaped.',
    'Write a Haskell function that validates a sequence of bowling frames and emits named validation errors.',
    'Implement a Julia routine for aligning temperature traces sampled at irregular times, allowing missing values.',
    'Write a Rust function to rank a hand in a five-card game with one wild card, returning a comparable tuple.',
    'Implement a C++ allocator-free formatter for nonnegative byte counts in binary units with sensible rounding.',
    'Write a PowerShell function that compares two service manifests and highlights meaningful field changes.',
    'Implement a TypeScript state machine for drag-and-drop between panels; cancel safely when a panel disappears.',
    'Write a Java program that prepares a side-by-side word diff and preserves layout across multiple lines.',
    'Implement a CSS-only legend with labeled swatches that wraps cleanly in narrow layouts and right-to-left text.',
    'Write R code that reshapes overlapping bird-count observations into one row per site and species.',
    'Implement a C# reader for a stream of length-prefixed messages where even the length can straddle reads.',
    'Write Python to lay out a rectangular page of mailing labels with alternating offsets on odd rows.',
    'Implement a PHP renderer that turns a time duration into localized units without changing rounding at boundaries.',
    'Write a PostgreSQL query that detects supervisor cycles in an employee table with a recursive traversal.',
    'Implement a Dart cache of in-flight image loads so concurrent callers share work but failures can be retried.',
)
TRAIN_PROSE = (
    'Write a scene in a laundry at closing time where a borrowed coat is quietly returned to its owner.',
    'Draft a care card for a borrowed block-printing roller. Explain what to clean first and what never to soak.',
    'Write a speech honoring the retiring crossing guard of a small primary school without using the word hero.',
    'Explain how to spot parallax when sketching a still life. Use a pencil, a mug, and a second viewpoint.',
    'Write an epistolary exchange between two former pen pals who find they remember the same holiday differently.',
    'Prepare a five-step checklist for the first volunteer to open a community seed exchange on a rainy morning.',
    'Describe a stage costume fitting from the point of view of the wardrobe apprentice. Include one small repair.',
    'Write a review of an imaginary collection of short radio plays, quoting two very different sound cues.',
    'Draft a note to tenants explaining a temporary change to rubbish collection with separate weekday and weekend plans.',
    'Explain why two spinning ice skaters draw in their arms at different times. Use a visual comparison, not formulas.',
    'Compose an interpretive museum label for a chipped blue salting jar with a documented repair but uncertain maker.',
    'Write the final conversation in a two-person play set in a closed photo booth. Leave one misunderstanding unresolved.',
    'Describe how to set up and support a communal puzzle table for people with different levels of mobility.',
    'Explain the trade-offs between three ways of transporting an heirloom ceramic bowl across town by bus.',
    'Write a letter from a ceramics buyer to a maker, declining delivery terms while offering a useful compromise.',
    'Compose a first-person account of learning a silent hand cue on a crowded ferry for the first time.',
    'Write a FAQ for a pop-up toy repair café; distinguish repairs people may watch from repairs left overnight.',
    'Write a clear comparison of a relief print and an intaglio print, using one example image in both media.',
    'Write a training scene for a bakery apprentice learning to tell two similar doughs apart without labels.',
    'Prepare an announcement for a neighborhood choir that must move rehearsal twice next month. Make the schedule scannable.',
    'Write a tightly observed description of a person trying to mend an umbrella on a tram while holding a paper bag.',
    'Draft an exhibit audio guide about a broken mechanical metronome. Separate how it worked from how it was used.',
    'Explain three practical ways to reduce sound spill when recording a conversation in a furnished apartment.',
    'Write a short reflective essay about why a writer intentionally leaves a crooked margin in a handmade booklet.',
    'Give a newcomer practical instructions for reading an unfamiliar public noticeboard and spotting outdated cards.',
    'Write a scene where a tinsmith interprets a knock at the door as part of the job they were already doing.',
    'Draft a calm correction to a newsletter that mixed up the dates of two free public events. Give sample dates.',
    'Explain why a familiar kitchen recipe may taste different when served cold. Use two contrasting examples.',
    'Write a monologue for someone who has carried a borrowed hat home in the wrong box but intends to return it.',
    'Draft directions for laying out a temporary walking route inside a crowded exhibition room without tripping hazards.',
    'Write a look back at a first adult swimming lesson, using movement and sensation rather than judging the student.',
    'Explain how a reader can compare two translations of a short poem without assuming one must be more literal.',
)
VALIDATION_CODE = (
    'Implement a Go package that sweeps stale scratch directories, allowing the caller to inject a test clock.',
    'Write a TypeScript utility that turns a ragged grid into keyboard navigation neighbors while skipping empty cells.',
    'Implement a Python serializer for an address book where user fields may contain literal newline and backslash characters.',
    'Write Rust code to choose the largest feasible poster sizes from a sorted list under a fixed width and height limit.',
    'Implement a C# command queue for a text editor that coalesces adjacent character inserts but respects cursor jumps.',
    'Write SQL to find transit cards that entered the same station but did not register any exit within two hours.',
    'Implement Swift logic for selecting an aspect-ratio crop anchored at a face location near the edge of a photograph.',
    'Build a Python iterator over a fictional recurring market rota with per-week exceptions and a known last date.',
)
VALIDATION_PROSE = (
    'Explain how to keep a written record of borrowed exhibition lamps so that bulbs, stands and shades are returned together.',
    'Write a dialogue in which two neighbors negotiate how to pack a fragile model boat into a sedan with limited space.',
    'Draft an accessible invitation to a public listening event. Explain how guests can attend without listening through headphones.',
    'Write a natural first-person account of restoring a childhood chalkboard after finding it in an attic.',
    'Explain how adding a backing board changes the way a framed map responds to moisture. Include a simple safe demonstration.',
    'Draft instructions for proofreading a translated restaurant menu with a friend who speaks only one of the languages.',
    'Write a short profile of a person who records the closing sounds of a large public market each day.',
    'Compose a tactful message to someone who repeatedly puts an object away in the wrong drawer in a shared workshop.',
)


def _prompts(code, prose):
    lead = 'Start directly with the requested deliverable; do not show planning or private reasoning.'
    return tuple((kind, f'{prompt}\n\n{lead}') for pair in zip(code, prose, strict=True)
                 for kind, prompt in zip(('code', 'prose'), pair, strict=True))


TRAIN = _prompts(TRAIN_CODE, TRAIN_PROSE)
VALIDATION = _prompts(VALIDATION_CODE, VALIDATION_PROSE)


class Positions(NamedTuple):
    coded: Tensor
    unary: Tensor
    ids: Tensor
    target: Tensor
    proposal: Tensor
    answer: Tensor

    def take(self, index):
        return Positions(*(tensor[index] for tensor in self))


class Examples:
    """Retain one base table and compact positions, never a per-position float32 shortlist codebook."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.prompt_ends = []
        self.table = self.data = None

    def record(self, table, coded, unary, ids, target, proposal):
        end = self.size + len(ids)
        if end > self.capacity:
            raise ValueError('distillation observations exceed the position limit')
        sources = coded, unary, ids, target, proposal
        if self.data is None:
            import torch

            # Do not keep a view into packed GPU model storage during training.
            self.table = table.detach().clone()
            self.data = Positions(*(x.new_empty((self.capacity, *x.shape[1:])) for x in sources),
                                  coded.new_empty((self.capacity,), dtype=torch.bool))
        for destination, source in zip(self.data[:-1], sources, strict=True):
            destination[self.size:end].copy_(source)
        self.size = end

    def finish_prompt(self, answer_positions):
        import torch

        start = self.prompt_ends[-1] if self.prompt_ends else 0
        if not answer_positions or len(answer_positions) != self.size - start:
            raise ValueError('visible-answer flags must match all reached decisions in the prompt')
        self.data.answer[start:self.size] = torch.tensor(answer_positions, device=self.data.answer.device)
        self.prompt_ends.append(self.size)

    def split(self, train_prompts):
        if not 0 < train_prompts < len(self.prompt_ends) or self.prompt_ends[-1] != self.size:
            raise ValueError('distillation requires two nonempty splits of completed prompts')
        end = self.prompt_ends[train_prompts - 1]
        return self.data.take(slice(0, end)), self.data.take(slice(end, self.size))


def filtered(scores, temperature=1.):
    """The fixed study policy: neutral penalties, 16 nominees, top-p .95 with ties."""
    import torch

    p = (scores / temperature).softmax(-1)
    ordered = p.sort(dim=-1, descending=True).values
    cutoff = torch.where(ordered.cumsum(-1) - ordered < .95, ordered, torch.inf).amin(-1, keepdim=True)
    kept = torch.where(p >= cutoff, p, 0.)
    return kept / kept.sum(dim=-1, keepdim=True)


def _bf16_values(value):
    import torch

    rounded = value.to(torch.bfloat16).float()
    # Straight-through gradients at the same two rounding points used by inference.
    return rounded.detach() + (value - value.detach()) if value.requires_grad else rounded


def _fold(rows, left, right):
    flat = rows.float().reshape(-1, DIM)
    return flat.addmm(flat @ left, right).reshape(rows.shape)


def _logits(table, positions, factors=None):
    rows = table[positions.ids]
    successor = rows.float() if factors is None else _bf16_values(_fold(rows, *factors))
    # The pinned walk first rounds predecessor * features to BF16 (already captured in coded),
    # accumulates two 128-channel blocks in FP32, rounds the sum to BF16, then adds unary.
    blocks = (successor * positions.coded.float().unsqueeze(1)).unflatten(-1, (2, DIM // 2)).sum(-1)
    return positions.unary.float() + _bf16_values(blocks[..., 0] + blocks[..., 1])


def _report(overlaps, answer):
    answer_overlap = overlaps[answer].mean().item()
    overall = overlaps.mean().item()
    n = int(answer.sum())
    weighted = (overlaps.sum().item() + (ANSWER_WEIGHT - 1) * answer_overlap * n) / (
        len(overlaps) + (ANSWER_WEIGHT - 1) * n)
    return dict(overlap=overall, answer_overlap=answer_overlap, answer_weighted_overlap=weighted)


def _evaluate(table, data, factors=None, *, replay=False):
    import torch

    overlaps = data.target.new_empty(len(data.ids))
    variation = 0.
    for start in range(0, len(data.ids), BATCH):
        window = slice(start, start + BATCH)
        examples = data.take(window)
        predicted = filtered(_logits(table, examples, factors))
        overlaps[window] = torch.minimum(predicted, examples.target).sum(-1)
        if replay:
            variation += (predicted - examples.proposal).abs().sum().item()
    metrics = _report(overlaps, data.answer)
    if replay:
        metrics['mean_total_variation_from_captured_proposal'] = variation / (2 * len(overlaps))
    return metrics


def _serialize(factors):
    return dict(zip(('left', 'right'), ([round(x, 8) for x in f.detach().flatten().tolist()]
                                      for f in factors), strict=True))


def _factor_tensors(arrays, device):
    import torch

    return (torch.tensor(arrays['left'], dtype=torch.float32, device=device).reshape(DIM, RANK),
            torch.tensor(arrays['right'], dtype=torch.float32, device=device).reshape(RANK, DIM))


def fit(examples, train_prompts):
    """Train on the first prompt split, then select a serialized update on held-out prompts."""
    import torch

    table = examples.table
    train, validation = examples.split(train_prompts)
    splits = (('training', train, train_prompts), ('validation', validation, len(examples.prompt_ends) - train_prompts))
    metrics = dict(seed=SEED, rank=RANK, selector_width=DIM, parameters=2 * DIM * RANK,
                   max_epochs=EPOCHS, batch_positions=BATCH, answer_weight=ANSWER_WEIGHT,
                   learning_rate=LEARNING_RATE, factor_l2=L2)
    with torch.no_grad():
        for name, data, prompts in splits:
            labeled = data.target.sum(-1) > 0
            if (not data.answer.any() or not labeled.any()
                    or any(not x.isfinite().all() for x in (data.coded, data.unary, data.target, data.proposal))):
                raise ValueError(f'{name} needs finite observations with target mass and visible-answer positions')
            actual = _report(torch.minimum(data.proposal, data.target).sum(-1), data.answer)
            replay = _evaluate(table, data, replay=True)
            if replay['mean_total_variation_from_captured_proposal'] > .0002:
                raise ValueError(f'{name} selector scores do not reproduce the captured proposal distribution')
            metrics[name] = dict(prompts=prompts, positions=len(data.ids), answer_positions=int(data.answer.sum()),
                                 positions_with_target_mass=int(labeled.sum()), base=actual, base_replay=replay)

    rng = torch.Generator(device=table.device).manual_seed(SEED)
    left = (torch.randn((DIM, RANK), dtype=torch.float32, device=table.device, generator=rng) * .02).requires_grad_()
    right = torch.zeros((RANK, DIM), dtype=torch.float32, device=table.device, requires_grad=True)
    factors = left, right
    optimizer = torch.optim.Adam(factors, lr=LEARNING_RATE)
    best_score, history = -1., []
    for epoch in range(1, EPOCHS + 1):
        order = torch.randperm(len(train.ids), device=table.device, generator=rng)
        for indices in order.split(BATCH):
            data = train.take(indices)
            labels = data.target * torch.where(data.answer, ANSWER_WEIGHT, 1.).unsqueeze(-1)
            logits = _logits(table, data, factors)
            # Only verifier probability inside the shortlist is supervised. Keep the update small.
            loss = -(labels * logits.log_softmax(-1)).sum() / labels.sum().clamp_min(1e-6)
            loss = loss + L2 * (left.square().mean() + right.square().mean())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for factor in factors:
                    factor.clamp_(-MAX_FACTOR, MAX_FACTOR)
        with torch.no_grad():
            stored = _serialize(factors)
            adapter = _factor_tensors(stored, table.device)
            candidate = _evaluate(table, validation, adapter)
        score = candidate['answer_weighted_overlap']
        if not 0. <= score <= 1.000001:
            raise ValueError('nonfinite or invalid validation overlap')
        history.append(dict(epoch=epoch, **candidate))
        if score > best_score:
            best_score, best, best_epoch = score, stored, epoch
    with torch.no_grad():
        metrics['training']['selected'] = _evaluate(table, train, _factor_tensors(best, table.device))
    metrics['validation']['selected'] = history[best_epoch - 1]
    metrics['validation']['improved_over_base'] = best_score > metrics['validation']['base']['answer_weighted_overlap']
    metrics['validation']['by_epoch'] = history
    return dict(schema=SCHEMA, target=TARGET.revision, assistant=ASSISTANT.revision, recipes=RECIPES,
                selector_width=DIM, rank=RANK, **best), metrics


def adapter_recipe(raw, active):
    # The two shipped fits retain their training provenance. No other artifact
    # crosses recipe revisions, including a modified copy of either fit.
    if active == '92d9f7f3f32347698bef4111c2bcd6d4d7fba1f9' and hashlib.sha256(raw).hexdigest() in {
        'f37d640f936789bb7fc797719ee62b0c1cdb14e1ccd4136abbd8325da2caec96',  # distilled.json
        '92fdf20c2559b239aa9176a95901b4acd763e0c2f67e29da5fcff21fd702a031',  # hidden.json
    }:
        return '971c64bc9a9156ecff6aa380c1b6b9014285cf42'
    return active


def _read_adapter(path):
    def distinct(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError('duplicate distillation adapter key')
        return result

    raw = path.read_bytes()
    values = json.loads(raw.decode('utf-8'), object_pairs_hook=distinct)
    if (not isinstance(values, dict) or values.get('schema') != SCHEMA
            or values.get('target') != TARGET.revision or values.get('assistant') != ASSISTANT.revision
            or values.get('recipes') != adapter_recipe(raw, RECIPES)):
        raise ValueError('distillation adapter is not for the pinned Glimmer checkpoint pair and recipe')
    if (type(values.get('selector_width')) is not int or values['selector_width'] != DIM
            or type(values.get('rank')) is not int or values['rank'] != RANK):
        raise ValueError('invalid distillation adapter dimensions')
    for side in ('left', 'right'):
        factors = values.get(side)
        if (not isinstance(factors, list) or len(factors) != DIM * RANK
                or not all(type(x) in (float, int) and -MAX_FACTOR <= x <= MAX_FACTOR for x in factors)):
            raise ValueError(f'invalid distillation {side} factors')
    return values


def patch_weights(text, path):
    """Replace only successor loading; export the adapted BF16 table as a numeric buffer."""
    adapter = _read_adapter(path)
    anchor = '''            "candidate_selector.successor_codebook",
        ))'''
    if text.count(anchor) != 1:
        raise RuntimeError('distillation patch does not uniquely match the pinned draft weights')
    replacement = f'''        ))
        import torch
        from ignition.preparation.persistent import persistent_empty
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        table = loader.load_tensor("candidate_selector.successor_codebook", temporary=True)
        left = torch.tensor({adapter['left']!r}, dtype=torch.float32, device=table.device).reshape({DIM}, {RANK})
        right = torch.tensor({adapter['right']!r}, dtype=torch.float32, device=table.device).reshape({RANK}, {DIM})
        successor = persistent_empty(table.shape, dtype=table.dtype, device=table.device)
        for start in range(0, table.shape[0], 4096):
            end = start + 4096
            rows = table[start:end].float()
            successor[start:end].copy_(rows.addmm(rows @ left, right))
        record_numeric_tensor(successor)
        values = (*values, successor)'''
    return text.replace(anchor, replacement, 1)
