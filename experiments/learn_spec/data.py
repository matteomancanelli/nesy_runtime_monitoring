"""Pilot workflows, balanced clean trace splits, and paired corruption."""

import hashlib
import random
from dataclasses import dataclass

import numpy as np

from experiments.declare_pilot.gen_models import mine, perturb, simulate
from experiments.learn_spec.modules import encode

SPLITS = ("train", "validation", "test")
AMBIGUOUS_CONFIDENCE = 0.65


class Proposals:
    def __init__(self, activities, log, rng):
        self.activities = activities
        self.index = {activity: j for j, activity in enumerate(activities)}
        self.log = log
        self.rng = rng
        self.seen = set()

    def take(self, count):
        unique = []
        while len(unique) < count:
            if self.rng.random() < 0.7:
                trace = self.rng.choice(self.log)
                for _ in range(self.rng.choice((1, 2, 3, 4, 6))):
                    trace = perturb(trace, self.activities, self.rng)
            else:
                trace = self.rng.choices(self.activities, k=self.rng.randint(2, 24))
            encoded = tuple(self.index[event] for event in trace)
            if encoded not in self.seen:
                unique.append(encoded)
                self.seen.add(encoded)
        return unique


def plant_constraints(library, mined, screening, max_size, rng):
    """Greedily preserve acceptance and a single-omission witness for each rule."""
    order = sorted({library.index[tuple(entry)] for entry in mined})
    rng.shuffle(order)
    passed = library.crisp(encode(screening), order)
    positive = np.ones(len(screening), dtype=bool)
    single_violations = np.empty((len(screening), 0), dtype=bool)
    selected = []
    counts = {}
    for j, candidate in enumerate(order):
        new_positive = positive & passed[:, j]
        new_witnesses = positive & ~passed[:, j]
        surviving = single_violations & passed[:, j, None]
        if new_positive.mean() < 0.10:
            continue
        if new_witnesses.sum() < 8 or (surviving.sum(axis=0) < 8).any():
            continue
        selected.append(candidate)
        positive = new_positive
        single_violations = np.column_stack([surviving, new_witnesses])
        counts[len(selected)] = {
            "positive_fraction": float(positive.mean()),
            "single_violation_counts": single_violations.sum(axis=0).tolist(),
            "n_screening_traces": len(screening),
        }
        if len(selected) == max_size:
            break
    return selected, counts


def build_plant(library, seed, max_size):
    for attempt in range(1, 31):
        rng = random.Random(f"plant-{seed}-{attempt}")
        activities, log = simulate(len(library.activities), 1_100, rng)
        mined = mine(activities, log[:300])
        proposals = Proposals(activities, log[300:], rng)
        screening = proposals.take(8_000)
        selected, counts = plant_constraints(library, mined, screening, max_size, rng)
        if len(selected) == max_size:
            return proposals, selected, counts, attempt, len(mined)
    raise RuntimeError(f"No eligible plant for seed {seed} after {attempt} attempts")


@dataclass
class TraceSplit:
    events: np.ndarray
    labels: np.ndarray
    description: dict


def sample_split(library, proposals, target, size):
    """Balance classes and reserve half the negatives for single-rule violations."""
    half = size // 2
    quotas = (half, half // 2, half - half // 2)
    bins = [[], [], []]
    unused = []
    draws = 0
    while any(len(bucket) < quota for bucket, quota in zip(bins, quotas, strict=True)):
        if draws >= max(50_000, 100 * size):
            raise RuntimeError(f"Failed to balance {size}: {[len(b) for b in bins]}")
        traces = proposals.take(max(size, 512))
        draws += len(traces)
        violations = (~library.crisp(encode(traces), target)).sum(axis=1)
        for trace, violation in zip(traces, violations, strict=True):
            category = min(int(violation), 2)
            if len(bins[category]) < quotas[category]:
                bins[category].append((trace, category == 0))
            else:
                unused.append(trace)
    proposals.seen.difference_update(unused)
    labelled = [entry for bucket in bins for entry in bucket]
    proposals.rng.shuffle(labelled)
    traces, labels = zip(*labelled, strict=True)
    events = encode(traces)
    labels = np.array(labels)
    lengths = (events >= 0).sum(axis=1)
    description = {
        "size": size,
        "positive": half,
        "single_violation_negatives": quotas[1],
        "multiple_violation_negatives": quotas[2],
        "draws": draws,
        "mean_length_positive": float(lengths[labels].mean()),
        "mean_length_negative": float(lengths[~labels].mean()),
        "sha256": hashlib.sha256(events.tobytes() + labels.tobytes()).hexdigest(),
    }
    return TraceSplit(events, labels, description)


class Corruption:
    def __init__(self, split, n_activities, seed):
        self.split = split
        self.n_activities = n_activities
        rng = np.random.default_rng(seed)
        self.label_draw = rng.random(len(split.labels))
        self.ambiguity_draw = rng.random(split.events.shape)
        self.swap = rng.random(split.events.shape) >= AMBIGUOUS_CONFIDENCE
        offsets = rng.integers(1, n_activities, size=split.events.shape)
        self.distractor = (split.events + offsets) % n_activities

    def noisy_labels(self, rate):
        return self.split.labels ^ (self.label_draw < rate)

    def noisy_events(self, rate):
        events = self.split.events
        valid = events >= 0
        ambiguous = valid & (self.ambiguity_draw < rate / (1 - AMBIGUOUS_CONFIDENCE))
        swapped = ambiguous & self.swap
        first = np.where(swapped, self.distractor, events)
        second = np.where(swapped, events, self.distractor)
        secondary = ambiguous.astype(np.float32) * (1 - AMBIGUOUS_CONFIDENCE)
        basis = np.eye(self.n_activities, dtype=np.float32)
        probabilities = basis[first] * (1 - secondary[:, :, None])
        probabilities += basis[second] * secondary[:, :, None]
        probabilities[~valid] = 0
        return (
            first,
            probabilities,
            {
                "top_symbol_error": float(swapped.sum() / valid.sum()),
                "ambiguous_cell_fraction": float(ambiguous.sum() / valid.sum()),
            },
        )
