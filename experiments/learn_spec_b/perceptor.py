"""A synthetic observation model with calibrated categorical posteriors."""

import numpy as np
from scipy.special import softmax

STRENGTHS = {"gaussian_moderate": (1.5, 4.0), "gaussian_high": (0.5, 2.8)}
CONFIDENCE_BINS = np.linspace(0, 1, 11)
AMBIGUITY_THRESHOLD = 0.75


def observation_logits(events, n_activities, bounds, seed):
    """Observe X = strength * one_hot(y) + N(0, I), with known strength."""
    valid = events >= 0
    rng = np.random.default_rng(seed)
    strength = rng.uniform(*bounds, size=(int(valid.sum()), 1))
    signals = rng.normal(size=(len(strength), n_activities))
    signals[np.arange(len(strength)), events[valid]] += strength[:, 0]
    # -strength**2 / 2 is common to all activities and cancels.
    return strength * signals


def fit_prior(log_likelihood):
    """Fit mixture proportions with unlabeled training observations only."""
    n_activities = log_likelihood.shape[1]
    prior = np.full(n_activities, 1 / n_activities)
    for _ in range(1000):
        posterior = softmax(log_likelihood + np.log(prior), axis=1)
        updated = (posterior.sum(axis=0) + 1) / (len(posterior) + n_activities)
        if np.max(np.abs(updated - prior)) < 1e-8:
            return updated
        prior = updated
    raise RuntimeError("Perceptor prior EM did not converge")


def symbol_stats(events, posterior):
    target = events[events >= 0]
    predicted = posterior.argmax(axis=1)
    confidence = posterior.max(axis=1)
    correct = predicted == target
    target_mass = posterior[np.arange(len(target)), target]
    bins = np.searchsorted(CONFIDENCE_BINS[1:-1], confidence, side="right")
    counts = np.bincount(bins, minlength=10)
    good = np.bincount(bins, weights=correct, minlength=10)
    mass = np.bincount(bins, weights=confidence, minlength=10)
    return {
        "n_events": len(target),
        "top_symbol_error": float(1 - correct.mean()),
        "ambiguous_cell_fraction": float((confidence < AMBIGUITY_THRESHOLD).mean()),
        "mean_confidence": float(confidence.mean()),
        "multiclass_brier": float(
            ((posterior**2).sum(axis=1) - 2 * target_mass + 1).mean()
        ),
        "per_event_nll": float(-np.log(target_mass).mean()),
        "ece": float(np.abs(good - mass).sum() / len(target)),
        "reliability": {
            "count": counts.tolist(),
            "correct": good.astype(int).tolist(),
            "confidence_sum": mass.tolist(),
        },
    }


def perceive(splits, n_activities, channel, seed, size):
    logits = [
        observation_logits(
            split.events, n_activities, STRENGTHS[channel], [764159, seed, size, index]
        )
        for index, split in enumerate(splits)
    ]
    prior = fit_prior(logits[0])
    observations = []
    for split, scores in zip(splits, logits, strict=True):
        events = split.events
        valid = events >= 0
        posterior = softmax(scores + np.log(prior), axis=1)
        probabilities = np.zeros((*events.shape, n_activities), dtype=np.float32)
        probabilities[valid] = posterior
        top = np.full_like(events, -1)
        top[valid] = posterior.argmax(axis=1)
        observations.append((top, probabilities, symbol_stats(events, posterior)))
    return observations, prior.tolist()
