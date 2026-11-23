"""Matched discrete and continuous searches over H7 candidate verdicts."""

import operator

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from experiments.learn_spec.learn import (
    EPSILON,
    GATE_THRESHOLDS,
    PENALTIES,
    loss_and_gradient,
    probability,
    validation_key,
)

MAX_CONTAMINATION = 0.3
OPTIMIZER = {
    "maxiter": 1200,
    "maxfun": 40000,
    "maxls": 50,
    "ftol": 1e-10,
    "gtol": 1e-4,
    "maxcor": 15,
}
PENALTY_ORDER = tuple(sorted(PENALTIES, reverse=True))
LOSS_TOLERANCE = 1e-12


def observed_acceptance(acceptance, contamination):
    observed = contamination + (1 - 2 * contamination) * acceptance
    return EPSILON + (1 - 2 * EPSILON) * observed


def gate_objective(parameters, violations, labels, penalty):
    """Evaluate the H7 objective, taking products over nonzero gates only."""
    gates, contamination = parameters[:-1], parameters[-1]
    active = np.flatnonzero(gates)
    active_violations = violations[active]
    factors = 1 - active_violations * gates[active, None]
    acceptance = factors.prod(axis=0)
    observed = observed_acceptance(acceptance, contamination)
    loss = row_losses(observed, labels).mean() + penalty * gates.sum()

    slope = (observed - labels) / (observed * (1 - observed))
    slope *= (1 - 2 * EPSILON) / len(labels)
    weighted = slope * (1 - 2 * contamination) * acceptance
    gradient = -(violations @ weighted)
    gradient[active] = -(active_violations / factors) @ weighted
    return loss, np.append(gradient + penalty, slope @ (1 - 2 * acceptance))


def row_losses(observed, labels):
    return -np.where(labels, np.log(observed), np.log1p(-observed))


def fit_gates(train, labels, validation, validation_labels, options=OPTIMIZER):
    violations = np.ascontiguousarray(1 - train.T.astype(float))
    uniform = np.full(train.shape[1] + 1, 0.002)
    uniform[-1] = 0.05
    informed = uniform.copy()
    contrast = train[labels].mean(axis=0) - train[~labels].mean(axis=0)
    informed[np.argsort(-contrast, kind="stable")[:8]] = 0.10
    bounds = [(0, 1 - EPSILON)] * train.shape[1] + [(0, MAX_CONTAMINATION)]
    lower, upper = np.asarray(bounds).T
    trials, statuses = [], []
    continuation = uniform
    for penalty in PENALTY_ORDER:
        restarts = []
        for name, initial in (("continuation", continuation), ("contrast", informed)):
            fit = minimize(
                gate_objective,
                initial,
                args=(violations, labels, penalty),
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                options=options,
            )
            projected = fit.x - np.clip(fit.x - fit.jac, lower, upper)
            status = {
                "penalty": penalty,
                "start": name,
                "converged": bool(fit.success),
                "at_cap": bool(
                    fit.nit >= options["maxiter"] or fit.nfev >= options["maxfun"]
                ),
                "iterations": fit.nit,
                "evaluations": fit.nfev,
                "projected_gradient_inf": float(np.abs(projected).max()),
                "message": fit.message,
                "objective": float(fit.fun),
            }
            statuses.append(status)
            restarts.append((fit, status))
        fit, status = min(restarts, key=lambda item: item[0].fun)
        continuation = fit.x.copy()
        for threshold in GATE_THRESHOLDS:
            selected = np.flatnonzero(fit.x[:-1] >= threshold).tolist()
            trials.append(
                {
                    "selected": selected,
                    "penalty": penalty,
                    "gate_threshold": threshold,
                    "label_contamination": float(fit.x[-1]),
                    "optimizer_converged": status["converged"],
                    "optimizer_at_cap": status["at_cap"],
                    "relaxed_training_objective": status["objective"],
                }
            )

    best = choose_validation(trials, validation, validation_labels)
    best["fit_status"] = statuses
    return best


def choose_validation(trials, features, labels):
    best = None
    best_key = None
    for trial in trials:
        key = validation_key(features, labels, trial["selected"])
        if best_key is None or key > best_key:
            best = {**trial, "validation_balanced_accuracy": key[0]}
            best_key = key
    return best


def hard_loss_table(n):
    errors = np.arange(n + 1) / n
    contamination = np.clip(
        (errors - EPSILON) / (1 - 2 * EPSILON), 0, MAX_CONTAMINATION
    )
    p_error = observed_acceptance(0, contamination)
    return -errors * np.log(p_error) - (1 - errors) * np.log1p(-p_error), contamination


def bitset(values):
    return int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")


def reduce_with_omissions(values, identity, combine):
    """Return the full reduction and the reduction omitting each item."""
    prefix = [identity]
    for value in values:
        prefix.append(combine(prefix[-1], value))
    suffix = identity
    omitted = [None] * len(values)
    for index in range(len(values) - 1, -1, -1):
        omitted[index] = combine(prefix[index], suffix)
        suffix = combine(values[index], suffix)
    return prefix[-1], omitted


def hard_local_search(masks, reject, losses, penalty, initial):
    selected = tuple(sorted(initial))
    moves = 0
    while True:
        outside = [i for i in range(len(masks)) if i not in selected]
        full, omitted = reduce_with_omissions(
            [masks[i] for i in selected], 0, operator.or_
        )
        errors = (full ^ reject).bit_count()
        objective = losses[errors] + penalty * len(selected)
        best_score, best_selection = objective, selected

        add_penalty = penalty * (len(selected) + 1)
        for add in outside:
            score = losses[((full | masks[add]) ^ reject).bit_count()] + add_penalty
            if score < best_score - LOSS_TOLERANCE:
                best_score, best_selection = score, (*selected, add)

        drop_penalty = penalty * (len(selected) - 1)
        swap_penalty = penalty * len(selected)
        for index, remainder in enumerate(omitted):
            kept = selected[:index] + selected[index + 1 :]
            score = losses[(remainder ^ reject).bit_count()] + drop_penalty
            if score < best_score - LOSS_TOLERANCE:
                best_score, best_selection = score, kept
            for add in outside:
                score = losses[((remainder | masks[add]) ^ reject).bit_count()]
                score += swap_penalty
                if score < best_score - LOSS_TOLERANCE:
                    best_score, best_selection = score, (*kept, add)

        if best_selection == selected:
            return selected, float(objective), errors, moves
        selected = tuple(sorted(best_selection))
        moves += 1


def fit_symbolic(train, labels, validation, validation_labels):
    """Minimize profiled binary-gate cross-entropy plus rule count penalty."""
    masks = [bitset(~verdict) for verdict in train.T]
    reject = bitset(~labels)
    losses, contamination = hard_loss_table(len(labels))
    singleton_order = sorted(
        range(len(masks)), key=lambda i: losses[(masks[i] ^ reject).bit_count()]
    )
    alternate = (singleton_order[1],)
    continuation = ()
    trials = []
    for penalty in PENALTY_ORDER:
        starts = dict.fromkeys(((), continuation, alternate))
        fits = [
            hard_local_search(masks, reject, losses, penalty, start) for start in starts
        ]
        selected, objective, errors, _ = min(
            fits, key=lambda fit: (fit[1], len(fit[0]))
        )
        continuation = selected
        trials.append(
            {
                "selected": list(selected),
                "penalty": penalty,
                "label_contamination": float(contamination[errors]),
                "training_objective": objective,
                "training_errors": errors,
                "search_moves": [fit[3] for fit in fits],
            }
        )
    return choose_validation(trials, validation, validation_labels)


def profile_soft(acceptance, labels):
    def loss(contamination):
        return row_losses(observed_acceptance(acceptance, contamination), labels).mean()

    fit = minimize_scalar(
        loss, method="bounded", bounds=(0, MAX_CONTAMINATION), options={"xatol": 1e-8}
    )
    return min(((float(loss(q)), float(q)) for q in (0, fit.x, MAX_CONTAMINATION)))


def soft_local_search(train, labels, penalty, initial):
    """Alternate one-rule moves at fixed noise with profiling the noise rate."""
    selected = tuple(sorted(initial))
    moves = 0
    while True:
        full, omitted = reduce_with_omissions(
            train[:, selected].T, np.ones(len(train)), operator.mul
        )
        loss, contamination = profile_soft(full, labels)
        objective = loss + penalty * len(selected)
        best_score, best_selection = objective, selected
        outside = [i for i in range(train.shape[1]) if i not in selected]
        additions = observed_acceptance(
            full[:, None] * train[:, outside], contamination
        )
        scores = row_losses(additions, labels[:, None]).mean(axis=0)
        if len(scores):
            index = int(scores.argmin())
            score = scores[index] + penalty * (len(selected) + 1)
            if score < best_score - LOSS_TOLERANCE:
                best_score, best_selection = score, (*selected, outside[index])
        if omitted:
            drops = observed_acceptance(np.array(omitted), contamination)
            scores = row_losses(drops, labels).mean(axis=1)
            index = int(scores.argmin())
            score = scores[index] + penalty * (len(selected) - 1)
            if score < best_score - LOSS_TOLERANCE:
                best_score, best_selection = (
                    score,
                    selected[:index] + selected[index + 1 :],
                )
        if best_selection == selected:
            return selected, objective, contamination, moves
        selected = tuple(sorted(best_selection))
        moves += 1


def fit_soft_symbolic(train, labels, validation, validation_labels, hard_selection):
    """Diagnostic for whether the soft inputs require a continuous gate fit."""
    continuation = ()
    trials = []
    for penalty in PENALTY_ORDER:
        starts = dict.fromkeys(((), continuation, tuple(hard_selection)))
        fits = [soft_local_search(train, labels, penalty, start) for start in starts]
        selected, objective, contamination, _ = min(
            fits, key=lambda fit: (fit[1], len(fit[0]))
        )
        continuation = selected
        trials.append(
            {
                "selected": list(selected),
                "penalty": penalty,
                "label_contamination": contamination,
                "training_objective": objective,
                "search_moves": [fit[3] for fit in fits],
            }
        )
    return choose_validation(trials, validation, validation_labels)


def verify_objectives():
    rng = np.random.default_rng(99823)
    labels = rng.random(35) > 0.5
    for features in (rng.random((35, 10)), rng.random((35, 10)) > 0.5):
        for n_zero in (0, 5, 10):
            params = rng.uniform(0.01, 0.29, size=11)
            params[:n_zero] = 0
            original = loss_and_gradient(
                params, 1 - features.astype(float), labels, 0.01
            )
            optimized = gate_objective(
                params, 1 - features.T.astype(float), labels, 0.01
            )
            np.testing.assert_allclose(optimized[0], original[0], atol=1e-12)
            np.testing.assert_allclose(optimized[1], original[1], atol=1e-12)
    features = rng.random((35, 10)) > 0.5
    masks = [bitset(~verdict) for verdict in features.T]
    errors, contamination = hard_loss_table(len(labels))
    for selected in ((), (0,), (2, 4)):
        passed = probability(features, selected)
        rejected = 0
        for idx in selected:
            rejected |= masks[idx]
        count = (rejected ^ bitset(~labels)).bit_count()
        assert count == np.count_nonzero(passed != labels)
        np.testing.assert_allclose(profile_soft(passed, labels)[0], errors[count])
        np.testing.assert_allclose(
            row_losses(
                observed_acceptance(passed, contamination[count]), labels
            ).mean(),
            errors[count],
        )
