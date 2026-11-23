"""A gated conjunction and positive-support Declare mining."""

import numpy as np
from scipy.optimize import minimize

PENALTIES = (0.0, 0.002, 0.01)
GATE_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
SUPPORT_THRESHOLDS = (1.0, 0.995, 0.99, 0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5)
EPSILON = 1e-7


def probability(features, selected):
    return features[:, selected].prod(axis=1)


def balanced_accuracy(predicted, labels):
    return float((predicted[labels].mean() + (~predicted[~labels]).mean()) / 2)


def validation_key(features, labels, selected):
    predicted = probability(features, selected) >= 0.5
    return balanced_accuracy(predicted, labels), -len(selected)


def loss_and_gradient(parameters, violations, labels, penalty):
    *_, contamination = parameters
    gates = parameters[:-1]
    factors = 1 - violations * gates
    acceptance = factors.prod(axis=1)
    observed = contamination + (1 - 2 * contamination) * acceptance
    observed = EPSILON + (1 - 2 * EPSILON) * observed
    loss = -(labels * np.log(observed) + (~labels) * np.log1p(-observed)).mean()
    loss += penalty * gates.sum()

    slope = (observed - labels) / (observed * (1 - observed))
    slope *= (1 - 2 * EPSILON) / len(labels)
    gate_gradient = -(violations / factors).T @ (
        slope * (1 - 2 * contamination) * acceptance
    )
    noise_gradient = slope @ (1 - 2 * acceptance)
    return loss, np.append(gate_gradient + penalty, noise_gradient)


def learn_gates(train, train_labels, validation, validation_labels):
    violations = 1 - train.astype(float)
    initial = np.full(train.shape[1] + 1, 0.002)
    initial[-1] = 0.05
    bounds = [(0, 1 - EPSILON)] * train.shape[1] + [(0, 0.3)]
    best = None
    best_key = None
    optimizers = []
    for penalty in PENALTIES:
        fit = minimize(
            loss_and_gradient,
            initial,
            args=(violations, train_labels, penalty),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 150, "ftol": 1e-8},
        )
        gates = fit.x[:-1]
        optimizers.append({"converged": bool(fit.success), "iterations": fit.nit})
        for threshold in GATE_THRESHOLDS:
            selected = np.flatnonzero(gates >= threshold).tolist()
            key = validation_key(validation, validation_labels, selected)
            if best_key is None or key > best_key:
                best_key = key
                best = {
                    "selected": selected,
                    "validation_balanced_accuracy": key[0],
                    "gate_threshold": threshold,
                    "gate_penalty": penalty,
                    "label_contamination": float(fit.x[-1]),
                    "optimizer_converged": bool(fit.success),
                }
    best["fit_status"] = optimizers
    return best


def mine_support(train, train_labels, validation, validation_labels):
    support = train[train_labels].mean(axis=0)
    fits = []
    for threshold in SUPPORT_THRESHOLDS:
        selected = np.flatnonzero(support >= threshold).tolist()
        key = validation_key(validation, validation_labels, selected)
        fits.append(
            (
                key,
                {
                    "selected": selected,
                    "validation_balanced_accuracy": key[0],
                    "support_threshold": threshold,
                },
            )
        )
    return fits[0][1], max(fits, key=lambda trial: trial[0])[1]


def verify_gradient():
    rng = np.random.default_rng(7629)
    params = rng.uniform(0.01, 0.29, size=5)
    violations = rng.uniform(size=(10, 4))
    labels = rng.uniform(size=10) > 0.5
    args = (violations, labels, 0.01)
    step = 1e-5 * np.eye(len(params))
    reference = [
        (
            loss_and_gradient(params + delta, *args)[0]
            - loss_and_gradient(params - delta, *args)[0]
        )
        / 2e-5
        for delta in step
    ]
    np.testing.assert_allclose(
        loss_and_gradient(params, *args)[1], reference, atol=1e-9
    )
