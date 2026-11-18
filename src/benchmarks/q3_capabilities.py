"""Reproducible synthetic evidence for the three scoped RuleRunner capabilities."""

from __future__ import annotations

import copy
import math

import torch
from torch import nn

from src.monitors.rulerunner.probabilistic_dependencies import (
    compile_probabilistic_monitor,
    state_storage_bytes,
)
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import TraceBDDCircuit


def wilson(successes: int, count: int) -> list[float] | None:
    if not count:
        return None
    z = 1.959963984540054
    fraction = successes / count
    denominator = 1 + z * z / count
    center = (fraction + z * z / (2 * count)) / denominator
    radius = (
        z
        * math.sqrt(fraction * (1 - fraction) / count + z * z / (4 * count * count))
        / denominator
    )
    return [center - radius, center + radius]


def calibration(score, y):
    rows = []
    for i in range(10):
        mask = (score >= i / 10) & (score < (i + 1) / 10 if i < 9 else score <= 1)
        if mask.any():
            rows.append(
                {
                    "bin": i,
                    "count": int(mask.sum()),
                    "probability": score[mask].mean().item(),
                    "frequency": y[mask].double().mean().item(),
                }
            )
    return rows


def metrics(score, y):
    bins = calibration(score, y)
    return {
        "brier": ((score - y.double()) ** 2).mean().item(),
        "bce": nn.functional.binary_cross_entropy(
            score.clamp(1e-9, 1 - 1e-9), y.double()
        ).item(),
        "accuracy": ((score >= 0.5) == y.bool()).double().mean().item(),
        "ece_10": sum(
            row["count"] * abs(row["probability"] - row["frequency"]) for row in bins
        )
        / y.numel(),
        "calibration": bins,
    }


def confidence_experiment(seeds=(6201, 6202, 6203, 6204, 6205), n=8192):
    rows, selection, alarms, risks, mismatch = [], [], [], [], []
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        logits = 2 * torch.randn((n, 8, 2), generator=g, dtype=torch.float64)
        logits += 1.5 * torch.randn((n, 1, 1), generator=g, dtype=torch.float64) - 0.7
        p = 0.02 + 0.96 * torch.sigmoid(logits)
        bits = torch.rand(p.shape, generator=g) < p
        y = (bits[:, :-2, 0] & bits[:, 2:, 1]).any(dim=1)
        monitor = compile_probabilistic_monitor("F(a & X X b)")
        with torch.no_grad():
            exact = monitor.acceptance_probability_tensor(p)
            rounded = ((p[:, :-2, 0] >= 0.5) & (p[:, 2:, 1] >= 0.5)).any(dim=1).double()
            # Preserve conditional independence, deliberately miscalibrate marginals.
            distorted = torch.sigmoid(torch.logit(p) / 0.5)
            wrong = monitor.acceptance_probability_tensor(distorted)
        for name, score in (
            ("exact_marginal", exact),
            ("round_then_monitor", rounded),
            ("miscalibrated_inputs", wrong),
        ):
            rows.append(
                {
                    "seed": seed,
                    "method": name,
                    "n": n,
                    **metrics(score, y),
                    "expected_brier": ((score - exact) ** 2 + exact * (1 - exact))
                    .mean()
                    .item(),
                }
            )
        for name, score in (("exact_marginal", exact), ("miscalibrated_inputs", wrong)):
            certainty = torch.maximum(score, 1 - score)
            for threshold in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                mask = certainty >= threshold
                errors = int(((score[mask] >= 0.5) != y[mask]).sum())
                count = int(mask.sum())
                true_error = torch.where(score >= 0.5, 1 - exact, exact)
                selection.append(
                    {
                        "seed": seed,
                        "method": name,
                        "threshold": threshold,
                        "selected": count,
                        "coverage": count / n,
                        "observed_error": errors / count if count else None,
                        "wilson_95": wilson(errors, count),
                        "model_reported_error": (1 - certainty[mask]).mean().item()
                        if count
                        else None,
                        "true_conditional_error": true_error[mask].mean().item()
                        if count
                        else None,
                    }
                )
        safety = compile_probabilistic_monitor("G(a -> X X b)")
        bounds = []
        with torch.no_grad():
            for t in range(8):
                bounds.append(safety.step(p[:, t]).permanent_violation_lower_bound)
            final_violation = 1 - safety.final_probability()
        bounds = torch.stack(bounds, dim=1)
        permanent = torch.zeros((n, 8), dtype=torch.bool)
        permanent[:, 2:] = (bits[:, :-2, 0] & ~bits[:, 2:, 1]).long().cumsum(dim=1) > 0
        for threshold in (0.5, 0.7, 0.9, 0.95):
            crossed = bounds >= threshold
            mask = crossed.any(dim=1)
            first = crossed.long().argmax(dim=1)[mask]
            truth = permanent[mask].gather(1, first[:, None]).squeeze(1)
            probability = bounds[mask].gather(1, first[:, None]).squeeze(1)
            count, errors = int(mask.sum()), int((~truth).sum())
            alarms.append(
                {
                    "seed": seed,
                    "threshold": threshold,
                    "alarms": count,
                    "coverage": count / n,
                    "mean_alarm_cell_0based": first.double().mean().item()
                    if count
                    else None,
                    "observed_false_declaration_rate": errors / count
                    if count
                    else None,
                    "expected_false_declaration_rate": (1 - probability).mean().item()
                    if count
                    else None,
                    "wilson_95": wilson(errors, count),
                }
            )
        # Terminal decisions include the last two obligations under END semantics.
        terminal_truth = permanent[:, -1] | bits[:, -2:, 0].any(dim=1)
        hard_alarm = ((p[:, :-2, 0] >= 0.5) & (p[:, 2:, 1] < 0.5)).any(dim=1) | (
            p[:, -2:, 0] >= 0.5
        ).any(dim=1)
        for false_alarm_cost, missed_cost in ((1.0, 1.0), (4.0, 1.0), (1.0, 4.0)):
            threshold = false_alarm_cost / (false_alarm_cost + missed_cost)
            for name, decision in (
                ("bayes_marginal", final_violation >= threshold),
                ("round_then_monitor", hard_alarm),
            ):
                observed = (
                    false_alarm_cost * (decision & ~terminal_truth).double()
                    + missed_cost * (~decision & terminal_truth).double()
                )
                expected = torch.where(
                    decision,
                    false_alarm_cost * (1 - final_violation),
                    missed_cost * final_violation,
                )
                risks.append(
                    {
                        "seed": seed,
                        "method": name,
                        "false_alarm_cost": false_alarm_cost,
                        "missed_cost": missed_cost,
                        "threshold": threshold,
                        "observed_cost_per_trace": observed.mean().item(),
                        "expected_cost_per_trace": expected.mean().item(),
                    }
                )
    # Atom marginals remain exactly 0.5, while truth has temporal dependence.
    for rho in (0.0, 0.5, 0.9):
        n_stress = n * len(seeds)
        g = torch.Generator().manual_seed(6299)
        bit = torch.rand((n_stress,), generator=g) < 0.5
        sequence = [bit]
        for _ in range(7):
            keep = torch.rand((n_stress,), generator=g) < rho
            bit = torch.where(keep, bit, torch.rand((n_stress,), generator=g) < 0.5)
            sequence.append(bit)
        bits = torch.stack(sequence, dim=1)
        y = (bits[:, :-1] & bits[:, 1:]).any(dim=1)
        p = torch.full((8, 1), 0.5, dtype=torch.float64)
        with torch.no_grad():
            iid = (
                compile_probabilistic_monitor("F(a & X a)")
                .acceptance_probability_tensor(p)
                .item()
            )
        q0, q1 = 0.5, 0.5
        for _ in range(7):
            q0, q1 = (
                q0 * (0.5 + 0.5 * rho) + q1 * (0.5 - 0.5 * rho),
                q0 * (0.5 - 0.5 * rho),
            )
        true_probability = 1 - q0 - q1
        mismatch.append(
            {
                "rho": rho,
                "n": n_stress,
                "iid_prediction": iid,
                "true_markov_probability": true_probability,
                "observed_frequency": y.double().mean().item(),
                "absolute_bias": abs(iid - true_probability),
                "excess_expected_brier": (iid - true_probability) ** 2,
            }
        )
    return {
        "seed_metrics": rows,
        "selective_predictions": selection,
        "first_crossing_alarms": alarms,
        "terminal_decision_costs": risks,
        "temporal_correlation_stress": mismatch,
    }


class SensorPerceptor(nn.Module):
    """Independent nonlinear sensor channels; training sees only trace labels."""

    def __init__(self):
        super().__init__()
        self.channels = nn.ModuleList(
            nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 1))
            for _ in range(2)
        )
        self.double()

    def forward(self, x):
        return torch.stack(
            [
                torch.sigmoid(head(x[..., i, :]).squeeze(-1))
                for i, head in enumerate(self.channels)
            ],
            dim=-1,
        )


def sensor_dataset(n, generator):
    x = torch.randn((n, 8, 2, 3), generator=generator, dtype=torch.float64)
    posterior = torch.sigmoid(2.4 * x[..., 0] * x[..., 1] + 1.5 * x[..., 2] - 1.2)
    bits = torch.rand(posterior.shape, generator=generator) < posterior
    labels = (bits[:, :-2, 0] & bits[:, 2:, 1]).any(dim=1).double()
    return x, posterior, bits, labels


def learning_experiment(
    seeds=(6301, 6302, 6303, 6304, 6305), steps=240, train_n=2048, test_n=4096
):
    formula = "F(a & X X b)"
    stream = compile_probabilistic_monitor(formula)
    sparse = SparseProbabilityDFA.compile(formula)
    bdd = TraceBDDCircuit.compile(formula, 8, order="event")
    methods = {
        "bounded_event_stream": stream.acceptance_probability_tensor,
        "exact_sparse_dfa": sparse.acceptance_probability_tensor,
        "trace_bdd_control": bdd.acceptance_probability_tensor,
    }
    rows = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        train_x, _, _, train_y = sensor_dataset(train_n, generator)
        test_x, truth_p, test_bits, test_y = sensor_dataset(test_n, generator)
        initial = SensorPerceptor()
        batches = [
            torch.randint(train_n, (512,), generator=generator) for _ in range(steps)
        ]
        reference = None
        with torch.no_grad():
            oracle = metrics(stream.acceptance_probability_tensor(truth_p), test_y)
            untrained = metrics(
                stream.acceptance_probability_tensor(initial(test_x)), test_y
            )
        for name, reason in methods.items():
            perceptor = copy.deepcopy(initial)
            optimizer = torch.optim.Adam(perceptor.parameters(), lr=0.015)
            history = []
            for step, indices in enumerate(batches):
                optimizer.zero_grad()
                score = reason(perceptor(train_x[indices])).clamp(1e-9, 1 - 1e-9)
                loss = nn.functional.binary_cross_entropy(score, train_y[indices])
                loss.backward()
                optimizer.step()
                if step == 0 or (step + 1) % 20 == 0:
                    with torch.no_grad():
                        history.append(
                            {
                                "step": step + 1,
                                "train_bce": nn.functional.binary_cross_entropy(
                                    reason(perceptor(train_x)).clamp(1e-9, 1 - 1e-9),
                                    train_y,
                                ).item(),
                            }
                        )
            parameters = torch.cat(
                [p.detach().flatten() for p in perceptor.parameters()]
            )
            if reference is None:
                reference = parameters.clone()
            error = (parameters - reference).abs().max().item()
            torch.testing.assert_close(parameters, reference, atol=1e-8, rtol=1e-8)
            with torch.no_grad():
                event_p = perceptor(test_x)
                score = reason(event_p)
                hard = (
                    ((event_p[:, :-2, 0] >= 0.5) & (event_p[:, 2:, 1] >= 0.5))
                    .any(dim=1)
                    .double()
                )
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "formula": formula,
                        "train_traces": train_n,
                        "test_traces": test_n,
                        "steps": steps,
                        "parameter_count": parameters.numel(),
                        "max_parameter_error_to_stream": error,
                        "learning_curve": history,
                        "test": metrics(score, test_y),
                        "thresholded_test": metrics(hard, test_y),
                        "untrained_test": untrained,
                        "oracle_test": oracle,
                        "event_accuracy_evaluation_only": (
                            (event_p >= 0.5) == test_bits
                        )
                        .double()
                        .mean()
                        .item(),
                        "event_posterior_mse_evaluation_only": (
                            (event_p - truth_p) ** 2
                        )
                        .mean()
                        .item(),
                    }
                )
    return rows


def dependency_audit():
    rows = []
    formulas = (
        "F(a & X a)",
        "F(a & X X a)",
        "G(a -> WX X a)",
        "F(a & !(X a))",
        "F(a & X(!a))",
        "F(a & X b) & G(c -> WX d)",
        "F(a & X a) | G(b -> WX b)",
    )
    generator = torch.Generator().manual_seed(6401)
    for formula in formulas:
        monitor = compile_probabilistic_monitor(formula)
        sparse = SparseProbabilityDFA.compile(formula)
        circuit = TraceBDDCircuit.compile(formula, 6)
        p = (
            0.1
            + 0.8
            * torch.rand(
                (3, 6, len(monitor.atoms)), generator=generator, dtype=torch.float64
            )
        ).requires_grad_()
        scores = [
            m.acceptance_probability_tensor(p) for m in (monitor, sparse, circuit)
        ]
        gradients = [
            torch.autograd.grad(s.sum(), p, retain_graph=True)[0] for s in scores
        ]
        for score, gradient in zip(scores[1:], gradients[1:], strict=True):
            torch.testing.assert_close(score, scores[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(gradient, gradients[0], atol=1e-12, rtol=1e-12)
        rows.append(
            {
                "formula": formula,
                "max_probability_error": max(
                    (s - scores[0]).abs().max().item() for s in scores[1:]
                ),
                "max_gradient_error": max(
                    (g - gradients[0]).abs().max().item() for g in gradients[1:]
                ),
                "dfa_states": sparse.n_states,
                "bdd_nodes": circuit.artifact_stats["decision_nodes"],
            }
        )
    return rows


def retention_experiment(checkpoints=(16, 128, 2048, 16384), batch=16):
    inference, training = [], []
    formulas = (
        "F(a & X X X X b)",
        "F(a & X X X X a)",
        "F(a & X X X X b) & G(c -> WX WX d)",
    )
    for formula in formulas:
        monitor = compile_probabilistic_monitor(formula)
        # One large input backing store deliberately supplies views to step().
        p = torch.full(
            (batch, max(checkpoints), len(monitor.atoms)), 0.15, dtype=torch.float64
        )
        with torch.no_grad():
            for t in range(max(checkpoints)):
                monitor.step(p[:, t])
                if t + 1 in checkpoints:
                    inference.append(
                        {
                            "formula": formula,
                            "length": t + 1,
                            "batch": batch,
                            "live_state_storage_bytes": state_storage_bytes(monitor),
                            "whole_input_storage_bytes": p.untyped_storage().nbytes(),
                        }
                    )
        # Ordinary autograd retains past computation despite bounded live recurrence.
        for length in (16, 128, 512):
            x = torch.full(
                (4, length, len(monitor.atoms)),
                0.15,
                dtype=torch.float64,
                requires_grad=True,
            )
            storages = {}

            def pack(tensor):
                storage = tensor.untyped_storage()
                storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
                score = monitor.acceptance_probability_tensor(x)
            saved = sum(storages.values())
            score.sum().backward()
            training.append(
                {
                    "formula": formula,
                    "length": length,
                    "batch": 4,
                    "saved_autograd_storage_bytes": saved,
                    "input_storage_bytes": x.untyped_storage().nbytes(),
                }
            )
    return {"no_grad_inference": inference, "full_autograd": training}
