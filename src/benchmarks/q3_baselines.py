"""Matched exact-probability baselines and dependency/order diagnostics."""

from __future__ import annotations

import time

import torch

from src.benchmarks.q3_probabilistic import delay_formula, learning_pilot
from src.monitors.deep_dfa import DeepDFAMonitorFactored
from src.monitors.rulerunner.probabilistic import (
    ProbabilisticBoundedEventMonitor,
    UnsupportedProbabilisticFormula,
    offline_event_circuit,
)
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import TraceBDDCircuit

METHODS = (
    "bounded_event_stream",
    "offline_arithmetic_circuit",
    "exact_factored_deepdfa",
    "exact_sparse_dfa",
    "compiled_event_bdd",
)


def build_backend(method: str, formula: str, length: int):
    if method in ("bounded_event_stream", "offline_arithmetic_circuit"):
        monitor = ProbabilisticBoundedEventMonitor.compile(formula)
        function = monitor.acceptance_probability_tensor
        if method == "offline_arithmetic_circuit":

            def function(p):
                return offline_event_circuit(monitor.spec, p)

        return function, {
            "horizon": monitor.spec.horizon,
            "n_atoms": len(monitor.atoms),
        }
    if method == "exact_factored_deepdfa":
        monitor = DeepDFAMonitorFactored.compile(formula)
        return monitor.acceptance_probability_tensor, {
            "n_states": monitor.artifact_stats.n_states,
            "n_cubes": monitor.artifact_stats.cube_count,
            "static_cube_tensor_bytes": monitor.artifact_stats.cube_tensor_bytes,
        }
    if method == "exact_sparse_dfa":
        monitor = SparseProbabilityDFA.compile(formula)
        return monitor.acceptance_probability_tensor, monitor.artifact_stats
    if method == "compiled_event_bdd":
        circuit = TraceBDDCircuit.compile(formula, length, order="event")
        return circuit.acceptance_probability_tensor, circuit.artifact_stats
    raise ValueError(f"unknown method: {method}")


def baseline_audit() -> list[dict]:
    rows = []
    generator = torch.Generator().manual_seed(5401)
    for formula in (
        "F(a & X b)",
        "F(a & X X b)",
        "G(a -> X b)",
        "G(a -> WX b)",
        "F(a & X(b | !c))",
        "F(!(X a) & b)",
        "F(a & X a)",
        "F(a | a)",
        "G(a -> F b)",
        "(F a) & (G a)",
        "a U b",
        "a R b",
    ):
        automaton = DeepDFAMonitorFactored.compile(formula)
        sparse = SparseProbabilityDFA.compile(formula)
        circuit = TraceBDDCircuit.compile(formula, 5)
        atoms = automaton._dt.atoms
        assert atoms == sparse.atoms == circuit.atoms
        methods = {
            "exact_factored_deepdfa": automaton.acceptance_probability_tensor,
            "exact_sparse_dfa": sparse.acceptance_probability_tensor,
            "compiled_time_bdd": circuit.acceptance_probability_tensor,
        }
        try:
            stream = ProbabilisticBoundedEventMonitor.compile(formula)
        except UnsupportedProbabilisticFormula as error:
            rejection = str(error)
        else:
            rejection = None
            methods["bounded_event_stream"] = stream.acceptance_probability_tensor
            methods["offline_arithmetic_circuit"] = lambda p: offline_event_circuit(
                stream.spec, p
            )
            event = TraceBDDCircuit.compile(formula, 5, order="event")
            methods["compiled_event_bdd"] = event.acceptance_probability_tensor
        p = (
            0.1
            + 0.8
            * torch.rand((3, 5, len(atoms)), dtype=torch.float64, generator=generator)
        ).requires_grad_()
        outputs = [function(p) for function in methods.values()]
        gradients = [
            torch.autograd.grad(score.sum(), p, retain_graph=True)[0]
            for score in outputs
        ]
        for score, gradient in zip(outputs[1:], gradients[1:], strict=True):
            torch.testing.assert_close(score, outputs[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(gradient, gradients[0], atol=1e-12, rtol=1e-12)
        rows.append(
            {
                "formula": formula,
                "seed": 5401,
                "atoms": list(atoms),
                "batch": 3,
                "length": 5,
                "methods": list(methods),
                "stream_rejection": rejection,
                "max_probability_error": max(
                    (score - outputs[0]).abs().max().item() for score in outputs[1:]
                ),
                "max_gradient_error": max(
                    (gradient - gradients[0]).abs().max().item()
                    for gradient in gradients[1:]
                ),
            }
        )
    return rows


def order_audit(delays=(1, 2, 4, 6, 8), length=24) -> list[dict]:
    rows = []
    for delay in delays:
        formula = delay_formula(delay)
        p = torch.full((2, length, 2), 0.37, dtype=torch.float64, requires_grad=True)
        expected = 1 - (1 - p[:, :-delay, 0] * p[:, delay:, 1]).prod(dim=1)
        expected_grad = torch.autograd.grad(expected.sum(), p)[0]
        for order in ("time", "event"):
            start = time.perf_counter()
            circuit = TraceBDDCircuit.compile(formula, length, order=order)
            duration = time.perf_counter() - start
            actual = circuit.acceptance_probability_tensor(p)
            gradient = torch.autograd.grad(actual.sum(), p)[0]
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(gradient, expected_grad, atol=1e-12, rtol=1e-12)
            rows.append(
                {
                    "delay": delay,
                    "formula": formula,
                    **circuit.artifact_stats,
                    "compile_duration_s_diagnostic": duration,
                    "max_probability_error": (actual - expected).abs().max().item(),
                    "max_gradient_error": (gradient - expected_grad).abs().max().item(),
                }
            )
    return rows


def baseline_learning(seeds=(4401, 4402, 4403), steps=120) -> list[dict]:
    sparse = SparseProbabilityDFA.compile(delay_formula(2))
    circuit = TraceBDDCircuit.compile(delay_formula(2), 8, order="event")
    return learning_pilot(
        seeds=seeds,
        steps=steps,
        extra_methods={
            "exact_sparse_dfa": sparse.acceptance_probability_tensor,
            "compiled_event_bdd": circuit.acceptance_probability_tensor,
        },
    )
