"""Exact trace marginals, finite boundaries, dependency rejection and gradients."""

from itertools import product

import pytest
import torch

from src.formula.compiler import compile_ltlf
from src.monitors.base import Verdict
from src.monitors.deep_dfa import DeepDFAMonitorFactored
from src.monitors.rulerunner.bounded_cilp import BoundedEventRuleRunnerMonitor
from src.monitors.rulerunner.probabilistic import (
    ProbabilisticBoundedEventMonitor,
    UnsupportedProbabilisticFormula,
    offline_event_circuit,
)
from tests.test_semantic_oracle import _direct_verdict


def brute_probability(formula: str, atoms: tuple[str, ...], p: torch.Tensor):
    """Sum independent trace masses using direct LTLf truth, not event rules."""
    assignments = list(product((False, True), repeat=p.numel()))
    bits = torch.tensor(assignments, dtype=torch.bool).reshape(
        len(assignments), *p.shape
    )
    accepting = []
    for word in bits:
        trace = [
            {atom: True for atom, present in zip(atoms, row, strict=True) if present}
            for row in word
        ]
        accepting.append(_direct_verdict(formula, trace) is Verdict.SATISFY)
    weights = (
        torch.where(bits, p, 1 - p).reshape(len(assignments), p.numel()).prod(dim=1)
    )
    return weights[torch.tensor(accepting)].sum()


@pytest.mark.parametrize(
    "formula",
    [
        "F(a & X b)",
        "G(a -> X b)",
        "F(a & X X b)",
        "F(a | WX b)",
        "G(!a | WX b)",
        "F(!(X a) & b)",
        "F(X WX a)",
        "G(WX X a)",
        "F(a & X(b | !c))",
        "G(a -> WX(!b & c))",
        "F true",
        "G false",
        "G(X true)",
        "F a",
        "G a",
    ],
)
def test_exact_marginal_and_every_stop_now_prefix(formula):
    monitor = ProbabilisticBoundedEventMonitor.compile(formula)
    generator = torch.Generator().manual_seed(13)
    p = 0.1 + 0.8 * torch.rand(
        (3, len(monitor.atoms)), generator=generator, dtype=torch.float64
    )
    for length in range(4):
        expected = brute_probability(formula, monitor.atoms, p[:length])
        actual = monitor.acceptance_probability_tensor(p[:length])
        circuit = offline_event_circuit(monitor.spec, p[:length])
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(circuit, expected, atol=1e-12, rtol=1e-12)
        monitor.reset()
        for cell in p[:length]:
            readout = monitor.step(cell)
        torch.testing.assert_close(monitor.final_probability().double(), expected)
        if length:
            assert 0 <= readout.permanent_satisfaction_lower_bound <= expected + 1e-12
            assert 0 <= readout.permanent_violation_lower_bound <= 1 - expected + 1e-12


@pytest.mark.parametrize("formula", ["F(a & X b)", "G(a -> WX b)"])
def test_gradients_match_exact_automaton_and_enumeration(formula):
    monitor = ProbabilisticBoundedEventMonitor.compile(formula)
    automaton = DeepDFAMonitorFactored.compile(formula)
    assert monitor.atoms == automaton._dt.atoms
    p = torch.tensor(
        [[0.24, 0.61], [0.72, 0.38], [0.45, 0.83]],
        dtype=torch.float64,
        requires_grad=True,
    )
    outputs = [
        monitor.acceptance_probability_tensor(p),
        offline_event_circuit(monitor.spec, p),
        automaton.acceptance_probability_tensor(p),
        brute_probability(formula, monitor.atoms, p),
    ]
    gradients = [
        torch.autograd.grad(score, p, retain_graph=True)[0] for score in outputs
    ]
    for score, gradient in zip(outputs[1:], gradients[1:], strict=True):
        torch.testing.assert_close(score, outputs[0], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(gradient, gradients[0], atol=1e-12, rtol=1e-12)
    assert torch.autograd.gradcheck(monitor.acceptance_probability_tensor, (p,))


def test_boolean_limit_matches_existing_bounded_rulerunner():
    formula = "F(a & X b)"
    soft = ProbabilisticBoundedEventMonitor.compile(formula)
    crisp = BoundedEventRuleRunnerMonitor.compile(formula)
    for bits in product((0.0, 1.0), repeat=6):
        p = torch.tensor(bits).reshape(3, 2)
        trace = [dict(zip(soft.atoms, map(bool, row), strict=True)) for row in p]
        expected = float(crisp.run(trace) is Verdict.SATISFY)
        assert soft.acceptance_probability_tensor(p).item() == expected


@pytest.mark.parametrize("formula", ["F(a & X a)", "F(a | a)", "F F a", "a U b"])
def test_unsupported_dependencies_and_skeletons_are_rejected(formula):
    with pytest.raises(UnsupportedProbabilisticFormula):
        ProbabilisticBoundedEventMonitor.compile(formula)


def test_naive_product_fails_on_shared_witness_variables():
    p = torch.full((3, 1), 0.5, dtype=torch.float64)
    exact = brute_probability("F(a & X a)", ("a",), p)
    naive = 1 - (1 - p[0, 0] * p[1, 0]) * (1 - p[1, 0] * p[2, 0])
    assert exact.item() == 0.375
    assert naive.item() == 0.4375


def test_stream_continuation_readout_does_not_flush_or_mutate():
    monitor = ProbabilisticBoundedEventMonitor.compile("F(a & X X b)")
    p = torch.tensor([[0.2, 0.4], [0.3, 0.5], [0.6, 0.7], [0.4, 0.8]])
    for i, cell in enumerate(p):
        monitor.step(cell)
        before = (tuple(monitor.history), monitor.aggregate, monitor.seen_cells)
        first, second = monitor.final_probability(), monitor.final_probability()
        torch.testing.assert_close(first, second)
        torch.testing.assert_close(
            first, monitor.acceptance_probability_tensor(p[: i + 1])
        )
        assert before == (tuple(monitor.history), monitor.aggregate, monitor.seen_cells)
        assert len(monitor.history) <= monitor.spec.horizon


def test_batch_lengths_empty_inputs_and_input_gradients():
    monitor = ProbabilisticBoundedEventMonitor.compile("G(a -> WX b)")
    p = torch.rand((3, 4, 2), dtype=torch.float64, requires_grad=True)
    actual = monitor.acceptance_probability_tensor(p, lengths=torch.tensor([0, 2, 4]))
    expected = torch.stack(
        [
            monitor.acceptance_probability_tensor(p[0, :0]),
            monitor.acceptance_probability_tensor(p[1, :2]),
            monitor.acceptance_probability_tensor(p[2]),
        ]
    )
    torch.testing.assert_close(actual, expected)
    gradient = torch.autograd.grad(actual.sum(), p)[0]
    assert not gradient[0].any() and not gradient[1, 2:].any()
    assert monitor.aggregate is None
    assert monitor.acceptance_probability_tensor(p[:0]).shape == (0,)
    assert monitor.acceptance_probability_tensor(p[:, :0]).tolist() == [1.0, 1.0, 1.0]


def test_readout_distinguishes_end_boundary_from_permanent_violation():
    monitor = ProbabilisticBoundedEventMonitor.compile("G X a")
    readout = monitor.step(torch.tensor([0.9]))
    assert readout.acceptance_if_stopped.item() == 0
    # The conservative delayed readout cannot identify global unsatisfiability.
    assert readout.permanent_violation_lower_bound.item() == 0
    assert readout.undecided_upper_bound.item() == 1
    readout = monitor.step(torch.tensor([0.8]))
    torch.testing.assert_close(
        readout.permanent_violation_lower_bound, torch.tensor(0.2)
    )


@pytest.mark.parametrize(
    "p", [torch.tensor([float("nan"), 0.2]), torch.tensor([-0.1, 0.3])]
)
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):
        ProbabilisticBoundedEventMonitor.compile("F(a & X b)").step(p)


def test_integer_probabilities_and_fractional_lengths_are_rejected():
    monitor = ProbabilisticBoundedEventMonitor.compile("F(a & X b)")
    with pytest.raises(TypeError):
        monitor.step(torch.tensor([0, 1]))
    with pytest.raises(ValueError):
        monitor.acceptance_probability_tensor(
            torch.rand(2, 3, 2), torch.tensor([1.0, 2.0])
        )


@pytest.mark.parametrize("formula", ["F(a & X b)", "G(a -> X b)", "G X a"])
def test_permanent_bounds_contain_exact_canonical_label_mass(formula):
    monitor = ProbabilisticBoundedEventMonitor.compile(formula)
    dfa = compile_ltlf(formula)
    p = torch.full((3, len(monitor.atoms)), 0.4, dtype=torch.float64)
    for length in range(1, 4):
        monitor.step(p[length - 1])
        readout = monitor.readout()
        sat = vio = 0.0
        for assignment in product((False, True), repeat=length * len(monitor.atoms)):
            word = torch.tensor(assignment).reshape(length, len(monitor.atoms))
            mass = torch.where(word, p[:length], 1 - p[:length]).prod().item()
            state = dfa.initial
            for cell in word:
                state = dfa.step(
                    state, dict(zip(monitor.atoms, map(bool, cell), strict=True))
                )
            sat += mass * (state in dfa.accepting_sinks)
            vio += mass * (state in dfa.trap_states)
        assert readout.permanent_satisfaction_lower_bound <= sat + 1e-12
        assert readout.permanent_violation_lower_bound <= vio + 1e-12
        assert readout.undecided_upper_bound >= 1 - sat - vio - 1e-12
