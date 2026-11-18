"""Independent finite-trace truth, overlapping dependencies, and gradients."""

from itertools import product

import pytest
import torch

from src.monitors.base import Verdict
from src.monitors.deep_dfa import DeepDFAMonitorFactored, DeepDFATensor
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import CircuitBudgetExceeded, TraceBDDCircuit
from tests.test_probabilistic_bounded_events import brute_probability
from tests.test_semantic_oracle import _direct_verdict

FORMULAS = (
    "F(a & X b)",
    "G(a -> WX b)",
    "F(a & X a)",
    "F(a | a)",
    "G(a -> F b)",
    "(F a) & (G a)",
    "a U b",
    "a R b",
    "!(a U b)",
    "WX X a",
    "X WX a",
    "G X a",
    "!a",
    "true",
    "false",
    "F true",
    "G false",
    "a -> b -> a",
)


@pytest.mark.parametrize("formula", FORMULAS)
def test_bdd_probabilities_and_gradients_against_truth_enumeration(formula):
    for length in range(4):
        circuit = TraceBDDCircuit.compile(formula, length)
        p = (
            torch.linspace(0.15, 0.85, length * len(circuit.atoms), dtype=torch.float64)
            .reshape(length, len(circuit.atoms))
            .requires_grad_()
        )
        actual = circuit.acceptance_probability_tensor(p)
        expected = brute_probability(formula, circuit.atoms, p)
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        actual_grad = torch.autograd.grad(actual, p)[0]
        expected_grad = torch.autograd.grad(expected, p)[0]
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("formula", FORMULAS)
def test_sparse_probabilities_and_gradients_against_exact_matrix(formula):
    sparse = SparseProbabilityDFA.compile(formula)
    dense = DeepDFAMonitorFactored.compile(formula)
    assert sparse.atoms == dense._dt.atoms
    p = torch.full((3, 4, len(sparse.atoms)), 0.37, dtype=torch.float64)
    p.requires_grad_()
    lengths = torch.tensor([0, 2, 4])
    actual = sparse.acceptance_probability_tensor(p, lengths)
    expected = dense.acceptance_probability_tensor(p, lengths)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual_grad = torch.autograd.grad(actual.sum(), p)[0]
    if expected.requires_grad:
        expected_grad = torch.autograd.grad(expected.sum(), p)[0]
    else:
        expected_grad = torch.zeros_like(p)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    for row, length in enumerate(lengths):
        truth = brute_probability(formula, sparse.atoms, p[row, :length])
        torch.testing.assert_close(actual[row], truth, atol=1e-12, rtol=1e-12)
    assert not actual_grad[0].any() and not actual_grad[1, 2:].any()


def test_sparse_execution_never_calls_dense_transition_matrix(monkeypatch):
    def forbidden(*args):
        raise AssertionError("dense matrix requested")

    monkeypatch.setattr(DeepDFATensor, "exact_matrix", forbidden)
    monitor = SparseProbabilityDFA.compile("F(a & X a)")
    p = torch.full((3, 1), 0.5, dtype=torch.float64, requires_grad=True)
    result = monitor.acceptance_probability_tensor(p)
    assert result.item() == 0.375
    assert torch.autograd.gradcheck(monitor.acceptance_probability_tensor, (p,))


@pytest.mark.parametrize("order", ["time", "atom", "event"])
def test_orders_preserve_boolean_function_and_bdd_invariants(order):
    formula = "F(a & X X b)"
    circuit = TraceBDDCircuit.compile(formula, 3, order=order)
    rank = {variable: i for i, variable in enumerate(circuit.variable_order)}
    assert len(set(circuit.nodes)) == len(circuit.nodes)
    for node_id, (variable, low, high) in enumerate(circuit.nodes, 2):
        assert low != high
        assert low < node_id and high < node_id
        for child in (low, high):
            if child > 1:
                assert rank[circuit.nodes[child - 2][0]] > rank[variable]
    for bits in product((False, True), repeat=6):
        p = torch.tensor(bits, dtype=torch.float64).reshape(3, 2)
        trace = [dict(zip(circuit.atoms, map(bool, row), strict=True)) for row in p]
        expected = float(_direct_verdict(formula, trace) is Verdict.SATISFY)
        assert circuit.acceptance_probability_tensor(p).item() == expected
    p = torch.full((2, 3, 2), 0.4, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(circuit.acceptance_probability_tensor, (p,))


def test_bdd_dependency_example_and_order_sensitivity():
    circuit = TraceBDDCircuit.compile("F(a & X a)", 3)
    assert circuit.acceptance_probability_tensor(torch.full((3, 1), 0.5)) == 0.375
    formula = "F(a & X X X X b)"
    time = TraceBDDCircuit.compile(formula, 12, order="time")
    event = TraceBDDCircuit.compile(formula, 12, order="event")
    assert len(event.nodes) == 2 * (12 - 4)
    assert len(time.nodes) > len(event.nodes)
    p = torch.full((12, 2), 0.4, dtype=torch.float64, requires_grad=True)
    torch.testing.assert_close(
        time.acceptance_probability_tensor(p), event.acceptance_probability_tensor(p)
    )


def test_baseline_empty_batches_and_validation():
    circuit = TraceBDDCircuit.compile("F(a & X b)", 3)
    sparse = SparseProbabilityDFA.compile("F(a & X b)")
    for monitor in (circuit, sparse):
        assert monitor.acceptance_probability_tensor(torch.empty(0, 3, 2)).shape == (0,)
        with pytest.raises(ValueError):
            monitor.acceptance_probability_tensor(torch.full((3, 2), float("nan")))
        with pytest.raises(TypeError):
            monitor.acceptance_probability_tensor(torch.zeros(3, 2, dtype=torch.long))
    assert sparse.acceptance_probability_tensor(torch.empty(0, 2)).item() == 0
    with pytest.raises(ValueError):
        circuit.acceptance_probability_tensor(torch.empty(2, 2))
    with pytest.raises(ValueError):
        sparse.acceptance_probability_tensor(
            torch.empty(2, 3, 2), torch.tensor([1.0, 2.0])
        )
    with pytest.raises(ValueError):
        sparse.acceptance_probability_tensor(
            torch.empty(2, 3, 2), torch.tensor([-1, 4])
        )
    with pytest.raises(ValueError):
        TraceBDDCircuit.compile("a", -1)
    with pytest.raises(ValueError):
        TraceBDDCircuit.compile("a", 1, order="unknown")
    with pytest.raises(CircuitBudgetExceeded):
        TraceBDDCircuit.compile("F(a & X b)", 4, max_nodes=2)


def test_zero_length_circuit_has_zero_input_gradient():
    circuit = TraceBDDCircuit.compile("G a", 0)
    p = torch.empty(2, 0, 1, dtype=torch.float64, requires_grad=True)
    output = circuit.acceptance_probability_tensor(p)
    assert output.tolist() == [1.0, 1.0]
    assert torch.autograd.grad(output.sum(), p)[0].shape == p.shape


def test_all_five_backends_train_the_same_fixed_spec_perceptor():
    from src.benchmarks.q3_baselines import baseline_learning

    rows = baseline_learning(seeds=(4401,), steps=40)
    assert len(rows) == 5
    for row in rows:
        assert row["max_parameter_difference_from_stream"] < 1e-9
        assert row["final_train_bce"] < row["initial_train_bce"]
