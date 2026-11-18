"""Check the official inference adapter against independent finite-trace truth."""

from itertools import product
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("nnf", reason="optional official-NeSyA environment")

from src.benchmarks.q3_contracts import calibrated_teacher  # noqa: E402
from src.benchmarks.q3_nesya import (  # noqa: E402
    confidence_comparison,
    learning_comparison,
    verify_native_automaton,
)
from src.monitors.base import Verdict  # noqa: E402
from src.monitors.nesya import OfficialNeSyA  # noqa: E402
from src.monitors.sparse_probability import SparseProbabilityDFA  # noqa: E402
from src.monitors.trace_bdd import TraceBDDCircuit  # noqa: E402
from tests.test_semantic_oracle import _direct_verdict  # noqa: E402


@pytest.mark.parametrize(
    "formula",
    (
        "F(a & X b)",
        "F(a & X X a)",
        "G(a -> WX X a)",
        "F(a & !(X a))",
        "F(a & X(!a))",
        "G(a -> F b)",
        "F(a & X b) & G(c -> WX c)",
        "a U b",
        "a R b",
    ),
)
def test_native_guards_probabilities_gradients_and_boundaries(formula):
    monitor = OfficialNeSyA.compile(formula)
    assert verify_native_automaton(monitor) > 0
    p = (
        torch.linspace(0.1, 0.9, 3 * len(monitor.atoms), dtype=torch.float64)
        .reshape(3, -1)
        .requires_grad_()
    )
    for stop in range(4):
        actual = monitor.acceptance_probability_tensor(p[:stop])
        expected = TraceBDDCircuit.compile(formula, stop).acceptance_probability_tensor(
            p[:stop]
        )
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(
            torch.autograd.grad(actual, p, retain_graph=True)[0],
            torch.autograd.grad(expected, p)[0],
            atol=1e-12,
            rtol=1e-12,
        )
    length = 2
    for values in product((False, True), repeat=length * len(monitor.atoms)):
        bits = torch.tensor(values, dtype=torch.float64).reshape(length, -1)
        trace = [
            {a: True for a, bit in zip(monitor.atoms, cell, strict=True) if bit}
            for cell in bits
        ]
        expected = _direct_verdict(formula, trace) is Verdict.SATISFY
        assert monitor.acceptance_probability_tensor(bits).item() == expected


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_adapter_calls_unmodified_forward_with_matching_dtype_and_restores_default(
    dtype,
):
    monitor = OfficialNeSyA.compile("F(a & X b)")
    p = torch.full((2, 4, 2), 0.3, dtype=dtype, requires_grad=True)
    before = torch.get_default_dtype()
    with patch.object(
        monitor.automaton, "forward", wraps=monitor.automaton.forward
    ) as call:
        score = monitor.acceptance_probability_tensor(p)
        assert call.call_count == 1
    assert score.dtype == dtype
    assert torch.get_default_dtype() == before
    expected = SparseProbabilityDFA.compile(
        monitor.formula
    ).acceptance_probability_tensor(p)
    torch.testing.assert_close(score, expected)
    assert torch.autograd.grad(score.sum(), p)[0].abs().max() > 0


def test_ragged_lengths_and_zero_input_gradient_for_empty():
    monitor = OfficialNeSyA.compile("G(a -> WX a)")
    p = torch.rand((3, 4, 1), dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([0, 1, 4])
    actual = monitor.acceptance_probability_tensor(p, lengths)
    expected = SparseProbabilityDFA.compile(
        monitor.formula
    ).acceptance_probability_tensor(p, lengths)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), p, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), p)[0],
    )
    assert actual[0].item() == 1
    with pytest.raises(ValueError):
        monitor.acceptance_probability_tensor(p, torch.tensor([-1, 0, 2]))


@pytest.mark.parametrize("formula", ("F(a | !a)", "G(a | !a)"))
def test_atom_free_shim_preserves_nonempty_vs_empty_semantics(formula):
    monitor = OfficialNeSyA.compile(formula)
    assert not monitor.atoms
    for length in (0, 1, 3):
        p = torch.empty((length, 0), dtype=torch.float64, requires_grad=True)
        actual = monitor.acceptance_probability_tensor(p)
        expected = _direct_verdict(formula, [{}] * length) is Verdict.SATISFY
        assert actual.item() == expected
        assert torch.autograd.grad(actual, p)[0].shape == p.shape


@pytest.mark.parametrize("formula", ("true", "false"))
def test_native_parser_literal_constant_limitation_is_visible(formula):
    with pytest.raises(RuntimeError, match="unreachable"):
        OfficialNeSyA.compile(formula)


def test_native_confidence_alarms_follow_correct_mass_and_bounds():
    rows = confidence_comparison(seeds=(2,), n=128)
    assert rows[0]["max_probability_error_to_stream"] < 1e-12
    for alarm in rows[0]["alarms"]:
        assert alarm["max_bound_difference_to_event_stream"] < 1e-12
        if alarm["alarms"]:
            assert alarm["expected_false_rate"] <= 1 - alarm["threshold"] + 1e-12


def test_native_learning_uses_the_identical_fixed_contract_objective():
    rows = learning_comparison(
        calibrated_teacher(n=1024), seeds=(2,), steps=2, train_n=32, test_n=64
    )
    assert len(rows) == 8
    for row in rows:
        assert row["max_parameter_error_to_stream"] < 1e-8
        assert row["parameter_count"] == 61 * len(row["atoms"])
