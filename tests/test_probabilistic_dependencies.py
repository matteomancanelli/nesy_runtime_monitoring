"""Independent semantic checks of overlapping events, tails and contract scopes."""

from itertools import product

import pytest
import torch

from src.formula.compiler import compile_ltlf
from src.monitors.base import Verdict
from src.monitors.rulerunner.probabilistic import (
    ProbabilisticBoundedEventMonitor,
    UnsupportedProbabilisticFormula,
    offline_event_circuit,
)
from src.monitors.rulerunner.probabilistic_dependencies import (
    RepeatedEventProbabilityMonitor,
    compile_probabilistic_monitor,
    state_storage_bytes,
)
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import TraceBDDCircuit
from tests.test_probabilistic_bounded_events import brute_probability
from tests.test_semantic_oracle import _direct_verdict

REPEATED = (
    "F(a & X a)",
    "F(a & X X a)",
    "G(a -> WX a)",
    "G(a -> X X a)",
    "G(!(a & X X a))",
    "F(a | WX a)",
    "F(a & !(X a))",
    "F(a & X(!a))",
    "G(a -> WX X a)",
    "G(a -> X WX a)",
    "F(!(WX a) | a)",
    "F(a -> X a)",
)
COMPOSED = (
    "F(a & X b) & G(c -> WX d)",
    "F(a & X a) | G(b -> WX b)",
    "F(a & X a) -> G(b -> WX b)",
    "!(F(a & X a) & G b)",
    "F true & G(a -> WX a)",
)


@pytest.mark.parametrize("formula", REPEATED + COMPOSED)
def test_marginals_and_gradients_against_truth_and_bdd(formula):
    monitor = compile_probabilistic_monitor(formula)
    length = 2 if len(monitor.atoms) > 2 else 4
    p = (
        torch.linspace(0.12, 0.88, length * len(monitor.atoms), dtype=torch.float64)
        .reshape(length, len(monitor.atoms))
        .requires_grad_()
    )
    for stop in range(length + 1):
        prefix = p[:stop]
        values = (
            monitor.acceptance_probability_tensor(prefix),
            brute_probability(formula, monitor.atoms, prefix),
            TraceBDDCircuit.compile(formula, stop).acceptance_probability_tensor(
                prefix
            ),
        )
        grads = [torch.autograd.grad(v, p, retain_graph=True)[0] for v in values]
        for value, grad in zip(values[1:], grads[1:], strict=True):
            torch.testing.assert_close(value, values[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(grad, grads[0], atol=1e-12, rtol=1e-12)
        if stop:
            readout = monitor.step(prefix[-1])
            torch.testing.assert_close(readout.acceptance_if_stopped, values[0])
            assert readout.permanent_satisfaction_lower_bound <= values[0] + 1e-12
            assert readout.permanent_violation_lower_bound <= 1 - values[0] + 1e-12
            torch.testing.assert_close(monitor.final_probability(), values[0])


@pytest.mark.parametrize("formula", REPEATED[:5] + COMPOSED[:3])
def test_ragged_batch_matches_exact_sparse_flow(formula):
    monitor = compile_probabilistic_monitor(formula)
    dfa = SparseProbabilityDFA.compile(formula)
    assert dfa.atoms == monitor.atoms
    p = torch.rand((3, 4, len(monitor.atoms)), dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([0, 2, 4])
    actual = monitor.acceptance_probability_tensor(p, lengths)
    expected = dfa.acceptance_probability_tensor(p, lengths)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), p, retain_graph=True)[0],
        torch.autograd.grad(expected.sum(), p)[0],
    )
    # Stateless batch evaluation must not alter a live stream.
    assert monitor.final_probability().ndim == 0


@pytest.mark.parametrize("formula", REPEATED)
def test_boolean_limits_and_nonmutating_end(formula):
    monitor = compile_probabilistic_monitor(formula)
    for bits in product((0.0, 1.0), repeat=4):
        monitor.reset()
        for t, bit in enumerate(bits):
            observed = monitor.step(torch.tensor([bit], dtype=torch.float64))
            trace = [{"a": True} if value else {} for value in bits[: t + 1]]
            expected = _direct_verdict(formula, trace) is Verdict.SATISFY
            assert observed.acceptance_if_stopped.item() == expected
            assert monitor.final_probability().item() == expected


@pytest.mark.parametrize(
    "formula",
    (
        "F(a & X a & X X a)",
        "F(a & a)",
        "G(X a & X X a)",
        "F(a & X a & b)",
        "F(a & X a) & G a",
        "F(a U b)",
        "F G a",
        "F(a & X a & X X true)",
        "a",
    ),
)
def test_unsupported_dependency_structures_fail_closed(formula):
    with pytest.raises(UnsupportedProbabilisticFormula):
        compile_probabilistic_monitor(formula)


def test_overlap_is_not_independent_event_multiplication():
    p = torch.full((3, 1), 0.5, dtype=torch.float64)
    monitor = compile_probabilistic_monitor("F(a & X a)")
    assert monitor.acceptance_probability_tensor(p).item() == 0.375
    assert 1 - (1 - 0.25) ** 2 == 0.4375


@pytest.mark.parametrize("formula", ("F(a & X X a)", "G(a -> WX X a)", COMPOSED[0]))
def test_input_gradcheck(formula):
    monitor = compile_probabilistic_monitor(formula)
    p = (
        0.2 + 0.6 * torch.rand((2, 4, len(monitor.atoms)), dtype=torch.float64)
    ).requires_grad_()
    assert torch.autograd.gradcheck(monitor.acceptance_probability_tensor, (p,))


@pytest.mark.parametrize("formula", ("F true", "G false", "F(a & X a)", COMPOSED[0]))
def test_empty_inputs_have_zero_gradients(formula):
    monitor = compile_probabilistic_monitor(formula)
    p = torch.empty((3, 0, len(monitor.atoms)), dtype=torch.float64, requires_grad=True)
    score = monitor.acceptance_probability_tensor(p)
    assert score.shape == (3,)
    assert torch.autograd.grad(score.sum(), p)[0].shape == p.shape
    if isinstance(monitor, ProbabilisticBoundedEventMonitor) and not isinstance(
        monitor, RepeatedEventProbabilityMonitor
    ):
        output = offline_event_circuit(monitor.spec, p)
        assert torch.autograd.grad(output.sum(), p)[0].shape == p.shape


@pytest.mark.parametrize(
    "formula,expected", (("F(a & X X a)", 64), ("F(a & X X b)", 80))
)
def test_live_storage_bounded_even_with_views_of_a_whole_trace(formula, expected):
    monitor = compile_probabilistic_monitor(formula)
    p = torch.full((2, 2048, len(monitor.atoms)), 0.4, dtype=torch.float64)
    with torch.no_grad():
        for t in range(p.shape[1]):
            monitor.step(p[:, t])
            if t >= 2:
                assert state_storage_bytes(monitor) == expected


def test_invalid_stream_input_does_not_advance_state():
    monitor = compile_probabilistic_monitor(COMPOSED[0])
    monitor.step(torch.full((2, 4), 0.5, dtype=torch.float64))
    before = monitor.final_probability().clone()
    for cell in (
        torch.full((1, 4), 0.5, dtype=torch.float64),
        torch.full((2, 4), 0.5),
        torch.full((2, 4), float("nan")),
    ):
        with pytest.raises(ValueError):
            monitor.step(cell)
        torch.testing.assert_close(monitor.final_probability(), before)


@pytest.mark.parametrize("formula", REPEATED[:5] + COMPOSED[:3])
def test_permanent_bounds_against_canonical_sink_and_trap_mass(formula):
    monitor = compile_probabilistic_monitor(formula)
    dfa = compile_ltlf(formula)
    atoms = monitor.atoms
    length = 2 if len(atoms) > 2 else 4
    p = torch.full((length, len(atoms)), 0.37, dtype=torch.float64)
    for stop in range(1, length + 1):
        sat, vio = 0.0, 0.0
        for assignment in product((False, True), repeat=stop * len(atoms)):
            state, mass = dfa.initial, 1.0
            for t in range(stop):
                observation = {}
                for a, atom in enumerate(atoms):
                    value = assignment[t * len(atoms) + a]
                    observation[atom] = value
                    mass *= p[t, a].item() if value else 1 - p[t, a].item()
                state = dfa.step(state, observation)
            sat += mass * (state in dfa.accepting_sinks)
            vio += mass * (state in dfa.trap_states)
        readout = monitor.step(p[stop - 1])
        assert readout.permanent_satisfaction_lower_bound <= sat + 1e-12
        assert readout.permanent_violation_lower_bound <= vio + 1e-12
        assert readout.undecided_upper_bound >= 1 - sat - vio - 1e-12
