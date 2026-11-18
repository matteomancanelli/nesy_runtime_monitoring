"""Matched official-NeSyA comparisons for the RuleRunner capability claims."""

from __future__ import annotations

from itertools import product

import torch

from src.benchmarks.q3_capabilities import metrics, wilson
from src.benchmarks.q3_contracts import (
    FAMILIES,
    Contract,
    contract_grid,
    learning_contract,
)
from src.formula.compiler import compile_ltlf
from src.monitors.nesya import OfficialNeSyA
from src.monitors.rulerunner.probabilistic import UnsupportedProbabilisticFormula
from src.monitors.rulerunner.probabilistic_dependencies import (
    compile_probabilistic_monitor,
)
from src.monitors.sparse_probability import SparseProbabilityDFA
from src.monitors.trace_bdd import TraceBDDCircuit

PUBLISHED_PATTERNS = (
    "G((tired | blocked) -> WX(!fast))",
    "G((!(fast) | !(gesture_ok)) -> WX((blocked | tired) U (fast | gesture_ok)))",
    "G((battery_low | night | blocked | tired) -> WX(!fast)) & "
    "G(fast & WX(fast) -> WX(WX(battery_low)))",
)


def verify_native_automaton(monitor):
    """Exhaust every guard valuation against the independent canonical parser."""
    canonical = compile_ltlf(monitor.formula)
    native = monitor.automaton
    assert monitor.atoms == canonical.atoms
    assert {q + 1 for q in native.states} == set(canonical.states)
    assert {q + 1 for q in native.accepting_states} == set(canonical.accepting)
    assert native.initial_state + 1 == canonical.initial
    count = 0
    for state in native.states:
        for bits in product((False, True), repeat=len(monitor.atoms)):
            obs = dict(zip(monitor.atoms, bits, strict=True))
            destinations = [
                q
                for q, guard in native.transitions[state].items()
                if guard.satisfied_by(obs)
            ]
            assert len(destinations) == 1
            assert destinations[0] + 1 == canonical.step(state + 1, obs)
            count += 1
    return count


def semantic_audit():
    formula_lengths = [(c.formula, c.length) for c in contract_grid()]
    formula_lengths.extend(
        [
            (f, 6)
            for f in (
                "G(a -> X b)",
                "G(a -> WX b)",
                "F(a & X(b | !c))",
                "F(!(X a) & b)",
                "F(a & !(X a))",
                "F(a & X(!a))",
                "G(a -> WX X a)",
                "G(a -> X WX a)",
                "F(a & X a & X X a)",
                "F(a & X a) & G a",
                "G(a -> F b)",
                "a U b",
                "a R b",
                "F G a",
                "F(a | !a)",
                "G(a | !a)",
                *PUBLISHED_PATTERNS,
            )
        ]
    )
    rows = []
    for formula, length in dict.fromkeys(formula_lengths):
        print(f"Audit: {formula}, L={length}", flush=True)
        native = OfficialNeSyA.compile(formula)
        valuation_count = verify_native_automaton(native)
        sparse = SparseProbabilityDFA.compile(formula)
        bdd = TraceBDDCircuit.compile(formula, length)
        atoms = bdd.atoms
        try:
            stream = compile_probabilistic_monitor(formula)
        except UnsupportedProbabilisticFormula as error:
            rejection = str(error)
            stream = None
        else:
            rejection = None
        g = torch.Generator().manual_seed(6701)
        p = (
            0.1
            + 0.8
            * torch.rand((4, length, len(atoms)), generator=g, dtype=torch.float64)
        ).requires_grad_()
        methods = {"official_nesya": native, "sparse_dfa": sparse, "trace_bdd": bdd}
        if stream is not None:
            methods["event_stream"] = stream

        def aligned(model, probabilities, lengths=None):
            indices = [atoms.index(a) for a in model.atoms]
            selected = probabilities[..., indices]
            if lengths is None:
                return model.acceptance_probability_tensor(selected)
            return model.acceptance_probability_tensor(selected, lengths)

        # The whole-trace BDD retains syntactic atoms that MONA may eliminate.
        # All gradients are compared in this common input coordinate system.
        values = [aligned(m, p) for m in methods.values()]
        gradients = [
            torch.autograd.grad(v.sum(), p, retain_graph=True)[0] for v in values
        ]
        for value, grad in zip(values[1:], gradients[1:], strict=True):
            torch.testing.assert_close(value, values[0], atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(grad, gradients[0], atol=1e-12, rtol=1e-12)
        bits = (p.detach() >= 0.5).double()
        torch.testing.assert_close(
            aligned(native, bits),
            aligned(sparse, bits),
        )
        lengths = torch.tensor([0, 1, length // 2, length])
        torch.testing.assert_close(
            aligned(native, p, lengths),
            aligned(sparse, p, lengths),
            atol=1e-12,
            rtol=1e-12,
        )
        boundary_error = 0.0
        for stop in range(length + 1):
            actual = aligned(native, p[0, :stop])
            expected = TraceBDDCircuit.compile(
                formula, stop
            ).acceptance_probability_tensor(p[0, :stop])
            boundary_error = max(boundary_error, abs((actual - expected).item()))
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        rows.append(
            {
                "formula": formula,
                "length": length,
                "methods": list(methods),
                "published_pattern": formula in PUBLISHED_PATTERNS,
                "event_stream_rejection": rejection,
                "verified_guard_valuations": valuation_count,
                "native_artifact": native.artifact_stats,
                "max_probability_error": max(
                    (v - values[0]).abs().max().item() for v in values[1:]
                ),
                "max_input_gradient_error": max(
                    (v - gradients[0]).abs().max().item() if v.numel() else 0.0
                    for v in gradients[1:]
                ),
                "max_boundary_probability_error": boundary_error,
            }
        )
    # Preserve two concrete compiler limitations of this snapshot as omissions.
    for formula in ("true", "false"):
        try:
            OfficialNeSyA.compile(formula)
        except RuntimeError as error:
            rows.append(
                {
                    "formula": formula,
                    "status": "upstream_parser_rejection",
                    "error": str(error),
                    "interpretation": "snapshot parser limitation; not expressivity",
                }
            )
        else:
            raise AssertionError(
                "native parser changed; update the recorded limitation"
            )
    return rows


def confidence_comparison(seeds=(6201, 6202, 6203, 6204, 6205), n=8192):
    final = OfficialNeSyA.compile("F(a & X X b)")
    safety = OfficialNeSyA.compile("G(a -> X X b)")
    canonical = compile_ltlf(safety.formula)
    trap_ids = [safety.automaton.state2id[q - 1] for q in canonical.trap_states]
    rows = []
    for seed in seeds:
        g = torch.Generator().manual_seed(seed)
        logits = 2 * torch.randn((n, 8, 2), generator=g, dtype=torch.float64)
        logits += 1.5 * torch.randn((n, 1, 1), generator=g, dtype=torch.float64) - 0.7
        p = 0.02 + 0.96 * torch.sigmoid(logits)
        bits = torch.rand(p.shape, generator=g) < p
        y = (bits[:, :-2, 0] & bits[:, 2:, 1]).any(1)
        with torch.no_grad():
            expected = compile_probabilistic_monitor(
                final.formula
            ).acceptance_probability_tensor(p)
            score = final.acceptance_probability_tensor(p)
            torch.testing.assert_close(score, expected, atol=1e-12, rtol=1e-12)
            safety_stream = compile_probabilistic_monitor(safety.formula)
            bounds = torch.stack(
                [
                    safety_stream.step(p[:, t]).permanent_violation_lower_bound
                    for t in range(8)
                ],
                dim=1,
            )
            distribution = safety.prefix_state_distributions(p)
            native_violation = distribution[..., trap_ids].sum(-1).T
            torch.testing.assert_close(
                distribution.sum(-1), torch.ones((8, n), dtype=p.dtype)
            )
            assert bool((native_violation + 1e-12 >= bounds).all())
            final_violation = 1 - safety.acceptance_probability_tensor(p)
            torch.testing.assert_close(
                final_violation,
                1 - safety_stream.final_probability(),
                atol=1e-12,
                rtol=1e-12,
            )
        alarms = []
        permanent = torch.zeros((n, 8), dtype=torch.bool)
        permanent[:, 2:] = (bits[:, :-2, 0] & ~bits[:, 2:, 1]).long().cumsum(1) > 0
        for threshold in (0.5, 0.7, 0.9, 0.95):
            crossed = native_violation >= threshold
            selected = crossed.any(1)
            first = crossed.long().argmax(1)[selected]
            truth = permanent[selected].gather(1, first[:, None]).squeeze(1)
            probabilities = (
                native_violation[selected].gather(1, first[:, None]).squeeze(1)
            )
            count, errors = int(selected.sum()), int((~truth).sum())
            alarms.append(
                {
                    "threshold": threshold,
                    "alarms": count,
                    "observed_false_rate": errors / count if count else None,
                    "expected_false_rate": (1 - probabilities).mean().item()
                    if count
                    else None,
                    "wilson_95": wilson(errors, count),
                    "max_bound_difference_to_event_stream": (native_violation - bounds)
                    .abs()
                    .max()
                    .item(),
                }
            )
        costs = []
        terminal_truth = permanent[:, -1] | bits[:, -2:, 0].any(1)
        for false_alarm, missed in ((1.0, 1.0), (4.0, 1.0), (1.0, 4.0)):
            threshold = false_alarm / (false_alarm + missed)
            declare = final_violation >= threshold
            costs.append(
                {
                    "false_alarm_cost": false_alarm,
                    "missed_cost": missed,
                    "observed_cost": (
                        false_alarm * (declare & ~terminal_truth).double()
                        + missed * (~declare & terminal_truth).double()
                    )
                    .mean()
                    .item(),
                    "expected_cost": torch.where(
                        declare,
                        false_alarm * (1 - final_violation),
                        missed * final_violation,
                    )
                    .mean()
                    .item(),
                }
            )
        rows.append(
            {
                "seed": seed,
                "n": n,
                "method": "official_nesya",
                **metrics(score, y),
                "max_probability_error_to_stream": (score - expected)
                .abs()
                .max()
                .item(),
                "alarms": alarms,
                "terminal_costs": costs,
            }
        )
    return rows


def learning_comparison(
    teacher, seeds=(6501, 6502, 6503, 6504, 6505), steps=240, train_n=2048, test_n=4096
):
    rows = []
    for family in FAMILIES:
        contract = Contract(family, 2, 8)
        native = OfficialNeSyA.compile(contract.formula)
        rows.extend(
            learning_contract(
                contract,
                teacher,
                seeds=seeds,
                steps=steps,
                train_n=train_n,
                test_n=test_n,
                extra_methods={"official_nesya": native.acceptance_probability_tensor},
            )
        )
    return rows


def cost_grid():
    cases = [Contract("delayed", k, 24) for k in (1, 2, 4, 8)]
    cases.extend(Contract(f, 2, 8) for f in ("recurrence", "persistence", "composed"))
    cases.extend(Contract("delayed", 2, length) for length in (128, 512))
    return cases
