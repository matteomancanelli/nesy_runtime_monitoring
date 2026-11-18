"""Independent temporal-offset checks and final-domain/arrival-clock guards."""

from itertools import product

import pytest

from src.benchmarks.q1_followup import (
    arrival_delay,
    arrival_schedule,
    certify_final_domain,
    delay_formula,
    workflow_corpus,
)
from src.monitors.base import Verdict
from src.monitors.factored_delay import (
    FactoredDelayMonitor,
    SymbolicEventPipelineMonitor,
)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_factored_monitors_against_direct_temporal_offsets(k):
    monitors = [
        cls.compile(delay_formula(k))
        for cls in (FactoredDelayMonitor, SymbolicEventPipelineMonitor)
    ]
    symbols = [
        {a: True for a, b in zip(("a", "b"), bits, strict=True) if b}
        for bits in product((False, True), repeat=2)
    ]
    for length in range(k + 2):
        for trace in product(symbols, repeat=length):
            witnesses = [
                t
                for t in range(k, length)
                if trace[t - k].get("a", False) and trace[t].get("b", False)
            ]
            expected = Verdict.SATISFY if witnesses else Verdict.VIOLATE
            for monitor in monitors:
                monitor.reset()
                for t, cell in enumerate(trace):
                    actual = monitor.step(cell)
                    assert actual is (
                        Verdict.SATISFY
                        if witnesses and t >= witnesses[0]
                        else Verdict.UNDECIDED
                    )
                assert monitor.final_verdict() is expected
                assert monitor.final_verdict() is expected


def test_workflow_corpus_is_declared_and_contains_distinct_compositions():
    cases = workflow_corpus()
    assert (
        len(cases)
        == len({c.identity for c in cases})
        == len({c.formula for c in cases})
        == 64
    )
    assert sum(len(c.clauses) == 1 for c in cases) == 7
    assert {c.category for c in cases} == {
        "single_template",
        "same_pair",
        "serial",
        "fork",
        "mixed_serial",
        "mixed_reverse",
        "triangle",
        "published_excerpt",
    }
    precedence = next(c for c in cases if c.identity == "chain_precedence")
    assert "!b &" in precedence.formula
    published = next(c for c in cases if c.category == "published_excerpt")
    assert len(published.clauses) == 5


def test_domain_check_replays_single_event_failure():
    result = certify_final_domain("G(a -> X b)", "single_event")
    assert result["status"] == "refuted"
    assert result["witness_length"] == 3
    assert all(len(s) <= 1 for s in result["witness"])
    assert result["nonempty_satisfiable"]


def test_published_excerpt_has_a_concrete_valid_two_event_refutation():
    from src.monitors.rulerunner.engine import RuleEngine
    from src.monitors.symbolic_dfa import SymbolicDFAMonitor

    case = next(c for c in workflow_corpus() if c.category == "published_excerpt")
    # Payment is followed immediately by the sole pre-enrolment; no enrolment
    # occurs, so its prerequisite constraints hold vacuously. All five clauses
    # hold directly, independently of the DFA and product checker.
    trace = [{"pay": True}, {"pre": True}]
    assert SymbolicDFAMonitor.compile(case.formula).run(trace) is Verdict.SATISFY
    assert RuleEngine.from_formula(case.formula).run(trace) is Verdict.VIOLATE
    result = certify_final_domain(case.formula, "single_event")
    assert result["witness"] == [["pay"], ["pre"]]
    # The published RuleRunner grammar assumes literal-only negation. Confirm
    # that this witness survives that grammar, rather than blaming our general
    # negation/implication extension. Strong/weak Next duality matters at END.
    literal_nnf = (
        "(G(!pay | X pre)) & ((!pre) U pay | G(!pre)) & "
        "((!enrol) U pre | G(!enrol)) & ((!enrol) U upload | G(!enrol)) & "
        "(G(!pre | WX G(!pre)))"
    )
    assert SymbolicDFAMonitor.compile(literal_nnf).run(trace) is Verdict.SATISFY
    assert RuleEngine.from_formula(literal_nnf).run(trace) is Verdict.VIOLATE


def test_safe_domain_and_incomplete_products_are_separate():
    assert certify_final_domain("a U b", "single_event")["status"] == "certified"
    assert (
        certify_final_domain("X X a", "arbitrary_sets", max_states=1)["status"]
        == "incomplete"
    )
    assert not certify_final_domain("G X a", "single_event")["nonempty_satisfiable"]


def test_end_is_a_boundary_not_an_extra_arrival_interval():
    clock = arrival_schedule(4, 60)
    assert clock == (0, 60, 120, 180, 180)
    assert arrival_delay(clock, 3, 4) == 0
    assert arrival_delay(arrival_schedule(4, 60, 120), 3, 4) == 120


def test_irregular_arrivals_and_order_validation():
    assert arrival_delay(arrival_schedule(4, 0.1, burst_gap_s=60), 0, 1) == 60.1
    with pytest.raises(ValueError):
        arrival_delay((0, 1, 1), 2, 1)
    with pytest.raises(ValueError):
        FactoredDelayMonitor.compile("G (a -> X b)")
