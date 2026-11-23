"""Root-local progression, finite boundaries and common-alphabet verdicts."""

from src.monitors.base import Verdict
from src.monitors.progression import (
    ProgressionRuleRunnerStructuredMonitor,
    build_factorized_progression_graph,
    build_progression_dfa,
)
from src.monitors.progression.formula import FALSE


def test_local_successor_union_survives_global_normalization_difference() -> None:
    # A b-event projects to false on the only relevant atom, a.
    constraints = ("X a", "X !a")
    formula = " & ".join(f"({f})" for f in constraints)
    graph = build_factorized_progression_graph(formula)
    successor = graph.states[graph.trans[0][0]]
    combined_keys = {graph.roots[i].key for i in successor}

    separate_keys = set()
    for constraint in constraints:
        local = build_factorized_progression_graph(constraint)
        for i in local.states[local.trans[0][0]]:
            separate_keys.add(local.roots[i].key)
    assert combined_keys == separate_keys == {"a", "NOT(a)", "EVENTUALLY(true)"}

    eager = build_progression_dfa(formula)
    assert eager.states[eager.trans[eager.initial][0]] == FALSE


def test_two_satisfiable_roots_can_be_jointly_permanently_violated() -> None:
    compile_monitor = ProgressionRuleRunnerStructuredMonitor.compile
    strong = compile_monitor("X true")
    weak = compile_monitor("WX false")
    conjunction = compile_monitor("(X true) & (WX false)")
    event = {"a": True}

    assert strong.step(event) is Verdict.UNDECIDED
    assert weak.step(event) is Verdict.UNDECIDED
    assert strong.final_verdict() is Verdict.VIOLATE
    assert weak.final_verdict() is Verdict.SATISFY
    assert conjunction.step(event) is Verdict.VIOLATE

    # The empty continuation witnesses the weak branch. One more event
    # witnesses the strong branch and rejects the weak branch.
    assert strong.step(event) is Verdict.SATISFY
    assert weak.step(event) is Verdict.VIOLATE


def test_one_hot_validity_uses_only_permitted_transitions() -> None:
    graph = build_factorized_progression_graph("G !(a & b)")
    assert graph.atoms == ("a", "b")
    assert 0 in graph.accepting
    # Both legal letters return to the same accepting state. All words over
    # that alphabet, including the empty and one-letter words, are accepted.
    assert graph.trans[0][0b01] == graph.trans[0][0b10] == 0
    assert graph.trans[0][0b11] not in graph.accepting
    assert 0 not in graph.accepting_sinks
