"""Declared Q1 follow-up corpus, exact final-language checks, and arrival clocks.

Generated Declare combinations are stress specifications, not observed workflow
models or a population sample. Two input domains distinguish arbitrary atom
sets from single-event process logs (empty observation means an other event).
"""

from __future__ import annotations

import re
import sys
import types
from collections import deque
from dataclasses import dataclass
from itertools import combinations, product

from src.benchmarks.formulas import DECLARE_SUITE
from src.formula.compiler import compile_ltlf
from src.monitors.base import Verdict
from src.monitors.rulerunner.engine import RuleEngine, RuleEngineState


@dataclass(frozen=True)
class WorkflowCase:
    identity: str
    category: str
    formula: str
    clauses: tuple[str, ...]


def workflow_corpus() -> tuple[WorkflowCase, ...]:
    templates = {f.name: f.formula for f in DECLARE_SUITE}
    # Standard ChainPrecedence also forbids its target at the initial position.
    # Correct only this new corpus; historical benchmark strings stay frozen.
    templates["chain_precedence"] = "!b & G(X(b) -> a)"
    names = list(templates)

    def clause(name, first="a", second="b"):
        return re.sub(
            r"\b[ab]\b", lambda m: {"a": first, "b": second}[m[0]], templates[name]
        )

    cases = []

    def add(identity, category, clauses):
        cases.append(
            WorkflowCase(
                identity,
                category,
                " & ".join(f"({c})" for c in clauses),
                tuple(clauses),
            )
        )

    for name in names:
        add(name, "single_template", [clause(name)])
    for left, right in combinations(names, 2):
        add(f"same_{left}_{right}", "same_pair", [clause(left), clause(right)])
    for i, name in enumerate(names):
        other = names[(i + 1) % len(names)]
        add(f"serial_{name}", "serial", [clause(name), clause(name, "b", "c")])
        add(f"fork_{name}", "fork", [clause(name), clause(name, "a", "c")])
        add(
            f"mixed_serial_{name}_{other}",
            "mixed_serial",
            [clause(name), clause(other, "b", "c")],
        )
        add(
            f"mixed_reverse_{name}_{other}",
            "mixed_reverse",
            [clause(name), clause(other, "b", "a")],
        )
        add(
            f"triangle_{name}",
            "triangle",
            [clause(name), clause(name, "b", "c"), clause(name, "a", "c")],
        )
    # Five constraints explicitly present in the university-enrolment example
    # of Di Ciccio & Montali (2022), pp. 5--6 and Fig. 11 of the preprint.
    # This is an excerpt, not the complete process model or an observed log.
    add(
        "university_enrolment_excerpt",
        "published_excerpt",
        [
            "G(pay -> X pre)",
            "(!pre) U pay | G(!pre)",
            "(!enrol) U pre | G(!enrol)",
            "(!enrol) U upload | G(!enrol)",
            "G(pre -> !X F pre)",
        ],
    )
    return tuple(cases)


def certify_final_domain(formula: str, domain: str, max_states: int = 30_000) -> dict:
    """Shortest final-language refutation, or exhausted-product certificate.

    Only final acceptance is classified here. Canonical permanent-prefix labels
    under a restricted alphabet would require domain-specific reachability; we
    intentionally make no such claim. Refutation stops at its first BFS witness.
    """
    if domain not in {"arbitrary_sets", "single_event"}:
        raise ValueError(domain)
    dfa = compile_ltlf(formula)
    engine = RuleEngine.from_formula(formula)
    atoms = tuple(sorted(set(dfa.atoms) | set(engine.atoms)))
    alphabet = [
        frozenset(a for a, b in zip(atoms, bits, strict=True) if b)
        for bits in product((False, True), repeat=len(atoms))
    ]
    if domain == "single_event":
        alphabet = [s for s in alphabet if len(s) <= 1]
    # Nonempty satisfiability separates genuine safety from vacuous agreement.
    reachable, todo = {dfa.initial}, deque([dfa.initial])
    satisfiable = False
    while todo:
        state = todo.popleft()
        for symbol in alphabet:
            nxt = dfa.step(state, {a: True for a in symbol})
            satisfiable |= nxt in dfa.accepting
            if nxt not in reachable:
                reachable.add(nxt)
                todo.append(nxt)

    initial = (engine.state().active, None, dfa.initial)
    parents = {initial: None}
    queue = deque([initial])
    witness = None
    status = "certified"
    if engine.final_verdict() is not (
        Verdict.SATISFY if dfa.initial in dfa.accepting else Verdict.VIOLATE
    ):
        witness, status = [], "refuted"
    while queue and witness is None:
        current = queue.popleft()
        active, decided, q = current
        for symbol in alphabet:
            obs = {a: True for a in symbol}
            engine.load_state(
                RuleEngineState(active, frozenset(), decided is not None, decided)
            )
            engine.step(obs)
            final = engine.final_verdict()
            state = engine.state()
            nxt_q = dfa.step(q, obs)
            expected = Verdict.SATISFY if nxt_q in dfa.accepting else Verdict.VIOLATE
            if final is not expected:
                path = [sorted(symbol)]
                cursor = current
                while parents[cursor] is not None:
                    cursor, previous = parents[cursor]
                    path.append(sorted(previous))
                witness, status = list(reversed(path)), "refuted"
                break
            successor = (state.active, state.decided, nxt_q)
            if successor not in parents:
                if len(parents) >= max_states:
                    status = "incomplete"
                    queue.clear()
                    break
                parents[successor] = (current, symbol)
                queue.append(successor)
    if witness is not None:
        engine.reset()
        replay_q = dfa.initial
        for symbol in witness:
            obs = {a: True for a in symbol}
            engine.step(obs)
            replay_q = dfa.step(replay_q, obs)
        assert (engine.final_verdict() is Verdict.SATISFY) != (
            replay_q in dfa.accepting
        )
    return {
        "domain": domain,
        "status": status,
        "product_states": len(parents),
        "dfa_states": len(dfa.states),
        "domain_reachable_dfa_states": len(reachable),
        "nonempty_satisfiable": bool(satisfiable),
        "witness": witness,
        "witness_length": len(witness) if witness is not None else None,
    }


def delay_formula(k: int) -> str:
    if k < 1:
        raise ValueError("positive delay required")
    return "F (a & " + "X " * k + "b)"


def resident_object_bytes(root: object) -> int:
    """Deduplicated Python object sizes; excludes tensor/array backing storage.

    Include function closures (DFA guards) but not global modules/code. This is
    an accounting convention, not process RSS or an intrinsic representation
    lower bound. Add the separately reported tensor/array backing bytes.
    """
    seen = set()

    def visit(value):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        size = sys.getsizeof(value)
        if isinstance(value, dict):
            return size + sum(visit(k) + visit(v) for k, v in value.items())
        if isinstance(value, (tuple, list, set, frozenset, deque)):
            return size + sum(map(visit, value))
        if isinstance(value, types.FunctionType):
            return size + sum(visit(c.cell_contents) for c in (value.__closure__ or ()))
        if type(value).__module__.startswith("src.") and hasattr(value, "__dict__"):
            return size + visit(vars(value))
        return size

    return visit(root)


def arrival_schedule(
    length: int, interval_s: float, end_grace_s: float = 0, burst_gap_s: float = 0
) -> tuple[float, ...]:
    """Virtual arrivals followed by END, with a gap before observation one.

    Explicit END may coincide with the final observation. It is not an extra
    arrival interval. All times are experimental assumptions, not measured logs.
    """
    if length < 1 or min(interval_s, end_grace_s, burst_gap_s) < 0:
        raise ValueError("requires positive length and nonnegative times")
    arrivals = [i * interval_s + (burst_gap_s if i else 0) for i in range(length)]
    return (*arrivals, arrivals[-1] + end_grace_s)


def arrival_delay(schedule: tuple[float, ...], canonical: int, reported: int) -> float:
    if not 0 <= canonical <= reported < len(schedule):
        raise ValueError("invalid decision indices")
    return schedule[reported] - schedule[canonical]
