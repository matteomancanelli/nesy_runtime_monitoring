"""RP1 checks: evaluators agree, the lasso translation is exact, DFA sampling
stays in the language, and MaxSAT and S0 agree on a small task."""

import random

import numpy as np
import pytest

from experiments.repair.stage0_core import Evaluator, Store
from experiments.rp1_repair.core import (BINARY, UNARY, Constraint, FiniteEval, LassoEval, ap,
                                         from_str, model_formula, pad, parse_prefix, to_lasso_ltl,
                                         to_prefix, to_str)

ACTS = ["a0", "a1", "a2", "a3"]


def _rf(rng, d):
    if d == 0 or rng.random() < 0.25:
        return ap(rng.choice(ACTS))
    op = rng.choice(UNARY + BINARY)
    return (op, _rf(rng, d - 1)) if op in UNARY else (op, _rf(rng, d - 1), _rf(rng, d - 1))


def test_evaluators_and_translation():
    rng = random.Random(0)
    traces = [[rng.randrange(4) for _ in range(rng.randint(1, 9))] for _ in range(200)]
    fe, le = FiniteEval(traces, ACTS), LassoEval(traces, ACTS)
    s = Store()
    c, l = pad(traces)
    ev = Evaluator(s, c, l, {a: i for i, a in enumerate(ACTS)})
    for _ in range(300):
        f = _rf(rng, 4)
        v = fe.verdict(f)
        assert (v == ev.verdict(s.from_str(to_str(f)))).all()
        assert (v == le.verdict(to_lasso_ltl(f))).all()
        assert from_str(to_str(f)) == f


def test_prefix_roundtrip():
    f = to_lasso_ltl(model_formula([Constraint("response", "a0", "a1"),
                                    Constraint("precedence", "a2", "a3")]))
    assert parse_prefix(to_prefix(f)) == f


def test_dfa_sampling():
    pytest.importorskip("zss")
    from experiments.rp1_repair.data import DFA

    f = model_formula([Constraint("response", "a0", "a1"), Constraint("chain_response", "a2", "a3")])
    d = DFA(to_str(f), ACTS)
    ws = d.sample(random.Random(1), 200, 4, 12)
    assert FiniteEval(ws, ACTS).verdict(f).all()
    nd = DFA(f"!({to_str(f)})", ACTS)
    assert not FiniteEval(nd.sample(random.Random(2), 200, 4, 12), ACTS).verdict(f).any()


def test_maxsat_matches_s0_on_small_task():
    pytest.importorskip("pysat")
    from experiments.rp1_repair.maxsmt import run_maxsat
    from experiments.rp1_repair.search import Problem, run_s0
    from experiments.rp1_repair.tasks import make_task

    t = make_task(1, 2, 6, 1, 20, 4, 8, 0.0)
    pb = Problem(from_str(t["phi0"]), t["acts"], t["pos"], [], t["ref"][:50], 0.0, t["lambda"])
    a, b = run_s0(pb, 60), run_maxsat(pb, 60)
    assert a["status"] == "exhausted" and b["status"] == "optimal"
    # MaxSAT's optimum over non-nested edits is never worse than S0's best single edit
    assert b["solver_cost"] <= a["best_J"] + 1e-9 or a["best_ted"] > 1
    assert np.isfinite(a["best_J"])
