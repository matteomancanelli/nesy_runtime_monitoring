"""Unit tests for Stage 0 (seconds). Run: python -m pytest -q experiments/repair/test_stage0.py"""

from __future__ import annotations

import random

import numpy as np

from experiments.repair import ltl_ast
from experiments.repair.stage0_core import Evaluator, Store
from experiments.repair.stage0_grammar import edits
from experiments.repair.stage0_search import is_success, run_s0, run_s1

ATOMS = ["a", "b", "c"]


def rand_formula(rng: random.Random, depth: int):
    if depth == 0 or rng.random() < 0.25:
        return ("ap", rng.choice(ATOMS))
    op = rng.choice(["not", "and", "or", "->", "X", "WX", "F", "G", "U", "R"])
    if op in ("not", "X", "WX", "F", "G"):
        return (op, rand_formula(rng, depth - 1))
    return (op, rand_formula(rng, depth - 1), rand_formula(rng, depth - 1))


def traces(seed: int, n=120, lmax=9):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(1, lmax + 1, size=n)
    L = int(lengths.max())
    codes = rng.integers(-1, len(ATOMS), size=(n, L)).astype(np.int16)  # -1 here = "other"
    codes[codes < 0] = 9
    pos = np.arange(L)[None, :]
    codes[pos >= lengths[:, None]] = -1
    obs = {a: (codes == i) for i, a in enumerate(ATOMS)}
    return codes, lengths, obs


def test_evaluator_matches_desk_table():
    rng = random.Random(1)
    codes, lengths, obs = traces(1)
    ref = ltl_ast.Table(obs, lengths)
    s = Store()
    ev = Evaluator(s, codes, lengths, {a: i for i, a in enumerate(ATOMS)})
    for _ in range(300):
        f = rand_formula(rng, 4)
        i = s.from_str(ltl_ast.to_str(f))
        assert np.array_equal(ev.verdict(i), ref.verdict(f)), ltl_ast.to_str(f)


def test_check_matches_full_evaluation():
    rng = random.Random(2)
    codes, lengths, _ = traces(2)
    s = Store()
    ev = Evaluator(s, codes, lengths, {a: i for i, a in enumerate(ATOMS)})
    for _ in range(60):
        f = s.from_str(ltl_ast.to_str(rand_formula(rng, 4)))
        es = edits(s, f, ATOMS)
        for e in rng.sample(es, min(25, len(es))):
            g = s.replace(f, e.path, e.new)
            assert s.replace_hash(f, e.path, e.new) == s.hashes[g]
            fresh = Evaluator(s, codes, lengths, ev.atom_code)
            assert np.array_equal(ev.check(f, e.path, e.new), fresh.verdict(g))
        for path, _n in s.occurrences(f):
            for const in (s.TRUE, s.FALSE):
                g = s.replace(f, path, const)
                fresh = Evaluator(s, codes, lengths, ev.atom_code)
                assert np.array_equal(ev.check(f, path, const), fresh.verdict(g))


def test_grammar_closed_under_inverses():
    rng = random.Random(3)
    s = Store()
    for _ in range(40):
        f = s.from_str(ltl_ast.to_str(rand_formula(rng, 4)))
        for e in edits(s, f, ATOMS):
            g = s.replace(f, e.path, e.new)
            back = {s.replace(g, e2.path, e2.new) for e2 in edits(s, g, ATOMS)}
            assert f in back, (s.to_str(f), e.kind, e.arg, s.to_str(g))


def test_methods_agree_on_success():
    rng = random.Random(4)
    codes, lengths, _ = traces(4, n=50)
    s = Store()
    ac = {a: i for i, a in enumerate(ATOMS)}
    for _ in range(15):
        target = s.from_str(ltl_ast.to_str(rand_formula(rng, 3)))
        ev = Evaluator(s, codes, lengths, ac)
        y = ev.verdict(target)
        es = edits(s, target, ATOMS)
        e = rng.choice(es)
        psi = s.replace(target, e.path, e.new)
        if np.array_equal(ev.verdict(psi), y):
            continue
        need = int((y == y).sum())
        for run in (run_s0, run_s1):
            r = run(s, ev, psi, ATOMS, y, need, budget=20_000)
            assert r.success_at is not None
            base, path, new, _d = r.found
            g = s.replace(base, path, new)
            fresh = Evaluator(s, codes, lengths, ac)
            assert is_success(fresh.verdict(g), y, need)
