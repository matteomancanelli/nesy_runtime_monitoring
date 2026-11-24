"""Spot table vs the lazy progression engine (independent of Spot and MONA).

Run: data/venv-deepdfa/bin/python -m pytest -q experiments/crisp/test_spot_dfa.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from monitors import DFAMonitor  # noqa: E402

FORMULAS = [
    ("X X a", ("a",)),
    ("F(((a & b) | ((a & c) | (a & d))))", ("a", "b", "c", "d")),
    ("F (a & X b)", ("a", "b")),
    ("(X a) & X (X a)", ("a",)),
    ("G X a", ("a",)),
    ("a U (b & X c)", ("a", "b", "c")),
    ("G(a -> F b)", ("a", "b")),
    ("G(a -> X((!a) U b))", ("a", "b")),
    ("!b & G(X(b) -> a)", ("a", "b")),
    ("(((!(b) U a) | G(!(b))) & G(b -> !(X(!(((!(b) U a) | G(!(b))))))))", ("a", "b")),
]


def progression_labels(formula, atoms, bits):
    from src.monitors.base import Verdict
    from src.monitors.progression.engine import ProgressionEngine

    eng = ProgressionEngine.compile(formula)
    out = []
    for tr in bits:
        eng.reset()
        row = []
        for cell in tr:
            eng.step(dict(zip(atoms, map(bool, cell))))
            row.append(eng.final_verdict() is Verdict.SATISFY)
        out.append(row)
    return np.array(out)


@pytest.mark.parametrize("formula,atoms", FORMULAS)
def test_boolean_alphabet(formula, atoms):
    rng = np.random.default_rng(7)
    bits = rng.integers(0, 2, size=(200, 12, len(atoms))).astype(bool)
    mon = DFAMonitor(formula, atoms, "boolean")
    got = mon.labels(bits, np.full(len(bits), 12))
    assert (got.stopnow == progression_labels(formula, atoms, bits)).all()
    # Monitor run() agrees with labels() in both modes.
    for mode in ("capacity", "deployment"):
        fin, _ = mon.run(bits, np.full(len(bits), 12), mode)
        assert list(got.final) == fin


@pytest.mark.parametrize("formula,atoms", FORMULAS[6:])
def test_onehot_alphabet(formula, atoms):
    rng = np.random.default_rng(8)
    codes = rng.integers(0, len(atoms) + 1, size=(200, 15))
    bits = np.zeros((200, 15, len(atoms)), dtype=bool)
    for j in range(len(atoms)):
        bits[:, :, j] = codes == j
    mon = DFAMonitor(formula, atoms, "onehot")
    got = mon.labels(bits, np.full(200, 15))
    assert (got.stopnow == progression_labels(formula, atoms, bits)).all()


@pytest.mark.parametrize("k", [1, 3, 6, 10])
def test_delay_family(k):
    f = "F (a & " + "X " * k + "b)"
    mon = DFAMonitor(f, ("a", "b"), "boolean")
    assert mon.table.n_states == 2**k + 1
    rng = np.random.default_rng(k)
    bits = rng.random((300, 32, 2)) < 0.3
    exp = np.array([any(t[i, 0] and t[i + k, 1] for i in range(32 - k)) for t in bits])
    assert (mon.labels(bits, np.full(300, 32)).final == exp).all()
