"""WS-B harness: ∂LTLf product semantics vs exact probabilities (T3 sanity)."""

import itertools

import pytest
import torch

from experiments.fuzzy_exact.semantics import (
    CategoricalProduct,
    Streams,
    bernoulli_prefix_acceptance,
    brute_force,
    fuzzy_values,
    parse,
    unrolling_read_once,
)


@pytest.fixture(autouse=True)
def _float64():
    old = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(old)


def _gap(formula, length, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(64, length, 2, generator=g)
    fz = fuzzy_values(parse(formula), {"a": p[..., 0], "b": p[..., 1]}, length)[:, 0]
    ex = bernoulli_prefix_acceptance(formula, p, ["a", "b"])[:, -1]
    return (fz - ex).abs().max().item()


@pytest.mark.parametrize(
    "formula,length,read_once",
    [
        ("F(a & X b)", 6, True),
        ("a U b", 6, True),
        ("F(a) -> F(b)", 6, True),
        ("G(a -> F b)", 1, True),
        ("G(a -> F b)", 2, False),
        ("F(a & X a)", 2, True),
        ("F(a & X a)", 3, False),
        ("(!b U a) | G(!b)", 4, False),
    ],
)
def test_read_once_iff_exact(formula, length, read_once):
    flag = unrolling_read_once(parse(formula), length, lambda a, t: (a, t)).read_once
    assert flag is read_once
    gap = _gap(formula, length)
    assert (gap < 1e-12) is read_once


def test_categorical_oracle_matches_enumeration():
    streams = Streams((("x", ("x0", "x1", "x2")), ("y", ("y0", "y1"))))
    g = torch.Generator().manual_seed(1)
    probs = {
        "x": torch.softmax(torch.randn(2, 3, 3, generator=g), -1),
        "y": torch.softmax(torch.randn(2, 3, 2, generator=g), -1),
    }
    formula = "G(x0 -> F y1) & F x2"
    acc = CategoricalProduct(["G(x0 -> F y1)", "F x2"], streams).prefix_acceptance(
        probs
    )
    letters = streams.letters()
    obs = [
        {f"x{i}": lx == i for i in range(3)} | {f"y{i}": ly == i for i in range(2)}
        for lx, ly in letters
    ]

    def weight(t, li):
        return probs["x"][0, t, letters[li][0]] * probs["y"][0, t, letters[li][1]]

    for n in (1, 2, 3):
        assert abs(brute_force(formula, n, weight, obs) - acc[0, n - 1]) < 1e-12


def test_bernoulli_forward_matches_enumeration():
    g = torch.Generator().manual_seed(2)
    p = torch.rand(1, 3, 2, generator=g)
    acc = bernoulli_prefix_acceptance("a R b", p, ["a", "b"])
    letters = list(itertools.product([0, 1], repeat=2))
    obs = [{"a": bool(x), "b": bool(y)} for x, y in letters]

    def weight(t, li):
        a, b = letters[li]
        return (p[0, t, 0] if a else 1 - p[0, t, 0]) * (
            p[0, t, 1] if b else 1 - p[0, t, 1]
        )

    for n in (1, 2, 3):
        assert abs(brute_force("a R b", n, weight, obs) - acc[0, n - 1]) < 1e-12
