"""Tiny LTLf AST, edit grammar and offline subformula x position evaluator.

Used only by the WS-D repair desk check (`docs/reports/WS-D-repair.md`).
Formulas are nested tuples:

    ("ap", "a") | ("true",) | ("not", x) | ("and", x, y) | ("or", x, y)
    | ("->", x, y) | ("X", x) | ("WX", x) | ("F", x) | ("G", x)
    | ("U", x, y) | ("R", x, y)

`to_str` prints the repository's surface syntax so that the progression
builders in `src/monitors/progression/` can compile the same formula.

`Table` evaluates every subformula at every position of a batch of padded
finite traces (strong X false at the last position, nonempty traces). Columns
are memoised by structural key, so evaluating an edited formula recomputes
only the columns whose keys are new: the edited subtree and its ancestors.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

UNARY = ("not", "X", "WX", "F", "G")
BINARY = ("and", "or", "->", "U", "R")
TEMPORAL_UNARY = ("X", "WX", "F", "G")


def ap(name: str):
    return ("ap", name)


def to_str(f) -> str:
    op = f[0]
    if op == "ap":
        return f[1]
    if op == "true":
        return "true"
    if op == "not":
        return f"!({to_str(f[1])})"
    if op in ("X", "WX", "F", "G"):
        return f"{op}({to_str(f[1])})"
    sym = {"and": "&", "or": "|", "->": "->", "U": "U", "R": "R"}[op]
    return f"({to_str(f[1])} {sym} {to_str(f[2])})"


def size(f) -> int:
    return 1 + sum(size(c) for c in f[1:] if isinstance(c, tuple))


def atoms(f) -> set[str]:
    if f[0] == "ap":
        return {f[1]}
    out: set[str] = set()
    for c in f[1:]:
        if isinstance(c, tuple):
            out |= atoms(c)
    return out


def children(f):
    return [c for c in f[1:] if isinstance(c, tuple)]


def nodes(f, path=()) -> Iterator[tuple[tuple[int, ...], tuple]]:
    """Pre-order (path, subformula). A path indexes children 0/1."""
    yield path, f
    for i, c in enumerate(children(f)):
        yield from nodes(c, path + (i,))


def get(f, path):
    for i in path:
        f = children(f)[i]
    return f


def replace(f, path, new):
    if not path:
        return new
    kids = children(f)
    kids[path[0]] = replace(kids[path[0]], path[1:], new)
    return (f[0], *kids)


# ---------------------------------------------------------------------------
# Edit grammar
# ---------------------------------------------------------------------------

def templates(p: str, q: str):
    """Small Declare-style conjunct library used by the add-conjunct edit."""
    P, Q = ap(p), ap(q)
    return {
        "existence": ("F", P),
        "absence": ("G", ("not", P)),
        "response": ("G", ("->", P, ("F", Q))),
        "chain_response": ("G", ("->", P, ("X", Q))),
        "precedence": ("or", ("U", ("not", Q), P), ("G", ("not", Q))),
    }


def single_edits(f, alphabet: list[str]):
    """Yield (edit description, cost, path, edited formula).

    Grammar (cost in brackets):
      atom_sub    p -> q                                   [1]
      or_atom     psi -> psi | p                           [2]
      and_atom    psi -> psi & p,  psi & !p                [2]
      negate      psi -> !psi ; !x -> x                    [1]
      unary_swap  among X, WX, F, G                        [1]
      binary_swap & <-> | ; U <-> R ; -> <-> &             [1]
      delete      binary -> either child ; unary temporal -> child  [1]
      add_conj    phi -> phi & T(p, q), T in templates     [3]
    """
    for path, sub in nodes(f):
        op = sub[0]
        if op == "ap":
            for q in alphabet:
                if q != sub[1]:
                    yield (f"atom_sub {sub[1]}->{q}", 1, path, replace(f, path, ap(q)))
        for p in alphabet:
            if op != "true":
                yield (f"or_atom {p}", 2, path, replace(f, path, ("or", sub, ap(p))))
                yield (f"and_atom {p}", 2, path, replace(f, path, ("and", sub, ap(p))))
                yield (f"and_notatom {p}", 2, path,
                       replace(f, path, ("and", sub, ("not", ap(p)))))
        if op == "not":
            yield ("unnegate", 1, path, replace(f, path, sub[1]))
        else:
            yield ("negate", 1, path, replace(f, path, ("not", sub)))
        if op in TEMPORAL_UNARY:
            for o in TEMPORAL_UNARY:
                if o != op:
                    yield (f"unary_swap {op}->{o}", 1, path, replace(f, path, (o, sub[1])))
            yield (f"delete {op}", 1, path, replace(f, path, sub[1]))
        if op in BINARY:
            swaps = {"and": ["or"], "or": ["and"], "U": ["R"], "R": ["U"], "->": ["and"]}[op]
            for o in swaps:
                yield (f"binary_swap {op}->{o}", 1, path, replace(f, path, (o, sub[1], sub[2])))
            yield (f"delete {op} keep0", 1, path, replace(f, path, sub[1]))
            yield (f"delete {op} keep1", 1, path, replace(f, path, sub[2]))
    for p in alphabet:
        for q in alphabet:
            for name, t in templates(p, q).items():
                if name in ("existence", "absence") and q != alphabet[0]:
                    continue  # unary templates: one copy per p
                if name not in ("existence", "absence") and p == q:
                    continue
                yield (f"add_conj {name}({p},{q})", 3, (), ("and", f, t))


def key(f) -> str:
    return to_str(f)


# ---------------------------------------------------------------------------
# Offline subformula x position table
# ---------------------------------------------------------------------------

class Table:
    """Memoised column evaluator over a fixed padded batch of traces.

    `obs[a]` is a bool array (n_traces, L). `lengths` holds each trace's
    length (>= 1). Column for subformula g is a bool array (n_traces, L)
    giving `w, i |= g` for i < len(w); entries at i >= len(w) are unused.
    `computed` counts column evaluations (the unit of work).
    """

    def __init__(self, obs: dict[str, np.ndarray], lengths: np.ndarray) -> None:
        self.obs = obs
        self.lengths = lengths
        n, L = next(iter(obs.values())).shape
        self.n, self.L = n, L
        pos = np.arange(L)[None, :]
        self.has_next = pos + 1 < lengths[:, None]  # (n, L)
        self.cache: dict[str, np.ndarray] = {}
        self.computed = 0

    def col(self, f) -> np.ndarray:
        k = key(f)
        c = self.cache.get(k)
        if c is not None:
            return c
        c = self._eval(f)
        self.cache[k] = c
        self.computed += 1
        return c

    def verdict(self, f) -> np.ndarray:
        return self.col(f)[:, 0]

    def _shift(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[:, :-1] = x[:, 1:]
        return out

    def _eval(self, f) -> np.ndarray:
        op = f[0]
        n, L = self.n, self.L
        if op == "ap":
            a = self.obs.get(f[1])
            return a.copy() if a is not None else np.zeros((n, L), bool)
        if op == "true":
            return np.ones((n, L), bool)
        if op == "not":
            return ~self.col(f[1])
        if op == "and":
            return self.col(f[1]) & self.col(f[2])
        if op == "or":
            return self.col(f[1]) | self.col(f[2])
        if op == "->":
            return ~self.col(f[1]) | self.col(f[2])
        if op == "X":
            return self.has_next & self._shift(self.col(f[1]))
        if op == "WX":
            return ~self.has_next | self._shift(self.col(f[1]))
        x = self.col(f[1])
        y = self.col(f[2]) if op in ("U", "R") else None
        out = np.zeros((n, L), bool)
        nxt = np.zeros(n, bool)
        for i in range(L - 1, -1, -1):
            hn = self.has_next[:, i]
            if op == "F":
                cur = x[:, i] | (hn & nxt)
            elif op == "G":
                cur = x[:, i] & (~hn | nxt)
            elif op == "U":
                cur = y[:, i] | (x[:, i] & hn & nxt)
            elif op == "R":
                cur = y[:, i] & (x[:, i] | ~hn | nxt)
            else:
                raise ValueError(op)
            out[:, i] = cur
            nxt = cur
        return out


def random_traces(rng: np.random.Generator, alphabet: list[str], n: int,
                  lmin: int, lmax: int, other: float = 0.2):
    """One-hot (single-event) traces; with probability `other` no atom holds."""
    lengths = rng.integers(lmin, lmax + 1, size=n)
    L = int(lengths.max())
    k = len(alphabet)
    ev = rng.integers(0, k, size=(n, L))
    none = rng.random((n, L)) < other
    obs = {}
    for j, a in enumerate(alphabet):
        obs[a] = (ev == j) & ~none
    return obs, lengths
