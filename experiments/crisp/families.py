"""Phase 2 (E3) synthetic DFA-wall families: formulas, traces, direct evaluators.

Families (ROADMAP E3; author approval 2026-11-24):
- resp:   n disjoint responses  AND_i G(a_i -> F b_i), one-hot over 2n atoms
          plus "other". Minimal DFA 2^n states (set of pending obligations).
- delayG: G(a -> X^k b), Boolean alphabet over {a, b}.
- delayF: F(a & X^k b), Boolean alphabet over {a, b} (negative case for C3).

The direct evaluators below are the gate reference past Spot's wall. They are
written from the LTLf semantics of each family (strong next: X^k b at position
i is false when i + k is past the end), share no code with Spot, MONA, the
progression engine or any monitor, and return the same Labels as the Spot
table: stop-now bit at every prefix, final verdict, and the exact three-valued
label (0 undecided, 1 permanently satisfied, 2 permanently violated) over the
deployed alphabet.
"""

from __future__ import annotations

import numpy as np

FAMILIES = ("resp", "delayG", "delayF")


def spec(family: str, size: int):
    """-> (formula, atoms, alphabet, constraints for the root network)."""
    if family == "resp":
        cons = [f"G(a{i} -> F(b{i}))" for i in range(size)]
        atoms = tuple(x for i in range(size) for x in (f"a{i}", f"b{i}"))
        return " & ".join(f"({c})" for c in cons), atoms, "onehot", cons
    if family == "delayG":
        f = "G(a -> " + "X " * size + "b)"
        return f, ("a", "b"), "boolean", [f]
    if family == "delayF":
        f = "F(a & " + "X " * size + "b)"
        return f, ("a", "b"), "boolean", [f]
    raise ValueError(family)


# ------------------------------------------------------------ evaluators ----
class Labels:
    def __init__(self, final, stopnow=None, three=None):
        self.final = final
        self.stopnow = stopnow
        self.three = three


class FamilyReference:
    """Direct semantic evaluator with the monitors' labels(bits, lengths) API."""

    def __init__(self, family: str, size: int, atoms):
        self.family, self.size, self.atoms = family, size, tuple(atoms)

    def labels(self, bits: np.ndarray, lengths) -> Labels:
        bits = np.asarray(bits, dtype=bool)
        lengths = np.asarray(lengths, dtype=np.int64)
        b, L, _ = bits.shape
        stopnow = np.zeros((b, L), dtype=bool)
        three = np.zeros((b, L), dtype=np.int8)
        k = self.size
        for i in range(b):
            n = int(lengths[i])
            row = bits[i, :n]
            if self.family == "delayG":
                a, bb = row[:, 0], row[:, 1]
                for t in range(n):
                    # violated by some a_j: j + k past t (pending, not permanent)
                    # or b false at j + k <= t (permanent).
                    perm = any(a[j] and not bb[j + k] for j in range(0, t - k + 1))
                    pending = any(a[j] for j in range(max(0, t - k + 1), t + 1))
                    stopnow[i, t] = not perm and not pending
                    three[i, t] = 2 if perm else 0
            elif self.family == "delayF":
                a, bb = row[:, 0], row[:, 1]
                sat = False
                for t in range(n):
                    j = t - k
                    if j >= 0 and a[j] and bb[t]:
                        sat = True
                    stopnow[i, t] = sat
                    three[i, t] = 1 if sat else 0
            elif self.family == "resp":
                pending = np.zeros(k, dtype=bool)
                for t in range(n):
                    for m in range(k):
                        if row[t, 2 * m]:  # a_m
                            pending[m] = True
                        if row[t, 2 * m + 1]:  # b_m (one-hot: never together with a_m)
                            pending[m] = False
                    stopnow[i, t] = not pending.any()
                    three[i, t] = 0  # one-hot: any obligation can still be met or reopened
            else:
                raise ValueError(self.family)
        final = stopnow[np.arange(b), np.maximum(lengths - 1, 0)]
        return Labels(final, stopnow, three)


# ---------------------------------------------------------------- traces ----
def timing_traces(family: str, size: int, atoms, count: int, L: int, seed: int):
    """Traces timed by the protocol: Bernoulli(0.5) per atom per step on the
    Boolean families (as in Phase 1), a uniform one-hot letter (2n atoms plus
    'other') on resp. -> (bits, lengths)."""
    rng = np.random.default_rng(seed)
    n = len(atoms)
    if family == "resp":
        idx = rng.integers(0, n + 1, size=(count, L))
        bits = np.zeros((count, L, n), dtype=bool)
        r, c = np.nonzero(idx < n)
        bits[r, c, idx[r, c]] = True
    else:
        bits = rng.integers(0, 2, size=(count, L, n), dtype=np.int8).astype(bool)
    return bits, np.full(count, L, dtype=np.int64)


def gate_traces(family: str, size: int, atoms, L: int, seed: int):
    """Extra gate traces that reach both verdicts and every boundary: biased
    random traces, random lengths, and directed controls."""
    rng = np.random.default_rng(seed + 7919)
    n = len(atoms)
    sets = []
    count = 256
    lens = rng.integers(1, L + 1, size=count).astype(np.int64)
    if family == "resp":
        # b letters frequent, so many prefixes have no pending obligation.
        w = np.array([0.15 / size, 0.6 / size] * size + [0.25])
        idx = rng.choice(n + 1, size=(count, L), p=w / w.sum())
        bits = np.zeros((count, L, n), dtype=bool)
        r, c = np.nonzero(idx < n)
        bits[r, c, idx[r, c]] = True
        sets.append((bits, lens))
        ctrl = np.zeros((4, L, n), dtype=bool)
        ctrl[1, 0, 0] = True  # a_0 pending to the end
        ctrl[2, 0, 0] = True
        ctrl[2, 1, 1] = True  # a_0 then b_0
        for m in range(size):  # all obligations opened, then closed in reverse
            if m < L // 2:
                ctrl[3, m, 2 * m] = True
                if L - 1 - m > m:
                    ctrl[3, L - 1 - m, 2 * m + 1] = True
        sets.append((ctrl, np.full(4, L, dtype=np.int64)))
    else:
        pa, pb = (0.08, 0.9) if family == "delayG" else (0.15, 0.15)
        bits = np.stack([rng.random((count, L)) < pa, rng.random((count, L)) < pb], axis=-1)
        sets.append((bits, lens))
        k = size
        ctrl = []
        for spec_ in ([], [(0, "a"), (k, "b")], [(0, "a"), (k + 1, "b")],
                      [(L - k - 1, "a"), (L - 1, "b")], [(L - k, "a")], [(L - 1, "a")],
                      [(i, "a") for i in range(L)], [(i, "b") for i in range(L)]):
            x = np.zeros((L, 2), dtype=bool)
            for t, s in spec_:
                if 0 <= t < L:
                    x[t, 0 if s == "a" else 1] = True
            ctrl.append(x)
        sets.append((np.stack(ctrl), np.full(len(ctrl), L, dtype=np.int64)))
    bits = np.concatenate([s[0] for s in sets])
    lens = np.concatenate([s[1] for s in sets])
    return bits, lens
