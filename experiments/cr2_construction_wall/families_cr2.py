"""CR2 families, traces and the independent reference evaluator.

Families (PIANO-ATTACCO-2026-12, CR2):
- resp        n disjoint responses AND_i G(a_i -> F b_i), one-hot (frozen WS-A
              family; local automata solve it: one 2-state DFA per conjunct).
- delayG      G(a -> X^k b), Boolean over {a, b} (one formula: local = global).
- delayF      F(a & X^k b): the counter-case, where the network grows as 2^k.
- nestedG     G(a -> X^k (b | X^j c)), j = 3, Boolean over {a, b, c} (new;
              one formula, so local automata coincide with the global DFA).
- declare_mix n Declare constraints (Winkler/BPIC template encodings) over a
              shared activity pool, one-hot (new; local automata solve it).

Traces. One-hot families: length 32 (as in CR1). Delay families: length
2k + 10 (nestedG: 2(k + j) + 10) with an early trigger, so every obligation
can mature at the largest k, and with the response present / absent at the
exact step in alternating traces.

Reference. ``LTLfEvaluator`` evaluates the formula directly from the LTLf
finite-trace semantics on every prefix (strong X false at the last position,
weak X true). It shares only the parser with the network and nothing with Spot,
Lydia, progression or any monitor. The frozen direct family evaluators of
WS-A (experiments/crisp/families.FamilyReference) are the reference for resp,
delayG and delayF; the gate phase cross-checks the two evaluators.
"""

from __future__ import annotations

import numpy as np

FAMILIES = ("resp", "delayG", "delayF", "nestedG", "declare_mix")
NESTED_J = 3
ONEHOT_L = 32
DECLARE_SEED = 20261209

# Winkler/BPIC encodings (results/winkler_pm/models_i0.75__s0.8.json), with
# A, B placeholders. Every template is satisfied by a trace of 'other' letters,
# so every conjunction is satisfiable.
DECLARE_TEMPLATES = {
    "response": "(G((A) -> F(B)))",
    "precedence": "(((!(B))U(A)) | G(!(B)))",
    "alternate_response": "(G((A) -> X((!(A)U( B)))))",
    "alternate_precedence": "(((!(B) U A) | G(!(B))) & G(B -> !(X(!(((!(B) U A) | G(!(B))))))))",
    "chain_response": "(G((A) -> X(B)))",
    "chain_precedence": "(!(B) & G(X(B) -> A))",
    "not_chain_response": "G(A -> !(X(B)))",
    "responded_existence": "(F(A) -> F(B))",
}


def declare_constraints(n: int):
    """First n constraints of one fixed seeded sequence (sizes are nested).
    Constraint i draws its two activities from a pool of i // 2 + 2, so
    activities are shared and the alphabet grows with n."""
    rng = np.random.default_rng(DECLARE_SEED)
    names = list(DECLARE_TEMPLATES)
    out, seen = [], set()
    for i in range(n):
        pool = i // 2 + 2
        while True:  # distinct constraints (redraw duplicates)
            t = names[int(rng.integers(len(names)))]
            a, b = (int(x) for x in rng.choice(pool, size=2, replace=False))
            if (t, a, b) not in seen:
                break
        seen.add((t, a, b))
        f = DECLARE_TEMPLATES[t].replace("A", f"a{a}").replace("B", f"a{b}")
        out.append((f"{t}[a{a},a{b}]", f))
    return out


def spec(family: str, size: int):
    """-> (formula, atoms, alphabet, constraints, L)."""
    if family in ("resp", "delayG", "delayF"):
        import families as wsa  # experiments/crisp

        f, atoms, alphabet, cons = wsa.spec(family, size)
        L = ONEHOT_L if family == "resp" else 2 * size + 10
        return f, atoms, alphabet, cons, L
    if family == "nestedG":
        f = "G(a -> " + "X " * size + "(b | " + "X " * NESTED_J + "c))"
        return f, ("a", "b", "c"), "boolean", [f], 2 * (size + NESTED_J) + 10
    if family == "declare_mix":
        cons = [c for _, c in declare_constraints(size)]
        used = sorted({int(x[1:]) for c in cons for x in _atoms_in(c)})
        atoms = tuple(f"a{i}" for i in used)
        return " & ".join(cons), atoms, "onehot", cons, ONEHOT_L
    raise ValueError(family)


def _atoms_in(formula: str):
    import re

    return set(re.findall(r"\ba\d+\b", formula))


def delay_of(family: str, size: int):
    """(k, j) for the delay families (j = 0 for delayG / delayF)."""
    return (size, NESTED_J) if family == "nestedG" else (size, 0)


# ---------------------------------------------------------------- traces ----
def timing_traces(family: str, size: int, atoms, count: int, L: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(atoms)
    if family in ("resp", "declare_mix"):
        idx = rng.integers(0, n + 1, size=(count, L))  # uniform one-hot letter (or 'other')
        bits = np.zeros((count, L, n), dtype=bool)
        r, c = np.nonzero(idx < n)
        bits[r, c, idx[r, c]] = True
        return bits, np.full(count, L, dtype=np.int64)
    k, j = delay_of(family, size)
    p = {"a": 0.1, "b": 0.5, "c": 0.5}
    bits = np.stack([rng.random((count, L)) < p[a] for a in atoms], axis=-1)
    t0 = rng.integers(0, 5, size=count)
    for i in range(count):  # early trigger; response present / absent at the exact step
        bits[i, t0[i], 0] = True
        if t0[i] + k < L:
            bits[i, t0[i] + k, 1] = (i % 2 == 0)
        if family == "nestedG" and t0[i] + k + j < L and i % 2 == 1:
            bits[i, t0[i] + k + j, 2] = (i % 4 == 1)
    return bits, np.full(count, L, dtype=np.int64)


def gate_traces(family: str, size: int, atoms, L: int, seed: int):
    """Extra correctness traces: biased random traces with random lengths
    and directed controls, reaching both verdicts and every boundary."""
    if family in ("resp", "delayG", "delayF"):
        import families as wsa

        return wsa.gate_traces(family, size, atoms, L, seed)
    rng = np.random.default_rng(seed + 7919)
    n = len(atoms)
    count = 256
    lens = rng.integers(1, L + 1, size=count).astype(np.int64)
    if family == "declare_mix":
        sets = []
        for bias in (0.0, 0.5):
            w = np.ones(n + 1)
            w[n] = 1.0 + bias * n  # more 'other' letters: fewer obligations
            idx = rng.choice(n + 1, size=(count // 2, L), p=w / w.sum())
            bits = np.zeros((count // 2, L, n), dtype=bool)
            r, c = np.nonzero(idx < n)
            bits[r, c, idx[r, c]] = True
            sets.append(bits)
        ctrl = np.zeros((2 + n, L, n), dtype=bool)  # all 'other'; then each activity alone at t=0
        for m in range(n):
            ctrl[2 + m, 0, m] = True
        ctrl[1, :, 0] = True  # the first activity at every step
        bits = np.concatenate(sets + [ctrl])
        lens = np.concatenate([lens, rng.integers(1, L + 1, size=len(ctrl)).astype(np.int64)])
        lens[count:count + 2] = L
        return bits, lens
    # nestedG
    k, j = delay_of(family, size)
    bits = np.stack([rng.random((count, L)) < pa for pa in (0.08, 0.6, 0.5)], axis=-1)
    ctrl = []
    for spec_ in ([], [(0, 0), (k, 1)], [(0, 0), (k + j, 2)], [(0, 0), (k + j + 1, 2)],
                  [(0, 0)], [(L - k - 1, 0), (L - 1, 1)], [(L - k - j - 1, 0), (L - 1, 2)],
                  [(L - 1, 0)], [(i, 0) for i in range(L)] + [(i, 1) for i in range(L)],
                  [(i, 0) for i in range(L)] + [(i, 2) for i in range(L)]):
        x = np.zeros((L, 3), dtype=bool)
        for t, s in spec_:
            if 0 <= t < L:
                x[t, s] = True
        ctrl.append(x)
    return (np.concatenate([bits, np.stack(ctrl)]),
            np.concatenate([lens, np.full(len(ctrl), L, dtype=np.int64)]))


# ------------------------------------------------------------- reference ----
class Labels:
    def __init__(self, final, stopnow):
        self.final = final
        self.stopnow = stopnow


class LTLfEvaluator:
    """Direct LTLf finite-trace semantics on every prefix, vectorized over
    traces. stopnow[i, t] = (w_i[0..t] |= phi)."""

    def __init__(self, formula: str, atoms):
        from src.monitors.rulerunner.parse_tree import parse

        self.root = parse(formula)
        self.atoms = tuple(atoms)
        self.order = list(self.root.subformulae())  # bottom-up, root last

    def _eval(self, bits, n):
        from src.monitors.rulerunner.parse_tree import Op

        B = bits.shape[0]
        v = {}
        for node in self.order:
            op, ch = node.op, [v[c.key] for c in node.children] if node.children else []
            if op is Op.ATOM:
                if node.atom in ("true", "True"):
                    x = np.ones((B, n), dtype=bool)
                elif node.atom in ("false", "False"):
                    x = np.zeros((B, n), dtype=bool)
                elif node.atom in self.atoms:
                    x = bits[:, :n, self.atoms.index(node.atom)].copy()
                else:
                    x = np.zeros((B, n), dtype=bool)  # atom outside the deployed alphabet
            elif op is Op.NOT:
                x = ~ch[0]
            elif op is Op.AND:
                x = ch[0] & ch[1]
            elif op is Op.OR:
                x = ch[0] | ch[1]
            elif op is Op.IMPLIES:
                x = ~ch[0] | ch[1]
            elif op in (Op.NEXT, Op.WEAK_NEXT):
                x = np.empty((B, n), dtype=bool)
                x[:, : n - 1] = ch[0][:, 1:]
                x[:, n - 1] = op is Op.WEAK_NEXT
            elif op is Op.EVENTUALLY:
                x = np.logical_or.accumulate(ch[0][:, ::-1], axis=1)[:, ::-1]
            elif op is Op.ALWAYS:
                x = np.logical_and.accumulate(ch[0][:, ::-1], axis=1)[:, ::-1]
            elif op in (Op.UNTIL, Op.RELEASE):
                a, b = ch
                x = np.empty((B, n), dtype=bool)
                x[:, n - 1] = b[:, n - 1]
                for i in range(n - 2, -1, -1):
                    if op is Op.UNTIL:
                        x[:, i] = b[:, i] | (a[:, i] & x[:, i + 1])
                    else:
                        x[:, i] = b[:, i] & (a[:, i] | x[:, i + 1])
            else:
                raise ValueError(op)
            v[node.key] = x
        return v[self.root.key][:, 0]

    def labels(self, bits, lengths) -> Labels:
        bits = np.asarray(bits, dtype=bool)
        lengths = np.asarray(lengths, dtype=np.int64)
        b, L, _ = bits.shape
        stop = np.zeros((b, L), dtype=bool)
        for n in range(1, L + 1):
            stop[:, n - 1] = self._eval(bits, n)
        valid = np.arange(L)[None, :] < lengths[:, None]
        stop &= valid
        final = stop[np.arange(b), np.maximum(lengths - 1, 0)]
        return Labels(final, stop)


def reference(family: str, size: int, formula: str, atoms):
    """The gate reference of the grid: WS-A direct evaluators where they
    exist, the LTLf evaluator otherwise."""
    if family in ("resp", "delayG", "delayF"):
        import families as wsa

        return wsa.FamilyReference(family, size, atoms)
    return LTLfEvaluator(formula, atoms)
