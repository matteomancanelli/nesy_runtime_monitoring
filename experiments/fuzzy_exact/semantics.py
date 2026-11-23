"""Product-fuzzy LTLf values (∂LTLf) and exact probabilities, for WS-B (H2, H3).

Fuzzy side: the ∂LTLf product semantics, reimplemented from the paper
(arXiv 2608.16443, Sec. 4.1-4.2): x⊗y = xy, x⊕y = x+y-xy, ⊖x = 1-x,
x⇒y = (⊖x)⊕y; X is 0 and WX is 1 at the last instant; F, G, U and R
use their expansion laws. The verdict is the value at position 0. The upstream
implementation (third_party/DiffLTLf) is used only as a cross-check
(upstream_check.py).

Exact side, two input laws:
- ``bernoulli``: every atom/time cell is an independent Bernoulli variable.
  Ground truth is the forward belief of the MONA DFA (reused from
  ``SparseProbabilityDFA``), or our probabilistic monitor where it admits the
  formula.
- ``categorical``: atoms are classes of streams. At each time each stream holds
  exactly one class, independently across streams and times. This is the law
  ∂LTLf's generator samples from (one uniform class per stream and step). Ground
  truth is an exact forward pass over the product of the per-root MONA DFAs,
  over the enumerated joint letters.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from src.formula.compiler import compile_ltlf
from src.monitors.rulerunner.parse_tree import Node, Op
from src.monitors.rulerunner.parse_tree import parse as _parse
from src.monitors.sparse_probability import SparseProbabilityDFA


@lru_cache(maxsize=None)
def parse(formula: str) -> Node:
    """Cached parse: building the ltlf2dfa lark parser dominates otherwise."""
    return _parse(formula)


# --------------------------------------------------------------------------
# Fuzzy product semantics (∂LTLf)


def _and(x, y):
    return x * y


def _or(x, y):
    return x + y - x * y


def _implies(x, y):
    return _or(1 - x, y)


def fuzzy_values(root: Node, values: dict[str, torch.Tensor], length: int):
    """Return v(φ, λ, i) for i = 0..length-1 as a (batch, length) tensor.

    ``values`` maps each atom to a (batch, length) tensor in [0, 1].
    The trace is nonempty and every row has the same length.
    """
    if length < 1:
        raise ValueError("∂LTLf evaluates nonempty traces")
    reference = next(iter(values.values())) if values else None
    memo: dict[str, torch.Tensor] = {}

    def const(c: float) -> torch.Tensor:
        if reference is None:
            return torch.full((1, length), c, dtype=torch.float64)
        return torch.full_like(reference, c)

    def ev(node: Node) -> torch.Tensor:
        hit = memo.get(node.key)
        if hit is not None:
            return hit
        op = node.op
        if op is Op.ATOM:
            if node.atom in ("true", "false"):
                out = const(float(node.atom == "true"))
            else:
                out = values[node.atom]
        elif op is Op.NOT:
            out = 1 - ev(node.children[0])
        elif op in (Op.AND, Op.OR, Op.IMPLIES):
            a, b = ev(node.children[0]), ev(node.children[1])
            out = {Op.AND: _and, Op.OR: _or, Op.IMPLIES: _implies}[op](a, b)
        elif op in (Op.NEXT, Op.WEAK_NEXT):
            c = ev(node.children[0])
            pad = 0.0 if op is Op.NEXT else 1.0
            out = torch.cat((c[:, 1:], torch.full_like(c[:, :1], pad)), dim=1)
        elif op is Op.ALWAYS:
            c = ev(node.children[0])
            out = torch.flip(torch.cumprod(torch.flip(c, [1]), dim=1), [1])
        elif op is Op.EVENTUALLY:
            c = ev(node.children[0])
            out = 1 - torch.flip(torch.cumprod(torch.flip(1 - c, [1]), dim=1), [1])
        elif op in (Op.UNTIL, Op.RELEASE):
            phi, psi = ev(node.children[0]), ev(node.children[1])
            cols = [None] * length
            # The X/WX after the last instant contributes 0 (U) or 1 (R).
            nxt = (
                torch.zeros_like(psi[:, 0])
                if op is Op.UNTIL
                else torch.ones_like(psi[:, 0])
            )
            for t in range(length - 1, -1, -1):
                if op is Op.UNTIL:
                    nxt = _or(psi[:, t], _and(phi[:, t], nxt))
                else:
                    nxt = _and(psi[:, t], _or(phi[:, t], nxt))
                cols[t] = nxt
            out = torch.stack(cols, dim=1)
        else:  # pragma: no cover
            raise AssertionError(op)
        memo[node.key] = out
        return out

    return ev(root)


def fuzzy_prefix_verdicts(root: Node, values: dict[str, torch.Tensor], length: int):
    """v(φ, λ[0:n], 0) for n = 1..length: (batch, length).

    ∂LTLf has no streaming form; each prefix is a fresh backward pass.
    """
    cols = []
    for n in range(1, length + 1):
        sliced = {a: v[:, :n] for a, v in values.items()}
        cols.append(fuzzy_values(root, sliced, n)[:, 0])
    return torch.stack(cols, dim=1)


# --------------------------------------------------------------------------
# Read-once test on the ∂LTLf unrolling (T3)


@dataclass(frozen=True)
class ReadOnceReport:
    read_once: bool
    first_clash: str | None  # "op@i shares var" for the first non-read-once node


def unrolling_read_once(root: Node, length: int, variable_of) -> ReadOnceReport:
    """Is the constant-folded unrolling of φ at position 0 read-once?

    ``variable_of(atom, t)`` names the random variable an atom occurrence reads:
    ``(atom, t)`` for the Bernoulli law, ``(stream, t)`` for the categorical law.
    The unrolling follows the ∂LTLf recursion exactly. Constant subterms
    (X past the end, true/false) are folded first. A binary node whose two
    non-constant children share a variable makes the unrolling not read-once.
    Supports are memoised per (subformula, position), so cost is O(|φ|·L).
    """
    memo: dict[tuple[str, int], object] = {}
    clash: list[str] = []

    def combine(op: Op, a, b, where: str):
        # a, b are either a float constant (0.0/1.0) or a frozenset support.
        if op is Op.IMPLIES:
            a = (1.0 - a) if isinstance(a, float) else a
            op = Op.OR
        if isinstance(a, float) or isinstance(b, float):
            c, other = (a, b) if isinstance(a, float) else (b, a)
            if op is Op.AND:
                return 0.0 if c == 0.0 else other
            return 1.0 if c == 1.0 else other
        if a & b and not clash:
            clash.append(f"{where} shares {sorted(a & b, key=str)[0]}")
        return a | b

    def sup(node: Node, i: int):
        if i >= length:
            raise AssertionError("position past the end")
        key = (node.key, i)
        if key in memo:
            return memo[key]
        op = node.op
        if op is Op.ATOM:
            if node.atom in ("true", "false"):
                out = float(node.atom == "true")
            else:
                out = frozenset([variable_of(node.atom, i)])
        elif op is Op.NOT:
            c = sup(node.children[0], i)
            out = (1.0 - c) if isinstance(c, float) else c
        elif op in (Op.AND, Op.OR, Op.IMPLIES):
            out = combine(
                op,
                sup(node.children[0], i),
                sup(node.children[1], i),
                f"{op.value}@{i}",
            )
        elif op in (Op.NEXT, Op.WEAK_NEXT):
            out = (
                sup(node.children[0], i + 1)
                if i + 1 < length
                else float(op is Op.WEAK_NEXT)
            )
        elif op in (Op.EVENTUALLY, Op.ALWAYS):
            inner = Op.OR if op is Op.EVENTUALLY else Op.AND
            tail = sup(node, i + 1) if i + 1 < length else float(op is Op.ALWAYS)
            out = combine(inner, sup(node.children[0], i), tail, f"{op.value}@{i}")
        elif op in (Op.UNTIL, Op.RELEASE):
            phi, psi = node.children
            tail = sup(node, i + 1) if i + 1 < length else float(op is Op.RELEASE)
            if op is Op.UNTIL:
                inner = combine(Op.AND, sup(phi, i), tail, f"U.and@{i}")
                out = combine(Op.OR, sup(psi, i), inner, f"U.or@{i}")
            else:
                inner = combine(Op.OR, sup(phi, i), tail, f"R.or@{i}")
                out = combine(Op.AND, sup(psi, i), inner, f"R.and@{i}")
        else:  # pragma: no cover
            raise AssertionError(op)
        memo[key] = out
        return out

    # Evaluate positions from the end so the recursion depth stays bounded.
    for i in range(length - 1, -1, -1):
        for node in root.subformulae():
            sup(node, i)
    return ReadOnceReport(not clash, clash[0] if clash else None)


# --------------------------------------------------------------------------
# Exact probabilities


def bernoulli_prefix_acceptance(formula: str, p: torch.Tensor, atoms: list[str]):
    """Exact P(prefix of length n satisfies φ), n = 1..L, independent Bernoulli.

    ``p`` is (batch, L, len(atoms)). Reuses the MONA DFA and the disjoint guard
    cubes of ``SparseProbabilityDFA``; only the per-step readout is added.
    """
    sdfa = _sparse_dfa(formula)
    index = [atoms.index(a) for a in sdfa.atoms]
    q_in = p[..., index] if index else p[..., :0]
    batch, length, _ = p.shape
    rt = sdfa.require_true.to(p.dtype)
    rf = sdfa.require_false.to(p.dtype)
    acc = sdfa.accepting.to(p.dtype)
    q = p.new_zeros(batch, sdfa.n_states)
    q[:, sdfa.initial] = 1
    out = []
    for t in range(length):
        cell = q_in[:, t, None, :]
        weights = (1 - rt * (1 - cell) - rf * cell).prod(dim=-1)
        flow = q[:, sdfa.sources] * weights
        q = p.new_zeros(batch, sdfa.n_states).index_add(1, sdfa.destinations, flow)
        out.append(q @ acc)
    return torch.stack(out, dim=1)


@lru_cache(maxsize=None)
def _sparse_dfa(formula: str) -> SparseProbabilityDFA:
    return SparseProbabilityDFA(compile_ltlf(formula))


@dataclass(frozen=True)
class Streams:
    """Categorical streams: stream name -> ordered class atoms."""

    classes: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def names(self):
        return [s for s, _ in self.classes]

    def stream_of(self, atom: str) -> str:
        for s, cs in self.classes:
            if atom in cs:
                return s
        raise KeyError(atom)

    def letters(self):
        """All joint letters: one class per stream, as tuples of class indices."""
        return list(itertools.product(*(range(len(cs)) for _, cs in self.classes)))

    def atom_values(self, probs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Fuzzy atom values: the softmax mass of each class (as ∂LTLf feeds them)."""
        return {c: probs[s][..., k] for s, cs in self.classes for k, c in enumerate(cs)}


@lru_cache(maxsize=None)
def categorical_oracle(roots: tuple[str, ...], streams: "Streams", cap: int = 200_000):
    return CategoricalProduct(list(roots), streams, cap)


class CategoricalProduct:
    """Exact forward belief over the product of per-root DFAs, categorical law.

    Joint states are discovered lazily and kept as a sparse support. This is a
    ground-truth oracle, not a competitor: it is exact whenever the reachable
    joint support stays below ``cap``.
    """

    def __init__(self, roots: list[str], streams: Streams, cap: int = 200_000):
        self.streams = streams
        self.letters = streams.letters()
        self.cap = cap
        tables, accepting, initial = [], [], []
        for f in roots:
            dfa = compile_ltlf(f)
            order = sorted(dfa.states)
            idx = {q: i for i, q in enumerate(order)}
            table = np.empty((len(order), len(self.letters)), dtype=np.int64)
            for li, letter in enumerate(self.letters):
                chosen = {
                    cs[k] for (_, cs), k in zip(streams.classes, letter, strict=True)
                }
                obs = {a: a in chosen for a in dfa.atoms}
                for q in order:
                    table[idx[q], li] = idx[dfa.step(q, obs)]
            tables.append(table)
            accepting.append(np.array([q in dfa.accepting for q in order]))
            initial.append(idx[dfa.initial])
        self.tables, self.accepting_sets, self.initial = tables, accepting, initial

    def letter_weights(self, probs: dict[str, torch.Tensor]) -> torch.Tensor:
        """(batch, L, |letters|) joint letter probabilities."""
        w = None
        for s_i, (s, _) in enumerate(self.streams.classes):
            col = probs[s][..., [letter[s_i] for letter in self.letters]]
            w = col if w is None else w * col
        return w

    def prefix_acceptance(self, probs: dict[str, torch.Tensor], per_root=False):
        """Exact P(prefix n accepted), n = 1..L: (batch, L).

        With ``per_root=True`` also returns (batch, L, n_roots) root marginals.
        """
        w = self.letter_weights(probs)
        batch, length, n_letters = w.shape
        support = np.array([self.initial], dtype=np.int64)  # (S, R)
        mass = w.new_ones(batch, 1)
        acc_out, root_out = [], []
        for t in range(length):
            nxt = np.stack(
                [tab[support[:, r]] for r, tab in enumerate(self.tables)], axis=-1
            )  # (S, letters, R)
            flat = nxt.reshape(-1, nxt.shape[-1])
            support, inverse = np.unique(flat, axis=0, return_inverse=True)
            if len(support) > self.cap:
                raise MemoryError(f"joint support {len(support)} exceeds cap")
            flow = (mass[:, :, None] * w[:, t, None, :]).reshape(batch, -1)
            mass = w.new_zeros(batch, len(support)).index_add(
                1, torch.as_tensor(inverse.reshape(-1)), flow
            )
            ok = np.stack(
                [
                    self.accepting_sets[r][support[:, r]]
                    for r in range(len(self.tables))
                ],
                axis=-1,
            )
            acc_out.append(mass @ torch.as_tensor(ok.all(axis=-1), dtype=w.dtype))
            if per_root:
                root_out.append(mass @ torch.as_tensor(ok, dtype=w.dtype))
        acc = torch.stack(acc_out, dim=1)
        if per_root:
            return acc, torch.stack(root_out, dim=1)
        return acc


def brute_force(formula: str, length: int, letters_weight, letter_obs):
    """Tiny-length oracle by enumeration; used only in self-checks."""
    dfa = compile_ltlf(formula)
    total = 0.0
    n = len(letter_obs)
    for word in itertools.product(range(n), repeat=length):
        q, w = dfa.initial, 1.0
        for t, li in enumerate(word):
            w *= letters_weight(t, li)
            q = dfa.step(q, letter_obs[li])
        if q in dfa.accepting:
            total += w
    return total


def node_atoms(root: Node) -> list[str]:
    return sorted(
        {
            n.atom
            for n in root.subformulae()
            if n.op is Op.ATOM and n.atom not in ("true", "false")
        }
    )


def top_conjuncts(formula: str) -> list[str]:
    """Roots of the conjunction (the root factorization of C3)."""
    root = parse(formula)
    out: list[Node] = []

    def walk(n: Node):
        if n.op is Op.AND:
            walk(n.children[0])
            walk(n.children[1])
        else:
            out.append(n)

    walk(root)
    return [n.key for n in out]
