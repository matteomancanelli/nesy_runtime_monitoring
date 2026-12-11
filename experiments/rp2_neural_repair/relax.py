"""RP2: continuous relaxation of the RP1 edit space on the unrolled monitor network.

Edit space (identical to RP1's MaxSAT): at every occurrence (site) of phi0 one
alternative is chosen, either keep or one single edit of the Stage 0 grammar
(`stage0_grammar.site_edits`); alternatives at different sites compose, so the
space is every set of non-nested Stage 0 edits.

Relaxation: each site carries a softmax selector over its alternatives. Every
node of the formula is a layer of the monitor unrolled over the trace: a tensor
of truth values [traces, positions], computed from its children with the
product t-norm (and = x*y, or = x+y-xy, not = 1-x) and the LTLf recurrences
(F and G as reverse cumulative products, X/WX as shifts, U/R as backward loops).
The value of a site is the selector-weighted mixture of its alternatives'
columns. With one-hot selectors and crisp traces every value is 0/1 and the
verdict equals the LTLf verdict of the decoded formula (checked in the tests);
for soft selectors the values are a relaxation used only to compute gradients,
not probabilities. Candidates are always decoded to a formula and rescored
exactly with RP1's evaluator and objective.
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.repair.stage0_core import Store
from experiments.repair.stage0_grammar import COST, site_edits
from experiments.rp1_repair.core import FiniteEval, to_str
from experiments.rp1_repair.search import Problem, store_to_tuple


def _rev_cumprod(x):
    return torch.flip(torch.cumprod(torch.flip(x, [1]), 1), [1])


class Data:
    """One padded batch of traces: one-hot atoms, validity and last-position masks."""

    def __init__(self, traces, acts):
        n = len(traces)
        T = max((len(t) for t in traces), default=1)
        code = {a: i for i, a in enumerate(acts)}
        idx = np.full((n, T), -1, dtype=np.int64)
        lens = np.zeros(n, dtype=np.int64)
        for i, t in enumerate(traces):
            lens[i] = len(t)
            for p, a in enumerate(t):
                idx[i, p] = a if isinstance(a, (int, np.integer)) else code[a]   # RP1 stores codes
        self.n, self.T = n, T
        ar = np.arange(T)[None, :]
        self.valid = torch.tensor(ar < lens[:, None])
        self.last = torch.tensor(ar == (lens[:, None] - 1))
        self.atoms = torch.stack([torch.tensor(idx == j, dtype=torch.float64) for j in range(len(acts))])
        self.code = code
        self.ones = torch.ones(n, T, dtype=torch.float64)
        self.zeros = torch.zeros(n, T, dtype=torch.float64)

    def atom(self, name):
        j = self.code.get(name)
        return self.zeros if j is None else self.atoms[j]

    def op(self, o, a, b=None):
        if o == "not":
            return 1 - a
        if o == "and":
            return a * b
        if o == "or":
            return a + b - a * b
        if o == "->":
            return 1 - a + a * b
        if o in ("X", "WX"):
            sh = torch.cat([a[:, 1:], self.zeros[:, :1]], 1)
            return torch.where(self.last, self.zeros if o == "X" else self.ones, sh)
        if o == "G":
            return _rev_cumprod(torch.where(self.valid, a, self.ones))
        if o == "F":
            return 1 - _rev_cumprod(torch.where(self.valid, 1 - a, self.ones))
        if o in ("U", "R"):
            cols = [None] * self.T
            nxt = self.zeros[:, 0]
            for p in range(self.T - 1, -1, -1):
                ap, bp, lp = a[:, p], b[:, p], self.last[:, p]
                if o == "U":
                    rec = bp + ap * nxt - bp * ap * nxt
                else:
                    rec = bp * (ap + nxt - ap * nxt)
                v = torch.where(lp, bp, rec)
                cols[p] = v
                nxt = v
            return torch.stack(cols, 1)
        raise ValueError(o)


class Relaxed:
    def __init__(self, pb: Problem):
        self.pb = pb
        s = self.s = Store()
        self.root = s.from_str(to_str(pb.phi0))
        self.acts = list(pb.acts)
        self.sites = {}
        for path, node in s.occurrences(self.root):
            self.sites[path] = (node, site_edits(s, node, self.acts))
        self.paths = list(self.sites)
        self.costs = {p: torch.tensor([0.0] + [float(COST[k]) for k, _a, _n in alts], dtype=torch.float64)
                      for p, (_n, alts) in self.sites.items()}
        # phi0 rejects ref0: only those reference traces can add weakening
        rej = ~FiniteEval(pb.ref, pb.acts).verdict(pb.phi0)
        self.ref0 = [t for t, r in zip(pb.ref, rej) if r]
        self.P, self.N = len(pb.pos), len(pb.neg)
        self.data = Data(pb.pos + pb.neg + self.ref0, self.acts)
        self.ev_train = FiniteEval(pb.pos + pb.neg, pb.acts) if (pb.pos or pb.neg) else None
        self.ev_ref = FiniteEval(pb.ref, pb.acts)
        self.ref0_rej = rej
        self.n_alts = {p: len(a) + 1 for p, (_n, a) in self.sites.items()}

    # ---- relaxed forward ------------------------------------------------
    def forward(self, probs):
        """probs: path -> tensor [n_alts]. Returns root verdicts for all traces."""
        s, d = self.s, self.data
        A = self.acts

        def build(path):
            node, alts = self.sites[path]
            k = s.keys[node]
            child = [build(path + (i,)) for i in range(len(s.kids(node)))]
            if k[0] == "ap":
                inner = d.atom(k[1])
            elif k[0] == "true":
                inner = d.ones
            elif k[0] == "false":
                inner = d.zeros
            else:
                inner = d.op(k[0], *child)
            p = probs[path]
            val = p[0] * inner
            wat = None
            for j, (kind, _arg, new) in enumerate(alts, start=1):
                nk = s.keys[new]
                if kind == "atom_sub":
                    if wat is None:
                        wat = torch.zeros(len(A), dtype=torch.float64)
                    wat = wat + p[j] * torch.nn.functional.one_hot(
                        torch.tensor(A.index(nk[1])), len(A)).double()
                    continue
                if kind == "negate":
                    col = 1 - inner
                elif kind in ("unnegate", "delete_unary", "delete_literal"):
                    col = child[0]
                elif kind == "unary_swap":
                    col = d.op(nk[0], child[0])
                elif kind == "binary_swap":
                    col = d.op(nk[0], child[0], child[1])
                elif kind == "insert_unary":
                    col = d.op(nk[0], inner)
                elif kind == "insert_literal":
                    lit = s.keys[nk[2]]
                    lc = d.atom(lit[1]) if lit[0] == "ap" else 1 - d.atom(s.keys[lit[1]][1])
                    col = d.op(nk[0], inner, lc)
                else:
                    raise ValueError(kind)
                val = val + p[j] * col
            if wat is not None:
                val = val + torch.einsum("a,anT->nT", wat, d.atoms)
            return val

        return build(())[:, 0]

    def surrogate(self, probs, mu):
        """Relaxed objective: edit cost + lambda * W + mu * (class-balanced training errors).

        The negatives are reweighted by P/N, so that the few expert negatives weigh
        as much in total as all the positives.
        """
        v = self.forward(probs)
        P, N = self.P, self.N
        err = (1 - v[:P]).sum() + (v[P:P + N].sum() * (P / N) if N else 0.0)
        W = v[P + N:].sum() / len(self.pb.ref)
        cost = sum((probs[p] * self.costs[p]).sum() for p in self.paths)
        return cost + self.pb.lam * W + mu * err

    # ---- discrete side ----------------------------------------------------
    def decode(self, choice):
        """choice: path -> alternative index (0 = keep). Returns a tuple formula."""
        s = self.s

        def dec(path):
            node, alts = self.sites[path]
            k = s.keys[node]
            kids = [dec(path + (i,)) for i in range(len(s.kids(node)))]
            base = node if not kids else s.mk(k[0], *kids)
            j = choice[path]
            if j == 0:
                return base
            kind, _arg, new = alts[j - 1]
            nk = s.keys[new]
            if kind == "atom_sub":
                return new
            if kind == "negate":
                return s.mk("not", base)
            if kind in ("unnegate", "delete_unary", "delete_literal"):
                return kids[0]
            if kind == "unary_swap":
                return s.mk(nk[0], kids[0])
            if kind == "binary_swap":
                return s.mk(nk[0], kids[0], kids[1])
            if kind == "insert_unary":
                return s.mk(nk[0], base)
            if kind == "insert_literal":
                return s.mk(nk[0], base, nk[2])
            raise ValueError(kind)

        return store_to_tuple(s, dec(()))

    def edit_cost(self, choice):
        return sum(float(self.costs[p][j]) for p, j in choice.items())

    def balanced_errors(self, f):
        """Exact class-balanced error count, the discrete counterpart of the surrogate's."""
        v = self.ev_train.verdict(f)
        P, N = self.P, self.N
        return float((~v[:P]).sum()) + (float(v[P:].sum()) * P / N if N else 0.0)

    def exact(self, f):
        """Exact training verdicts, feasibility, W (RP1 definitions)."""
        pb = self.pb
        v = self.ev_train.verdict(f) if self.ev_train is not None else np.zeros(0, bool)
        P = self.P
        okP = int(v[:P].sum())
        okN = int((~v[P:]).sum())
        feasible = okP >= pb.needP and okN >= pb.needN
        errors = (P - okP) + (self.N - okN)
        vr = self.ev_ref.verdict(f)
        W = float((vr & self.ref0_rej).sum()) / len(pb.ref)
        return feasible, errors, W
