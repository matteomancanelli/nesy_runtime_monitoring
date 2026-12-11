"""S0 and S1 (Stage 0 enumerators) adapted to the RP1 objective, anytime.

Reused unchanged from `experiments/repair/`: the hash-consed `Store`, the
incremental `Evaluator` and the edit grammar (`stage0_grammar.edits`, closed
under inverses, costs 1-2). What changes for RP1:

- **Feasibility** replaces "consistency": at least ceil((1 - tau) * P) training
  positives accepted and, when negatives are given, at least
  ceil((1 - tau) * N) negatives rejected.
- **Anytime objective.** The search does not stop at the first feasible
  candidate. Every feasible candidate is scored with the common objective
  J = TED(phi0, phi') + lambda * W(phi'), W measured on the reference sample
  (only the reference traces that phi0 rejects can count). The best J so far is
  kept; the run ends when the order is exhausted or the time budget expires.
- **Depth.** S0 keeps the Stage 0 depth (<= 2 edits). S1 goes to depth 3.

Both report: time to the first feasible candidate, best J and its time,
evaluations, and whether the order was exhausted ("no candidate within the
budget" vs "search interrupted").
"""

from __future__ import annotations

import heapq
import time

import numpy as np

from experiments.repair.stage0_core import Evaluator, Store
from experiments.repair.stage0_grammar import cost_order, edits
from experiments.rp1_repair.core import pad, ted

S1_MAX_DEPTH = 3


def store_to_tuple(s: Store, i: int):
    k = s.keys[i]
    if k[0] == "ap":
        return ("ap", k[1])
    if k[0] in ("true", "false"):
        return (k[0],)
    return (k[0], *(store_to_tuple(s, c) for c in k[1:]))


class Problem:
    """Everything a method needs: phi0, alphabet, training sample, reference."""

    def __init__(self, phi0, acts, pos, neg, ref, tau, lam):
        self.phi0, self.acts, self.pos, self.neg, self.ref = phi0, acts, pos, neg, ref
        self.tau, self.lam = tau, lam
        self.needP = int(np.ceil((1 - tau) * len(pos) - 1e-9))
        self.needN = int(np.ceil((1 - tau) * len(neg) - 1e-9))


class Searcher:
    def __init__(self, pb: Problem, budget_s: float):
        self.pb = pb
        self.s = Store()
        from experiments.rp1_repair.core import to_str

        self.root = self.s.from_str(to_str(pb.phi0))
        code = {a: i for i, a in enumerate(pb.acts)}
        train = pb.pos + pb.neg
        c, l = pad(train)
        self.ev = Evaluator(self.s, c, l, code)
        self.isP = np.array([True] * len(pb.pos) + [False] * len(pb.neg))
        cr, lr = pad(pb.ref)
        self.evr = Evaluator(self.s, cr, lr, code)
        self.ref0_rej = ~self.evr.verdict(self.root)
        self.budget = budget_s
        self.t0 = time.perf_counter()
        self.evals = 0
        self.first_feasible_s = None
        self.best = None  # (J, ted, W, formula tuple, time)
        self.feasible_count = 0

    def elapsed(self):
        return time.perf_counter() - self.t0

    def out_of_time(self):
        return self.elapsed() >= self.budget

    def errors(self, v):
        return int((~v[self.isP]).sum() + v[~self.isP].sum())

    def feasible(self, v) -> bool:
        return int(v[self.isP].sum()) >= self.pb.needP and int((~v[~self.isP]).sum()) >= self.pb.needN

    def consider(self, base, path, new, v):
        self.evals += 1
        if not self.feasible(v):
            return
        self.feasible_count += 1
        if self.first_feasible_s is None:
            self.first_feasible_s = self.elapsed()
        vr = self.evr.check(base, path, new)
        W = float((vr & self.ref0_rej).sum()) / len(self.pb.ref)
        node = self.s.replace(base, path, new)
        f = store_to_tuple(self.s, node)
        d = ted(self.pb.phi0, f)
        J = d + self.pb.lam * W
        if self.best is None or J < self.best[0] - 1e-12:
            self.best = (J, d, W, f, self.elapsed())

    def result(self, exhausted: bool):
        b = self.best
        return {
            "status": "exhausted" if exhausted else "budget",
            "evals": self.evals, "feasible_candidates": self.feasible_count,
            "first_feasible_s": self.first_feasible_s,
            "best_J": b[0] if b else None, "best_ted": b[1] if b else None,
            "best_W": b[2] if b else None, "best_s": b[4] if b else None,
            "formula": b[3] if b else None, "elapsed_s": self.elapsed(),
        }


def run_s0(pb: Problem, budget_s: float):
    S = Searcher(pb, budget_s)
    s, root, atoms = S.s, S.root, list(pb.acts)
    seen = {s.hashes[root]}
    level1 = []
    for e in cost_order(edits(s, root, atoms)):
        if S.out_of_time():
            return S.result(False)
        h = s.replace_hash(root, e.path, e.new)
        if h in seen:
            continue
        seen.add(h)
        S.consider(root, e.path, e.new, S.ev.check(root, e.path, e.new))
        level1.append(e)
    for e1 in level1:
        base = s.replace(root, e1.path, e1.new)
        for e in cost_order(edits(s, base, atoms)):
            if S.out_of_time():
                return S.result(False)
            h = s.replace_hash(base, e.path, e.new)
            if h in seen:
                continue
            seen.add(h)
            S.consider(base, e.path, e.new, S.ev.check(base, e.path, e.new))
    return S.result(True)


def _site_order(S: Searcher, B: int):
    s, ev = S.s, S.ev
    vB = ev.verdict(B)
    y = S.isP
    M = vB != y
    scored = []
    for rank, (path, _n) in enumerate(s.occurrences(B)):
        vt = ev.check(B, path, s.TRUE)
        vf = ev.check(B, path, s.FALSE)
        fix = int((M & ((vt == y) | (vf == y))).sum())
        scored.append((-fix, -len(path), rank, path))
    scored.sort()
    return [p for *_x, p in scored]


def _children(S: Searcher, B: int):
    order = _site_order(S, B)
    by_site: dict = {}
    for e in edits(S.s, B, list(S.pb.acts)):
        by_site.setdefault(e.path, []).append(e)
    for p in order:
        for e in sorted(by_site.get(p, ()), key=lambda e: (e.cost, e.seq)):
            yield e


def run_s1(pb: Problem, budget_s: float):
    """Stage 0's S1 (sensitivity localiser, best-first on training errors),
    depth <= S1_MAX_DEPTH, anytime."""
    S = Searcher(pb, budget_s)
    s = S.s
    seen = {s.hashes[S.root]}
    heap = [(S.errors(S.ev.verdict(S.root)), 0, 0)]
    payload = {0: ("node", S.root)}
    gens = {}
    seq = 1
    while heap:
        if S.out_of_time():
            return S.result(False)
        err, depth, k = heap[0]
        if k not in gens:
            if payload[k][0] == "lazy":
                _, base, e = payload[k]
                payload[k] = ("node", s.replace(base, e.path, e.new))
            gens[k] = _children(S, payload[k][1])
        e = next(gens[k], None)
        if e is None:
            heapq.heappop(heap)
            del gens[k]
            continue
        B = payload[k][1]
        h = s.replace_hash(B, e.path, e.new)
        if h in seen:
            continue
        seen.add(h)
        v = S.ev.check(B, e.path, e.new)
        S.consider(B, e.path, e.new, v)
        if depth + 1 < S1_MAX_DEPTH:
            heapq.heappush(heap, (S.errors(v), depth + 1, seq))
            payload[seq] = ("lazy", B, e)
            seq += 1
    return S.result(True)
