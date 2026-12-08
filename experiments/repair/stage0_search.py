"""Stage 0 search methods S0 and S1 with a shared verifier and budget.

Common to both (frozen in config.json):
- A candidate is a formula obtained from the corrupted formula by a sequence of
  at most two grammar edits. Candidates are identified by structural hash;
  a candidate already evaluated in the same unit is skipped and not counted.
- One *evaluation* = verdicts of one new candidate on the 50 training traces
  (`Evaluator.check`). Budget: 10^5 evaluations per unit.
- Success: #training traces where the candidate's verdict equals the unit's
  (possibly noisy) label >= the same count for the planted formula. With clean
  labels this is full consistency. `is_success` is the single definition used
  by both methods.

S0, cost-ordered BFS: all single edits of the corrupted formula psi0 in
(cost, generator order); then, for each level-1 candidate in that order, all
its single edits in (cost, generator order).

S1, sensitivity localiser, best-first:
- Site scores of a formula B: M = training traces misclassified by B. For
  every occurrence u, replace u by the constant true and by the constant false
  (two ancestor-only checks); fix(u) = #{w in M : either replacement makes w
  correct}. Because each LTLf operator is monotone or antitone in each argument
  and u is a single occurrence, some column at u corrects w iff one of the two
  constants does, so fix(u) bounds what any edit at u can correct.
- Site order: (-fix(u), -depth(u), pre-order). Edits at a site: (cost,
  generator order). Children of B = sites in site order, edits within site.
- Frontier entries (errors, depth, creation order). Repeatedly take the entry
  with the smallest key, evaluate its next child; a depth-1 child joins the
  frontier with its own errors (materialised lazily). Site scores are computed
  when an entry is first expanded; those checks are timed and reported as
  `sens_checks`, not counted as evaluations.
"""

from __future__ import annotations

import heapq
import time

import numpy as np

from experiments.repair.stage0_core import Evaluator, Store
from experiments.repair.stage0_grammar import cost_order, edits

BUDGET = 100_000
MAX_DEPTH = 2


def is_success(v: np.ndarray, y: np.ndarray, need: int) -> bool:
    return int((v == y).sum()) >= need


class Result:
    def __init__(self):
        self.evals = 0
        self.success_at = None
        self.time_to_success = None
        self.found = None  # (base id, path, new id, edit descs)
        self.sens_checks = 0
        self.sens_time = 0.0
        self.expanded = 0


def _desc(e):
    return f"{e.kind}[{e.arg}]@{'.'.join(map(str, e.path)) or 'root'}"


def run_s0(s: Store, ev: Evaluator, psi0: int, atoms, y, need, budget=BUDGET) -> Result:
    r = Result()
    t0 = time.perf_counter()
    seen = {s.hashes[psi0]}
    level1 = []
    for e in cost_order(edits(s, psi0, atoms)):
        if r.evals >= budget:
            break
        h = s.replace_hash(psi0, e.path, e.new)
        if h in seen:
            continue
        seen.add(h)
        r.evals += 1
        if is_success(ev.check(psi0, e.path, e.new), y, need):
            r.success_at = r.evals
            r.time_to_success = time.perf_counter() - t0
            r.found = (psi0, e.path, e.new, [_desc(e)])
            return r
        level1.append(e)
    r.expanded = 1
    for e1 in level1:
        if r.evals >= budget:
            break
        base = s.replace(psi0, e1.path, e1.new)
        r.expanded += 1
        for e in cost_order(edits(s, base, atoms)):
            if r.evals >= budget:
                break
            h = s.replace_hash(base, e.path, e.new)
            if h in seen:
                continue
            seen.add(h)
            r.evals += 1
            if is_success(ev.check(base, e.path, e.new), y, need):
                r.success_at = r.evals
                r.time_to_success = time.perf_counter() - t0
                r.found = (base, e.path, e.new, [_desc(e1), _desc(e)])
                return r
    return r


def site_order(s: Store, ev: Evaluator, B: int, y: np.ndarray, r: Result):
    t0 = time.perf_counter()
    vB = ev.verdict(B)
    M = vB != y
    scored = []
    for rank, (path, _node) in enumerate(s.occurrences(B)):
        vt = ev.check(B, path, s.TRUE)
        vf = ev.check(B, path, s.FALSE)
        r.sens_checks += 2
        fix = int((M & ((vt == y) | (vf == y))).sum())
        scored.append((-fix, -len(path), rank, path))
    scored.sort()
    r.sens_time += time.perf_counter() - t0
    return [p for *_x, p in scored]


def children_s1(s: Store, ev: Evaluator, B: int, atoms, y, r: Result):
    order = site_order(s, ev, B, y, r)
    by_site: dict[tuple, list] = {}
    for e in edits(s, B, atoms):
        by_site.setdefault(e.path, []).append(e)
    for p in order:
        for e in sorted(by_site.get(p, ()), key=lambda e: (e.cost, e.seq)):
            yield e


def run_s1(s: Store, ev: Evaluator, psi0: int, atoms, y, need, budget=BUDGET) -> Result:
    r = Result()
    t0 = time.perf_counter()
    seen = {s.hashes[psi0]}
    err0 = int((ev.verdict(psi0) != y).sum())
    # entry: [errors, depth, seq] ; payload in dicts
    heap = [(err0, 0, 0)]
    payload = {0: ("node", psi0, [])}  # ("node", id, descs) or ("lazy", base, edit, descs)
    gens = {}
    seq = 1
    while heap and r.evals < budget:
        err, depth, k = heap[0]
        if k not in gens:
            kind = payload[k][0]
            if kind == "lazy":
                _, base, e, descs = payload[k]
                node = s.replace(base, e.path, e.new)
                payload[k] = ("node", node, descs)
            node = payload[k][1]
            gens[k] = children_s1(s, ev, node, atoms, y, r)
            r.expanded += 1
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
        r.evals += 1
        v = ev.check(B, e.path, e.new)
        descs = payload[k][2] + [_desc(e)]
        if is_success(v, y, need):
            r.success_at = r.evals
            r.time_to_success = time.perf_counter() - t0
            r.found = (B, e.path, e.new, descs)
            return r
        if depth + 1 < MAX_DEPTH:
            heapq.heappush(heap, (int((v != y).sum()), depth + 1, seq))
            payload[seq] = ("lazy", B, e, descs)
            seq += 1
    return r


METHODS = {"S0": run_s0, "S1": run_s1}
