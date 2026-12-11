"""Direct MaxSAT encoding of the S0/S1 edit space and the RP1 objective,
solved with the released Open-WBO 2.1 (the binary bundled with ATLAS,
`third_party/ATLAS/lib/open-wbo`, linear search SAT-UNSAT: anytime).

Edit space: at every occurrence (site) u of phi0 the solver picks one
alternative with a one-hot selector: keep, or one single edit of the Stage 0
grammar at u (`stage0_grammar.site_edits`). Alternatives at different sites
compose (an edit at u is applied to the possibly edited children of u), so the
space is every set of non-nested Stage 0 edits, with no limit on their number.
Edits inside a freshly inserted node are not representable (S0 at depth 2 can
do some of them).

Semantics: LTLf, one Boolean per (site, trace, position), Tseitin gates for
the operators with backward recurrences (F, G, U, R) and constant propagation
for atoms. Two samples share the selectors: the training traces and the
reference traces that phi0 rejects (only those can add weakening).

Weights (integers, scaled by |R|): choosing alternative j at a site costs
COST[j] * |R| (soft unit clause not sel_j); each reference trace accepted costs
lambda. Hard: at least needP positives accepted and needN negatives rejected
(PySAT sequential-counter cardinality). Objective = grammar cost + lambda * W;
grammar cost equals TED for non-overlapping single edits. The returned formula
is rescored with the common TED-based scorer like every other method.

An earlier z3 bit-vector formulation found no model within 300 s on the base
task and ignored its timeout while bit-blasting; it was replaced before any
measured run (declared in the protocol).
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from pysat.card import CardEnc, EncType

from experiments.repair.stage0_core import Store
from experiments.repair.stage0_grammar import COST, site_edits
from experiments.rp1_repair.core import FiniteEval, to_str
from experiments.rp1_repair.search import Problem, store_to_tuple

REPO = Path(__file__).resolve().parents[2]
OPEN_WBO = REPO / "third_party" / "ATLAS" / "lib" / "open-wbo"


class CNF:
    def __init__(self):
        self.n = 1                 # var 1 = TRUE
        self.hard = [[1]]
        self.soft = []             # (weight, clause)

    def new(self):
        self.n += 1
        return self.n

    T = 1
    F = -1

    def AND(self, a, b):
        if a == self.F or b == self.F:
            return self.F
        if a == self.T:
            return b
        if b == self.T or a == b:
            return a
        if a == -b:
            return self.F
        g = self.new()
        self.hard += [[-g, a], [-g, b], [g, -a, -b]]
        return g

    def OR(self, a, b):
        return -self.AND(-a, -b)


class World:
    """Columns of literals over the concatenated positions of one sample."""

    def __init__(self, cnf: CNF, traces, acts):
        self.c = cnf
        self.code = {a: i for i, a in enumerate(acts)}
        self.traces = traces
        self.blocks = []
        pos = 0
        for t in traces:
            self.blocks.append((pos, len(t)))
            pos += len(t)
        self.N = pos
        self.flat = [a for t in traces for a in t]
        self.ones = [cnf.T] * self.N
        self.zeros = [cnf.F] * self.N

    def atom(self, name):
        c = self.code.get(name, -99)
        return [self.c.T if a == c else self.c.F for a in self.flat]

    def op(self, o, a, b=None):
        c = self.c
        if o == "not":
            return [-x for x in a]
        if o == "and":
            return [c.AND(x, y) for x, y in zip(a, b)]
        if o == "or":
            return [c.OR(x, y) for x, y in zip(a, b)]
        if o == "->":
            return [c.OR(-x, y) for x, y in zip(a, b)]
        out = [0] * self.N
        for s, n in self.blocks:
            nxt = None
            for p in range(s + n - 1, s - 1, -1):
                last = p == s + n - 1
                if o == "X":
                    v = c.F if last else a[p + 1]
                elif o == "WX":
                    v = c.T if last else a[p + 1]
                elif o == "F":
                    v = a[p] if last else c.OR(a[p], nxt)
                elif o == "G":
                    v = a[p] if last else c.AND(a[p], nxt)
                elif o == "U":
                    v = b[p] if last else c.OR(b[p], c.AND(a[p], nxt))
                elif o == "R":
                    v = b[p] if last else c.AND(b[p], c.OR(a[p], nxt))
                else:
                    raise ValueError(o)
                out[p] = v
                nxt = v
        return out

    def verdicts(self, col):
        return [col[s] for s, _n in self.blocks]


def encode(pb: Problem):
    s = Store()
    root = s.from_str(to_str(pb.phi0))
    atoms = list(pb.acts)
    rej = ~FiniteEval(pb.ref, pb.acts).verdict(pb.phi0)
    ref0 = [t for t, r in zip(pb.ref, rej) if r]
    cnf = CNF()
    R = len(pb.ref)
    sites = {}
    for path, node in s.occurrences(root):
        alts = site_edits(s, node, atoms)
        sel = [cnf.new() for _ in range(len(alts) + 1)]   # sel[0] = keep
        enc = CardEnc.equals(sel, bound=1, top_id=cnf.n, encoding=EncType.seqcounter)
        cnf.n = max(cnf.n, enc.nv)
        cnf.hard += enc.clauses
        for j, (kind, _a, _n) in enumerate(alts, start=1):
            cnf.soft.append((COST[kind] * R, [-sel[j]]))
        sites[path] = (node, sel, alts)

    def build(w: World, path, memo):
        node, sel, alts = sites[path]
        k = s.keys[node]
        child = [build(w, path + (i,), memo) for i in range(len(s.kids(node)))]
        if k[0] == "ap":
            inner = w.atom(k[1])
        elif k[0] == "true":
            inner = w.ones
        elif k[0] == "false":
            inner = w.zeros
        else:
            inner = w.op(k[0], *child)
        cols = [inner]
        for kind, _arg, new in alts:
            nk = s.keys[new]
            if kind == "atom_sub":
                cols.append(w.atom(nk[1]))
            elif kind == "negate":
                cols.append([-x for x in inner])
            elif kind in ("unnegate", "delete_unary", "delete_literal"):
                cols.append(child[0])
            elif kind == "unary_swap":
                cols.append(w.op(nk[0], child[0]))
            elif kind == "binary_swap":
                cols.append(w.op(nk[0], child[0], child[1]))
            elif kind == "insert_unary":
                cols.append(w.op(nk[0], inner))
            elif kind == "insert_literal":
                lit = s.keys[nk[2]]
                lc = w.atom(lit[1]) if lit[0] == "ap" else [-x for x in w.atom(s.keys[lit[1]][1])]
                cols.append(w.op(nk[0], inner, lc))
            else:
                raise ValueError(kind)
        out = [cnf.new() for _ in range(w.N)]
        for j, col in enumerate(cols):
            sj = sel[j]
            for o, x in zip(out, col):
                cnf.hard.append([-sj, -o, x])
                cnf.hard.append([-sj, o, -x])
        return out

    wt = World(cnf, pb.pos + pb.neg, pb.acts)
    vt = wt.verdicts(build(wt, (), {}))
    P = len(pb.pos)
    for lits, need in ((vt[:P], pb.needP), ([-x for x in vt[P:]], pb.needN)):
        if not lits or need <= 0:
            continue
        if need >= len(lits):
            cnf.hard += [[x] for x in lits]
        else:
            enc = CardEnc.atleast(lits, bound=need, top_id=cnf.n, encoding=EncType.seqcounter)
            cnf.n = max(cnf.n, enc.nv)
            cnf.hard += enc.clauses
    nref = 0
    if ref0:
        wr = World(cnf, ref0, pb.acts)
        for v in wr.verdicts(build(wr, (), {})):
            cnf.soft.append((pb.lam, [-v]))
        nref = wr.N
    return s, root, sites, cnf, {"positions_train": wt.N, "positions_ref": nref}


def run_maxsat(pb: Problem, budget_s: float, workdir: str | None = None):
    t0 = time.perf_counter()

    class _EncodingBudget(Exception):
        pass

    def _alarm(_sig, _frm):
        raise _EncodingBudget

    # The budget covers encoding too: building the CNF in Python can exceed it on long traces.
    prev = signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, max(budget_s - 1, 0.01))
    try:
        s, root, sites, cnf, info = encode(pb)
    except _EncodingBudget:
        return {"status": "budget", "phase": "encoding", "formula": None,
                "elapsed_s": time.perf_counter() - t0, "first_feasible_s": None}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev)
    top = sum(w for w, _c in cnf.soft) + 1
    info.update(vars=cnf.n, hard=len(cnf.hard), soft=len(cnf.soft),
                n_sites=len(sites), n_alternatives=sum(len(a) for *_x, a in sites.values()))
    fd, path = tempfile.mkstemp(suffix=".wcnf", dir=workdir)
    with os.fdopen(fd, "w") as fh:
        fh.write(f"p wcnf {cnf.n} {len(cnf.hard) + len(cnf.soft)} {top}\n")
        for c in cnf.hard:
            fh.write(f"{top} {' '.join(map(str, c))} 0\n")
        for w, c in cnf.soft:
            fh.write(f"{w} {' '.join(map(str, c))} 0\n")
    build_s = time.perf_counter() - t0
    info["build_s"] = build_s
    remaining = budget_s - build_s
    if remaining < 1:
        os.unlink(path)
        info.update(status="budget", phase="encoding", formula=None, elapsed_s=time.perf_counter() - t0,
                    first_feasible_s=None)
        return info
    proc = subprocess.Popen([str(OPEN_WBO), "-algorithm=1", f"-cpu-lim={int(remaining)}", path],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    first, last_o, status, model = None, None, None, None
    deadline = t0 + budget_s + 5
    for line in proc.stdout:
        if line.startswith("o "):
            last_o = int(line.split()[1])
            if first is None:
                first = time.perf_counter() - t0
        elif line.startswith("s "):
            status = line[2:].strip()
        elif line.startswith("v "):
            model = line[2:].split()
        if time.perf_counter() > deadline:
            proc.kill()
    proc.wait()
    os.unlink(path)
    elapsed = time.perf_counter() - t0
    info.update(elapsed_s=elapsed, first_feasible_s=first, solver_status=status,
                solver_cost=(last_o / len(pb.ref) if last_o is not None else None))
    if model is None:
        info.update(status="exhausted" if status == "UNSATISFIABLE" else "budget", formula=None)
        return info
    if len(model) == 1 and len(model[0]) > 1 and set(model[0]) <= {"0", "1"}:
        truth = {i + 1 for i, ch in enumerate(model[0]) if ch == "1"}
    else:
        truth = {int(x) for x in model if int(x) > 0}

    def decode(p):
        node, sel, alts = sites[p]
        k = s.keys[node]
        kids = [decode(p + (i,)) for i in range(len(s.kids(node)))]
        base = node if not kids else s.mk(k[0], *kids)
        j = next(j for j, v in enumerate(sel) if v in truth)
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

    f = store_to_tuple(s, decode(()))
    info.update(status="optimal" if status == "OPTIMUM FOUND" else "budget", formula=f)
    return info
