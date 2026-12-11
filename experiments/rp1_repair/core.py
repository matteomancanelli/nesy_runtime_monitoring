"""RP1 core: formulas, Declare templates, revision generator, translations, evaluators.

Formulas are nested tuples (the same shapes as `experiments/repair/ltl_ast.py`):

    ("ap", name) | ("true",) | ("false",) | ("not", x) | ("and", x, y)
    | ("or", x, y) | ("->", x, y) | ("X", x) | ("WX", x) | ("F", x) | ("G", x)
    | ("U", x, y) | ("R", x, y)

LTLf semantics over nonempty finite single-event traces (one activity per
position); strong X is false at the last position.

The revision generator works on *constraint objects* (template, activities,
alternatives, exceptions, window variant), never on the search grammar of
`experiments/repair/stage0_grammar.py`. That separation is the RP1 fix for the
Stage 0 limit "errors generated with the same grammar as the search".

The LTL translation used for the released lasso-based tools (ATLAS,
LTL-Sketcher) encodes a finite trace w as the lasso w . {end}^omega, where
`end` is a fresh atom true only on the final looping state, and maps

    t(p) = p, t(!x) = !t(x), t(x op y) = t(x) op t(y) for op in &, |, ->
    t(X x)  = X(!end & t(x))          t(WX x) = X(end | t(x))
    t(F x)  = F(!end & t(x))          t(G x)  = G(end | t(x))
    t(x U y) = t(x) U (!end & t(y))   t(x R y) = t(x) R (end | t(y))

so that w |=_f phi iff w.{end}^omega |= t(phi) for nonempty w
(`test_rp1.py` checks this on random formulas and traces).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

UNARY = ("not", "X", "WX", "F", "G")
BINARY = ("and", "or", "->", "U", "R")


# ---------------------------------------------------------------------------
# Formula utilities
# ---------------------------------------------------------------------------

def ap(n: str):
    return ("ap", n)


def Not(x):
    return ("not", x)


def And(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = ("and", out, x)
    return out


def Or(*xs):
    out = xs[0]
    for x in xs[1:]:
        out = ("or", out, x)
    return out


def kids(f):
    return [c for c in f[1:] if isinstance(c, tuple)]


def size(f) -> int:
    return 1 + sum(size(c) for c in kids(f))


def atoms(f) -> set[str]:
    if f[0] == "ap":
        return {f[1]}
    out: set[str] = set()
    for c in kids(f):
        out |= atoms(c)
    return out


def to_str(f) -> str:
    """Repository surface syntax (parsed by src.monitors.rulerunner.parse_tree)."""
    op = f[0]
    if op == "ap":
        return f[1]
    if op in ("true", "false"):
        return op
    if op == "not":
        return f"!({to_str(f[1])})"
    if op in ("X", "WX", "F", "G"):
        return f"{op}({to_str(f[1])})"
    if op == "hole":
        return f"?{f[1]}"
    sym = {"and": "&", "or": "|", "->": "->", "U": "U", "R": "R"}[op]
    return f"({to_str(f[1])} {sym} {to_str(f[2])})"


def from_str(s: str):
    """Parse the repository syntax into a tuple formula."""
    from src.monitors.rulerunner.parse_tree import Op, parse

    names = {Op.NOT: "not", Op.AND: "and", Op.OR: "or", Op.IMPLIES: "->",
             Op.NEXT: "X", Op.WEAK_NEXT: "WX", Op.EVENTUALLY: "F",
             Op.ALWAYS: "G", Op.UNTIL: "U", Op.RELEASE: "R"}

    def walk(n):
        if n.op is Op.ATOM:
            return ("true",) if n.atom == "true" else (("false",) if n.atom == "false" else ap(n.atom))
        return (names[n.op], *(walk(c) for c in n.children))

    return walk(parse(s))


def nodes(f, path=()):
    yield path, f
    for i, c in enumerate(kids(f)):
        yield from nodes(c, path + (i,))


def get(f, path):
    for i in path:
        f = kids(f)[i]
    return f


def replace(f, path, new):
    if not path:
        return new
    ks = kids(f)
    ks[path[0]] = replace(ks[path[0]], path[1:], new)
    return (f[0], *ks)


# ---------------------------------------------------------------------------
# Tree edit distance (Zhang-Shasha, released `zss` package)
# ---------------------------------------------------------------------------

def _label(f) -> str:
    return f[1] if f[0] == "ap" else f[0]


def ted(a, b) -> int:
    """Unit-cost ordered tree edit distance (insert, delete, relabel)."""
    import zss

    return int(zss.simple_distance(
        a, b, get_children=kids, get_label=_label,
        label_dist=lambda x, y: 0 if x == y else 1))


# ---------------------------------------------------------------------------
# Declare templates and constraint objects
# ---------------------------------------------------------------------------

BINARY_TEMPLATES = ("response", "precedence", "chain_response", "not_coexistence",
                    "responded_existence", "not_succession")
UNARY_TEMPLATES = ("existence", "absence")
TEMPLATES = BINARY_TEMPLATES + UNARY_TEMPLATES
# Templates whose target slot accepts alternatives (relaxation by disjunction).
ALT_SLOT = {"response": "b", "chain_response": "b", "responded_existence": "b",
            "precedence": "a", "existence": "a"}


@dataclass
class Constraint:
    t: str
    a: str
    b: str | None = None
    alt: list[str] = field(default_factory=list)   # alternatives in the ALT_SLOT
    exc: list[str] = field(default_factory=list)   # exception atoms: C | F e
    var: str | None = None                          # window variant
    cid: int = -1                                   # identity across revisions

    def copy(self):
        return Constraint(self.t, self.a, self.b, list(self.alt), list(self.exc), self.var, self.cid)

    def to_dict(self):
        return {"t": self.t, "a": self.a, "b": self.b, "alt": self.alt, "exc": self.exc,
                "var": self.var, "cid": self.cid}

    @staticmethod
    def from_dict(d):
        return Constraint(d["t"], d["a"], d["b"], list(d["alt"]), list(d["exc"]), d["var"], d["cid"])

    def atoms(self) -> set[str]:
        out = {self.a} | ({self.b} if self.b else set())
        return out | set(self.alt) | set(self.exc)

    def describe(self) -> str:
        s = f"{self.t}({self.a}{',' + self.b if self.b else ''})"
        if self.var:
            s += f"[{self.var}]"
        if self.alt:
            s += f"+alt{self.alt}"
        if self.exc:
            s += f"+exc{self.exc}"
        return s


def _slot(c: Constraint, which: str):
    base = ap(c.a if which == "a" else c.b)
    if ALT_SLOT.get(c.t) == which and c.alt:
        return Or(base, *[ap(x) for x in c.alt])
    return base


def constraint_formula(c: Constraint):
    A, B = _slot(c, "a"), (_slot(c, "b") if c.b else None)
    t = c.t
    if t == "existence":
        f = ("F", A)
    elif t == "absence":
        f = ("G", Not(A))
    elif t == "response":
        if c.var == "bounded3":
            f = ("G", ("->", A, Or(("X", B), ("X", ("X", B)), ("X", ("X", ("X", B))))))
        else:
            f = ("G", ("->", A, ("F", B)))
    elif t == "chain_response":
        if c.var == "within2":
            f = ("G", ("->", A, Or(("X", B), ("X", ("X", B)))))
        else:
            f = ("G", ("->", A, ("X", B)))
    elif t == "precedence":
        f = Or(("U", Not(B), A), ("G", Not(B)))
    elif t == "not_coexistence":
        f = Not(And(("F", A), ("F", B)))
    elif t == "responded_existence":
        f = ("->", ("F", A), ("F", B))
    elif t == "not_succession":
        f = ("G", ("->", A, Not(("F", B))))
    else:
        raise ValueError(t)
    for e in c.exc:
        f = Or(f, ("F", ap(e)))
    return f


def model_formula(cs: list[Constraint]):
    return And(*[constraint_formula(c) for c in cs])


def random_constraint(rng: random.Random, acts: list[str]) -> Constraint:
    t = rng.choice(TEMPLATES)
    if t in UNARY_TEMPLATES:
        return Constraint(t, rng.choice(acts))
    a, b = rng.sample(acts, 2)
    return Constraint(t, a, b)


# ---------------------------------------------------------------------------
# Revision generator (distinct from the search grammar)
# ---------------------------------------------------------------------------

REVISION_TYPES = ("relax_chain", "alternative", "exception_new_atom", "drop",
                  "window", "insert")
REVISION_KIND = {"relax_chain": "relaxation", "alternative": "relaxation",
                 "exception_new_atom": "relaxation", "drop": "relaxation",
                 "window": "non-standard operator", "insert": "subformula insertion"}


def applicable(cs: list[Constraint], acts: list[str], used: set[str]):
    """-> list of (type, index) revisions applicable to the model."""
    out = []
    for i, c in enumerate(cs):
        if c.t == "chain_response" and c.var is None:
            out.append(("relax_chain", i))
        if c.t in ALT_SLOT:
            base = c.a if ALT_SLOT[c.t] == "a" else c.b
            if [x for x in acts if x not in c.atoms() and x != base]:
                out.append(("alternative", i))
        if [x for x in acts if x not in used]:
            out.append(("exception_new_atom", i))
        if len(cs) >= 2:
            out.append(("drop", i))
        if (c.t == "chain_response" and c.var is None) or (c.t == "response" and c.var is None):
            out.append(("window", i))
    out.append(("insert", -1))
    return out


def apply_revision(rng: random.Random, cs: list[Constraint], acts: list[str],
                   used: set[str], typ: str, i: int) -> tuple[list[Constraint], str]:
    cs = [c.copy() for c in cs]
    if typ == "relax_chain":
        cs[i].t = "response"
        return cs, f"relax_chain {cs[i].describe()}"
    if typ == "alternative":
        c = cs[i]
        base = c.a if ALT_SLOT[c.t] == "a" else c.b
        x = rng.choice([x for x in acts if x not in c.atoms() and x != base])
        c.alt.append(x)
        return cs, f"alternative {x} in {c.describe()}"
    if typ == "exception_new_atom":
        e = rng.choice([x for x in acts if x not in used])
        cs[i].exc.append(e)
        return cs, f"exception {e} on {cs[i].describe()}"
    if typ == "drop":
        c = cs.pop(i)
        return cs, f"drop {c.describe()}"
    if typ == "window":
        c = cs[i]
        c.var = "within2" if c.t == "chain_response" else "bounded3"
        return cs, f"window {c.describe()}"
    if typ == "insert":
        c = random_constraint(rng, acts)
        c.cid = max([x.cid for x in cs] + [999]) + 1
        cs.append(c)
        return cs, f"insert {c.describe()}"
    raise ValueError(typ)


def revise(rng: random.Random, cs0: list[Constraint], acts: list[str], r: int):
    """Apply r revisions in sequence: the type is drawn uniformly among the
    applicable types, then the constraint uniformly. `used` = atoms of the
    *initial* model, so an exception atom is new with respect to phi0."""
    used = set().union(*[c.atoms() for c in cs0])
    cs, log = cs0, []
    for _ in range(r):
        opts = applicable(cs, acts, used)
        typ = rng.choice(sorted({t for t, _ in opts}))      # type uniform, then site uniform
        i = rng.choice([j for t, j in opts if t == typ])
        cs, d = apply_revision(rng, cs, acts, used, typ, i)
        log.append({"type": typ, "kind": REVISION_KIND[typ], "desc": d})
        used |= set().union(*[c.atoms() for c in cs]) if cs else set()
    return cs, log


# ---------------------------------------------------------------------------
# LTLf -> LTL (end-atom lasso) translation and oracle sketch
# ---------------------------------------------------------------------------

END = "end"


def to_lasso_ltl(f):
    op = f[0]
    ne = Not(ap(END))
    if op in ("ap", "true", "false", "hole"):
        return f
    if op == "not":
        return Not(to_lasso_ltl(f[1]))
    if op in ("and", "or", "->"):
        return (op, to_lasso_ltl(f[1]), to_lasso_ltl(f[2]))
    if op == "X":
        return ("X", And(ne, to_lasso_ltl(f[1])))
    if op == "WX":
        return ("X", Or(ap(END), to_lasso_ltl(f[1])))
    if op == "F":
        return ("F", And(ne, to_lasso_ltl(f[1])))
    if op == "G":
        return ("G", Or(ap(END), to_lasso_ltl(f[1])))
    if op == "U":
        return ("U", to_lasso_ltl(f[1]), And(ne, to_lasso_ltl(f[2])))
    if op == "R":
        return ("R", to_lasso_ltl(f[1]), Or(ap(END), to_lasso_ltl(f[2])))
    raise ValueError(op)


def diff_sites(a, b, path=()):
    """Top-down structural diff: paths in `a` of maximal differing subtrees."""
    if a == b:
        return []
    if a[0] != b[0] or len(kids(a)) != len(kids(b)) or a[0] == "ap":
        return [path]
    out = []
    for i, (x, y) in enumerate(zip(kids(a), kids(b))):
        out += diff_sites(x, y, path + (i,))
    return out


def oracle_sketch_constraints(cs0: list[Constraint], cs1: list[Constraint]):
    """Constraint-level oracle localisation (the revisions are known):
    unchanged constraints are kept; a dropped constraint becomes a hole; an
    inserted constraint adds a conjunct hole; a modified constraint keeps its
    exception-free core with holes at the maximal differing subtrees, plus one
    disjunct hole if it gained exceptions."""
    by1 = {c.cid: c for c in cs1}
    parts, k = [], 0

    def hole():
        nonlocal k
        k += 1
        return ("hole", k)

    for c0 in cs0:
        c1 = by1.get(c0.cid)
        f0 = constraint_formula(c0)
        if c1 is None:
            parts.append(hole())
            continue
        if constraint_formula(c1) == f0:
            parts.append(f0)
            continue
        b0, b1 = c0.copy(), c1.copy()
        b0.exc, b1.exc = [], []
        g0, g1 = constraint_formula(b0), constraint_formula(b1)
        sk = g0
        for p in sorted(diff_sites(g0, g1), key=len, reverse=True):
            sk = replace(sk, p, hole())
        for e in c0.exc:
            sk = Or(sk, ("F", ap(e)))
        if set(c1.exc) - set(c0.exc):
            sk = Or(sk, hole())
        parts.append(sk)
    ids0 = {c.cid for c in cs0}
    for c1 in cs1:
        if c1.cid not in ids0:
            parts.append(hole())
    return And(*parts)


def oracle_sketch(phi0, phistar):
    """phi0 with a type-0 hole at every maximal subtree that differs from phi*."""
    f = phi0
    for k, p in enumerate(sorted(diff_sites(phi0, phistar), key=len, reverse=True)):
        f = replace(f, p, ("hole", k + 1))
    return f


# ---------------------------------------------------------------------------
# Traces and evaluators
# ---------------------------------------------------------------------------

def pad(traces: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    n = len(traces)
    L = max((len(t) for t in traces), default=1)
    codes = np.full((n, L), -1, dtype=np.int32)
    for i, t in enumerate(traces):
        codes[i, :len(t)] = t
    return codes, np.array([len(t) for t in traces], dtype=np.int32)


class FiniteEval:
    """Vectorised LTLf evaluation at position 0 (reference for the benchmark)."""

    def __init__(self, traces: list[list[int]], acts: list[str]):
        self.codes, self.lengths = pad(traces)
        self.n, self.L = self.codes.shape
        pos = np.arange(self.L)[None, :]
        self.valid = pos < self.lengths[:, None]
        self.has_next = pos + 1 < self.lengths[:, None]
        self.code = {a: i for i, a in enumerate(acts)}

    def col(self, f, memo=None):
        memo = {} if memo is None else memo
        if f in memo:
            return memo[f]
        op = f[0]
        if op == "ap":
            c = (self.codes == self.code.get(f[1], -99)) & self.valid
        elif op == "true":
            c = self.valid.copy()
        elif op == "false":
            c = np.zeros_like(self.valid)
        else:
            a = self.col(f[1], memo)
            b = self.col(f[2], memo) if len(f) > 2 else None
            c = self._apply(op, a, b)
        memo[f] = c
        return c

    def _apply(self, op, a, b):
        V = self.valid
        if op == "not":
            return ~a & V
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "->":
            return (~a | b) & V
        if op in ("X", "WX"):
            s = np.zeros_like(a)
            s[:, :-1] = a[:, 1:]
            return (self.has_next & s) if op == "X" else (((~self.has_next) | s) & V)
        if op == "F":
            return np.logical_or.accumulate((a & V)[:, ::-1], axis=1)[:, ::-1]
        if op == "G":
            return np.logical_and.accumulate((a | ~V)[:, ::-1], axis=1)[:, ::-1] & V
        if op in ("U", "R"):
            out = np.zeros_like(a)
            nxt = np.zeros(self.n, dtype=bool)
            for p in range(self.L - 1, -1, -1):
                v = V[:, p]
                last = ~self.has_next[:, p]
                if op == "U":
                    cur = b[:, p] | (a[:, p] & nxt & ~last)
                else:  # x R y = y & (x | WX(x R y))
                    cur = b[:, p] & (a[:, p] | last | nxt)
                cur &= v
                out[:, p] = cur
                nxt = cur
            return out
        raise ValueError(op)

    def verdict(self, f) -> np.ndarray:
        return self.col(f)[:, 0].copy()


class LassoEval:
    """LTL evaluation on lassos w.{end}^omega (the encoding given to ATLAS and
    LTL-Sketcher). Position len(w) is the end state that loops to itself."""

    def __init__(self, traces: list[list[int]], acts: list[str]):
        ext = [list(t) + [-2] for t in traces]          # -2 = end state
        self.codes, self.lengths = pad(ext)
        self.n, self.L = self.codes.shape
        pos = np.arange(self.L)[None, :]
        self.valid = pos < self.lengths[:, None]
        self.is_end = self.codes == -2
        self.code = {a: i for i, a in enumerate(acts)}

    def col(self, f, memo=None):
        memo = {} if memo is None else memo
        if f in memo:
            return memo[f]
        op = f[0]
        if op == "ap":
            c = self.is_end.copy() if f[1] == END else (self.codes == self.code.get(f[1], -99)) & self.valid
        elif op == "true":
            c = self.valid.copy()
        elif op == "false":
            c = np.zeros_like(self.valid)
        else:
            a = self.col(f[1], memo)
            b = self.col(f[2], memo) if len(f) > 2 else None
            c = self._apply(op, a, b)
        memo[f] = c
        return c

    def _apply(self, op, a, b):
        V = self.valid
        if op == "not":
            return ~a & V
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "->":
            return (~a | b) & V
        if op == "X":
            s = np.zeros_like(a)
            s[:, :-1] = a[:, 1:]
            return np.where(self.is_end, a, s) & V
        # Backward recurrences; at the end state the successor is itself.
        out = np.zeros_like(a)
        nxt = np.zeros(self.n, dtype=bool)
        for p in range(self.L - 1, -1, -1):
            v = V[:, p]
            e = self.is_end[:, p]
            ap_, bp = a[:, p], (b[:, p] if b is not None else None)
            if op == "X":
                cur = np.where(e, ap_, nxt)
            elif op == "F":
                cur = ap_ | (~e & nxt)
            elif op == "G":
                cur = ap_ & (e | nxt)
            elif op == "U":
                cur = bp | (ap_ & ~e & nxt)
            elif op == "R":
                cur = bp & (ap_ | e | nxt)
            else:
                raise ValueError(op)
            cur = cur & v
            out[:, p] = cur
            nxt = np.where(v, cur, nxt)
        return out

    def verdict(self, f) -> np.ndarray:
        return self.col(f)[:, 0].copy()


# ---------------------------------------------------------------------------
# Prefix syntax used by ATLAS / LTL-Sketcher (op(args)), and its parser
# ---------------------------------------------------------------------------

_PFX_OUT = {"not": "!", "and": "&", "or": "|", "->": "->", "X": "X", "F": "F",
            "G": "G", "U": "U"}


def to_prefix(f, name=lambda a: a) -> str:
    op = f[0]
    if op == "ap":
        return name(f[1])
    if op == "hole":
        return f"?{f[1]}"
    if op in ("true", "false", "WX", "R"):
        raise ValueError(f"operator {op} has no prefix form for the released tools")
    args = ",".join(to_prefix(c, name) for c in kids(f))
    return f"{_PFX_OUT[op]}({args})"


_PFX_IN = {"!": "not", "&": "and", "|": "or", "->": "->", "X": "X", "F": "F",
           "G": "G", "U": "U"}


def parse_prefix(s: str, name=lambda a: a):
    """Parse 'op(a,b)' / infix-free prefix output of ATLAS and LTL-Sketcher."""
    s = s.strip()
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(s) and s[pos] == " ":
            pos += 1

    def term():
        nonlocal pos
        skip()
        for tok in ("->", "!", "&", "|", "X", "F", "G", "U"):
            if s.startswith(tok + "(", pos) or (tok in "!&|" and s.startswith(tok, pos)
                                                 and pos + len(tok) < len(s) and s[pos + len(tok)] == "("):
                pos += len(tok) + 1
                args = [term()]
                skip()
                while s[pos] == ",":
                    pos += 1
                    args.append(term())
                    skip()
                assert s[pos] == ")", (s, pos)
                pos += 1
                return (_PFX_IN[tok], *args)
        if s[pos] == "(":
            pos += 1
            t = term()
            skip()
            assert s[pos] == ")"
            pos += 1
            return t
        j = pos
        while pos < len(s) and (s[pos].isalnum() or s[pos] == "_"):
            pos += 1
        tok = s[j:pos]
        if tok in ("true", "false"):
            return (tok,)
        return ap(name(tok))

    out = term()
    return out
