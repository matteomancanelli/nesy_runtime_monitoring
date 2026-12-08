"""Stage 0 core: hash-consed LTLf DAG, vectorised offline table, fast candidate checks.

Formulas live in a per-task `Store`. A node is an int id whose key is
`(op, *children)`; atoms are `("ap", name)`, constants `("true",)` and
`("false",)`. Identical subformulas share an id, so a local edit rebuilds only
the path from the edited occurrence to the root.

`Evaluator` computes the subformula x position table over a fixed batch of
padded single-event traces (codes, -1 padding; strong X false at the last
position). Every temporal operator is a constant number of numpy calls:

    F x     reverse cumulative OR over valid positions
    G x     reverse cumulative AND (invalid positions read true)
    x U y   next position with y <= next position with not x
    x R y   not(not x U not y)

`check(base, path, new)` evaluates the formula obtained by replacing the
occurrence at `path` in `base` with `new`, recomputing only the new subtree and
the ancestors on the path. Above the highest temporal ancestor only position 0
matters, so the Boolean spine is evaluated on (n,) vectors.

The desk-run evaluator (`ltl_ast.Table`, loop-based and validated against the
progression oracle) is the reference for `test_stage0.py`.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

UNARY_T = ("X", "WX", "F", "G")
BOOL_BIN = ("and", "or", "->")
TEMP_BIN = ("U", "R")
BIG = np.int32(1 << 30)
_MASK = (1 << 61) - 1


class Store:
    def __init__(self) -> None:
        self.keys: list[tuple] = []
        self.index: dict[tuple, int] = {}
        self.hashes: list[int] = []
        self.sizes: list[int] = []
        self.TRUE = self.mk("true")
        self.FALSE = self.mk("false")

    def mk(self, op: str, *args) -> int:
        key = (op, *args)
        i = self.index.get(key)
        if i is not None:
            return i
        i = len(self.keys)
        self.keys.append(key)
        self.index[key] = i
        if op == "ap":
            h = hash(("ap", args[0])) & _MASK
            s = 1
        else:
            h = hash((op, *(self.hashes[c] for c in args))) & _MASK
            s = 1 + sum(self.sizes[c] for c in args)
        self.hashes.append(h)
        self.sizes.append(s)
        return i

    def op(self, i: int) -> str:
        return self.keys[i][0]

    def kids(self, i: int) -> tuple[int, ...]:
        k = self.keys[i]
        return () if k[0] in ("ap", "true", "false") else k[1:]

    def vhash(self, op: str, kid_hashes: tuple[int, ...]) -> int:
        """Hash a node that is not (necessarily) interned, from child hashes."""
        return hash((op, *kid_hashes)) & _MASK

    # -- conversion -------------------------------------------------------
    def from_str(self, formula: str) -> int:
        from src.monitors.rulerunner.parse_tree import Op, parse

        names = {Op.NOT: "not", Op.AND: "and", Op.OR: "or", Op.IMPLIES: "->",
                 Op.NEXT: "X", Op.WEAK_NEXT: "WX", Op.EVENTUALLY: "F",
                 Op.ALWAYS: "G", Op.UNTIL: "U", Op.RELEASE: "R"}
        memo: dict[int, int] = {}

        def walk(node) -> int:
            k = id(node)
            if k in memo:
                return memo[k]
            if node.op is Op.ATOM:
                r = self.TRUE if node.atom == "true" else (
                    self.FALSE if node.atom == "false" else self.mk("ap", node.atom))
            else:
                r = self.mk(names[node.op], *(walk(c) for c in node.children))
            memo[k] = r
            return r

        return walk(parse(formula))

    def to_str(self, i: int) -> str:
        k = self.keys[i]
        op = k[0]
        if op == "ap":
            return k[1]
        if op in ("true", "false"):
            return op
        if op == "not":
            return f"!({self.to_str(k[1])})"
        if op in UNARY_T:
            return f"{op}({self.to_str(k[1])})"
        sym = {"and": "&", "or": "|", "->": "->", "U": "U", "R": "R"}[op]
        return f"({self.to_str(k[1])} {sym} {self.to_str(k[2])})"

    def atoms(self, i: int) -> set[str]:
        out: set[str] = set()
        stack = [i]
        seen = set()
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            if self.op(j) == "ap":
                out.add(self.keys[j][1])
            stack.extend(self.kids(j))
        return out

    # -- occurrences ------------------------------------------------------
    def occurrences(self, root: int) -> list[tuple[tuple[int, ...], int]]:
        """Pre-order list of (path, node id); a path indexes children."""
        out = []
        stack = [((), root)]
        while stack:
            path, i = stack.pop()
            out.append((path, i))
            kids = self.kids(i)
            for c in range(len(kids) - 1, -1, -1):
                stack.append((path + (c,), kids[c]))
        return out

    def ancestors(self, root: int, path: tuple[int, ...]) -> list[int]:
        """Node ids from the root down to (excluding) the occurrence at path."""
        out = []
        i = root
        for c in path:
            out.append(i)
            i = self.kids(i)[c]
        return out

    def at(self, root: int, path: tuple[int, ...]) -> int:
        i = root
        for c in path:
            i = self.kids(i)[c]
        return i

    def replace(self, root: int, path: tuple[int, ...], new: int) -> int:
        if not path:
            return new
        k = self.keys[root]
        kids = list(k[1:])
        kids[path[0]] = self.replace(kids[path[0]], path[1:], new)
        return self.mk(k[0], *kids)

    def replace_hash(self, root: int, path: tuple[int, ...], new: int) -> int:
        """Structural hash of replace(root, path, new) without interning."""
        anc = self.ancestors(root, path)
        h = self.hashes[new]
        for depth in range(len(path) - 1, -1, -1):
            node = anc[depth]
            k = self.keys[node]
            hs = [self.hashes[c] for c in k[1:]]
            hs[path[depth]] = h
            h = self.vhash(k[0], tuple(hs))
        return h


class Evaluator:
    """Offline subformula x position table over one batch of traces."""

    def __init__(self, store: Store, codes: np.ndarray, lengths: np.ndarray,
                 atom_code: dict[str, int], cache_bytes: int = 64 << 20) -> None:
        self.s = store
        self.codes = codes
        self.n, self.L = codes.shape
        pos = np.arange(self.L)[None, :]
        self.valid = pos < lengths[:, None]
        self.has_next = pos + 1 < lengths[:, None]
        self.idx = np.broadcast_to(np.arange(self.L, dtype=np.int32), (self.n, self.L))
        self.atom_code = atom_code
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cache_bytes = cache_bytes
        self.bytes = 0
        self.columns_computed = 0

    # -- primitive column operators ---------------------------------------
    def _shift(self, x):
        out = np.zeros_like(x)
        out[:, :-1] = x[:, 1:]
        return out

    def _next_idx(self, cond):
        a = np.where(cond & self.valid, self.idx, BIG)
        return np.minimum.accumulate(a[:, ::-1], axis=1)[:, ::-1]

    def apply(self, op: str, a, b=None) -> np.ndarray:
        if op == "not":
            return ~a
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "->":
            return ~a | b
        if op == "X":
            return self.has_next & self._shift(a)
        if op == "WX":
            return ~self.has_next | self._shift(a)
        if op == "F":
            x = a & self.valid
            return np.logical_or.accumulate(x[:, ::-1], axis=1)[:, ::-1]
        if op == "G":
            x = a | ~self.valid
            return np.logical_and.accumulate(x[:, ::-1], axis=1)[:, ::-1]
        if op == "U":
            ny = self._next_idx(b)
            nx = self._next_idx(~a)
            return (ny < BIG) & (ny <= nx)
        if op == "R":
            ny = self._next_idx(~b)
            nx = self._next_idx(a)
            return ~((ny < BIG) & (ny <= nx))
        raise ValueError(op)

    @staticmethod
    def apply0(op: str, a, b=None):
        """Boolean ops on position-0 vectors."""
        if op == "not":
            return ~a
        if op == "and":
            return a & b
        if op == "or":
            return a | b
        if op == "->":
            return ~a | b
        raise ValueError(op)

    # -- memoised columns ---------------------------------------------------
    def col(self, i: int) -> np.ndarray:
        c = self.cache.get(i)
        if c is not None:
            self.cache.move_to_end(i)
            return c
        k = self.s.keys[i]
        op = k[0]
        if op == "ap":
            code = self.atom_code.get(k[1], -99)
            c = (self.codes == code) & self.valid
        elif op == "true":
            c = np.ones((self.n, self.L), bool)
        elif op == "false":
            c = np.zeros((self.n, self.L), bool)
        else:
            args = [self.col(j) for j in k[1:]]
            c = self.apply(op, *args)
        self.columns_computed += 1
        self.cache[i] = c
        self.bytes += c.nbytes
        while self.bytes > self.cache_bytes and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.bytes -= old.nbytes
        return c

    def verdict(self, root: int) -> np.ndarray:
        return self.col(root)[:, 0].copy()

    def check(self, base: int, path: tuple[int, ...], new: int,
              new_col: np.ndarray | None = None) -> np.ndarray:
        """Verdicts of replace(base, path, new) without interning it."""
        s = self.s
        anc = s.ancestors(base, path)
        c = self.col(new) if new_col is None else new_col
        # Shallowest temporal ancestor (depth 0 = root). Strictly above it only
        # position 0 matters; at and below it full columns are needed.
        min_t = len(anc)
        for d, node in enumerate(anc):
            if s.op(node) not in ("not", "and", "or", "->"):
                min_t = d
                break
        vec = None
        for d in range(len(anc) - 1, -1, -1):
            node = anc[d]
            k = s.keys[node]
            op = k[0]
            j = path[d]
            if d < min_t and vec is None:
                vec = c[:, 0]
            if vec is None:
                if op == "not":
                    c = ~c
                else:
                    other = self.col(k[2 - j]) if len(k) == 3 else None
                    if len(k) == 2:
                        c = self.apply(op, c)
                    elif j == 0:
                        c = self.apply(op, c, other)
                    else:
                        c = self.apply(op, other, c)
            else:
                if op == "not":
                    vec = ~vec
                else:
                    other = self.col(k[2 - j])[:, 0]
                    vec = self.apply0(op, vec, other) if j == 0 else self.apply0(op, other, vec)
        if vec is None:
            vec = c[:, 0]
        return vec
