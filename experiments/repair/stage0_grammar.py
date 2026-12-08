"""Stage 0 edit grammar, closed under inverses.

An edit is (cost, type_rank, path, new_node_builder description). `edits(store,
root, atoms)` yields Edit tuples in *generator order*: occurrences in pre-order,
and at each occurrence the edit types in TYPE_ORDER, arguments in sorted order.

Edit types and costs (G):
  atom_sub        p -> q, q in atoms \\ {p}                         1
  negate          u -> !u                                          1
  unnegate        !x -> x                                          1
  unary_swap      O(x) -> O'(x), O, O' in {X, WX, F, G}             1
  binary_swap     within {&, |, ->} (all ordered pairs), U <-> R    1
  insert_unary    u -> O(u), O in {X, WX, F, G}                     1
  delete_unary    O(x) -> x, O in {X, WX, F, G}                     1
  insert_literal  u -> (u op l), op in {&, |}, l in {p, !p}         2
  delete_literal  (x op l) -> x, op in {&, |}, l a literal           2

Inverse pairs: atom_sub/atom_sub, negate/unnegate, unary_swap/unary_swap,
binary_swap/binary_swap, insert_unary/delete_unary,
insert_literal/delete_literal. `test_stage0.py` checks closure on random
formulas: for every edit e of f there is an edit of e(f) whose result is f.
Constants (true/false) are never edited by atom_sub.
"""

from __future__ import annotations

from typing import NamedTuple

from experiments.repair.stage0_core import BOOL_BIN, TEMP_BIN, UNARY_T, Store

TYPE_ORDER = ("atom_sub", "negate", "unnegate", "unary_swap", "binary_swap",
              "insert_unary", "delete_unary", "insert_literal", "delete_literal")
COST = {"atom_sub": 1, "negate": 1, "unnegate": 1, "unary_swap": 1,
        "binary_swap": 1, "insert_unary": 1, "delete_unary": 1,
        "insert_literal": 2, "delete_literal": 2}


class Edit(NamedTuple):
    cost: int
    seq: int          # generator order
    path: tuple
    kind: str
    arg: str          # human-readable argument
    new: int          # interned replacement node id


def is_literal(s: Store, i: int) -> bool:
    op = s.op(i)
    if op == "ap":
        return True
    return op == "not" and s.op(s.kids(i)[0]) == "ap"


def site_edits(s: Store, node: int, atoms: list[str]):
    """Edits at one occurrence, in TYPE_ORDER then argument order."""
    k = s.keys[node]
    op = k[0]
    out = []
    if op == "ap":
        for q in atoms:
            if q != k[1]:
                out.append(("atom_sub", f"{k[1]}->{q}", s.mk("ap", q)))
    out.append(("negate", "", s.mk("not", node)))
    if op == "not":
        out.append(("unnegate", "", k[1]))
    if op in UNARY_T:
        for o in UNARY_T:
            if o != op:
                out.append(("unary_swap", f"{op}->{o}", s.mk(o, k[1])))
    if op in BOOL_BIN:
        for o in BOOL_BIN:
            if o != op:
                out.append(("binary_swap", f"{op}->{o}", s.mk(o, k[1], k[2])))
    if op in TEMP_BIN:
        o = "R" if op == "U" else "U"
        out.append(("binary_swap", f"{op}->{o}", s.mk(o, k[1], k[2])))
    for o in UNARY_T:
        out.append(("insert_unary", o, s.mk(o, node)))
    if op in UNARY_T:
        out.append(("delete_unary", op, k[1]))
    for bop in ("and", "or"):
        for p in atoms:
            a = s.mk("ap", p)
            out.append(("insert_literal", f"{bop} {p}", s.mk(bop, node, a)))
            out.append(("insert_literal", f"{bop} !{p}", s.mk(bop, node, s.mk("not", a))))
    if op in ("and", "or") and is_literal(s, k[2]):
        out.append(("delete_literal", f"{op} {s.to_str(k[2])}", k[1]))
    return out


def edits(s: Store, root: int, atoms: list[str]) -> list[Edit]:
    """All edits of root in generator order (occurrence pre-order, then type)."""
    out: list[Edit] = []
    seq = 0
    for path, node in s.occurrences(root):
        for kind, arg, new in site_edits(s, node, atoms):
            out.append(Edit(COST[kind], seq, path, kind, arg, new))
            seq += 1
    return out


def cost_order(es: list[Edit]) -> list[Edit]:
    """S0 order: cost ascending, generator order within cost (stable)."""
    return sorted(es, key=lambda e: (e.cost, e.seq))


def describe(s: Store, root: int, e: Edit) -> str:
    return f"{e.kind}[{e.arg}]@{'.'.join(map(str, e.path)) or 'root'}"
