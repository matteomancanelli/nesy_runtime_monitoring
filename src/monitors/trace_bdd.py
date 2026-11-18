"""General finite-trace ROBDD compilation and differentiable weighted counting.

Independent Bernoulli atom/time variables are shared wherever they recur in
the formula. Unlike local probability identities, Shannon branches therefore
remain exact with overlapping temporal witnesses. The compiled artifact is
specific to a trace length and variable order. This is a local knowledge-
compilation baseline, not an execution of NeSyA or a third-party PC package.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.monitors.rulerunner.parse_tree import Node, Op, parse
from src.monitors.rulerunner.probabilistic import (
    _check_probabilities,
    compile_probability_spec,
)


class CircuitBudgetExceeded(RuntimeError):
    """The explicitly configured construction-node budget was exhausted."""


class _BDD:
    def __init__(self, order: tuple[int, ...], max_nodes: int):
        self.rank = {variable: rank for rank, variable in enumerate(order)}
        self.max_nodes = max_nodes
        self.nodes: list[tuple[int, int, int]] = [(-1, 0, 0), (-1, 1, 1)]
        self.unique: dict[tuple[int, int, int], int] = {}
        self.cache: dict[tuple[str, int, int], int] = {}
        self.negated = {0: 1, 1: 0}

    def make(self, variable: int, low: int, high: int) -> int:
        if low == high:
            return low
        key = (variable, low, high)
        if key not in self.unique:
            if len(self.nodes) - 2 >= self.max_nodes:
                raise CircuitBudgetExceeded(
                    f"construction exceeds {self.max_nodes} nodes"
                )
            self.unique[key] = len(self.nodes)
            self.nodes.append(key)
        return self.unique[key]

    def negate(self, node: int) -> int:
        if node not in self.negated:
            variable, low, high = self.nodes[node]
            self.negated[node] = self.make(
                variable, self.negate(low), self.negate(high)
            )
            self.negated[self.negated[node]] = node
        return self.negated[node]

    def apply(self, operator: str, left: int, right: int) -> int:
        left, right = sorted((left, right))
        if left == right:
            return left
        if operator == "and":
            if left == 0:
                return 0
            if left == 1:
                return right
        else:
            if left == 0:
                return right
            if left == 1:
                return 1
        key = (operator, left, right)
        if key not in self.cache:
            lv, ll, lh = self.nodes[left]
            rv, rl, rh = self.nodes[right]
            variable = min((lv, rv), key=self.rank.__getitem__)
            low = self.apply(
                operator,
                ll if lv == variable else left,
                rl if rv == variable else right,
            )
            high = self.apply(
                operator,
                lh if lv == variable else left,
                rh if rv == variable else right,
            )
            self.cache[key] = self.make(variable, low, high)
        return self.cache[key]


def _empty_value(node: Node) -> bool:
    if node.op is Op.ATOM:
        return node.atom == "true"
    if node.op is Op.NOT:
        return not _empty_value(node.children[0])
    if node.op in (Op.NEXT, Op.EVENTUALLY, Op.UNTIL):
        return False
    if node.op in (Op.WEAK_NEXT, Op.ALWAYS, Op.RELEASE):
        return True
    left, right = map(_empty_value, node.children)
    if node.op is Op.AND:
        return left and right
    if node.op is Op.OR:
        return left or right
    if node.op is Op.IMPLIES:
        return not left or right
    raise AssertionError(node.op)


def _variable_order(
    formula: str, atoms: tuple[str, ...], length: int, order: str
) -> tuple[int, ...]:
    width = len(atoms)
    if order == "time":
        return tuple(range(length * width))
    if order == "atom":
        return tuple(t * width + a for a in range(width) for t in range(length))
    if order != "event":
        raise ValueError("order must be 'time', 'atom', or 'event'")
    # An explicit specification-aware ordering, available for the certified
    # bounded-event fragment. No hidden search over orders or test outcomes.
    spec = compile_probability_spec(formula)
    leaves: list[tuple[int, int]] = []

    def visit(node: Node, offset: int):
        if node.op is Op.ATOM:
            if node.atom in atoms:
                leaves.append((atoms.index(node.atom), offset))
        else:
            for child in node.children:
                visit(child, offset + int(node.op in (Op.NEXT, Op.WEAK_NEXT)))

    visit(spec.event, 0)
    variables = [
        (t + offset) * width + atom
        for t in range(length)
        for atom, offset in leaves
        if t + offset < length
    ]
    return tuple(dict.fromkeys(variables + list(range(length * width))))


@dataclass(frozen=True)
class TraceBDDCircuit:
    formula: str
    atoms: tuple[str, ...]
    length: int
    order_name: str
    variable_order: tuple[int, ...]
    nodes: tuple[tuple[int, int, int], ...]
    root: int
    construction_nodes: int

    @classmethod
    def compile(
        cls, formula: str, length: int, *, order: str = "time", max_nodes: int = 100_000
    ) -> TraceBDDCircuit:
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length must be a nonnegative integer")
        if (
            isinstance(max_nodes, bool)
            or not isinstance(max_nodes, int)
            or max_nodes < 0
        ):
            raise ValueError("max_nodes must be a nonnegative integer")
        root = parse(formula)
        atoms = tuple(
            sorted(
                {
                    n.atom
                    for n in root.subformulae()
                    if n.op is Op.ATOM and n.atom not in ("true", "false")
                }
            )
        )
        variables = _variable_order(formula, atoms, length, order)
        bdd = _BDD(variables, max_nodes)
        values: dict[str, list[int]] = {}
        for node in root.subformulae():
            children = [values[c.key] for c in node.children]
            if node.op is Op.ATOM:
                if node.atom in ("true", "false"):
                    result = [int(node.atom == "true")] * length
                else:
                    result = [
                        bdd.make(t * len(atoms) + atoms.index(node.atom), 0, 1)
                        for t in range(length)
                    ]
            elif node.op is Op.NOT:
                result = [bdd.negate(value) for value in children[0]]
            elif node.op in (Op.NEXT, Op.WEAK_NEXT):
                result = (children[0][1:] + [int(node.op is Op.WEAK_NEXT)])[:length]
            elif node.op in (Op.AND, Op.OR, Op.IMPLIES):
                result = [
                    bdd.apply(
                        "and" if node.op is Op.AND else "or",
                        bdd.negate(left) if node.op is Op.IMPLIES else left,
                        right,
                    )
                    for left, right in zip(*children, strict=True)
                ]
            else:
                accumulator = int(node.op in (Op.ALWAYS, Op.RELEASE))
                result = []
                for t in reversed(range(length)):
                    if node.op in (Op.EVENTUALLY, Op.ALWAYS):
                        accumulator = bdd.apply(
                            "or" if node.op is Op.EVENTUALLY else "and",
                            children[0][t],
                            accumulator,
                        )
                    elif node.op is Op.UNTIL:
                        accumulator = bdd.apply(
                            "or",
                            children[1][t],
                            bdd.apply("and", children[0][t], accumulator),
                        )
                    elif node.op is Op.RELEASE:
                        accumulator = bdd.apply(
                            "and",
                            children[1][t],
                            bdd.apply("or", children[0][t], accumulator),
                        )
                    else:
                        raise AssertionError(node.op)
                    result.append(accumulator)
                result.reverse()
            values[node.key] = result
        root_id = values[root.key][0] if length else int(_empty_value(root))
        # Keep only the reachable final graph; intermediate suffix circuits
        # contribute to compilation cost but not persistent evaluation size.
        reachable = {0, 1}
        pending = [root_id]
        while pending:
            node_id = pending.pop()
            if node_id not in reachable:
                reachable.add(node_id)
                pending.extend(bdd.nodes[node_id][1:])
        mapping = {old: new for new, old in enumerate(sorted(reachable))}
        packed = tuple(
            (v, mapping[low], mapping[high])
            for old in sorted(reachable)
            if old > 1
            for v, low, high in [bdd.nodes[old]]
        )
        return cls(
            formula,
            atoms,
            length,
            order,
            variables,
            packed,
            mapping[root_id],
            len(bdd.nodes) - 2,
        )

    @property
    def artifact_stats(self) -> dict:
        return {
            "decision_nodes": len(self.nodes),
            "construction_nodes": self.construction_nodes,
            "order": self.order_name,
            "trace_length": self.length,
            # Logical serialized int64 triples, excluding Python overhead,
            # variable order, metadata and terminals; not measured resident RAM.
            "node_triples_int64_bytes": 24 * len(self.nodes),
        }

    def acceptance_probability_tensor(
        self, probabilities: torch.Tensor
    ) -> torch.Tensor:
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        single = probabilities.ndim == 2
        p = probabilities.unsqueeze(0) if single else probabilities
        if p.shape[1] != self.length:
            raise ValueError(f"circuit compiled for exactly {self.length} cells")
        flat = p.reshape(p.shape[0], self.length * len(self.atoms))
        zero = p.sum(dim=(1, 2)) * 0
        values = [zero, zero + 1]
        for variable, low, high in self.nodes:
            weight = flat[:, variable]
            values.append((1 - weight) * values[low] + weight * values[high])
        result = values[self.root]
        return result[0] if single else result
