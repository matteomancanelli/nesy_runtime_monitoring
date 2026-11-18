"""Dependency-aware bounded-event probabilities and disjoint contract composition.

Independent Bernoulli atom/time inputs remain required. Repeated-atom events
are *not* independent: two-state messages along residue chains account for
their overlap. This is a RuleRunner-derived arithmetic extension, not CILP.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.monitors.rulerunner.parse_tree import Node, Op, parse
from src.monitors.rulerunner.probabilistic import (
    ProbabilisticBoundedEventMonitor,
    ProbabilityReadout,
    UnsupportedProbabilisticFormula,
    _check_probabilities,
)


def _bounded_truth(node: Node, cells: list[bool], position: int = 0) -> bool:
    if node.op is Op.ATOM:
        return (
            node.atom == "true" if node.atom in ("true", "false") else cells[position]
        )
    if node.op in (Op.NEXT, Op.WEAK_NEXT):
        if position + 1 == len(cells):
            return node.op is Op.WEAK_NEXT
        return _bounded_truth(node.children[0], cells, position + 1)
    left = _bounded_truth(node.children[0], cells, position)
    if node.op is Op.NOT:
        return not left
    right = _bounded_truth(node.children[1], cells, position)
    if node.op is Op.AND:
        return left and right
    if node.op is Op.OR:
        return left or right
    if node.op is Op.IMPLIES:
        return not left or right
    raise AssertionError(node.op)


@dataclass(frozen=True)
class RepeatedEventSpec:
    formula: str
    operator: Op
    atoms: tuple[str, ...]
    horizon: int
    # Allowed means the event is true for G and false for F.
    allowed: tuple[tuple[bool, bool], tuple[bool, bool]]
    tail_allowed: tuple[tuple[bool, bool], ...]


def compile_repeated_spec(formula: str) -> RepeatedEventSpec:
    root = parse(formula)
    if root.op not in (Op.EVENTUALLY, Op.ALWAYS):
        raise UnsupportedProbabilisticFormula(
            "repeated events require F beta or G beta"
        )
    event = root.children[0]
    occurrences: list[tuple[str, int]] = []

    def visit(node: Node, offset: int) -> int:
        if node.op is Op.ATOM:
            if node.atom not in ("true", "false"):
                occurrences.append((node.atom, offset))
            return offset
        if node.op in (Op.NEXT, Op.WEAK_NEXT):
            return visit(node.children[0], offset + 1)
        if node.op in (Op.NOT, Op.AND, Op.OR, Op.IMPLIES):
            return max(visit(child, offset) for child in node.children)
        raise UnsupportedProbabilisticFormula(
            "event must use only Boolean operators and X/WX"
        )

    horizon = visit(event, 0)
    if (
        len(occurrences) != 2
        or occurrences[0][0] != occurrences[1][0]
        or sorted(offset for _, offset in occurrences) != [0, horizon]
        or horizon < 1
    ):
        raise UnsupportedProbabilisticFormula(
            "requires two occurrences of one atom at offsets 0 and k>=1, with horizon k"
        )

    def allowed(cells: list[bool]) -> bool:
        truth = _bounded_truth(event, cells)
        return truth if root.op is Op.ALWAYS else not truth

    interior = tuple(
        tuple(allowed([x] + [False] * (horizon - 1) + [y]) for y in (False, True))
        for x in (False, True)
    )
    # Evaluate actual finite syntax: NOT(X a) and X(!a) have different tails.
    tails = tuple(
        tuple(allowed([x] + [False] * (length - 1)) for x in (False, True))
        for length in range(1, horizon + 1)
    )
    return RepeatedEventSpec(
        formula, root.op, (occurrences[0][0],), horizon, interior, tails
    )


class RepeatedEventProbabilityMonitor(ProbabilisticBoundedEventMonitor):
    """Exact overlapping two-occurrence events with 2k scalar messages per batch.

    Events link t to t+k. Their graph consists of k disjoint chains. Each
    message stores joint mass of all allowed observed edges and the last bit.
    Stop-now readout applies the actual finite-tail truth table, without flush.
    """

    def __init__(self, spec: RepeatedEventSpec):
        self.spec = spec
        self.atoms = spec.atoms
        self.reset()

    @classmethod
    def compile(cls, formula: str) -> RepeatedEventProbabilityMonitor:
        return cls(compile_repeated_spec(formula))

    def reset(self) -> None:
        self.messages: list[torch.Tensor | None] = [None] * self.spec.horizon
        self.seen_cells = 0
        self.signature = None

    def _advance(self, cell: torch.Tensor) -> None:
        signature = (cell.shape[:-1], cell.dtype, cell.device)
        if self.signature is not None and signature != self.signature:
            raise ValueError("stream batch shape, dtype and device must stay fixed")
        self.signature = signature
        residue = self.seen_cells % self.spec.horizon
        previous = self.messages[residue]
        p = cell[..., 0]
        if previous is None:
            message = torch.stack((1 - p, p), dim=-1)
        else:
            q0, q1 = previous.unbind(dim=-1)
            allowed = self.spec.allowed
            message = torch.stack(
                (
                    (q0 * allowed[0][0] + q1 * allowed[1][0]) * (1 - p),
                    (q0 * allowed[0][1] + q1 * allowed[1][1]) * p,
                ),
                dim=-1,
            )
        self.messages[residue] = message
        self.seen_cells += 1

    def _mass(self, include_tail: bool) -> torch.Tensor:
        first = next((q for q in self.messages if q is not None), None)
        if first is None:
            return torch.tensor(1.0)
        result = torch.ones_like(first[..., 0])
        for residue, message in enumerate(self.messages):
            if message is None:
                continue
            if include_tail:
                remaining = ((self.seen_cells - 1 - residue) % self.spec.horizon) + 1
                low, high = self.spec.tail_allowed[remaining - 1]
                mass = message[..., 0] * low + message[..., 1] * high
            else:
                mass = message.sum(dim=-1)
            result = result * mass
        return result

    def final_probability(self) -> torch.Tensor:
        mass = self._mass(include_tail=True)
        return 1 - mass if self.spec.operator is Op.EVENTUALLY else mass

    def readout(self) -> ProbabilityReadout:
        score = self.final_probability()
        matured = 1 - self._mass(include_tail=False)
        zero = torch.zeros_like(score)
        sat, vio = (
            (matured, zero) if self.spec.operator is Op.EVENTUALLY else (zero, matured)
        )
        return ProbabilityReadout(score, sat, vio, 1 - sat - vio)

    def acceptance_probability_tensor(self, probabilities, lengths=None):
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        single = probabilities.ndim == 2
        p = probabilities.unsqueeze(0) if single else probabilities
        batch, length, _ = p.shape
        if lengths is None:
            runner = type(self)(self.spec)
            for t in range(length):
                runner._advance(p[:, t])
            result = runner.final_probability().to(p) + p.sum(dim=(1, 2)) * 0
        else:
            lens = torch.as_tensor(lengths, device=p.device)
            if lens.shape != (batch,) or lens.dtype not in (torch.int32, torch.int64):
                raise ValueError("lengths must be an integer tensor of shape (batch,)")
            if bool(((lens < 0) | (lens > length)).any()):
                raise ValueError("lengths are outside the padded trace")
            result = (
                torch.stack(
                    [
                        self.acceptance_probability_tensor(p[i, :n])
                        for i, n in enumerate(lens.tolist())
                    ]
                )
                if batch
                else p.sum(dim=(1, 2))
            )
        return result[0] if single else result


def _combine_probability(op: Op, left: torch.Tensor, right=None):
    if op is Op.NOT:
        return 1 - left
    if op is Op.AND:
        return left * right
    if op is Op.OR:
        return left + right - left * right
    if op is Op.IMPLIES:
        return 1 - left * (1 - right)
    raise AssertionError(op)


class IndependentContractMonitor:
    """Boolean composition of admitted temporal clauses with disjoint atom scopes."""

    def __init__(self, formula: str, op: Op, children):
        self.formula, self.op, self.children = formula, op, children
        if len(children) == 2 and set(children[0].atoms) & set(children[1].atoms):
            raise UnsupportedProbabilisticFormula(
                "composed clauses must have disjoint atom scopes"
            )
        self.atoms = tuple(sorted({atom for child in children for atom in child.atoms}))
        self.indices = [
            [self.atoms.index(atom) for atom in child.atoms] for child in children
        ]
        self.reset()

    def reset(self):
        for child in self.children:
            child.reset()
        self.signature = None

    def step(self, probabilities):
        _check_probabilities(probabilities, len(self.atoms), (1, 2))
        signature = (
            probabilities.shape[:-1],
            probabilities.dtype,
            probabilities.device,
        )
        if self.signature is not None and signature != self.signature:
            raise ValueError("stream batch shape, dtype and device must stay fixed")
        self.signature = signature
        for child, indices in zip(self.children, self.indices, strict=True):
            child.step(probabilities[..., indices])
        return self.readout()

    def final_probability(self):
        return _combine_probability(
            self.op, *(child.final_probability() for child in self.children)
        )

    def readout(self):
        children = [child.readout() for child in self.children]
        left = children[0]
        if self.op is Op.NOT:
            sat, vio = (
                left.permanent_violation_lower_bound,
                left.permanent_satisfaction_lower_bound,
            )
        else:
            right = children[1]
            s1, v1 = (
                left.permanent_satisfaction_lower_bound,
                left.permanent_violation_lower_bound,
            )
            s2, v2 = (
                right.permanent_satisfaction_lower_bound,
                right.permanent_violation_lower_bound,
            )
            if self.op is Op.AND:
                sat, vio = s1 * s2, v1 + v2 - v1 * v2
            elif self.op is Op.OR:
                sat, vio = s1 + s2 - s1 * s2, v1 * v2
            else:
                sat, vio = v1 + s2 - v1 * s2, s1 * v2
        return ProbabilityReadout(self.final_probability(), sat, vio, 1 - sat - vio)

    def acceptance_probability_tensor(self, probabilities, lengths=None):
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        return _combine_probability(
            self.op,
            *(
                child.acceptance_probability_tensor(
                    probabilities[..., indices], lengths
                )
                for child, indices in zip(self.children, self.indices, strict=True)
            ),
        )


def compile_probabilistic_monitor(formula: str):
    """Select a certified support structure; reject unsupported overlap."""
    root = parse(formula)
    if root.op in (Op.EVENTUALLY, Op.ALWAYS):
        try:
            return ProbabilisticBoundedEventMonitor.compile(formula)
        except UnsupportedProbabilisticFormula:
            return RepeatedEventProbabilityMonitor.compile(formula)
    if root.op in (Op.NOT, Op.AND, Op.OR, Op.IMPLIES):
        children = tuple(
            compile_probabilistic_monitor(child.key) for child in root.children
        )
        return IndependentContractMonitor(formula, root.op, children)
    raise UnsupportedProbabilisticFormula(
        "requires admitted F/G clauses and disjoint Boolean composition"
    )


def state_storage_bytes(monitor) -> int:
    """Live tensor storage, excluding the graph and static/input data."""
    if isinstance(monitor, IndependentContractMonitor):
        return sum(state_storage_bytes(child) for child in monitor.children)
    if isinstance(monitor, RepeatedEventProbabilityMonitor):
        tensors = monitor.messages
    else:
        tensors = [monitor.aggregate, *monitor.history]
    storages = {}
    for tensor in tensors:
        if tensor is not None:
            storage = tensor.untyped_storage()
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(storages.values())
