"""Exact arithmetic bounded-event extension for a conservative F/G fragment.

This is not a softening of the published CILP network. Each event contains only
Boolean operators and X/WX and reads each atom once. Under independent atom/time
Bernoulli inputs, event instances have disjoint supports, so their probabilities
can be combined exactly without a distribution over all pipeline states.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch

from src.monitors.rulerunner.bounded import eventize_bounded_islands
from src.monitors.rulerunner.parse_tree import Node, Op, parse


class UnsupportedProbabilisticFormula(ValueError):
    """The conservative exact arithmetic compiler does not admit this formula."""


@dataclass(frozen=True)
class ProbabilisticEventSpec:
    formula: str
    operator: Op
    event: Node
    atoms: tuple[str, ...]
    horizon: int
    eventized_skeleton: str


@dataclass(frozen=True)
class ProbabilityReadout:
    acceptance_if_stopped: torch.Tensor
    permanent_satisfaction_lower_bound: torch.Tensor
    permanent_violation_lower_bound: torch.Tensor
    undecided_upper_bound: torch.Tensor


def compile_probability_spec(formula: str) -> ProbabilisticEventSpec:
    root = parse(formula)
    if root.op not in (Op.EVENTUALLY, Op.ALWAYS):
        raise UnsupportedProbabilisticFormula("requires F beta or G beta")
    event = root.children[0]
    offsets: dict[str, int] = {}

    def visit(node: Node, offset: int) -> int:
        if node.op is Op.ATOM:
            if node.atom not in ("true", "false"):
                assert node.atom is not None
                if node.atom in offsets:
                    raise UnsupportedProbabilisticFormula(
                        f"repeated atom {node.atom!r}: independent event supports "
                        "are not certified by this compiler"
                    )
                offsets[node.atom] = offset
            return offset
        if node.op in (Op.NEXT, Op.WEAK_NEXT):
            return visit(node.children[0], offset + 1)
        if node.op in (Op.NOT, Op.AND, Op.OR, Op.IMPLIES):
            # Visit every occurrence, including shared DAG objects.
            return max(visit(child, offset) for child in node.children)
        raise UnsupportedProbabilisticFormula(
            "beta must be bounded: only Boolean operators, X and WX are allowed"
        )

    horizon = visit(event, 0)
    eventized = eventize_bounded_islands(formula)
    return ProbabilisticEventSpec(
        formula, root.op, event, tuple(sorted(offsets)), horizon, eventized.skeleton
    )


def _check_probabilities(p: torch.Tensor, n_atoms: int, dimensions: tuple[int, ...]):
    if not isinstance(p, torch.Tensor) or not p.is_floating_point():
        raise TypeError("probabilities must be a floating-point torch.Tensor")
    if p.ndim not in dimensions or p.shape[-1] != n_atoms:
        raise ValueError(f"expected last dimension {n_atoms} and rank {dimensions}")
    if not bool(torch.isfinite(p).all()) or bool(((p < 0) | (p > 1)).any()):
        raise ValueError("probabilities must be finite and lie in [0, 1]")


def _event_probability(
    node: Node,
    cells: list[torch.Tensor],
    position: int,
    index: dict[str, int],
) -> torch.Tensor:
    reference = cells[0][..., 0] if index else cells[0].sum(dim=-1)
    if node.op is Op.ATOM:
        if node.atom in ("true", "false"):
            return torch.full_like(reference, float(node.atom == "true"))
        return cells[position][..., index[node.atom]]
    if node.op in (Op.NEXT, Op.WEAK_NEXT):
        if position + 1 == len(cells):
            return torch.full_like(reference, float(node.op is Op.WEAK_NEXT))
        return _event_probability(node.children[0], cells, position + 1, index)
    left = _event_probability(node.children[0], cells, position, index)
    if node.op is Op.NOT:
        return 1 - left
    right = _event_probability(node.children[1], cells, position, index)
    if node.op is Op.AND:
        return left * right
    if node.op is Op.OR:
        return left + right - left * right
    if node.op is Op.IMPLIES:
        return 1 - left * (1 - right)
    raise AssertionError(node.op)


class ProbabilisticBoundedEventMonitor:
    """Streaming exact final probabilities with conservative permanent bounds.

    step accepts (A,) or (B,A) tensors in ``atoms`` order. Under no_grad, forward
    state retains at most H cells and an accumulator; training keeps the graph
    needed by autograd. Readout includes truncated tails without changing state.
    """

    def __init__(self, spec: ProbabilisticEventSpec):
        self.spec = spec
        self.atoms = spec.atoms
        self.index = {atom: i for i, atom in enumerate(self.atoms)}
        self.reset()

    @classmethod
    def compile(cls, formula: str) -> ProbabilisticBoundedEventMonitor:
        return cls(compile_probability_spec(formula))

    def reset(self) -> None:
        self.history: deque[torch.Tensor] = deque()
        self.aggregate: torch.Tensor | None = None
        self.seen_cells = 0

    def _combine(self, previous: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        if self.spec.operator is Op.EVENTUALLY:
            return previous + (1 - previous) * event
        return previous * event

    def _advance(self, cell: torch.Tensor) -> None:
        if self.aggregate is None:
            self.aggregate = cell.new_full(
                cell.shape[:-1], float(self.spec.operator is Op.ALWAYS)
            )
        elif (
            cell.shape[:-1] != self.aggregate.shape
            or cell.dtype != self.aggregate.dtype
            or cell.device != self.aggregate.device
        ):
            raise ValueError("stream batch shape, dtype and device must stay fixed")
        # Copy the small cell so no_grad streaming does not retain the storage
        # of a whole input trace when its cells are views into a larger tensor.
        self.history.append(cell.clone())
        self.seen_cells += 1
        if len(self.history) > self.spec.horizon:
            event = _event_probability(
                self.spec.event, list(self.history), 0, self.index
            )
            self.aggregate = self._combine(self.aggregate, event)
            self.history.popleft()

    def step(self, probabilities: torch.Tensor) -> ProbabilityReadout:
        _check_probabilities(probabilities, len(self.atoms), (1, 2))
        self._advance(probabilities)
        return self.readout()

    def final_probability(self) -> torch.Tensor:
        """Exact stop-now marginal; nonmutating and reusable if streaming continues."""
        if self.aggregate is None:
            return torch.tensor(float(self.spec.operator is Op.ALWAYS))
        score = self.aggregate
        cells = list(self.history)
        for position in range(len(cells)):
            event = _event_probability(self.spec.event, cells, position, self.index)
            score = self._combine(score, event)
        return score

    def readout(self) -> ProbabilityReadout:
        score = self.final_probability()
        zero = torch.zeros_like(score)
        aggregate = self.aggregate
        if aggregate is None:
            sat, vio = zero, zero
        elif self.spec.operator is Op.EVENTUALLY:
            sat, vio = aggregate, zero
        else:
            sat, vio = zero, 1 - aggregate
        return ProbabilityReadout(score, sat, vio, 1 - sat - vio)

    def acceptance_probability_tensor(
        self, probabilities: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Stateless differentiable (L,A)/(B,L,A) inference.

        Uniform batches use one shared recurrence. Ragged batches are evaluated
        individually; no throughput claim is made for that compatibility path.
        The live streaming state on this instance is left unchanged.
        """
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        unbatched = probabilities.ndim == 2
        p = probabilities.unsqueeze(0) if unbatched else probabilities
        batch, length, _ = p.shape
        if lengths is not None:
            lens = torch.as_tensor(lengths, device=p.device)
            if lens.shape != (batch,) or lens.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise ValueError(
                    f"lengths must be an integer tensor of shape ({batch},)"
                )
            if bool(((lens < 0) | (lens > length)).any()):
                raise ValueError("lengths are outside the padded trace")
            if batch == 0:
                return p.sum(dim=(1, 2))
            scores = [
                self.acceptance_probability_tensor(p[i, :n])
                for i, n in enumerate(lens.tolist())
            ]
            result = torch.stack(scores)
        else:
            runner = type(self)(self.spec)
            runner.aggregate = p.new_full(
                (batch,), float(self.spec.operator is Op.ALWAYS)
            )
            for t in range(length):
                runner._advance(p[:, t])
            result = runner.final_probability()
        # Constants and empty traces have a well-defined zero input gradient.
        result = result + p.sum(dim=(1, 2)) * 0
        return result[0] if unbatched else result


def offline_event_circuit(
    spec: ProbabilisticEventSpec, probabilities: torch.Tensor
) -> torch.Tensor:
    """Transparent offline arithmetic-circuit control, not a general PC library.

    Vectorizes events across all positions and stores O(B*L*|beta|) intermediate
    arithmetic values. It uses the same admitted semantics, without streaming.
    """
    _check_probabilities(probabilities, len(spec.atoms), (2, 3))
    unbatched = probabilities.ndim == 2
    p = probabilities.unsqueeze(0) if unbatched else probabilities
    batch, length, _ = p.shape
    index = {atom: i for i, atom in enumerate(spec.atoms)}

    def evaluate(node: Node) -> torch.Tensor:
        if node.op is Op.ATOM:
            if node.atom in ("true", "false"):
                return p.new_full((batch, length), float(node.atom == "true"))
            return p[..., index[node.atom]]
        if node.op in (Op.NEXT, Op.WEAK_NEXT):
            child = evaluate(node.children[0])
            if length == 0:
                return child
            boundary = p.new_full((batch, 1), float(node.op is Op.WEAK_NEXT))
            return torch.cat((child[:, 1:], boundary), dim=1)
        left = evaluate(node.children[0])
        if node.op is Op.NOT:
            return 1 - left
        right = evaluate(node.children[1])
        if node.op is Op.AND:
            return left * right
        if node.op is Op.OR:
            return left + right - left * right
        if node.op is Op.IMPLIES:
            return 1 - left * (1 - right)
        raise AssertionError(node.op)

    events = evaluate(spec.event)
    result = (
        1 - (1 - events).prod(dim=1)
        if spec.operator is Op.EVENTUALLY
        else events.prod(dim=1)
    )
    result = result + p.sum(dim=(1, 2)) * 0
    return result[0] if unbatched else result
