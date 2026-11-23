"""Stop-now heads for the pilot's fixed, root-local progression modules."""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import product

import numpy as np
import torch

from experiments.declare_pilot.gen_models import BINARY, UNARY, holds, template_dfa
from experiments.declare_pilot.measure import build_root_local
from src.monitors.base import Verdict
from src.monitors.progression.progression import holds_empty
from src.monitors.progression.structured import (
    ProgressionRuleRunnerStructuredMonitor,
    _StructuredNet,
)


@dataclass
class Module:
    name: str
    formula: str
    arguments: tuple[str, ...]
    transitions: np.ndarray  # [state, activity], with initial state 0
    accepting: np.ndarray


def residual_dfa(formula, activities):
    """Lift the CILP root transition relation to local active-root sets."""
    graph, _ = build_root_local([formula])
    observations = [{activity: True} for activity in activities]
    symbols = [
        [graph.root_symbol(root, obs) for root in range(len(graph.roots))]
        for obs in observations
    ]
    states = [graph.initial]
    indices = {graph.initial: 0}
    rows = []
    for roots in states:
        row = []
        for symbol in symbols:
            successor = frozenset().union(
                *(graph.root_trans[root][symbol[root]] for root in roots)
            )
            if successor not in indices:
                indices[successor] = len(states)
                states.append(successor)
            row.append(indices[successor])
        rows.append(row)
    boundary = [holds_empty(root) for root in graph.roots]
    accepting = [all(boundary[root] for root in roots) for roots in states]
    return np.array(rows), np.array(accepting)


def language_signature(transitions, accepting):
    """Canonical minimal DFA for a candidate on nonempty one-hot traces."""
    # Add an initial state that excludes the empty trace for every candidate.
    transitions = np.vstack([transitions, transitions[0]])
    accepting = np.append(accepting, False)
    partition = accepting.astype(int)
    while True:
        signatures = np.column_stack([partition, partition[transitions]])
        refined = np.unique(signatures, axis=0, return_inverse=True)[1]
        if np.array_equal(refined, partition):
            break
        partition = refined
    initial = partition[-1]
    queue = [initial]
    indices = {initial: 0}
    rows = []
    for group in queue:
        representative = np.flatnonzero(partition == group)[0]
        row = []
        for target in partition[transitions[representative]]:
            if target not in indices:
                indices[target] = len(queue)
                queue.append(target)
            row.append(indices[target])
        rows.append((bool(accepting[representative]), tuple(row)))
    return tuple(rows)


def encode(traces):
    lengths = np.array([len(trace) for trace in traces])
    encoded = np.full((len(traces), lengths.max()), -1, dtype=np.int16)
    for row, trace in zip(encoded, traces, strict=True):
        row[: len(trace)] = trace
    return encoded


class Library:
    def __init__(self, activities):
        self.activities = activities
        self.modules = []
        self.aliases = defaultdict(list)
        self.index = {}
        canonical = {}
        instances = [
            (name, template, (activity,))
            for name, template in UNARY.items()
            for activity in activities
        ] + [
            (name, template, (a, b))
            for name, template in BINARY.items()
            for a, b in product(activities, repeat=2)
            if a != b
        ]
        for name, template, arguments in instances:
            formula = template.format(**dict(zip(("a", "b"), arguments)))
            transition, accepting = residual_dfa(formula, activities)
            signature = language_signature(transition, accepting)
            if signature not in canonical:
                canonical[signature] = len(self.modules)
                self.modules.append(
                    Module(name, formula, arguments, transition, accepting)
                )
            index = canonical[signature]
            self.index[name, formula] = index
            self.aliases[index].append((name, formula))

        count = len(self.modules)
        width = max(len(module.accepting) for module in self.modules)
        self.transitions = np.zeros((len(activities) + 1, count, width), dtype=int)
        self.accepting = np.zeros((count, width), dtype=bool)
        self.columns = np.arange(count)
        self.arg_a, self.arg_b = [], []
        destinations = np.zeros((3, count, width), dtype=int)
        for i, module in enumerate(self.modules):
            n = len(module.accepting)
            self.transitions[:-1, i, :n] = module.transitions.T
            self.transitions[-1, i] = np.arange(width)
            self.accepting[i, :n] = module.accepting
            a = activities.index(module.arguments[0])
            b = (
                activities.index(module.arguments[1])
                if len(module.arguments) == 2
                else -1
            )
            other = next(j for j in range(len(activities)) if j not in (a, b))
            self.arg_a.append(a)
            self.arg_b.append(b if b != -1 else len(activities))
            destinations[:, i, :n] = self.transitions[[other, a, b], i, :n]
        destinations += (self.columns * width)[None, :, None]
        self.destinations = torch.from_numpy(destinations.reshape(3, -1))

    def crisp(self, events, columns=None):
        columns = self.columns if columns is None else np.asarray(columns, dtype=int)
        states = np.zeros((len(events), len(columns)), dtype=int)
        for event in events.T:
            states = self.transitions[event[:, None], columns, states]
        return self.accepting[columns, states]

    def belief(self, probabilities, valid):
        """Exact local belief for independent categorical draws across cells."""
        batch, length, _ = probabilities.shape
        if not np.allclose(probabilities.sum(axis=-1)[valid], 1):
            raise ValueError("Event probabilities must sum to 1 at valid cells")
        probabilities = torch.nn.functional.pad(torch.from_numpy(probabilities), (0, 1))
        valid = torch.from_numpy(valid)
        count, width = self.accepting.shape
        belief = torch.zeros((batch, count, width), dtype=probabilities.dtype)
        belief[:, :, 0] = 1
        for t in range(length):
            p_a = probabilities[:, t, self.arg_a]
            p_b = probabilities[:, t, self.arg_b]
            updated = torch.zeros_like(belief).flatten(1)
            for dest, mass in zip(
                self.destinations, (1 - p_a - p_b, p_a, p_b), strict=True
            ):
                flow = (belief * mass[:, :, None]).flatten(1)
                updated.index_add_(1, dest, flow)
            belief = torch.where(
                valid[:, t, None, None], updated.view_as(belief), belief
            )
        return (belief * torch.from_numpy(self.accepting)).sum(dim=2).numpy()

    def formula(self, columns):
        return " & ".join(f"({self.modules[i].formula})" for i in columns) or "true"

    def verify(self):
        """Audit every module against CILP and the pilot MONA template DFA."""
        # Two-letter constraints distinguish a, b and any other message. Using
        # all six activities through length 3 also tests argument substitutions.
        traces = [
            trace
            for length in range(1, 4)
            for trace in product(range(len(self.activities)), repeat=length)
        ]
        encoded = encode(traces)
        expected = self.crisp(encoded)
        observations = [[{self.activities[e]: True} for e in t] for t in traces]
        names = [[self.activities[e] for e in t] for t in traces]
        for j, module in enumerate(self.modules):
            dfa = template_dfa(module.name, (UNARY | BINARY)[module.name])
            arguments = (*module.arguments, None)[:2]
            mona = [holds(dfa, trace, *arguments) for trace in names]
            network = crisp_network([module.formula])
            cilp = [v is Verdict.SATISFY for v in network.batch_run(observations)]
            if not (
                np.array_equal(expected[:, j], mona) and np.array_equal(mona, cilp)
            ):
                raise RuntimeError(f"Local monitor mismatch for {module.formula}")

        one_hot = np.eye(len(self.activities))[encoded.clip(min=0)]
        np.testing.assert_allclose(self.belief(one_hot, encoded >= 0), expected)

        rng = np.random.default_rng(7189)
        probabilities = rng.dirichlet(np.ones(len(self.activities)), size=(3, 3))
        lengths = np.array([1, 2, 3])
        # Explicitly sum over all alternative categorical traces at each length.
        all_expected = []
        for k, length in enumerate(lengths):
            sequences = np.array(
                list(product(range(len(self.activities)), repeat=length))
            )
            weights = probabilities[k, np.arange(length), sequences].prod(axis=1)
            all_expected.append(weights @ self.crisp(sequences))
        exact = self.belief(probabilities, np.arange(3)[None, :] < lengths[:, None])
        np.testing.assert_allclose(exact, all_expected, atol=1e-12)
        return {"crisp_traces_per_module": len(traces), "soft_exhaustive_cases": 3}


def crisp_network(formulas):
    graph, _ = build_root_local(formulas or ["true"])
    return ProgressionRuleRunnerStructuredMonitor(
        _StructuredNet(graph, torch.device("cpu"))
    )


def compare_languages(library, left, right, state_limit=4_000):
    """Check nonempty one-hot languages, with a cap on residual product states."""
    if tuple(left) == tuple(right):
        return "equivalent"
    columns = np.array(sorted(set(left) | set(right)), dtype=int)
    left_mask = np.isin(columns, left)
    right_mask = np.isin(columns, right)
    transitions = library.transitions[:-1, columns]
    accepting = library.accepting[columns]
    # Once a conjunction has a locally dead member, it can never recover.
    # Mark such states before product search and avoid exploring dead sides.
    live = accepting.copy()
    local = np.arange(len(columns))[None, :, None]
    while True:
        expanded = live | live[local, transitions].any(axis=0)
        if np.array_equal(expanded, live):
            break
        live = expanded
    initial = np.zeros(len(columns), dtype=int)
    work = deque()
    seen = set()

    def visit(state):
        key = tuple(state)
        if key not in seen:
            seen.add(key)
            work.append(state)

    for step in transitions[:, np.arange(len(columns)), initial]:
        visit(step)
    while work:
        if len(seen) > state_limit:
            return "capped"
        state = work.popleft()
        bits = accepting[np.arange(len(columns)), state]
        if bits[left_mask].all() != bits[right_mask].all():
            return "different"
        possible = live[np.arange(len(columns)), state]
        if possible[left_mask].all() or possible[right_mask].all():
            for step in transitions[:, np.arange(len(columns)), state]:
                visit(step)
    return "equivalent"
