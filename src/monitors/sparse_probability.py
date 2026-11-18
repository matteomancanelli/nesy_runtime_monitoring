"""Exact independent-Bernoulli DFA flow without a dense Q-by-Q matrix.

This local baseline shares MONA and the disjoint guard-cube compiler with the
local DeepDFA implementation. It changes execution, not automaton semantics.
It still keeps an explicit distribution over every DFA state.
"""

from __future__ import annotations

import torch

from src.formula.compiler import DFA, compile_ltlf
from src.monitors.deep_dfa import _guard_cubes
from src.monitors.rulerunner.probabilistic import _check_probabilities


class SparseProbabilityDFA:
    def __init__(self, dfa: DFA):
        self.atoms = dfa.atoms
        states = {state: i for i, state in enumerate(sorted(dfa.states))}
        self.n_states = len(states)
        self.initial = states[dfa.initial]
        self.accepting = torch.tensor(
            [state in dfa.accepting for state in sorted(dfa.states)]
        )
        atom_index = {atom: i for i, atom in enumerate(self.atoms)}
        true_rows, false_rows, sources, destinations = [], [], [], []
        for edge in dfa.transitions:
            for cube in _guard_cubes(edge.label, atom_index):
                true_rows.append([cube.get(atom) is True for atom in self.atoms])
                false_rows.append([cube.get(atom) is False for atom in self.atoms])
                sources.append(states[edge.src])
                destinations.append(states[edge.dst])
        self.sources = torch.tensor(sources, dtype=torch.long)
        self.destinations = torch.tensor(destinations, dtype=torch.long)
        self.require_true = torch.tensor(true_rows, dtype=torch.bool).reshape(
            len(sources), len(self.atoms)
        )
        self.require_false = torch.tensor(false_rows, dtype=torch.bool).reshape(
            len(sources), len(self.atoms)
        )

    @classmethod
    def compile(cls, formula: str) -> SparseProbabilityDFA:
        return cls(compile_ltlf(formula))

    @property
    def artifact_stats(self) -> dict:
        tensors = (
            self.sources,
            self.destinations,
            self.require_true,
            self.require_false,
            self.accepting,
        )
        return {
            "n_states": self.n_states,
            "n_cubes": self.sources.numel(),
            "tensor_bytes": sum(t.numel() * t.element_size() for t in tensors),
        }

    def acceptance_probability_tensor(
        self, probabilities: torch.Tensor, lengths: torch.Tensor | None = None
    ) -> torch.Tensor:
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        single = probabilities.ndim == 2
        p = probabilities.unsqueeze(0) if single else probabilities
        batch, length, _ = p.shape
        if lengths is None:
            lengths = torch.full((batch,), length, device=p.device, dtype=torch.long)
        elif (
            lengths.shape != (batch,)
            or lengths.dtype not in (torch.int32, torch.int64)
            or bool(((lengths < 0) | (lengths > length)).any())
        ):
            raise ValueError("lengths must be an integer vector within [0, L]")
        lengths = lengths.to(device=p.device)
        source = self.sources.to(device=p.device)
        destination = self.destinations.to(device=p.device)
        rt = self.require_true.to(device=p.device, dtype=p.dtype)
        rf = self.require_false.to(device=p.device, dtype=p.dtype)
        q = p.new_zeros(batch, self.n_states)
        q[:, self.initial] = 1
        # Keep even empty/constant traces connected to inputs with zero gradient.
        q = q + (p.sum(dim=(1, 2)) * 0)[:, None]
        for t in range(length):
            cell = p[:, t, None, :]
            weights = (1 - rt * (1 - cell) - rf * cell).prod(dim=-1)
            flow = q[:, source] * weights
            updated = p.new_zeros(batch, self.n_states).index_add(1, destination, flow)
            q = torch.where((t < lengths)[:, None], updated, q)
        result = (q * self.accepting.to(device=p.device, dtype=p.dtype)).sum(dim=-1)
        return result[0] if single else result
