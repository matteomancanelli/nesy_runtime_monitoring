"""Thin adapter for the pinned official NeSyA/DeepFA implementation.

Compilation calls upstream parse_sapienza_to_fa, including DSHARP and its
determinism check; inference calls upstream DeepFA.forward unchanged. A dtype
context aligns its default-allocated tensors with our inputs. This context is
process-global: the adapter is intended for serial, isolated benchmark workers.
Empty traces and ragged batches are API extensions, explicitly kept outside
the timed fixed-length native inference path.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch

from src.formula.compiler import _MONA_LOCK
from src.monitors.rulerunner.probabilistic import _check_probabilities

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party/nesya"


@contextmanager
def default_dtype(dtype):
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        yield
    finally:
        torch.set_default_dtype(previous)


def upstream_modules():
    if not (UPSTREAM / "deepfa/automaton.py").exists():
        raise RuntimeError(
            "Initialize third_party/nesya with git submodule update --init"
        )
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    import nnf
    from deepfa.utils import parse_sapienza_to_fa

    return nnf, parse_sapienza_to_fa


class OfficialNeSyA:
    def __init__(self, automaton, formula):
        self.automaton = automaton
        self.formula = formula
        self.atoms = tuple(automaton.symbols)
        self.n_states = len(automaton.states)

    @classmethod
    def compile(cls, formula):
        _, parser = upstream_modules()
        import ltlf2dfa.ltlf2dfa as impl

        # Upstream ltlf2dfa writes beside the installed package. Isolate only
        # its scratch directory; the native parser/guard compiler stay intact.
        compiler_dir = str(ROOT / "third_party/bin")
        if not shutil.which("dsharp") and not (Path(compiler_dir) / "dsharp").exists():
            raise RuntimeError("Build DSHARP with scripts/setup_nesya.py first")
        with _MONA_LOCK, tempfile.TemporaryDirectory(prefix="nesya-mona-") as tmp:
            old_dir, old_path = impl.PACKAGE_DIR, os.environ.get("PATH", "")
            try:
                impl.PACKAGE_DIR = tmp
                os.environ["PATH"] = compiler_dir + os.pathsep + old_path
                automaton = parser(formula, drop_rejecting=False)
            finally:
                impl.PACKAGE_DIR = old_dir
                os.environ["PATH"] = old_path
        return cls(automaton, formula)

    @property
    def artifact_stats(self):
        guards = [
            g for edges in self.automaton.transitions.values() for g in edges.values()
        ]
        # Structurally distinct NNF nodes (nnf uses structural equality),
        # not physical object counts, byte estimates or logical lower bounds.
        nodes = set()
        for guard in guards:
            nodes.update(guard.walk())
        return {
            "n_states": self.n_states,
            "guarded_edges": len(guards),
            "compiled_nnf_nodes": len(nodes),
        }

    def _native(self, p, *, accumulate=False):
        nnf, _ = upstream_modules()
        index = {a: i for i, a in enumerate(self.atoms)}

        def labelling(var: nnf.Var):
            probability = p[..., index[str(var.name)]]
            return probability if var.true else 1 - probability

        # DeepFA hardcodes torch.zeros/ones without a dtype. No changes to
        # compilation, guard evaluation, state update or output aggregation.
        with default_dtype(p.dtype):
            return self.automaton.forward(labelling, accumulate=accumulate)

    def acceptance_probability_tensor(self, probabilities, lengths=None):
        _check_probabilities(probabilities, len(self.atoms), (2, 3))
        single = probabilities.ndim == 2
        p = probabilities.unsqueeze(0) if single else probabilities
        batch, length, _ = p.shape
        if lengths is not None:
            if (
                lengths.shape != (batch,)
                or lengths.dtype not in (torch.int32, torch.int64)
                or bool(((lengths < 0) | (lengths > length)).any())
            ):
                raise ValueError("lengths must be an integer vector within [0, L]")
            # Grouping avoids fabricated padding symbols/transitions.
            result = p.new_zeros(batch)
            for stop in lengths.unique().tolist():
                selected = (lengths == stop).nonzero().flatten().to(p.device)
                scores = self.acceptance_probability_tensor(p[selected, :stop])
                result = result.index_copy(0, selected, scores)
        elif not length:
            result = p.sum(dim=(1, 2)) * 0 + float(
                self.automaton.initial_state in self.automaton.accepting_states
            )
        elif not self.atoms:
            # Upstream forward cannot sample a literal for an atom-free DFA.
            # Follow its constant guards, including a nonaccepting start that
            # becomes accepting after a cell (e.g. F(a | !a)).
            state = self.automaton.initial_state
            for _ in range(length):
                destinations = [
                    q
                    for q, guard in self.automaton.transitions[state].items()
                    if guard.satisfied_by({})
                ]
                if len(destinations) != 1:
                    raise RuntimeError(
                        "constant guard automaton is incomplete or nondeterministic"
                    )
                state = destinations[0]
            result = p.sum(dim=(1, 2)) * 0 + float(
                state in self.automaton.accepting_states
            )
        else:
            result = self._native(p)
        return result[0] if single else result

    def prefix_state_distributions(self, p):
        """Upstream accumulated output has shape (L,B,Q), excludes initial state."""
        _check_probabilities(p, len(self.atoms), (3,))
        if not p.shape[1] or not self.atoms:
            raise ValueError(
                "native accumulated output needs nonempty traces and atoms"
            )
        return self._native(p, accumulate=True)
