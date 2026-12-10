"""Vectorized (level-batched, sparse) realization of the structured progression net.

CR1 (PIANO-ATTACCO-2026-12). ``structured._StructuredNet`` executes one CILP
module per closure node and one per residual root, each as a dense matmul over
the whole shared literal space, in a Python loop. This module computes the
*same* network, with the *same* rules, weights and biases, as a fixed handful
of tensor operations per trace cell:

* evaluation: the per-node ``last`` modules of all closure nodes at the same
  depth form one stacked CILP layer (depth = longest path to a leaf; a node
  reads only its children, which are strictly shallower), so a cell runs one
  layer per depth level instead of one module per node;
* reactivation: the per-root modules form one stacked CILP layer over
  ``[state, atoms]``; the OR across modules is the OR inside each stacked
  output unit (an OR neuron over every hidden unit that targets it);
* label head: unchanged (one dense layer, identical construction).

Stacked layers are stored sparse. Backends (the same rules in every case):

* ``"csr"`` (default): ``torch.sparse_csr_tensor`` with ``addmm``;
* ``"ell"``: padded ELLPACK, rows grouped by number of nonzeros into
  power-of-two buckets so padding stays small (pad entries have weight 0);
* ``"dense"``: stacked layers kept dense (ablation: removes the Python loop
  over modules but keeps the dense-over-shared-space work of the original).

Activations are stored feature-major, shape (n, B). The internal truth space
is the closure re-ordered by (depth, kind), so the heads written by each level
are one contiguous slice; this is a permutation of the literal space, not a
change of the network. ``advance`` keeps the batch-major contract of
``_StructuredNet.advance`` for lockstep checks.

All weights are +-W (W = 1.0, from ``rulerunner.cilp``) and biases are
half-integers or integers, so every pre-activation is an exactly representable
float32 value and the sign activation yields bit-identical outputs to the
per-module realization. Output rows that no rule targets (constant -1 in the
per-module layers, hence no-ops under the OR/max) are dropped.

CPU and CUDA run the same code (tensor ops only; no host sync inside a cell).
"""

from __future__ import annotations

import warnings

import torch

from src.monitors.progression.formula import Op
from src.monitors.progression.structured import (
    FactorizedProgressionGraph,
    _last_rules,
)
from src.monitors.rulerunner.cilp import _W
from src.monitors.rulerunner.rules import Literal, Rule

BACKENDS = ("csr", "ell", "dense")
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")


def _buckets(nnz: list[int]) -> dict[int, list[int]]:
    """Row ids grouped by power-of-two padded width (width 0 for empty rows)."""
    out: dict[int, list[int]] = {}
    for r, n in enumerate(nnz):
        width = 0 if n == 0 else 1 << (n - 1).bit_length()
        out.setdefault(width, []).append(r)
    return out


class _SparseMap:
    """Affine map y = W x + b on feature-major x (n_in, B) -> (n_rows, B)."""

    def __init__(self, cols, vals, bias, n_in, backend, device):
        self.backend = backend
        self.n_rows = len(bias)
        self.n_in = n_in
        self.nnz = sum(len(c) for c in cols)
        self.bias = torch.tensor(bias, dtype=torch.float32).view(-1, 1).to(device)
        if backend == "dense":
            W = torch.zeros((self.n_rows, n_in), dtype=torch.float32)
            for r, (cs, vs) in enumerate(zip(cols, vals)):
                for c, v in zip(cs, vs):
                    W[r, c] = v
            self.W = W.to(device)
        elif backend == "csr":
            crow, col, val = [0], [], []
            for cs, vs in zip(cols, vals):
                order = sorted(range(len(cs)), key=lambda j: cs[j])
                col.extend(cs[j] for j in order)
                val.extend(vs[j] for j in order)
                crow.append(len(col))
            self.W = torch.sparse_csr_tensor(
                torch.tensor(crow, dtype=torch.int64),
                torch.tensor(col, dtype=torch.int64),
                torch.tensor(val, dtype=torch.float32),
                size=(self.n_rows, n_in),
            ).to(device)
        elif backend == "ell":
            self.groups = []
            for width, ids in sorted(_buckets([len(c) for c in cols]).items()):
                if width == 0:
                    continue  # bias-only rows
                idx = torch.zeros((len(ids), width), dtype=torch.int64)
                w = torch.zeros((len(ids), width, 1), dtype=torch.float32)
                for i, r in enumerate(ids):
                    for j, (c, v) in enumerate(zip(cols[r], vals[r])):
                        idx[i, j] = c
                        w[i, j, 0] = v
                self.groups.append(
                    (torch.tensor(ids, dtype=torch.int64).to(device), idx.view(-1).to(device),
                     w.to(device), len(ids), width)
                )
            self.single = len(self.groups) == 1 and self.groups[0][3] == self.n_rows
        else:
            raise ValueError(backend)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.backend != "ell":
            return torch.addmm(self.bias, self.W, x)
        B = x.shape[1]
        if self.single:
            _, idx, w, n, width = self.groups[0]
            return (x.index_select(0, idx).view(n, width, B) * w).sum(1) + self.bias
        y = self.bias.expand(self.n_rows, B).clone()
        for ids, idx, w, n, width in self.groups:
            y.index_add_(0, ids, (x.index_select(0, idx).view(n, width, B) * w).sum(1))
        return y

    def tensors(self):
        if self.backend == "dense":
            return [self.W, self.bias]
        if self.backend == "csr":
            return [self.W.crow_indices(), self.W.col_indices(), self.W.values(), self.bias]
        return [self.bias] + [t for g in self.groups for t in g[:3]]


class _StackedLayer:
    """One CILP layer (rules -> hidden -> heads), mirroring
    ``rulerunner.cilp._layer_matrices``: one hidden unit per rule, weight +-W
    per body literal, hidden bias -W (n - 0.5), output weight W, output bias
    W (k - 1) for a head with k rules. Heads with k = 0 are dropped."""

    def __init__(self, rules, in_index, n_in, out_index, backend, device, sign):
        h_cols, h_vals, h_bias = [], [], []
        heads: dict[int, list[int]] = {}
        for c, rule in enumerate(rules):
            body = sorted(rule.body, key=lambda l: (in_index[l.name], l.negated))
            h_cols.append([in_index[l.name] for l in body])
            h_vals.append([-_W if l.negated else _W for l in body])
            h_bias.append(-_W * (len(rule.body) - 0.5))
            heads.setdefault(out_index[rule.head.name], []).append(c)
        self.out_rows = sorted(heads)
        o_cols = [heads[h] for h in self.out_rows]
        o_vals = [[_W] * len(heads[h]) for h in self.out_rows]
        o_bias = [_W * (len(heads[h]) - 1) for h in self.out_rows]
        self.n_hidden = len(rules)
        self.ih = _SparseMap(h_cols, h_vals, h_bias, n_in, backend, device)
        self.ho = _SparseMap(o_cols, o_vals, o_bias, len(rules), backend, device)
        self._sign = sign

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x (n_in, B) +-1 -> outputs of the targeted heads (len(out_rows), B)."""
        return self._sign(self.ho(self._sign(self.ih(x))))

    @property
    def nnz(self) -> int:
        return self.ih.nnz + self.ho.nnz

    def tensors(self):
        return self.ih.tensors() + self.ho.tensors()


def node_depths(graph: FactorizedProgressionGraph) -> dict[str, int]:
    depth: dict[str, int] = {}
    for node in graph.closure:  # postorder: children first
        depth[node.key] = 0 if not node.args else 1 + max(depth[c.key] for c in node.args)
    return depth


def reactivation_rules(graph: FactorizedProgressionGraph, root_keys) -> list[Rule]:
    """Exactly the rules of ``_StructuredNet.react_net``, module by module."""
    rules: list[Rule] = []
    for source, key in enumerate(root_keys):
        rel = graph.relevant[source]
        for symbol, successors in graph.root_trans[source].items():
            body = {Literal(f"R[{key}]")}
            body.update(
                Literal(f"obs:{atom}", negated=not bool((symbol >> j) & 1))
                for j, atom in enumerate(rel)
            )
            for successor in successors:
                rules.append(Rule(frozenset(body), Literal(f"R[{root_keys[successor]}]")))
    return rules


class VectorizedStructuredNet:
    """The structured progression network, executed level-batched and sparse."""

    def __init__(self, graph: FactorizedProgressionGraph, device="cpu", backend: str = "csr"):
        device = torch.device(device)
        self.graph, self.device, self.backend = graph, device, backend
        self._one = torch.tensor(1.0, device=device)
        self._neg = torch.tensor(-1.0, device=device)
        sign = self._sign
        self.n_roots = len(graph.roots)
        root_keys = [r.key for r in graph.roots]

        # Truth space: closure ordered by (depth, atoms first, rule-bearing next).
        depth = node_depths(graph)
        rules_of = {n.key: _last_rules(n) for n in graph.closure}

        def kind(n):
            return 0 if n.op is Op.ATOM else (1 if rules_of[n.key] else 2)

        order = sorted(range(len(graph.closure)),
                       key=lambda i: (depth[graph.closure[i].key], kind(graph.closure[i]), i))
        nodes = [graph.closure[i] for i in order]
        self.truth_index = {n.key: i for i, n in enumerate(nodes)}
        self.n_truth = len(nodes)
        self.eval_levels = []  # (layer, start, stop)
        for d in sorted({depth[n.key] for n in nodes}):
            heads = [n for n in nodes if depth[n.key] == d and rules_of[n.key]]
            if not heads:
                continue
            rules = [r for n in heads for r in rules_of[n.key]]
            layer = _StackedLayer(rules, self.truth_index, self.n_truth, self.truth_index,
                                  backend, device, sign)
            start = self.truth_index[heads[0].key]
            assert layer.out_rows == list(range(start, start + len(heads)))
            self.eval_levels.append((layer, start, start + len(heads)))
        atom_nodes = [n for n in nodes if n.op is Op.ATOM]
        assert [self.truth_index[n.key] for n in atom_nodes] == list(range(len(atom_nodes)))
        self.n_clamped = len(atom_nodes)
        self.clamp_src = torch.tensor([graph.atoms.index(n.key) for n in atom_nodes],
                                      dtype=torch.int64, device=device)

        # Reactivation: one stacked layer over [state; atoms].
        self.n_atoms = len(graph.atoms)
        react_index = {
            **{f"R[{k}]": i for i, k in enumerate(root_keys)},
            **{f"obs:{a}": self.n_roots + i for i, a in enumerate(graph.atoms)},
        }
        out_index = {f"R[{k}]": i for i, k in enumerate(root_keys)}
        self.react = _StackedLayer(reactivation_rules(graph, root_keys), react_index,
                                   self.n_roots + self.n_atoms, out_index, backend, device, sign)
        self.react_full = self.react.out_rows == list(range(self.n_roots))
        self.react_rows = torch.tensor(self.react.out_rows, dtype=torch.int64, device=device)

        self.root_truth_idx = torch.tensor([self.truth_index[k] for k in root_keys],
                                           dtype=torch.int64, device=device)
        initial = torch.full((self.n_roots, 1), -1.0)
        for root in graph.initial:
            initial[root, 0] = 1.0
        self.initial_state = initial.to(device)

        # Label head: same dense construction as _StructuredNet (feature-major).
        n_states = len(graph.states)
        W_ih = torch.empty((n_states, self.n_roots))
        for i, state in enumerate(graph.states):
            for root in range(self.n_roots):
                W_ih[i, root] = 1.0 if root in state else -1.0
        b_h = torch.full((n_states, 1), -(self.n_roots - 0.5))
        W_ho = torch.zeros((2, n_states))
        for s in graph.accepting_sinks:
            W_ho[0, s] = 1.0
        for s in graph.trap_states:
            W_ho[1, s] = 1.0
        b_o = torch.tensor([[len(graph.accepting_sinks) - 1.0], [len(graph.trap_states) - 1.0]])
        if not graph.accepting_sinks:
            b_o[0, 0] = -1.0
        if not graph.trap_states:
            b_o[1, 0] = -1.0
        self.label = tuple(t.to(device) for t in (W_ih, b_h, W_ho, b_o))

    def _sign(self, x: torch.Tensor) -> torch.Tensor:
        """CILP sign activation: +1 if x > 0 else -1 (cilp._step_activation)."""
        return torch.where(x > 0, self._one, self._neg)

    # -- one cell, feature-major --------------------------------------------
    def cell(self, state: torch.Tensor, atoms: torch.Tensor):
        """state (n_roots, B), atoms (n_atoms, B), both +-1.
        Returns (next_state, sat, vio, last); the last three are (B,) bool."""
        B = atoms.shape[1]
        x = torch.full((self.n_truth, B), -1.0, device=self.device)
        x[: self.n_clamped] = atoms.index_select(0, self.clamp_src)
        for layer, start, stop in self.eval_levels:
            torch.maximum(x[start:stop], layer(x), out=x[start:stop])
        root_truth = x.index_select(0, self.root_truth_idx)
        last = ((state <= 0) | (root_truth > 0)).all(dim=0)
        y = self.react(torch.cat([state, atoms], dim=0))
        if self.react_full:
            nxt = y  # every register is targeted: max(-1, y) = y
        else:
            nxt = torch.full_like(state, -1.0)
            nxt[self.react_rows] = y
        W_ih, b_h, W_ho, b_o = self.label
        lab = self._sign(torch.addmm(b_o, W_ho, self._sign(torch.addmm(b_h, W_ih, nxt))))
        return nxt, lab[0] > 0, lab[1] > 0, last

    def advance(self, state, truth0, atoms):
        """Batch-major contract of ``_StructuredNet.advance`` (truth0 ignored:
        the clamped atom slots are rebuilt from ``atoms``)."""
        nxt, sat, vio, last = self.cell(state.t(), atoms.t())
        return nxt.t(), sat, vio, last

    @property
    def initial_batch_major(self) -> torch.Tensor:
        return self.initial_state.view(1, -1)

    # -- fused trace loop ----------------------------------------------------
    @torch.no_grad()
    def run(self, atoms_seq: torch.Tensor, lengths: torch.Tensor, record: bool):
        """atoms_seq (L, n_atoms, B) +-1 float32 on the device; lengths (B,).

        Returns (final (B,) bool, bits (L, B) bool or None). bits[t] is the
        stop-now ``last`` bit after cell t (valid for t < length); final is the
        bit at each trace's last cell. All B traces advance through all L
        cells (padding cells are computed and ignored)."""
        L, _, B = atoms_seq.shape
        state = self.initial_state.expand(self.n_roots, B)
        last_t = lengths - 1
        if record:
            bits = torch.empty((L, B), dtype=torch.bool, device=self.device)
            for t in range(L):
                state, _, _, bits[t] = self.cell(state, atoms_seq[t])
            final = bits.gather(0, last_t.clamp(min=0).view(1, -1)).view(-1)
            return final, bits
        final = torch.zeros(B, dtype=torch.bool, device=self.device)
        for t in range(L):
            state, _, _, last = self.cell(state, atoms_seq[t])
            final = torch.where(last_t == t, last, final)
        return final, None

    def tensors(self):
        ts = [t for layer, _, _ in self.eval_levels for t in layer.tensors()]
        return ts + self.react.tensors() + list(self.label)

    def storage_bytes(self) -> int:
        return int(sum(t.numel() * t.element_size() for t in self.tensors()))

    def stats(self) -> dict:
        return {
            "backend": self.backend,
            "roots": self.n_roots,
            "closure": self.n_truth,
            "eval_levels": len(self.eval_levels),
            "eval_hidden": sum(l.n_hidden for l, _, _ in self.eval_levels),
            "react_hidden": self.react.n_hidden,
            "nnz": sum(l.nnz for l, _, _ in self.eval_levels) + self.react.nnz,
            "label_states": len(self.graph.states),
        }


# --------------------------------------------------------------------------
# Monitor-level adapter (for re-running the structured monitor's tests)
# --------------------------------------------------------------------------


class _BatchMajorAdapter:
    """Exposes a ``VectorizedStructuredNet`` through the attribute set that
    ``ProgressionRuleRunnerStructuredMonitor`` reads from ``_StructuredNet``."""

    def __init__(self, vec: VectorizedStructuredNet) -> None:
        self.vec = vec
        self.graph = vec.graph
        self.device = vec.device
        self.roots = vec.graph.roots
        self.n_roots = vec.n_roots
        self.n_truth = vec.n_truth
        self.atom_cols: dict[str, int] = {}  # truth0 is rebuilt from the atoms
        self.n_atoms = vec.n_atoms
        self.atom_index = {a: i for i, a in enumerate(vec.graph.atoms)}
        self.initial_state = vec.initial_state.view(-1)

    def advance(self, state, truth0, atoms):
        return self.vec.advance(state, truth0, atoms)


def _vectorized_monitor_class():
    from src.monitors.progression.structured import (
        ProgressionRuleRunnerStructuredMonitor,
        build_factorized_progression_graph,
    )

    class ProgressionRuleRunnerVectorizedMonitor(ProgressionRuleRunnerStructuredMonitor):
        """The structured monitor with its network executed level-batched."""

        @classmethod
        def compile(cls, formula, device="cpu", backend="csr"):
            graph = build_factorized_progression_graph(formula)
            return cls(_BatchMajorAdapter(VectorizedStructuredNet(graph, device, backend)))

    return ProgressionRuleRunnerVectorizedMonitor


ProgressionRuleRunnerVectorizedMonitor = _vectorized_monitor_class()
