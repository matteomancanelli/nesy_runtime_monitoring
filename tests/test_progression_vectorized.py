"""CR1: the vectorized structured progression network equals the per-module one.

Three kinds of check:
1. weights: every stacked layer holds exactly the per-node / per-root CILP
   rows of ``_StructuredNet`` (hidden layer identical up to the truth-space
   permutation; each stacked output unit is the OR over the union of the
   modules' rules for that head);
2. lockstep: (next_state, sat, vio, last) identical at every cell, all
   backends, CPU and CUDA, full aggregate graphs and root-local graphs;
3. behaviour: the behavioural tests of test_progression_structured.py and
   test_root_factorization.py re-run with the vectorized network.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch

import tests.test_progression_structured as T_struct
import tests.test_root_factorization as T_root
from src.monitors.progression.structured import (
    _StructuredNet,
    build_factorized_progression_graph,
)
from src.monitors.progression.vectorized import (
    BACKENDS,
    ProgressionRuleRunnerVectorizedMonitor,
    VectorizedStructuredNet,
    node_depths,
)

_ALL = T_struct._ALL
_ROOT_LOCAL = [
    ["G(a0 -> F(b0))", "G(a1 -> F(b1))", "G(a2 -> F(b2))"],
    ["G(a -> X X X b)"],
    ["F(a & X X X b)"],
    ["X a", "X !a"],
    ["(X true)", "(WX false)"],
    ["G (a -> F b)", "F (a & X b)", "a U (b & X c)", "G X a"],
]


def _seed(text: str) -> int:
    return int(hashlib.md5(text.encode()).hexdigest()[:8], 16)


def _root_local(constraints):
    from experiments.declare_pilot.measure import build_root_local

    return build_root_local(list(constraints))[0]


def _old_truth0(old, graph, atoms):
    B = atoms.shape[0]
    tr0 = torch.full((B, old.n_truth), -1.0, device=atoms.device)
    for key, j in old.atom_cols.items():
        tr0[:, j] = atoms[:, graph.atoms.index(key)]
    return tr0


def _lockstep(graph, L, B, seed, device="cpu", backends=BACKENDS):
    rng = np.random.default_rng(seed)
    A = len(graph.atoms)
    seq = torch.from_numpy(np.where(rng.random((L, B, A)) < 0.5, 1.0, -1.0).astype(np.float32))
    seq = seq.to(device)
    old = _StructuredNet(graph, torch.device(device))
    nets = {b: VectorizedStructuredNet(graph, device, b) for b in backends}
    s_old = old.initial_state.unsqueeze(0).repeat(B, 1)
    s_new = {b: s_old.clone() for b in backends}
    for t in range(L):
        a = seq[t]
        ref = old.advance(s_old, _old_truth0(old, graph, a), a)
        s_old = ref[0]
        for b, net in nets.items():
            got = net.advance(s_new[b], None, a)
            s_new[b] = got[0]
            for x, y, name in zip(ref, got, ("state", "sat", "vio", "last")):
                assert torch.equal(x, y), f"{b}: {name} differs at cell {t}"
    # fused loop == stepwise
    lengths = torch.from_numpy(rng.integers(1, L + 1, size=B)).to(device)
    for b, net in nets.items():
        final, bits = net.run(seq.permute(0, 2, 1).contiguous(), lengths, record=True)
        final_a, none = net.run(seq.permute(0, 2, 1).contiguous(), lengths, record=False)
        assert none is None and torch.equal(final, final_a)
        st = old.initial_state.unsqueeze(0).repeat(B, 1)
        ref_bits = []
        for t in range(L):
            st, _, _, last = old.advance(st, _old_truth0(old, graph, seq[t]), seq[t])
            ref_bits.append(last)
        ref_bits = torch.stack(ref_bits)
        assert torch.equal(bits, ref_bits)
        assert torch.equal(final, ref_bits.gather(0, (lengths - 1).view(1, -1)).view(-1))


# ----------------------------------------------------------------- weights ---
def _dense(m):
    W = m.W.to_dense() if m.backend == "csr" else m.W
    return W.cpu(), m.bias.view(-1).cpu()


@pytest.mark.parametrize("formula", _ALL)
def test_stacked_layers_hold_the_per_module_rules(formula: str) -> None:
    graph = build_factorized_progression_graph(formula)
    old = _StructuredNet(graph, torch.device("cpu"))
    vec = VectorizedStructuredNet(graph, "cpu", "csr")
    perm = [vec.truth_index[n.key] for n in graph.closure]  # old column -> new column
    depth = node_depths(graph)
    for layer, start, stop in vec.eval_levels:
        W, b = _dense(layer.ih)
        level_nodes = [n for n in graph.closure
                       if n.key in vec.truth_index and start <= vec.truth_index[n.key] < stop]
        level_nodes.sort(key=lambda n: vec.truth_index[n.key])
        assert len({depth[n.key] for n in level_nodes}) == 1
        rows_old = torch.cat([old.eval_net[n.key][0] for n in level_nodes])
        bias_old = torch.cat([old.eval_net[n.key][1] for n in level_nodes])
        assert torch.equal(W[:, perm], rows_old)
        assert torch.equal(b, bias_old)
        Wo, bo = _dense(layer.ho)
        ho_old = torch.cat([old.eval_net[n.key][2] for n in level_nodes], dim=1)
        assert torch.equal(Wo, ho_old[[graph.closure.index(n) for n in level_nodes]])
        k = (Wo != 0).sum(1).float()
        assert torch.equal(bo, k - 1.0)
    # reactivation: stacked hidden rows == per-root rows, module after module
    W, b = _dense(vec.react.ih)
    assert torch.equal(W, torch.cat([old.react_net[r.key][0] for r in graph.roots]))
    assert torch.equal(b, torch.cat([old.react_net[r.key][1] for r in graph.roots]))
    Wo, bo = _dense(vec.react.ho)
    ho_old = torch.cat([old.react_net[r.key][2] for r in graph.roots], dim=1)[: old.n_roots]
    assert torch.equal(Wo, ho_old[vec.react.out_rows])
    assert not ho_old[[i for i in range(old.n_roots) if i not in vec.react.out_rows]].any()
    assert torch.equal(bo, (Wo != 0).sum(1).float() - 1.0)
    for x, y in zip(vec.label, old.label_layer):
        assert torch.equal(x.view(-1), y.view(-1))


# ---------------------------------------------------------------- lockstep ---
@pytest.mark.parametrize("formula", _ALL)
def test_lockstep_full_graph_cpu(formula: str) -> None:
    _lockstep(build_factorized_progression_graph(formula), L=12, B=64, seed=_seed(formula))


@pytest.mark.parametrize("constraints", _ROOT_LOCAL, ids=lambda c: " & ".join(c)[:40])
def test_lockstep_root_local_cpu(constraints) -> None:
    _lockstep(_root_local(constraints), L=16, B=64, seed=_seed(str(constraints)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("formula", ["G (a -> F b)", "F (a & X b)", "a U b", "(X a) & (X !a)"])
def test_lockstep_cuda(formula: str) -> None:
    _lockstep(build_factorized_progression_graph(formula), L=10, B=32, seed=_seed(formula),
              device="cuda", backends=("csr", "ell", "dense"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_lockstep_root_local_cuda() -> None:
    _lockstep(_root_local(_ROOT_LOCAL[0]), L=12, B=32, seed=1, device="cuda")


# --------------------------------------------------------------- behaviour ---
_BEHAVIOUR = [
    (T_struct, "test_structured_matches_eager_flat_and_dfa", _ALL),
    (T_struct, "test_structured_batch_equals_sequential_cpu", _ALL),
    (T_struct, "test_structured_short_traces_match_dfa", None),
    (T_struct, "test_structured_ragged_batch", None),
    (T_struct, "test_structured_mixed_batch_preserves_empty_trace_semantics", None),
    (T_struct, "test_structured_counterexample", None),
    (T_struct, "test_structured_cross_root_violate", None),
    (T_struct, "test_structured_effective_device_is_cpu", None),
    (T_root, "test_two_satisfiable_roots_can_be_jointly_permanently_violated", None),
]
_CASES = [
    (mod, name, arg)
    for mod, name, args in _BEHAVIOUR
    for arg in (args if args is not None else [None])
]


@pytest.mark.parametrize(
    "mod,name,arg", _CASES, ids=[f"{n}[{a}]" if a else n for _, n, a in _CASES]
)
def test_structured_behaviour_with_vectorized_net(monkeypatch, mod, name, arg) -> None:
    monkeypatch.setattr(mod, "ProgressionRuleRunnerStructuredMonitor",
                        ProgressionRuleRunnerVectorizedMonitor)
    fn = getattr(mod, name)
    fn(arg) if arg is not None else fn()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("formula", ["G (a -> F b)", "F (a & X b)", "a U b"])
def test_structured_cuda_behaviour_with_vectorized_net(monkeypatch, formula) -> None:
    monkeypatch.setattr(T_struct, "ProgressionRuleRunnerStructuredMonitor",
                        ProgressionRuleRunnerVectorizedMonitor)
    T_struct.test_structured_batch_equals_sequential_cuda(formula)
