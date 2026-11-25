"""Monitor adapters for the crisp protocol.

Every adapter takes the same input: a Boolean NumPy array ``bits`` of shape
(b, L_max, |atoms|) plus ``lengths`` (b,). Decoding to the monitor's native
input happens inside ``run`` and is therefore inside the timed region.

Monitors
- ``dfa``:    Spot table walked by a per-trace pure-Python loop (ours; no
              optimisation beyond a table lookup).
- ``deepdfa``: released DeepDFA ``ProbabilisticAutoma`` (third_party/DeepDFA
              @ e74c5f5), initialised with ``initFromDfa`` from the same
              Spot table; our driver calls the released ``step`` once per
              time step under ``torch.no_grad`` (the released ``forward``
              fails at batch size 1 and returns only the last output).
- ``O``, ``B``, ``B+``, ``P``: flat RuleRunner constructions from ``src/``,
              built through ``src.benchmarks.e2._compile_monitor`` exactly as
              in the archived rq2/rq4 runs; public ``batch_run``/``step`` API.
- ``root``:   root-factored progression network
              (``experiments/declare_pilot/measure.py::build_root_local`` +
              ``_StructuredNet``), stop-now output only.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from common import DEEPDFA_DIR, DEEPDFA_TEMP, MEM_CAP
from spot_dfa import boolean_alphabet, build_table, onehot_alphabet

RR_SPECS = {
    "O": "rulerunner_original_flat",
    "B": "rulerunner_bounded_flat_default",
    "B+": "rulerunner_bounded_flat_exact",
    "P": "rulerunner_progression_flat",
}


def decode_letters(bits: np.ndarray, alphabet: str) -> np.ndarray:
    if alphabet == "boolean":
        w = (1 << np.arange(bits.shape[2], dtype=np.int64))
        return bits.astype(np.int64) @ w
    idx = bits.argmax(axis=2).astype(np.int64)
    idx[~bits.any(axis=2)] = bits.shape[2]
    return idx


def letters_of(atoms, alphabet):
    return boolean_alphabet(tuple(atoms)) if alphabet == "boolean" else onehot_alphabet(tuple(atoms))


class Labels:
    """Per-trace reference/claimed labels used by the correctness gate."""

    def __init__(self, final, stopnow=None, three=None):
        self.final = np.asarray(final, dtype=bool)  # (b,)
        self.stopnow = stopnow  # (b, L) bool or None (valid up to length)
        self.three = three  # (b, L) int8 0/1/2 or None


# ------------------------------------------------------------------ DFA -----
class DFAMonitor:
    kind = "dfa"

    def __init__(self, formula, atoms, alphabet):
        self.atoms, self.alphabet = tuple(atoms), alphabet
        self.stages = {}
        self.table = build_table(formula, letters_of(atoms, alphabet))
        self.stages.update(self.table.stages)
        print(f"[stage] runner_init states={self.table.n_states}", file=sys.stderr, flush=True)
        t = time.perf_counter()
        self._delta = self.table.delta.tolist()
        self._acc = self.table.accepting.tolist()
        self._status = self.table.status.tolist()
        self.stages["runner_init"] = time.perf_counter() - t

    def storage_bytes(self):
        return self.table.table_bytes()

    def stats(self):
        return {"dfa_states": self.table.n_states, "spot_states": self.table.spot_states,
                "letters": self.table.n_letters, "spot_peak_rss": self.table.spot_peak_rss,
                "trap_states": int(self.table.trap.sum()), "sink_states": int(self.table.sink.sum())}

    def run(self, bits, lengths, mode):
        rows = decode_letters(bits, self.alphabet).tolist()
        delta, acc, status = self._delta, self._acc, self._status
        lens = lengths.tolist()
        full = bits.shape[1]
        out = []
        processed = 0
        if mode == "capacity":
            for row, n in zip(rows, lens):
                q = 0
                for a in (row if n == full else row[:n]):
                    q = delta[q][a]
                out.append(acc[q])
                processed += n
            return out, processed
        for row, n in zip(rows, lens):
            q = 0
            verdict = None
            for a in (row if n == full else row[:n]):
                q = delta[q][a]
                processed += 1
                s = status[q]
                if s:
                    verdict = s == 1
                    break
            out.append(acc[q] if verdict is None else verdict)
        return out, processed

    def labels(self, bits, lengths):
        letters = decode_letters(bits, self.alphabet)
        b, L = letters.shape
        q = np.zeros(b, dtype=np.int64)
        stopnow = np.zeros((b, L), dtype=bool)
        three = np.zeros((b, L), dtype=np.int8)
        st = self.table.status
        for t in range(L):
            q = self.table.delta[q, letters[:, t]]
            stopnow[:, t] = self.table.accepting[q]
            three[:, t] = st[q]
        final = stopnow[np.arange(b), np.asarray(lengths) - 1]
        return Labels(final, stopnow, three)


# -------------------------------------------------------------- DeepDFA -----
_DEEPDFA = None


def _deepdfa_module():
    global _DEEPDFA
    if _DEEPDFA is None:
        sys.path.insert(0, str(DEEPDFA_DIR))
        import DeepAutoma  # released code, unmodified (needs pythomata in the venv)

        assert DeepAutoma.device == "cpu", DeepAutoma.device
        _DEEPDFA = DeepAutoma
    return _DEEPDFA


class DeepDFAMonitor:
    kind = "deepdfa"

    def __init__(self, formula, atoms, alphabet):
        import torch

        self.atoms, self.alphabet = tuple(atoms), alphabet
        self.stages = {}
        t = time.perf_counter()
        DA = _deepdfa_module()
        self.stages["import_deepdfa"] = time.perf_counter() - t
        self.table = build_table(formula, letters_of(atoms, alphabet))
        self.stages.update(self.table.stages)
        n, nl = self.table.n_states, self.table.n_letters
        t = time.perf_counter()
        model = DA.ProbabilisticAutoma(nl, n, 2)
        self.stages["probabilistic_automa_init"] = time.perf_counter() - t
        t = time.perf_counter()
        delta = self.table.delta
        reduced = {s: {a: int(delta[s, a]) for a in range(nl)} for s in range(n)}
        final_states = set(np.flatnonzero(self.table.accepting).tolist())
        self.stages["dfa_dict"] = time.perf_counter() - t
        t = time.perf_counter()
        model.initFromDfa(reduced, final_states)
        self.stages["initFromDfa"] = time.perf_counter() - t
        self.model = model
        self.n, self.nl = n, nl
        self._status = torch.from_numpy(self.table.status.astype(np.int64))
        self._torch = torch

    def check_exact(self):
        """Released step() applies softmax(x/temp); require exact 0/1 tensors."""
        DA = _deepdfa_module()
        with self._torch.no_grad():
            tp = DA.sftmx_with_temp(self.model.trans_prob, DEEPDFA_TEMP)
            fm = DA.sftmx_with_temp(self.model.fin_matrix, DEEPDFA_TEMP)
            ok = bool(((tp == 0) | (tp == 1)).all()) and bool(((fm == 0) | (fm == 1)).all())
        return ok

    def storage_bytes(self):
        m = self.model
        return int(m.trans_prob.numel() * m.trans_prob.element_size()
                   + m.fin_matrix.numel() * m.fin_matrix.element_size())

    def step_bytes(self, b):
        """Estimated peak working set of one released step at batch b."""
        n, nl = self.n, self.nl
        # trans_prob + its softmax copy (|Σ||Q|²) + index_select (b|Q|²) + vectors.
        return 4 * (2 * nl * n * n + b * n * n + 4 * b * n)

    def feasible(self, b):
        return self.step_bytes(b) + 600 * 1024**2 < MEM_CAP

    def stats(self):
        return {"dfa_states": self.n, "letters": self.nl, "spot_states": self.table.spot_states,
                "trans_prob_shape": list(self.model.trans_prob.shape)}

    def _drive(self, bits, lengths, mode, record):
        torch = self._torch
        letters = torch.from_numpy(decode_letters(bits, self.alphabet))
        b, L = letters.shape
        lens = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
        model = self.model
        processed = 0
        with torch.no_grad():
            s = torch.zeros((b, self.n))
            s[:, 0] = 1.0
            accs = torch.zeros((b, L))
            if mode == "deployment":
                decided = torch.zeros(b, dtype=torch.long)  # 0 undecided, 1 sat, 2 vio
                done = torch.zeros(b, dtype=torch.bool)
            for t in range(L):
                s, r = model.step(s, letters[:, t], DEEPDFA_TEMP)
                s = s.view(b, -1)
                r = r.view(b, 2)
                accs[:, t] = r[:, 1]
                processed += b
                if mode == "deployment":
                    st = self._status[s.argmax(dim=1)]
                    alive = (~done) & (t < lens)
                    newly = alive & (st != 0)
                    decided[newly] = st[newly]
                    done |= newly | (lens <= t + 1)
                    if bool(done.all()):
                        break
        final = accs.gather(1, (lens - 1).view(-1, 1)).view(-1) > 0.5
        if mode == "deployment":
            final = torch.where(decided == 0, final, decided == 1)
        return final.tolist(), processed, (accs > 0.5) if record else None

    def run(self, bits, lengths, mode):
        final, processed, _ = self._drive(bits, lengths, mode, False)
        return final, processed

    def labels(self, bits, lengths):
        final, _, acc = self._drive(bits, lengths, "capacity", True)
        return Labels(final, acc.numpy())


# ----------------------------------------------------------- RuleRunner -----
class RRMonitor:
    kind = "rr"

    def __init__(self, name, formula, atoms, alphabet, certificate="cached"):
        import torch

        from types import SimpleNamespace

        from src.benchmarks.e2 import MONITOR_SPEC_BY_ID, StageRecorder, _compile_monitor

        self.name, self.atoms, self.alphabet = name, tuple(atoms), alphabet
        spec = MONITOR_SPEC_BY_ID[RR_SPECS[name]]
        # _compile_monitor reads only .formula and .requested_device.
        request = SimpleNamespace(formula=formula, requested_device="cpu")
        stages = StageRecorder("cpu", torch)
        if certificate != "cached" and name in ("B", "B+"):
            # Real-log level 1 only: certify the skeleton on the fly (MONA inside src/).
            from src.monitors.rulerunner.bounded_cilp import BoundedEventRuleRunnerMonitor

            self.monitor = BoundedEventRuleRunnerMonitor.compile(
                formula, certificate=certificate, exact_online=(name == "B+"), stage_callback=stages)
        else:
            self.monitor = _compile_monitor(spec, request, stages)
        self.stages = dict(stages.durations)
        self.spec = spec

    def storage_bytes(self):
        from src.benchmarks.e2 import _tensor_inventory

        return int(_tensor_inventory(self.monitor)["persistent_tensor_allocated_bytes"])

    def stats(self):
        from src.benchmarks.e2 import _artifact_stats

        st = _artifact_stats(self.monitor, self.spec)
        return {k: v for k, v in st.items() if isinstance(v, (int, float, str, bool)) or v is None}

    def _traces(self, bits, lengths):
        atoms = self.atoms
        cells = bits.tolist()
        return [[dict(zip(atoms, c)) for c in (row if n == len(row) else row[:n])]
                for row, n in zip(cells, lengths.tolist())]

    def run(self, bits, lengths, mode):
        from src.monitors.base import Verdict

        traces = self._traces(bits, lengths)
        if mode == "capacity":
            v = self.monitor.batch_run(traces, early_termination=False)
            return [x is Verdict.SATISFY for x in v], int(sum(lengths))
        if len(traces) == 1:  # streaming: step until a definite verdict
            m = self.monitor
            m.reset()
            processed = 0
            verdict = Verdict.UNDECIDED
            for obs in traces[0]:
                processed += 1
                verdict = m.step(obs)
                if verdict is not Verdict.UNDECIDED:
                    break
            if verdict is Verdict.UNDECIDED:
                verdict = m.final_verdict()
            return [verdict is Verdict.SATISFY], processed
        v = self.monitor.batch_run(traces, early_termination=True)
        return [x is Verdict.SATISFY for x in v], int(sum(lengths))  # batch path processes all cells

    def labels(self, bits, lengths):
        from src.monitors.base import Verdict

        # Three-valued labels from a step-only pass. final_verdict() is NOT
        # called mid-trace: the bounded monitors finalise their buffer in it
        # (verified: interleaving changes 149/512 later labels on a U (b & X c)).
        code = {Verdict.UNDECIDED: 0, Verdict.SATISFY: 1, Verdict.VIOLATE: 2}
        traces = self._traces(bits, lengths)
        b, L = bits.shape[0], bits.shape[1]
        three = np.zeros((b, L), dtype=np.int8)
        m = self.monitor
        for i, tr in enumerate(traces):
            m.reset()
            for t, obs in enumerate(tr):
                three[i, t] = code[m.step(obs)]
        batch = self.monitor.batch_run(traces, early_termination=False)
        final = [x is Verdict.SATISFY for x in batch]
        return Labels(final, None, three)

    def prefix_finals(self, bits, lengths, chunk=512):
        """Stop-now bit at every prefix = batch_run final verdict of the prefix
        taken as a complete trace (public batch API, capacity mode)."""
        from src.monitors.base import Verdict

        traces = self._traces(bits, lengths)
        pref = [(i, t, tr[: t + 1]) for i, tr in enumerate(traces) for t in range(len(tr))]
        out = np.zeros(bits.shape[:2], dtype=bool)
        for s in range(0, len(pref), chunk):
            part = pref[s:s + chunk]
            v = self.monitor.batch_run([p for _, _, p in part], early_termination=False)
            for (i, t, _), x in zip(part, v):
                out[i, t] = x is Verdict.SATISFY
        return out


# ------------------------------------------------------------ root net ------
class RootMonitor:
    kind = "root"

    def __init__(self, constraints, atoms, alphabet):
        import torch

        from experiments.declare_pilot.measure import build_root_local
        from src.monitors.progression.structured import _StructuredNet

        # Phase 2 (E3): build_root_local enumerates every valuation of each
        # root's atoms, so Boolean-alphabet formulas are supported as well.
        assert alphabet in ("onehot", "boolean")
        self.atoms = tuple(atoms)
        self.stages = {}
        t = time.perf_counter()
        graph, self.max_rel = build_root_local(list(constraints))
        self.stages["root_graph"] = time.perf_counter() - t
        t = time.perf_counter()
        self.net = _StructuredNet(graph, torch.device("cpu"))
        self.stages["structured_net"] = time.perf_counter() - t
        self.graph = graph
        self._torch = torch
        net = self.net
        self._truth_cols = np.array([net.atom_cols.get(a, -1) for a in self.atoms])
        self._atom_cols = np.array([net.atom_index.get(a, -1) for a in self.atoms])

    def _tensors(self):
        net = self.net
        return [t for layer in list(net.eval_net.values()) + list(net.react_net.values()) for t in layer]

    def storage_bytes(self):
        return int(sum(t.numel() * t.element_size() for t in self._tensors()))

    def stats(self):
        ts = self._tensors()
        return {"roots": len(self.graph.roots), "closure": len(self.graph.closure),
                "max_guard_atoms": self.max_rel,
                "dense_entries": int(sum(t.numel() for t in ts)),
                "nonzero_entries": int(sum(int((t != 0).sum()) for t in ts))}

    def _drive(self, bits, lengths, record):
        torch = self._torch
        net = self.net
        b, L, _ = bits.shape
        tb = np.transpose(bits, (1, 0, 2))
        truth = np.full((L, b, net.n_truth), -1.0, dtype=np.float32)
        atomv = np.full((L, b, net.n_atoms), -1.0, dtype=np.float32)
        for j in range(len(self.atoms)):
            if self._truth_cols[j] >= 0:
                truth[:, :, self._truth_cols[j]] = np.where(tb[:, :, j], 1.0, -1.0)
            if self._atom_cols[j] >= 0:
                atomv[:, :, self._atom_cols[j]] = np.where(tb[:, :, j], 1.0, -1.0)
        truth, atomv = torch.from_numpy(truth), torch.from_numpy(atomv)
        lens = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
        bitsout = torch.zeros((b, L), dtype=torch.bool)
        with torch.no_grad():
            state = net.initial_state.unsqueeze(0).repeat(b, 1)
            for i in range(L):
                state, _, _, last = net.advance(state, truth[i], atomv[i])
                bitsout[:, i] = last
        final = bitsout.gather(1, (lens - 1).view(-1, 1)).view(-1)
        return final.tolist(), int(b * L), bitsout if record else None

    def run(self, bits, lengths, mode):
        final, processed, _ = self._drive(bits, lengths, False)
        return final, processed

    def labels(self, bits, lengths):
        final, _, out = self._drive(bits, lengths, True)
        return Labels(final, out.numpy())


def build(name, formula, atoms, alphabet, constraints=None):
    if name == "DFA":
        return DFAMonitor(formula, atoms, alphabet)
    if name == "DeepDFA":
        return DeepDFAMonitor(formula, atoms, alphabet)
    if name == "root":
        return RootMonitor(constraints, atoms, alphabet)
    return RRMonitor(name, formula, atoms, alphabet)
