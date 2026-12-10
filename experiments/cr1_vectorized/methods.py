"""CR1 method adapters: one contract for every monitor.

Input (same for all): ``bits`` Boolean NumPy array (b, L, |atoms|) and
``lengths`` (b,). Decoding to the monitor's native input happens inside
``run`` and is therefore inside the timed region.

Output modes (same for all):
- ``final``:  NumPy bool (b,): verdict of the whole trace (stop-now acceptance
              at its last cell, the frozen root monitor's output).
- ``prefix``: NumPy bool (b, L): the "if it ended now" (stop-now) verdict after
              every cell, returned to the caller (cells t >= length are padding
              and must be ignored). The final verdict is returned as well.

No early termination for anyone: every method visits every offered cell
(batched methods also visit the padding cells up to the batch's own maximum
length; ``processed`` counts them).

Methods
- ``DFA``       Spot 2.16.3 table (experiments/crisp/spot_dfa.build_table),
                walked by a per-trace pure-Python loop (the frozen Phase 1
                control, unchanged in final mode).
- ``DFA_batch`` the same Spot table, batched tensor lookup (one gather per
                cell over the batch; the standard technique, written once with
                torch, no further tuning).
- ``DeepDFA``   released DeepDFA ProbabilisticAutoma (third_party/DeepDFA @
                e74c5f5) initialised from the same Spot table; the frozen
                Phase 1 driver (``experiments/crisp/monitors.DeepDFAMonitor``).
- ``root_old``  root-factored progression network, per-module Python loop
                (``structured._StructuredNet`` + the frozen ``RootMonitor``
                driver): the "before".
- ``root_vec``  the same network, level-batched sparse CSR
                (``vectorized.VectorizedStructuredNet``): the "after".
- ``root_vec_ell`` / ``root_vec_dense``: ablations of the stacked layers'
                storage (ELL padded by shape; dense stacked).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CRISP = REPO / "experiments" / "crisp"
for p in (str(REPO), str(CRISP)):
    if p not in sys.path:
        sys.path.insert(0, p)

METHODS = ("DFA", "DFA_batch", "DeepDFA", "root_old", "root_vec", "root_vec_ell", "root_vec_dense")
MODES = ("final", "prefix")


def _decode_letters(bits, alphabet):
    from monitors import decode_letters

    return decode_letters(bits, alphabet)


# ------------------------------------------------------------------ DFA -----
class DFA:
    name = "DFA"

    def __init__(self, formula, atoms, alphabet, constraints=None):
        from monitors import DFAMonitor

        self.m = DFAMonitor(formula, atoms, alphabet)
        self.table = self.m.table
        self.stages = dict(self.m.stages)

    def run(self, bits, lengths, mode):
        if mode == "final":
            out, processed = self.m.run(bits, lengths, "capacity")
            return np.asarray(out, dtype=bool), None, processed
        rows = _decode_letters(bits, self.m.alphabet).tolist()
        delta, acc = self.m._delta, self.m._acc
        lens = lengths.tolist()
        full = bits.shape[1]
        pref = np.zeros(bits.shape[:2], dtype=bool)
        final = []
        processed = 0
        for i, (row, n) in enumerate(zip(rows, lens)):
            q = 0
            r = []
            for a in (row if n == full else row[:n]):
                q = delta[q][a]
                r.append(acc[q])
            pref[i, :n] = r
            final.append(acc[q])
            processed += n
        return np.asarray(final, dtype=bool), pref, processed

    def storage_bytes(self):
        return self.m.storage_bytes()

    def stats(self):
        return self.m.stats()


class DFABatch:
    name = "DFA_batch"

    def __init__(self, formula, atoms, alphabet, constraints=None):
        import torch

        from monitors import letters_of
        from spot_dfa import build_table

        self.alphabet = alphabet
        self.table = build_table(formula, letters_of(tuple(atoms), alphabet))
        self.stages = dict(self.table.stages)
        t = time.perf_counter()
        self.nl = self.table.n_letters
        self.delta = torch.from_numpy(self.table.delta.astype(np.int64)).reshape(-1).contiguous()
        self.acc = torch.from_numpy(self.table.accepting.astype(bool))
        self.stages["runner_init"] = time.perf_counter() - t
        self.torch = torch

    def run(self, bits, lengths, mode):
        torch = self.torch
        letters = torch.from_numpy(_decode_letters(bits, self.alphabet))  # (b, L) int64
        b, L = letters.shape
        lens = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
        q = torch.zeros(b, dtype=torch.int64)
        nl, delta, acc = self.nl, self.delta, self.acc
        if mode == "prefix":
            pref = torch.empty((b, L), dtype=torch.bool)
            for t in range(L):
                q = delta[q * nl + letters[:, t]]
                pref[:, t] = acc[q]
            final = pref.gather(1, (lens - 1).view(-1, 1)).view(-1)
            return final.numpy(), pref.numpy(), b * L
        final = torch.zeros(b, dtype=torch.bool)
        last_t = lens - 1
        for t in range(L):
            q = delta[q * nl + letters[:, t]]
            final = torch.where(last_t == t, acc[q], final)
        return final.numpy(), None, b * L

    def storage_bytes(self):
        return int(self.delta.numel() * 8 + self.acc.numel())

    def stats(self):
        return {"dfa_states": self.table.n_states, "letters": self.nl,
                "spot_states": self.table.spot_states}


class DeepDFA:
    name = "DeepDFA"

    def __init__(self, formula, atoms, alphabet, constraints=None):
        from monitors import DeepDFAMonitor

        self.m = DeepDFAMonitor(formula, atoms, alphabet)
        self.table = self.m.table
        self.stages = dict(self.m.stages)

    def feasible(self, b):
        return self.m.feasible(b)

    def run(self, bits, lengths, mode):
        final, processed, acc = self.m._drive(bits, lengths, "capacity", mode == "prefix")
        return np.asarray(final, dtype=bool), (acc.numpy() if acc is not None else None), processed

    def storage_bytes(self):
        return self.m.storage_bytes()

    def stats(self):
        s = self.m.stats()
        s["exact_tensors"] = self.m.check_exact()
        return s


# ------------------------------------------------------------- networks -----
class RootOld:
    name = "root_old"

    def __init__(self, formula, atoms, alphabet, constraints=None):
        from monitors import RootMonitor

        self.m = RootMonitor(constraints, atoms, alphabet)
        self.graph = self.m.graph
        self.stages = dict(self.m.stages)

    def run(self, bits, lengths, mode):
        # The frozen driver computes and stores the bit of every cell in both
        # modes; final mode returns only the final verdicts.
        final, processed, out = self.m._drive(bits, lengths, mode == "prefix")
        return np.asarray(final, dtype=bool), (out.numpy() if out is not None else None), processed

    def storage_bytes(self):
        return self.m.storage_bytes()

    def stats(self):
        return self.m.stats()


class RootVec:
    name = "root_vec"
    backend = "csr"

    def __init__(self, formula, atoms, alphabet, constraints=None, device="cpu"):
        import torch

        from experiments.declare_pilot.measure import build_root_local
        from src.monitors.progression.vectorized import VectorizedStructuredNet

        assert alphabet in ("onehot", "boolean")
        self.torch = torch
        self.stages = {}
        t = time.perf_counter()
        self.graph, self.max_rel = build_root_local(list(constraints))
        self.stages["root_graph"] = time.perf_counter() - t
        t = time.perf_counter()
        self.net = VectorizedStructuredNet(self.graph, device, self.backend)
        self.stages["vectorized_net"] = time.perf_counter() - t
        # input column j of bits -> net atom row (or -1 if the atom is unused)
        cols = [self.graph.atoms.index(a) if a in self.graph.atoms else -1 for a in atoms]
        self.src = np.array([j for j, c in enumerate(cols) if c >= 0], dtype=np.int64)
        self.dst = np.array([c for c in cols if c >= 0], dtype=np.int64)
        self.device = torch.device(device)

    def run(self, bits, lengths, mode):
        torch = self.torch
        b, L, _ = bits.shape
        x = np.full((L, self.net.n_atoms, b), -1.0, dtype=np.float32)
        x[:, self.dst, :] = np.where(bits[:, :, self.src], 1.0, -1.0).transpose(1, 2, 0)
        seq = torch.from_numpy(x).to(self.device)
        lens = torch.from_numpy(np.asarray(lengths, dtype=np.int64)).to(self.device)
        final, out = self.net.run(seq, lens, mode == "prefix")
        if out is not None:
            return final.cpu().numpy(), out.t().cpu().numpy(), b * L
        return final.cpu().numpy(), None, b * L

    def storage_bytes(self):
        return self.net.storage_bytes()

    def stats(self):
        return {**self.net.stats(), "max_guard_atoms": self.max_rel}


class RootVecEll(RootVec):
    name = "root_vec_ell"
    backend = "ell"


class RootVecDense(RootVec):
    name = "root_vec_dense"
    backend = "dense"


CLASSES = {c.name: c for c in (DFA, DFABatch, DeepDFA, RootOld, RootVec, RootVecEll, RootVecDense)}


def build(name, formula, atoms, alphabet, constraints=None):
    return CLASSES[name](formula, atoms, alphabet, constraints)
