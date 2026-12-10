"""CR3 runners: the CR1/CR2 replay loops, parametric in the device, plus one
generic CUDA-graph arm.

Contract (CR1/CR2): input ``bits`` (b, L, |atoms|) bool NumPy and ``lengths``
(b,); output the stop-now ("if it ended now") verdict after every cell (b, L)
and the final verdict (b,). No early termination. Every torch runner has

- ``encode(bits, lengths)`` -> host tensors (the method's native input; the
  decoding is the CR1/CR2 decoding);
- ``fn(*device_inputs)``  -> device tensors (final, prefix): the replay loop,
  operation for operation the CR1/CR2 loop (CR2 ``TableGather`` and
  ``LocalGather``, CR1 ``DeepDFA._drive`` with the released ``step``, CR1
  ``RootVec.run`` with ``VectorizedStructuredNet.run``), with every tensor on
  ``device``;
- ``decode(outputs)`` -> NumPy (final, prefix).

The CR3 gate checks on CPU that each runner gives bit-identical outputs to the
CR1/CR2 adapter it restates, and on CUDA that it gives the same bits as on CPU.

Two measurements per cell:
- end-to-end: NumPy bits in, NumPy verdicts out (decode, host->device copy,
  replay, device->host copy), the CR1/CR2 contract;
- on-device: inputs already encoded and on the device, outputs left there.

Arms: ``eager`` calls ``fn``; ``cudagraphs`` wraps ``fn`` in ``CudaGraphArm``,
the same wrapper for every method (one capture per input shape, then replay).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from common_cr3 import GPU_MEM_FRACTION  # noqa: E402  (also puts CR1/CR2/crisp on sys.path)
from common import DEEPDFA_DIR, DEEPDFA_TEMP, MEM_CAP  # experiments/crisp/common.py
from monitors import decode_letters  # experiments/crisp/monitors.py


def deepautoma():
    """The released DeepDFA module (third_party/DeepDFA @ e74c5f5, unmodified).
    Its module-level ``device`` is cuda:0 when a GPU is visible, else cpu."""
    if str(DEEPDFA_DIR) not in sys.path:
        sys.path.insert(0, str(DEEPDFA_DIR))
    import DeepAutoma

    return DeepAutoma


def sync_for(device) -> callable:
    if torch.device(device).type == "cuda":
        return torch.cuda.synchronize
    return lambda: None


# ------------------------------------------------------------------ tables --
class TableRunner:
    """CR2 TableGather (= CR1 DFA_batch), prefix mode, on ``device``."""

    name = "DFA_batch"

    def __init__(self, table, alphabet, device):
        self.alphabet, self.device = alphabet, torch.device(device)
        self.nl = table.n_letters
        self.delta = torch.from_numpy(table.delta.astype(np.int64)).reshape(-1).contiguous().to(self.device)
        self.acc = torch.from_numpy(table.accepting.astype(bool)).to(self.device)

    def encode(self, bits, lengths):
        return (torch.from_numpy(decode_letters(bits, self.alphabet)),
                torch.from_numpy(np.asarray(lengths, dtype=np.int64)))

    @torch.no_grad()
    def fn(self, letters, lens):
        b, L = letters.shape
        q = torch.zeros(b, dtype=torch.int64, device=self.device)
        pref = torch.empty((b, L), dtype=torch.bool, device=self.device)
        nl, delta, acc = self.nl, self.delta, self.acc
        for t in range(L):
            q = delta[q * nl + letters[:, t]]
            pref[:, t] = acc[q]
        final = pref.gather(1, (lens - 1).view(-1, 1)).view(-1)
        return final, pref

    @staticmethod
    def decode(out):
        final, pref = out
        return final.cpu().numpy(), pref.cpu().numpy()

    def storage_bytes(self):
        return int(self.delta.numel() * 8 + self.acc.numel())


class LocalRunner(TableRunner):
    """CR2 LocalGather (local automata stacked, one gather per cell)."""

    name = "local_batch"

    def __init__(self, tables, alphabet, device):
        self.alphabet, self.device = alphabet, torch.device(device)
        nl = tables[0].n_letters
        assert all(tb.n_letters == nl for tb in tables)
        sizes = [tb.n_states for tb in tables]
        base = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        flat = np.concatenate([tb.delta.astype(np.int64) + o for tb, o in zip(tables, base)], axis=0)
        self.nl = nl
        self.delta = torch.from_numpy(flat.reshape(-1).copy()).to(self.device)
        self.acc = torch.from_numpy(np.concatenate([tb.accepting.astype(bool) for tb in tables])).to(self.device)
        self.base = torch.from_numpy(base).to(self.device)
        self.n_automata = len(tables)

    @torch.no_grad()
    def fn(self, letters, lens):
        b, L = letters.shape
        q = self.base.unsqueeze(0).repeat(b, 1)
        pref = torch.empty((b, L), dtype=torch.bool, device=self.device)
        nl, delta, acc = self.nl, self.delta, self.acc
        for t in range(L):
            q = delta[q * nl + letters[:, t: t + 1]]
            pref[:, t] = acc[q].all(dim=1)
        final = pref.gather(1, (lens - 1).view(-1, 1)).view(-1)
        return final, pref

    def storage_bytes(self):
        return int(self.delta.numel() * 8 + self.acc.numel() + self.base.numel() * 8)


# ----------------------------------------------------------------- DeepDFA --
def deepdfa_tensors(table):
    """The tensors the released ``initFromDfa`` writes, built by scatter:
    trans_prob[a, s, delta[s, a]] = 1, fin_matrix[s, accepting[s]] = 1, zero
    elsewhere. Used to load a timed-and-cached construction quickly; the gate
    checks exact equality with the released ``initFromDfa``."""
    n, nl = table.n_states, table.n_letters
    tp = torch.zeros((nl, n, n), dtype=torch.float32)
    s = torch.arange(n).repeat(nl)
    a = torch.arange(nl).repeat_interleave(n)
    tp[a, s, torch.from_numpy(table.delta.astype(np.int64)).t().reshape(-1)] = 1.0
    fm = torch.zeros((n, 2), dtype=torch.float32)
    fm[torch.arange(n), torch.from_numpy(table.accepting.astype(np.int64))] = 1.0
    return tp, fm


def deepdfa_released(table, device):
    """Released construction: ProbabilisticAutoma + initFromDfa (CR1 adapter
    logic), then the tensors moved to ``device``."""
    DA = deepautoma()
    n, nl = table.n_states, table.n_letters
    model = DA.ProbabilisticAutoma(nl, n, 2)
    delta = table.delta
    reduced = {s: {a: int(delta[s, a]) for a in range(nl)} for s in range(n)}
    model.initFromDfa(reduced, set(np.flatnonzero(table.accepting).tolist()))
    model.trans_prob = model.trans_prob.detach().to(device).requires_grad_(True)
    model.fin_matrix = model.fin_matrix.detach().to(device).requires_grad_(True)
    return model


class DeepDFARunner:
    """CR1 DeepDFA adapter's replay (released ``ProbabilisticAutoma.step`` at
    temperature 1e-3, exact 0/1 tensors), on ``device``."""

    name = "DeepDFA"

    def __init__(self, table, alphabet, device, model=None):
        DA = deepautoma()
        self.alphabet, self.device = alphabet, torch.device(device)
        self.n, self.nl = table.n_states, table.n_letters
        if model is None:
            model = DA.ProbabilisticAutoma(self.nl, self.n, 2)  # released constructor
            tp, fm = deepdfa_tensors(table)
            model.trans_prob = tp.to(self.device).requires_grad_(True)
            model.fin_matrix = fm.to(self.device).requires_grad_(True)
        self.model = model

    def step_bytes(self, b):
        """CR1 DeepDFAMonitor.step_bytes: peak working set of one released step."""
        n, nl = self.n, self.nl
        return 4 * (2 * nl * n * n + b * n * n + 4 * b * n)

    def feasible(self, b):
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(self.device).total_memory
            return self.step_bytes(b) < GPU_MEM_FRACTION * total
        return self.step_bytes(b) + 600 * 1024**2 < MEM_CAP  # CR1/CR2 rule, unchanged

    def encode(self, bits, lengths):
        return (torch.from_numpy(decode_letters(bits, self.alphabet)),
                torch.from_numpy(np.asarray(lengths, dtype=np.int64)))

    @torch.no_grad()
    def fn(self, letters, lens):
        b, L = letters.shape
        model = self.model
        s = torch.zeros((b, self.n), device=self.device)
        s[:, 0] = 1.0
        accs = torch.zeros((b, L), device=self.device)
        for t in range(L):
            s, r = model.step(s, letters[:, t], DEEPDFA_TEMP)
            s = s.view(b, -1)
            r = r.view(b, 2)
            accs[:, t] = r[:, 1]
        final = accs.gather(1, (lens - 1).view(-1, 1)).view(-1) > 0.5
        return final, accs > 0.5

    decode = staticmethod(TableRunner.decode)

    def storage_bytes(self):
        m = self.model
        return int(m.trans_prob.numel() * 4 + m.fin_matrix.numel() * 4)


# --------------------------------------------------------------------- net --
class NetRunner:
    """CR1 RootVec (``VectorizedStructuredNet``, CSR) on ``device``."""

    name = "root_vec"

    def __init__(self, graph, atoms, device):
        from src.monitors.progression.vectorized import VectorizedStructuredNet

        self.device = torch.device(device)
        self.net = VectorizedStructuredNet(graph, self.device, "csr")
        cols = [graph.atoms.index(a) if a in graph.atoms else -1 for a in atoms]
        self.src = np.array([j for j, c in enumerate(cols) if c >= 0], dtype=np.int64)
        self.dst = np.array([c for c in cols if c >= 0], dtype=np.int64)

    def encode(self, bits, lengths):
        b, L, _ = bits.shape
        x = np.full((L, self.net.n_atoms, b), -1.0, dtype=np.float32)
        x[:, self.dst, :] = np.where(bits[:, :, self.src], 1.0, -1.0).transpose(1, 2, 0)
        return torch.from_numpy(x), torch.from_numpy(np.asarray(lengths, dtype=np.int64))

    def fn(self, x, lens):
        return self.net.run(x, lens, True)  # (final (B,), bits (L, B))

    @staticmethod
    def decode(out):
        final, bits = out
        return final.cpu().numpy(), bits.t().cpu().numpy()

    def storage_bytes(self):
        return self.net.storage_bytes()


# ------------------------------------------------------------- Python loop --
class PyLoopRunner:
    """CR2 TableLoop (= CR1 DFA): Spot table walked by a per-trace Python
    loop, CPU only, end-to-end only (it has no device input)."""

    name = "DFA"

    def __init__(self, table, alphabet):
        import methods_cr2 as m2

        self.loop = m2.TableLoop(table, alphabet)

    def e2e(self, bits, lengths):
        final, pref, _ = self.loop.run(bits, lengths, "prefix")
        return np.asarray(final, dtype=bool), pref


# -------------------------------------------------------------------- arms --
class CaptureError(RuntimeError):
    """A CUDA-graph capture failed (the CUDA context may be unusable after it)."""


class CudaGraphArm:
    """Generic CUDA-graph wrapper, identical for every torch method: one
    capture per input-shape signature (after two warm-up calls on a side
    stream), then ``copy_`` of the new inputs into the static buffers and one
    ``replay``. Outputs are the static output tensors (valid until the next
    call). The method's own code is not touched; for DeepDFA the captured
    function calls the released ``step``."""

    WARMUP = 2

    def __init__(self, fn):
        self.fn = fn
        self.graphs = {}
        self.capture_s = 0.0

    def __call__(self, *inputs):
        key = tuple((tuple(t.shape), t.dtype) for t in inputs)
        g = self.graphs.get(key)
        if g is None:
            g = self.graphs[key] = self._capture(inputs)
        graph, static_in, static_out = g
        for s, t in zip(static_in, inputs):
            s.copy_(t)
        graph.replay()
        return static_out

    def _capture(self, inputs):
        try:
            return self._capture_inner(inputs)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CaptureError(f"{type(exc).__name__}: {exc}") from exc

    def _capture_inner(self, inputs):
        t0 = time.perf_counter()
        static_in = [t.clone() for t in inputs]
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(self.WARMUP):
                self.fn(*static_in)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            static_out = self.fn(*static_in)
        torch.cuda.synchronize()
        self.capture_s += time.perf_counter() - t0
        return graph, static_in, static_out


class Exec:
    """One runner under one arm. ``dev(*inputs)`` runs on device inputs;
    ``e2e(bits, lengths)`` is the full NumPy-to-NumPy call."""

    def __init__(self, runner, arm):
        self.r = runner
        self.arm = arm
        self.graph = None
        if isinstance(runner, PyLoopRunner):
            assert arm == "eager"
            self.device = torch.device("cpu")
            return
        self.device = runner.device
        if arm == "cudagraphs":
            assert self.device.type == "cuda", "CUDA graphs need a CUDA device"
            self.graph = CudaGraphArm(runner.fn)
        elif arm != "eager":
            raise ValueError(arm)

    @property
    def has_device_path(self):
        return not isinstance(self.r, PyLoopRunner)

    @property
    def capture_s(self):
        return self.graph.capture_s if self.graph is not None else 0.0

    def dev(self, *inputs):
        return (self.graph or self.r.fn)(*inputs)

    def to_device(self, bits, lengths):
        return tuple(t.to(self.device) for t in self.r.encode(bits, lengths))

    def e2e(self, bits, lengths):
        if not self.has_device_path:
            return self.r.e2e(bits, lengths)
        return self.r.decode(self.dev(*self.to_device(bits, lengths)))
