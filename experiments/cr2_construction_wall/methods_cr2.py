"""CR2 method groups: one construction, one or more runners, one contract.

Contract (as in CR1): ``run(bits (b, L, |atoms|) bool, lengths (b,), mode)``
-> ``(final (b,) bool, prefix (b, L) bool or None, processed cells)``. Prefix
mode returns the stop-now ("if it ended now") verdict after every cell. No
early termination for anyone. Decoding the bits to the runner's input is inside
the timed call.

Groups (a group is built once per unit; each runner's construction cost is the
group's shared build plus the runner's own initialisation):
- ``global``  Spot 2.16.3 ``ltlf2dfa`` global MTDFA -> explicit minimal table
              (experiments/crisp/spot_dfa.build_table, the WS-A/CR1 pipeline).
              Runners: ``DFA`` (per-trace Python loop, CR1's DFA) and
              ``DFA_batch`` (one torch gather per cell, CR1's DFA_batch).
- ``deepdfa`` released DeepDFA @ e74c5f5 initialised from the same table
              (CR1's DeepDFA adapter, unchanged).
- ``local``   one Spot table per constraint (local automata, Maggi style),
              stop-now = AND of the local stop-now bits. Runners: ``local``
              (per-trace Python loop) and ``local_batch`` (all tables stacked,
              one gather per cell). For one-formula families this is the
              global DFA again.
- ``root_vec`` the CR1 vectorized root-factored network (unchanged adapter).
- ``buffer``  declared control for the delay families: a symbolic shift
              register per trace (pending triggers, pending nested
              obligations), per-trace Python loop. Hand-written per family; not
              a general compiler.
- ``lydia``   Lydia (``/usr/local/bin/lydia``) construction only: the released
              binary builds its DFA (``-s`` summary). Its replay is not
              measured (its DFA is the same minimal DFA up to isomorphism; the
              end-to-end curve for Lydia uses the DFA table's replay and says so).
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "experiments" / "crisp"), str(REPO / "experiments" / "cr1_vectorized")):
    if p not in sys.path:
        sys.path.insert(0, p)

GROUPS = {
    "global": ("DFA", "DFA_batch"),
    "deepdfa": ("DeepDFA",),
    "local": ("local", "local_batch"),
    "root_vec": ("root_vec",),
    "buffer": ("buffer",),
}
DELAY_FAMILIES = ("delayG", "delayF", "nestedG")
LYDIA_BIN = "/usr/local/bin/lydia"


def _decode(bits, alphabet):
    from monitors import decode_letters

    return decode_letters(bits, alphabet)


def _letters(atoms, alphabet):
    from monitors import letters_of

    return letters_of(tuple(atoms), alphabet)


# ------------------------------------------------------------- tables -------
class TableLoop:
    """CR1 ``DFA`` prefix loop on a prebuilt table (same code path)."""

    name = "DFA"

    def __init__(self, table, alphabet):
        t = time.perf_counter()
        self.alphabet = alphabet
        self.delta = table.delta.tolist()
        self.acc = table.accepting.tolist()
        self.init_s = time.perf_counter() - t

    def run(self, bits, lengths, mode):
        rows = _decode(bits, self.alphabet).tolist()
        delta, acc = self.delta, self.acc
        lens = lengths.tolist()
        full = bits.shape[1]
        pref = np.zeros(bits.shape[:2], dtype=bool) if mode == "prefix" else None
        final = []
        processed = 0
        for i, (row, n) in enumerate(zip(rows, lens)):
            q = 0
            if pref is None:
                for a in (row if n == full else row[:n]):
                    q = delta[q][a]
            else:
                r = []
                for a in (row if n == full else row[:n]):
                    q = delta[q][a]
                    r.append(acc[q])
                pref[i, :n] = r
            final.append(acc[q])
            processed += n
        return np.asarray(final, dtype=bool), pref, processed


class TableGather:
    """CR1 ``DFA_batch``: one gather per cell over the batch."""

    name = "DFA_batch"

    def __init__(self, table, alphabet):
        import torch

        t = time.perf_counter()
        self.torch, self.alphabet = torch, alphabet
        self.nl = table.n_letters
        self.delta = torch.from_numpy(table.delta.astype(np.int64)).reshape(-1).contiguous()
        self.acc = torch.from_numpy(table.accepting.astype(bool))
        self.init_s = time.perf_counter() - t

    def run(self, bits, lengths, mode):
        torch = self.torch
        letters = torch.from_numpy(_decode(bits, self.alphabet))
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


class LocalLoop:
    """Local automata, per-trace Python loop: every table steps on every cell."""

    name = "local"

    def __init__(self, tables, alphabet):
        t = time.perf_counter()
        self.alphabet = alphabet
        self.deltas = [tb.delta.tolist() for tb in tables]
        self.accs = [tb.accepting.tolist() for tb in tables]
        self.m = len(tables)
        self.init_s = time.perf_counter() - t

    def run(self, bits, lengths, mode):
        rows = _decode(bits, self.alphabet).tolist()
        lens = lengths.tolist()
        full = bits.shape[1]
        pairs = list(zip(self.deltas, self.accs))
        pref = np.zeros(bits.shape[:2], dtype=bool) if mode == "prefix" else None
        final = []
        processed = 0
        for i, (row, n) in enumerate(zip(rows, lens)):
            qs = [0] * self.m
            ok = True
            r = []
            for a in (row if n == full else row[:n]):
                qs = [d[q][a] for (d, _), q in zip(pairs, qs)]
                ok = all(acc[q] for (_, acc), q in zip(pairs, qs))
                r.append(ok)
            if pref is not None:
                pref[i, :n] = r
            final.append(ok)
            processed += n
        return np.asarray(final, dtype=bool), pref, processed


class LocalGather:
    """Local automata stacked into one table: one gather and one all() per cell."""

    name = "local_batch"

    def __init__(self, tables, alphabet):
        import torch

        t = time.perf_counter()
        self.torch, self.alphabet = torch, alphabet
        nl = tables[0].n_letters
        assert all(tb.n_letters == nl for tb in tables)
        sizes = [tb.n_states for tb in tables]
        base = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        flat = np.concatenate([tb.delta.astype(np.int64) + o for tb, o in zip(tables, base)], axis=0)
        self.nl = nl
        self.delta = torch.from_numpy(flat.reshape(-1).copy())
        self.acc = torch.from_numpy(np.concatenate([tb.accepting.astype(bool) for tb in tables]))
        self.base = torch.from_numpy(base)
        self.init_s = time.perf_counter() - t

    def run(self, bits, lengths, mode):
        torch = self.torch
        letters = torch.from_numpy(_decode(bits, self.alphabet))
        b, L = letters.shape
        lens = torch.from_numpy(np.asarray(lengths, dtype=np.int64))
        q = self.base.unsqueeze(0).repeat(b, 1)  # (b, m) global state ids
        nl, delta, acc = self.nl, self.delta, self.acc
        if mode == "prefix":
            pref = torch.empty((b, L), dtype=torch.bool)
            for t in range(L):
                q = delta[q * nl + letters[:, t : t + 1]]
                pref[:, t] = acc[q].all(dim=1)
            final = pref.gather(1, (lens - 1).view(-1, 1)).view(-1)
            return final.numpy(), pref.numpy(), b * L
        final = torch.zeros(b, dtype=torch.bool)
        last_t = lens - 1
        for t in range(L):
            q = delta[q * nl + letters[:, t : t + 1]]
            final = torch.where(last_t == t, acc[q].all(dim=1), final)
        return final.numpy(), None, b * L


# ------------------------------------------------------------- buffer -------
class Buffer:
    """Declared control for G(a -> X^k b), F(a & X^k b), G(a -> X^k (b | X^j c)):
    integer shift registers per trace (bit i = event i steps ago)."""

    name = "buffer"

    def __init__(self, family, k, j):
        t = time.perf_counter()
        self.family, self.k, self.j = family, k, j
        self.init_s = time.perf_counter() - t

    def run(self, bits, lengths, mode):
        fam, k, j = self.family, self.k, self.j
        mk, mj = (1 << k) - 1, (1 << j) - 1
        top_k, top_j = 1 << (k - 1), (1 << (j - 1)) if j else 0
        cols = bits.transpose(0, 2, 1).tolist()  # (b, atoms, L)
        lens = lengths.tolist()
        pref = np.zeros(bits.shape[:2], dtype=bool) if mode == "prefix" else None
        final = []
        processed = 0
        for i, (c, n) in enumerate(zip(cols, lens)):
            A = C = 0
            bad = sat = False
            out = []
            av, bv = c[0], c[1]
            cv = c[2] if fam == "nestedG" else None
            for t in range(n):
                if fam == "delayF":
                    if not sat and (A & top_k) and bv[t]:
                        sat = True
                    A = ((A << 1) | av[t]) & mk
                    out.append(sat)
                    continue
                if fam == "nestedG":
                    if (C & top_j) and not cv[t]:
                        bad = True
                    ob = bool(A & top_k) and not bv[t]
                    C = ((C << 1) | ob) & mj
                elif (A & top_k) and not bv[t]:  # delayG
                    bad = True
                A = ((A << 1) | av[t]) & mk
                out.append(not bad and A == 0 and C == 0)
            if pref is not None:
                pref[i, :n] = out
            final.append(out[-1] if out else False)
            processed += n
        return np.asarray(final, dtype=bool), pref, processed


# -------------------------------------------------------------- builders ----
def build_group(group, family, size, formula, atoms, alphabet, constraints):
    """-> (runners {name: runner}, shared construction seconds, stages, stats)."""
    from spot_dfa import build_table

    stages, stats = {}, {}
    t0 = time.perf_counter()
    if group == "global":
        table = build_table(formula, _letters(atoms, alphabet))
        shared = time.perf_counter() - t0
        stages.update(table.stages)
        stats.update(dfa_states=table.n_states, spot_states=table.spot_states, letters=table.n_letters,
                     table_bytes=table.table_bytes())
        runners = {"DFA": TableLoop(table, alphabet), "DFA_batch": TableGather(table, alphabet)}
        return runners, shared, stages, stats
    if group == "local":
        tables = []
        for c in constraints:
            tables.append(build_table(c, _letters(atoms, alphabet)))
        shared = time.perf_counter() - t0
        for k in ("spot", "hoa_parse", "split_minimize", "flags"):
            stages[k] = sum(tb.stages.get(k, 0.0) for tb in tables)
        stats.update(automata=len(tables), local_states=[tb.n_states for tb in tables],
                     local_states_total=int(sum(tb.n_states for tb in tables)),
                     local_states_max=int(max(tb.n_states for tb in tables)),
                     table_bytes=int(sum(tb.table_bytes() for tb in tables)))
        runners = {"local": LocalLoop(tables, alphabet), "local_batch": LocalGather(tables, alphabet)}
        return runners, shared, stages, stats
    if group == "deepdfa":
        from methods import DeepDFA

        m = DeepDFA(formula, atoms, alphabet, constraints)
        shared = time.perf_counter() - t0
        m.init_s = 0.0
        stages.update(m.stages)
        stats.update(m.stats())
        stats["storage_bytes"] = m.storage_bytes()
        return {"DeepDFA": m}, shared, stages, stats
    if group == "root_vec":
        from methods import RootVec

        m = RootVec(formula, atoms, alphabet, constraints)
        shared = time.perf_counter() - t0
        m.init_s = 0.0
        stages.update(m.stages)
        stats.update(m.stats())
        stats["storage_bytes"] = m.storage_bytes()
        return {"root_vec": m}, shared, stages, stats
    if group == "buffer":
        from families_cr2 import delay_of

        k, j = delay_of(family, size)
        m = Buffer(family, k, j)
        return {"buffer": m}, time.perf_counter() - t0, stages, {"k": k, "j": j}
    raise ValueError(group)


def run_lydia(formula, timeout, as_cap):
    """Released Lydia binary, construction only. -> dict (status, wall, states)."""
    import resource

    from spot_dfa import to_spot

    def limit():
        resource.setrlimit(resource.RLIMIT_AS, (as_cap, as_cap))

    f = to_spot(formula)  # strong next X[!], as for Spot
    t = time.perf_counter()
    try:
        p = subprocess.run([LYDIA_BIN, "-l", "ltlf", "-s", "-i", f], capture_output=True, text=True,
                           timeout=timeout, preexec_fn=limit)
    except subprocess.TimeoutExpired:
        return {"status": "cap", "failure_reason": f"lydia timeout {timeout:.0f} s",
                "lydia_wall_s": time.perf_counter() - t}
    wall = time.perf_counter() - t
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    out = p.stdout + p.stderr
    m = re.search(r"Number of states\D*(\d+)", out)
    if p.returncode != 0 or not m:
        mem = any(s in out for s in ("bad_alloc", "out of memory", "Cannot allocate", "memory"))
        return {"status": "cap" if (mem or p.returncode < 0) else "error",
                "failure_reason": f"lydia rc={p.returncode}: {out[-300:]}", "lydia_wall_s": wall,
                "lydia_peak_rss": peak}
    return {"status": "ok", "lydia_wall_s": wall, "lydia_states": int(m.group(1)),
            "lydia_peak_rss": peak, "lydia_summary": out[-600:]}


def run_spot_alone(formula, timeout, as_cap):
    """Released ltlf2dfa binary only (no parse, no minimisation): the wall
    sensitivity check."""
    import resource

    from spot_dfa import SpotFailure, run_spot

    t = time.perf_counter()
    try:
        hoa = run_spot(formula, timeout=timeout, cap=as_cap)
    except subprocess.TimeoutExpired:
        return {"status": "cap", "failure_reason": f"spot timeout {timeout:.0f} s",
                "spot_wall_s": time.perf_counter() - t}
    except SpotFailure as exc:
        return {"status": "cap" if "alloc" in str(exc) or "memory" in str(exc) else "error",
                "failure_reason": str(exc)[:400], "spot_wall_s": time.perf_counter() - t}
    wall = time.perf_counter() - t
    n = int(re.search(r"^States:\s*(\d+)", hoa, re.M).group(1))
    return {"status": "ok", "spot_wall_s": wall, "spot_states": n, "hoa_bytes": len(hoa),
            "spot_peak_rss": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024}
