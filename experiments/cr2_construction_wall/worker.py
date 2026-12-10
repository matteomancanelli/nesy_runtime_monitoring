"""CR2 fresh-process worker: python worker.py '<json config>'.

Tasks
- cell:       one (family, size, group, rep). Build the group once (timed,
              under a 900 s alarm), check every runner's prefix and final
              outputs against the reference on the timed and the gate traces
              (untimed), then time the first replay and the steady replays of
              all N_TRACES traces in batches of b, prefix mode, for every
              (runner, b) in a seeded shuffled order.
- lydia:      Lydia construction of the family formula (released binary).
- tool_alone: Spot or Lydia alone at a raised memory cap (wall sensitivity).
- gate_ref:   cross-checks of the references before the grid: LTLf evaluator
              vs the WS-A direct evaluators, vs the Spot table, and the buffer
              control vs the reference, at small sizes.

The last stdout line is a JSON result.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_cr2 import setup_worker_env  # noqa: E402

setup_worker_env()

T_IMPORT0 = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import spot_dfa  # noqa: E402  (experiments/crisp)
import src.monitors.progression.structured  # noqa: E402,F401
import src.monitors.progression.vectorized  # noqa: E402,F401
from experiments.declare_pilot import measure as _pilot  # noqa: E402,F401
from monitors import _deepdfa_module  # noqa: E402

import families_cr2 as fam2  # noqa: E402
import methods_cr2 as m2  # noqa: E402
from common_cr2 import (  # noqa: E402
    BUILD_TIMEOUT_S, N_TRACES, TOOL_AS_SAFETY, fingerprint, measure,
)

# Same memory criterion for every method: the driver's process-tree RSS cap.
# Spot keeps only a machine safety net on its address space, and the
# construction timeout is the protocol's 900 s (WS-A used RLIMIT_AS 2.5 GiB
# and 180 s for Spot alone; CR2 declares the change).
spot_dfa.run_spot.__defaults__ = (BUILD_TIMEOUT_S, TOOL_AS_SAFETY)
_deepdfa_module()
IMPORT_S = time.perf_counter() - T_IMPORT0


def rss() -> int:
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith("VmRSS:"):
            return int(row.split()[1]) * 1024
    return 0


def peak_rss() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def _alarm(signum, frame):
    raise TimeoutError(f"construction exceeded {BUILD_TIMEOUT_S} s")


def batches_of(bits, lengths, b):
    return [(bits[i:i + b], lengths[i:i + b]) for i in range(0, len(lengths), b)]


def check(runner, sets, refs, bmax):
    """Prefix and final outputs vs the reference. -> dict of counts."""
    fm = pm = n = 0
    for (xb, lb), exp in zip(sets, refs):
        for i in range(0, len(lb), bmax):
            x, l = xb[i:i + bmax], lb[i:i + bmax]
            final, pref, _ = runner.run(x, l, "prefix")
            final2, _, _ = runner.run(x, l, "final")
            valid = np.arange(x.shape[1])[None, :] < l[:, None]
            ef = exp.final[i:i + bmax]
            es = exp.stopnow[i:i + bmax]
            fm += int((np.asarray(final) != ef).sum()) + int((np.asarray(final2) != ef).sum())
            pm += int(((pref != es) & valid).sum())
            n += int(valid.sum())
    return {"final_mismatch": fm, "stopnow_mismatch": pm, "prefixes": n}


# ------------------------------------------------------------------ cell ----
def task_cell(cfg):
    import signal

    fam, size, group = cfg["family"], cfg["size"], cfg["group"]
    formula, atoms, alphabet, cons, L = fam2.spec(fam, size)
    bits, lengths = fam2.timing_traces(fam, size, atoms, cfg["n_traces"], L, cfg["seed"])
    gbits, glens = fam2.gate_traces(fam, size, atoms, L, cfg["seed"])
    ref = fam2.reference(fam, size, formula, atoms)
    t = time.perf_counter()
    refs = [ref.labels(bits, lengths), ref.labels(gbits, glens)]
    ref_s = time.perf_counter() - t

    base = rss()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(BUILD_TIMEOUT_S)
    t0 = time.perf_counter()
    try:
        runners, shared, stages, stats = m2.build_group(group, fam, size, formula, atoms, alphabet, cons)
    finally:
        signal.alarm(0)
    build_s = time.perf_counter() - t0
    info = {"L": L, "n_atoms": len(atoms), "n_constraints": len(cons), "alphabet": alphabet,
            "build_s": build_s, "shared_construction_s": shared, "stages": stages, "stats": stats,
            "construction_s": {k: shared + r.init_s for k, r in runners.items()},
            "rss_before_build": base, "rss_after_build": rss(), "import_s": IMPORT_S,
            "reference_s": ref_s, "fingerprint": fingerprint()}

    feasible = {}
    for name, r in runners.items():
        feasible[name] = [b for b in cfg["batches"] if not hasattr(r, "feasible") or r.feasible(b)]
    if not any(feasible.values()):
        return {**cfg, **info, "status": "cap",
                "failure_reason": "DeepDFA step working set + 600 MB exceeds the cap at every b"}

    chk = {}
    for name, r in runners.items():
        bmax = max(feasible[name]) if feasible[name] else 1
        chk[name] = check(r, [(bits, lengths), (gbits, glens)], refs, bmax)
    info["check"] = chk
    if any(v["final_mismatch"] or v["stopnow_mismatch"] for v in chk.values()):
        return {**cfg, **info, "status": "output_mismatch"}

    rows = []
    combos = [(name, b) for name in runners for b in cfg["batches"]]
    order = np.random.default_rng(cfg["seed"]).permutation(len(combos))
    for i in order:
        name, b = combos[i]
        r = runners[name]
        if b not in feasible[name]:
            rows.append({"runner": name, "batch": b, "status": "cap",
                         "failure_reason": "DeepDFA step working set + 600 MB exceeds the cap"})
            continue
        bl = batches_of(bits, lengths, b)

        def replay():
            p = 0
            for xb, lb in bl:
                p += r.run(xb, lb, "prefix")[2]
            return p

        w0, s0 = time.time(), time.perf_counter()
        processed = replay()
        first = time.perf_counter() - s0
        drift = (time.time() - w0) - first
        samples, inner = measure(replay, first)
        steady = float(np.median(samples)) if samples else None
        rows.append({"runner": name, "batch": b, "status": "ok", "first_replay_s": first,
                     "first_clock_drift_s": drift, "samples_s": samples, "inner": inner,
                     "steady_s": steady, "steady_measured": bool(samples),
                     "per_trace_s": (steady if steady is not None else first) / len(lengths),
                     "processed_cells": processed, "offered_cells": int(lengths.sum()),
                     "n_traces": int(len(lengths))})
    return {**cfg, **info, "status": "ok", "rows": rows, "peak_rss": peak_rss()}


# ----------------------------------------------------------------- tools ----
def task_lydia(cfg):
    formula, atoms, alphabet, cons, L = fam2.spec(cfg["family"], cfg["size"])
    res = m2.run_lydia(formula, cfg.get("timeout", BUILD_TIMEOUT_S), TOOL_AS_SAFETY)
    return {**cfg, **res, "construction_s": {"lydia": res.get("lydia_wall_s")},
            "n_atoms": len(atoms), "n_constraints": len(cons), "fingerprint": fingerprint()}


def task_tool_alone(cfg):
    formula, atoms, alphabet, cons, L = fam2.spec(cfg["family"], cfg["size"])
    fn = m2.run_lydia if cfg["tool"] == "lydia" else m2.run_spot_alone
    res = fn(formula, cfg["timeout"], max(TOOL_AS_SAFETY, cfg["mem_cap"] + 2**30))
    return {**cfg, **res, "fingerprint": fingerprint()}


# ----------------------------------------------------------------- gates ----
def task_gate_ref(cfg):
    """Reference cross-checks at one (family, size)."""
    fam, size = cfg["family"], cfg["size"]
    formula, atoms, alphabet, cons, L = fam2.spec(fam, size)
    t0 = time.perf_counter()
    sets = [fam2.timing_traces(fam, size, atoms, 64, L, cfg["seed"]),
            fam2.gate_traces(fam, size, atoms, L, cfg["seed"])]
    ltl = fam2.LTLfEvaluator(formula, atoms)
    out = {"prefixes": 0}
    mism = {}

    def cmp(key, a, b, lb):
        valid = np.arange(a.stopnow.shape[1])[None, :] < lb[:, None]
        mism[key] = mism.get(key, 0) + int(((a.stopnow != b.stopnow) & valid).sum()) + \
            int((np.asarray(a.final) != np.asarray(b.final)).sum())

    table = spot_dfa.build_table(formula, m2._letters(atoms, alphabet))
    loop = m2.TableLoop(table, alphabet)
    buf = None
    if fam in m2.DELAY_FAMILIES:
        k, j = fam2.delay_of(fam, size)
        buf = m2.Buffer(fam, k, j)
    for xb, lb in sets:
        e = ltl.labels(xb, lb)
        out["prefixes"] += int(lb.sum())
        if fam in ("resp", "delayG", "delayF"):
            import families as wsa

            w = wsa.FamilyReference(fam, size, atoms).labels(xb, lb)
            cmp("ltlf_vs_wsa_direct", e, fam2.Labels(np.asarray(w.final), w.stopnow & (
                np.arange(xb.shape[1])[None, :] < lb[:, None])), lb)
        f, p, _ = loop.run(xb, lb, "prefix")
        cmp("ltlf_vs_spot_table", e, fam2.Labels(f, p), lb)
        if buf is not None:
            f, p, _ = buf.run(xb, lb, "prefix")
            cmp("ltlf_vs_buffer", e, fam2.Labels(f, p), lb)
    bad = sum(mism.values())
    return {**cfg, "status": "ok" if bad == 0 else "gate_fail", "mismatch": mism, **out,
            "dfa_states": table.n_states, "wall_s": time.perf_counter() - t0, "fingerprint": fingerprint()}


TASKS = {"cell": task_cell, "lydia": task_lydia, "tool_alone": task_tool_alone, "gate_ref": task_gate_ref}


def _is_memory(exc) -> bool:
    s = f"{type(exc).__name__}: {exc}"
    return isinstance(exc, MemoryError) or any(
        k in s for k in ("can't allocate memory", "DefaultCPUAllocator", "bad_alloc", "out of memory",
                         "Cannot allocate memory", "BDD"))


def main():
    cfg = json.loads(sys.argv[1])
    try:
        out = TASKS[cfg["task"]](cfg)
    except Exception as exc:  # noqa: BLE001
        import subprocess
        import traceback

        cap = isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)) or _is_memory(exc)
        out = {**cfg, "status": "cap" if cap else "error",
               "failure_reason": f"{type(exc).__name__}: {exc}"[:800],
               "traceback": traceback.format_exc()[-2000:]}
    print(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else (
        o.tolist() if hasattr(o, "tolist") else str(o))))


if __name__ == "__main__":
    main()
