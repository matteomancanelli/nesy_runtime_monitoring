"""CR1 fresh-process worker: python worker.py '<json config>'.

Tasks
- bpic:     BPIC 2017 (Winkler model bpic2017_loan__i0.75__s0.8, 478
            constraints): construction (timed once), first replay of K traces
            in ceil(K/b) batches (timed), output check (untimed), steady
            replays (timed, only if the first replay <= 120 s and ran in one
            process). Long first replays are split into segments of >= 300 s;
            each segment appends a record (fsync) and, if asked, saves its
            prefix bits, so a crash loses at most one segment.
- syn:      synthetic family cell: construction, output check against the
            direct family evaluator on the timed and the gate traces, then for
            every (b, mode) in a seeded shuffled order: first call + steady.
- gate_syn: lockstep old vs vectorized network (state, sat, vio, last at every
            cell; csr, ell and dense backends) on the timed and gate traces of
            a family size or a formula; vectorized bits vs the reference.
- gate_bpic_lockstep: the same lockstep on a block of BPIC traces (log order).
- gate_bpic_full: vectorized bits on all BPIC traces vs the Spot reference and
            the root_old reference bits saved by the K = 31,509 timing cell.
- spot_ref: Spot stop-now bits of every BPIC prefix, saved once.

The last stdout line is a JSON result.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_cr1 import setup_worker_env  # noqa: E402

setup_worker_env()

T_IMPORT0 = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import families  # noqa: E402  (experiments/crisp)
import src.monitors.progression.structured  # noqa: E402,F401
import src.monitors.progression.vectorized  # noqa: E402,F401
from experiments.declare_pilot import measure as _pilot  # noqa: E402,F401
from monitors import _deepdfa_module  # noqa: E402

from common_cr1 import (  # noqa: E402
    BPIC_CASES, BUILD_TIMEOUT_S, OUT, REPO, SEGMENT_S, append_record, atomic_save_npz,
    fingerprint, measure, read_records, same_env, utc,
)
from methods import build  # noqa: E402

_deepdfa_module()
IMPORT_S = time.perf_counter() - T_IMPORT0

MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
MODEL_ID = "bpic2017_loan__i0.75__s0.8"
BPIC_ATOMS = tuple(f"a{i}" for i in range(9))
CODES = REPO / "data/crisp/bpic2017_codes.npz"
REF = OUT / "ref"
SPOT_REF = REF / "bpic2017_spot_stopnow.npz"


def rss() -> int:
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith("VmRSS:"):
            return int(row.split()[1]) * 1024
    return 0


def peak_rss() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


# ------------------------------------------------------------------ data ----
def bpic_model():
    m = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
    return m["formula"], [c for _, c in m["constraints"]]


def onehot(codes, lens, n):
    Lmax = int(lens.max())
    c = codes[:, :Lmax]
    bits = np.zeros((c.shape[0], Lmax, n), dtype=bool)
    rows, cols = np.nonzero((c >= 0) & (c < n))
    bits[rows, cols, c[rows, cols]] = True
    return bits, lens.astype(np.int64)


def bpic_traces(seed, K):
    """Frozen WS-A selection: seeded permutation of the cases, first K."""
    z = np.load(CODES)
    codes, lens = z["codes"], z["lengths"]
    assert len(lens) == BPIC_CASES
    ids = np.random.default_rng(seed).permutation(len(lens))[:K]
    bits, lengths = onehot(codes[ids], lens[ids], len(BPIC_ATOMS))
    return ids, bits, lengths


def chunks_of(bits, lengths, b):
    """Batches of b traces in order, padding trimmed to each batch's maximum."""
    out = []
    for i in range(0, len(lengths), b):
        lb = lengths[i:i + b]
        out.append((bits[i:i + b, : int(lb.max())], lb))
    return out


def spot_reference():
    z = np.load(SPOT_REF)
    return z["stopnow"], z["lengths"]


def check_outputs(final, pref, ids_or_none, lb, ref_stopnow, ref_final):
    """-> (final mismatches, prefix mismatches, prefixes checked)."""
    fm = int((np.asarray(final) != ref_final).sum())
    if pref is None:
        return fm, 0, 0
    L = pref.shape[1]
    valid = np.arange(L)[None, :] < lb[:, None]
    pm = int(((pref != ref_stopnow[:, :L]) & valid).sum())
    return fm, pm, int(valid.sum())


# ------------------------------------------------------------------ bpic ----
def task_bpic(cfg):
    method, b, K, mode = cfg["method"], cfg["b"], cfg["K"], cfg["mode"]
    unit = cfg["unit_id"]
    seg_path = OUT / "raw" / "segments.jsonl"
    fp = fingerprint()
    prev = [r for r in read_records(seg_path) if r["unit_id"] == unit]
    discard = [r for r in prev if same_env(r["fingerprint"], fp)]
    prev = [r for r in prev if not same_env(r["fingerprint"], fp)]
    start = max((r["batch_hi"] for r in prev), default=0)

    ids, bits, lengths = bpic_traces(cfg["seed"], K)
    batches = chunks_of(bits, lengths, b)
    ref_stop, ref_len = spot_reference()
    formula, constraints = bpic_model()

    base = rss()
    t0 = time.perf_counter()
    mon = build(method, formula, BPIC_ATOMS, "onehot", constraints)
    construction = time.perf_counter() - t0
    info = {"construction_s": construction, "stages": getattr(mon, "stages", {}),
            "rss_before_build": base, "rss_after_build": rss(), "storage_bytes": mon.storage_bytes(),
            "stats": mon.stats(), "import_s": IMPORT_S, "fingerprint": fp,
            "n_batches": len(batches), "offered_cells": int(lengths.sum()),
            "resumed_from_batch": start, "discarded_segments_env_changed": len(discard)}
    if hasattr(mon, "feasible") and not mon.feasible(b):
        return {**cfg, **info, "status": "cap",
                "failure_reason": f"DeepDFA step working set {mon.m.step_bytes(b)} B + 600 MB > cap"}

    def segment(lo, hi, elapsed, processed, outs):
        fm = pm = npref = 0
        save = []
        for j, (final, pref) in zip(range(lo, hi), outs):
            sl = slice(j * b, j * b + len(batches[j][1]))
            tid = ids[sl]
            a, p, n = check_outputs(final, pref, tid, batches[j][1], ref_stop[tid],
                                    ref_stop[tid, ref_len[tid] - 1])
            fm, pm, npref = fm + a, pm + p, npref + n
            if cfg.get("save_bits") and pref is not None:
                save.append((tid, pref))
        if save:
            Lm = ref_stop.shape[1]
            tids = np.concatenate([t for t, _ in save])
            arr = np.zeros((len(tids), Lm), dtype=bool)
            r = 0
            for t, p in save:
                arr[r:r + len(t), : p.shape[1]] = p
                r += len(t)
            atomic_save_npz(REF / f"{unit}_seg{lo:05d}.npz", trace_ids=tids, bits=arr,
                            lengths=ref_len[tids])
        rec = {"unit_id": unit, "batch_lo": lo, "batch_hi": hi, "monitoring_s": elapsed,
               "processed_cells": processed,
               "offered_cells": int(sum(int(batches[j][1].sum()) for j in range(lo, hi))),
               "final_mismatch": fm, "stopnow_mismatch": pm, "prefixes_checked": npref,
               "construction_s": construction, "pid": os.getpid(), "fingerprint": fp,
               "time_utc": utc()}
        append_record(seg_path, rec)
        return rec

    # First replay, checkpointed in segments.
    segs = []
    j = start
    redone = 0
    while j < len(batches):
        lo, outs, processed = j, [], 0
        w0, s0 = time.time(), time.perf_counter()
        while j < len(batches):
            xb, lb = batches[j]
            final, pref, p = mon.run(xb, lb, mode)
            outs.append((final, pref))
            processed += p
            j += 1
            if time.perf_counter() - s0 >= SEGMENT_S:
                break
        elapsed = time.perf_counter() - s0
        if abs((time.time() - w0) - elapsed) > 5 and redone < 3:  # suspend/resume: redo segment
            print(f"[segment] clock drift in batches {lo}-{j}: redo", file=sys.stderr, flush=True)
            redone += 1
            j = lo
            continue
        segs.append(segment(lo, j, elapsed, processed, outs))
    info["segments_redone_clock_drift"] = redone
    allsegs = prev + segs
    first = sum(s["monitoring_s"] for s in allsegs)
    out = {**cfg, **info, "first_replay_s": first, "segments": len(allsegs),
           "segment_pids": sorted({s["pid"] for s in allsegs}),
           "processed_cells": int(sum(s["processed_cells"] for s in allsegs)),
           "final_mismatch": int(sum(s["final_mismatch"] for s in allsegs)),
           "stopnow_mismatch": int(sum(s["stopnow_mismatch"] for s in allsegs)),
           "prefixes_checked": int(sum(s["prefixes_checked"] for s in allsegs)),
           "peak_rss_after_first": peak_rss()}
    one_process = len(out["segment_pids"]) == 1
    if one_process and first <= 120:
        def replay():
            for xb, lb in batches:
                mon.run(xb, lb, mode)

        samples, inner = measure(replay, first)
        out.update(steady_samples_s=samples, steady_inner=inner,
                   steady_s=float(np.median(samples)) if samples else None)
    else:
        out.update(steady_samples_s=[], steady_s=None,
                   steady_note="not measured: first replay > 120 s or resumed across processes")
    bad = out["final_mismatch"] + out["stopnow_mismatch"]
    out.update(status="ok" if bad == 0 else "output_mismatch", peak_rss=peak_rss())
    return out


# ------------------------------------------------------------------- syn ----
def task_syn(cfg):
    import signal

    fam, size, method = cfg["family"], cfg["size"], cfg["method"]
    formula, atoms, alphabet, cons = families.spec(fam, size)
    bits, lengths = families.timing_traces(fam, size, atoms, cfg["n_traces"], cfg["L"], cfg["seed"])
    gbits, glens = families.gate_traces(fam, size, atoms, cfg["L"], cfg["seed"])
    ref = families.FamilyReference(fam, size, atoms)

    def _alarm(signum, frame):
        raise TimeoutError(f"construction exceeded {BUILD_TIMEOUT_S} s")

    base = rss()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(BUILD_TIMEOUT_S)
    t0 = time.perf_counter()
    try:
        mon = build(method, formula, atoms, alphabet, cons)
    finally:
        signal.alarm(0)
    construction = time.perf_counter() - t0
    info = {"construction_s": construction, "stages": getattr(mon, "stages", {}),
            "rss_before_build": base, "rss_after_build": rss(), "storage_bytes": mon.storage_bytes(),
            "stats": mon.stats(), "import_s": IMPORT_S, "fingerprint": fingerprint()}
    # Output check (untimed): prefix and final outputs vs the family evaluator.
    chk = {}
    for name, (xb, lb) in (("timed", (bits, lengths)), ("gate", (gbits, glens))):
        bmax = len(lb) if not hasattr(mon, "feasible") else max(
            [x for x in (1, 16, 128, len(lb)) if mon.feasible(x)], default=1)
        fm = pm = n = 0
        for i in range(0, len(lb), bmax):
            x, l = xb[i:i + bmax], lb[i:i + bmax]
            exp = ref.labels(x, l)
            final, pref, _ = mon.run(x, l, "prefix")
            final2, _, _ = mon.run(x, l, "final")
            valid = np.arange(x.shape[1])[None, :] < l[:, None]
            fm += int((final != exp.final).sum()) + int((final2 != exp.final).sum())
            pm += int(((pref != exp.stopnow) & valid).sum())
            n += int(valid.sum())
        chk[name] = {"final_mismatch": fm, "stopnow_mismatch": pm, "prefixes": n}
    info["check"] = chk
    if any(v["final_mismatch"] or v["stopnow_mismatch"] for v in chk.values()):
        return {**cfg, **info, "status": "output_mismatch"}
    rows = []
    combos = [(b, m) for b in cfg["batches"] for m in ("final", "prefix")]
    order = np.random.default_rng(cfg["seed"]).permutation(len(combos))
    for i in order:
        b, mode = combos[i]
        if hasattr(mon, "feasible") and not mon.feasible(b):
            rows.append({"batch": b, "mode": mode, "status": "cap",
                         "failure_reason": f"DeepDFA step working set {mon.m.step_bytes(b)} B "
                                           f"+ 600 MB exceeds the cap"})
            continue
        xb, lb = bits[:b], lengths[:b]
        t = time.perf_counter()
        _, _, processed = mon.run(xb, lb, mode)
        first = time.perf_counter() - t
        samples, inner = measure(lambda: mon.run(xb, lb, mode), first)
        rows.append({"batch": b, "mode": mode, "status": "ok", "first_call_s": first,
                     "samples_s": samples, "inner": inner,
                     "s_per_batch": float(np.median(samples)) if samples else first,
                     "steady_measured": bool(samples),
                     "processed_cells": processed, "offered_cells": int(lb.sum())})
    return {**cfg, **info, "status": "ok", "rows": rows, "peak_rss": peak_rss()}


# ----------------------------------------------------------------- gates ----
def _lockstep(graph, bits_list, atoms):
    """Old vs vectorized (csr/ell/dense) at every cell. bits_list: list of
    (bits (b, L, |atoms|), lengths). -> dict with mismatch counts and the
    vectorized stop-now bits (per set)."""
    from src.monitors.progression.structured import _StructuredNet
    from src.monitors.progression.vectorized import BACKENDS, VectorizedStructuredNet

    old = _StructuredNet(graph, torch.device("cpu"))
    vec = {be: VectorizedStructuredNet(graph, "cpu", be) for be in BACKENDS}
    gatoms = list(graph.atoms)
    col = [atoms.index(a) if a in atoms else -1 for a in gatoms]
    mism = {be: {"state": 0, "sat": 0, "vio": 0, "last": 0} for be in BACKENDS}
    cells = 0
    vbits = []
    with torch.no_grad():
        for xb, lb in bits_list:
            B, L, _ = xb.shape
            a = np.full((L, B, len(gatoms)), -1.0, dtype=np.float32)
            for j, c in enumerate(col):
                if c >= 0:
                    a[:, :, j] = np.where(xb[:, :, c].T, 1.0, -1.0)
            a = torch.from_numpy(a)
            so = old.initial_state.unsqueeze(0).repeat(B, 1)
            sv = {be: so.clone() for be in BACKENDS}
            out = np.zeros((B, L), dtype=bool)
            for t in range(L):
                tr0 = torch.full((B, old.n_truth), -1.0)
                for key, j in old.atom_cols.items():
                    tr0[:, j] = a[t, :, gatoms.index(key)]
                r_old = old.advance(so, tr0, a[t])
                so = r_old[0]
                for be, net in vec.items():
                    r = net.advance(sv[be], None, a[t])
                    sv[be] = r[0]
                    for name, x, y in zip(("state", "sat", "vio", "last"), r_old, r):
                        if not torch.equal(x, y):
                            mism[be][name] += 1
                    if be == "csr":
                        out[:, t] = r[3].numpy()
                cells += B
            vbits.append(out)
    return mism, cells, vbits


def task_gate_syn(cfg):
    from experiments.declare_pilot.measure import build_root_local

    fam, size = cfg["family"], cfg["size"]
    formula, atoms, alphabet, cons = families.spec(fam, size)
    t0 = time.perf_counter()
    graph, _ = build_root_local(cons)
    sets = [families.timing_traces(fam, size, atoms, 128, cfg["L"], cfg["seed"]),
            families.gate_traces(fam, size, atoms, cfg["L"], cfg["seed"])]
    mism, cells, vbits = _lockstep(graph, sets, list(atoms))
    ref = families.FamilyReference(fam, size, atoms)
    pm = fm = n = 0
    for (xb, lb), out in zip(sets, vbits):
        exp = ref.labels(xb, lb)
        valid = np.arange(xb.shape[1])[None, :] < lb[:, None]
        pm += int(((out != exp.stopnow) & valid).sum())
        fm += int((out[np.arange(len(lb)), lb - 1] != exp.final).sum())
        n += int(valid.sum())
    bad = sum(v for m in mism.values() for v in m.values()) + pm + fm
    return {**cfg, "status": "ok" if bad == 0 else "gate_fail", "lockstep_mismatch_cells": mism,
            "lockstep_cells": cells, "ref_stopnow_mismatch": pm, "ref_final_mismatch": fm,
            "prefixes": n, "roots": len(graph.roots), "closure": len(graph.closure),
            "wall_s": time.perf_counter() - t0, "fingerprint": fingerprint()}


def task_gate_bpic_lockstep(cfg):
    from experiments.declare_pilot.measure import build_root_local

    lo, hi = cfg["trace_lo"], cfg["trace_hi"]
    z = np.load(CODES)
    codes, lens = z["codes"], z["lengths"]
    ids = np.arange(lo, min(hi, len(lens)))
    bits, lengths = onehot(codes[ids], lens[ids], len(BPIC_ATOMS))
    t0 = time.perf_counter()
    _, constraints = bpic_model()
    graph, _ = build_root_local(constraints)
    sets = chunks_of(bits, lengths, 128)
    mism, cells, vbits = _lockstep(graph, sets, list(BPIC_ATOMS))
    ref_stop, ref_len = spot_reference()
    pm = n = 0
    r = 0
    for (xb, lb), out in zip(sets, vbits):
        tid = ids[r:r + len(lb)]
        r += len(lb)
        valid = np.arange(xb.shape[1])[None, :] < lb[:, None]
        pm += int(((out != ref_stop[tid, : xb.shape[1]]) & valid).sum())
        n += int(valid.sum())
    bad = sum(v for m in mism.values() for v in m.values()) + pm
    return {**cfg, "status": "ok" if bad == 0 else "gate_fail", "lockstep_mismatch_cells": mism,
            "lockstep_cells": cells, "spot_stopnow_mismatch": pm, "prefixes": n,
            "wall_s": time.perf_counter() - t0, "fingerprint": fingerprint()}


def task_gate_bpic_full(cfg):
    """All BPIC prefixes: vectorized (every backend) vs Spot and vs root_old."""
    from experiments.declare_pilot.measure import build_root_local
    from src.monitors.progression.vectorized import BACKENDS, VectorizedStructuredNet

    z = np.load(CODES)
    codes, lens = z["codes"], z["lengths"]
    bits, lengths = onehot(codes, lens, len(BPIC_ATOMS))
    ref_stop, ref_len = spot_reference()
    old = np.zeros_like(ref_stop)
    seen = np.zeros(len(lens), dtype=bool)
    for f in sorted(REF.glob(f"{cfg['old_unit']}_seg*.npz")):
        s = np.load(f)
        old[s["trace_ids"]] = s["bits"]
        seen[s["trace_ids"]] = True
    t0 = time.perf_counter()
    _, constraints = bpic_model()
    graph, _ = build_root_local(constraints)
    valid = np.arange(ref_stop.shape[1])[None, :] < lens[:, None]
    res = {}
    for be in BACKENDS:
        net = VectorizedStructuredNet(graph, "cpu", be)
        out = np.zeros_like(ref_stop)
        for i in range(0, len(lens), 128):
            xb, lb = bits[i:i + 128], lengths[i:i + 128]
            L = int(lb.max())
            xb = xb[:, :L]
            a = np.where(xb, 1.0, -1.0).astype(np.float32).transpose(1, 2, 0)
            idx = [list(BPIC_ATOMS).index(x) for x in graph.atoms]
            seq = torch.from_numpy(np.ascontiguousarray(a[:, idx, :]))
            _, b = net.run(seq, torch.from_numpy(lb), True)
            out[i:i + len(lb), :L] = b.t().numpy()
        res[be] = {"vs_spot": int(((out != ref_stop) & valid).sum()),
                   "vs_root_old": int(((out != old) & valid & seen[:, None]).sum()),
                   "final_vs_spot": int((out[np.arange(len(lens)), lens - 1]
                                         != ref_stop[np.arange(len(lens)), lens - 1]).sum())}
    old_vs_spot = int(((old != ref_stop) & valid & seen[:, None]).sum())
    bad = sum(v for r in res.values() for v in r.values()) + old_vs_spot
    complete = bool(seen.all())
    return {**cfg, "status": ("ok" if bad == 0 else "gate_fail") if complete else "incomplete_reference",
            "per_backend": res, "root_old_vs_spot": old_vs_spot,
            "prefixes": int(valid.sum()), "prefixes_with_old_reference": int((valid & seen[:, None]).sum()),
            "traces": int(len(lens)), "old_reference_complete": complete,
            "wall_s": time.perf_counter() - t0, "fingerprint": fingerprint()}


def task_gate_formula(cfg):
    """P1 synthetic formulas: lockstep on the root-local graph of [formula]
    and on the full aggregate graph (non-trivial sat/vio head), and the
    vectorized stop-now bits vs the Spot table."""
    from experiments.declare_pilot.measure import build_root_local
    from monitors import DFAMonitor
    from src.monitors.progression.structured import build_factorized_progression_graph

    formula, atoms = cfg["formula"], list(cfg["atoms"])
    rng = np.random.default_rng(cfg["seed"])
    L = cfg["L"]
    sets = [(rng.integers(0, 2, size=(128, L, len(atoms))).astype(bool), np.full(128, L, dtype=np.int64)),
            (rng.random((128, L, len(atoms))) < 0.2, rng.integers(1, L + 1, size=128).astype(np.int64))]
    t0 = time.perf_counter()
    out = {}
    for kind in ("root_local", "full"):
        graph = (build_root_local([formula])[0] if kind == "root_local"
                 else build_factorized_progression_graph(formula))
        mism, cells, vbits = _lockstep(graph, sets, atoms)
        out[kind] = {"lockstep_mismatch_cells": mism, "lockstep_cells": cells,
                     "roots": len(graph.roots), "label_states": len(graph.states)}
        if kind == "root_local":
            ref = DFAMonitor(formula, atoms, "boolean")
            pm = n = 0
            for (xb, lb), o in zip(sets, vbits):
                exp = ref.labels(xb, lb)
                valid = np.arange(L)[None, :] < lb[:, None]
                pm += int(((o != exp.stopnow) & valid).sum())
                n += int(valid.sum())
            out[kind].update(spot_stopnow_mismatch=pm, prefixes=n)
    bad = sum(v for k in out.values() for m in k["lockstep_mismatch_cells"].values() for v in m.values())
    bad += out["root_local"]["spot_stopnow_mismatch"]
    return {**cfg, "status": "ok" if bad == 0 else "gate_fail", **out,
            "wall_s": time.perf_counter() - t0, "fingerprint": fingerprint()}


def task_spot_ref(cfg):
    from monitors import DFAMonitor

    formula, _ = bpic_model()
    z = np.load(CODES)
    codes, lens = z["codes"], z["lengths"]
    bits, lengths = onehot(codes, lens, len(BPIC_ATOMS))
    t0 = time.perf_counter()
    dfa = DFAMonitor(formula, BPIC_ATOMS, "onehot")
    lab = dfa.labels(bits, lengths)
    valid = np.arange(bits.shape[1])[None, :] < lengths[:, None]
    stop = lab.stopnow & valid
    atomic_save_npz(SPOT_REF, stopnow=stop, lengths=lengths)
    return {**cfg, "status": "ok", "wall_s": time.perf_counter() - t0, "traces": int(len(lengths)),
            "prefixes": int(valid.sum()), "accepted_final": int(lab.final.sum()),
            "accepted_prefixes": int(stop.sum()), "dfa_states": dfa.table.n_states,
            "spot_states": dfa.table.spot_states, "path": str(SPOT_REF),
            "fingerprint": fingerprint()}


def task_breakdown(cfg):
    """Per-cell cost split of root_vec on BPIC (H4 attribution, not a headline
    timing): eval levels, last bit, reactivation, label head; torch ops per
    cell from the profiler; the same for DFA_batch's single-gather cell."""
    from torch.profiler import ProfilerActivity, profile

    from experiments.declare_pilot.measure import build_root_local
    from src.monitors.progression.vectorized import VectorizedStructuredNet

    b, ncells = cfg["b"], cfg["cells"]
    ids, bits, lengths = bpic_traces(cfg["seed"], b)
    _, constraints = bpic_model()
    graph, _ = build_root_local(constraints)
    net = VectorizedStructuredNet(graph, "cpu", cfg.get("backend", "csr"))
    idx = [list(BPIC_ATOMS).index(x) for x in graph.atoms]
    L = bits.shape[1]
    a_all = torch.from_numpy(np.ascontiguousarray(
        np.where(bits, 1.0, -1.0).astype(np.float32).transpose(1, 2, 0)[:, idx, :]))
    parts = {"clamp": 0.0, "eval_levels": 0.0, "last": 0.0, "react": 0.0, "label": 0.0}
    state = net.initial_state.expand(net.n_roots, b)
    tp = time.perf_counter
    n = 0
    with torch.no_grad():
        for rep in range(ncells // L + 1):
            state = net.initial_state.expand(net.n_roots, b)
            for t in range(L):
                atoms = a_all[t]
                t0 = tp()
                x = torch.full((net.n_truth, b), -1.0)
                x[: net.n_clamped] = atoms.index_select(0, net.clamp_src)
                t1 = tp()
                for layer, s, e in net.eval_levels:
                    torch.maximum(x[s:e], layer(x), out=x[s:e])
                t2 = tp()
                rt = x.index_select(0, net.root_truth_idx)
                _ = ((state <= 0) | (rt > 0)).all(dim=0)
                t3 = tp()
                y = net.react(torch.cat([state, atoms], dim=0))
                nxt = y if net.react_full else state
                t4 = tp()
                W_ih, b_h, W_ho, b_o = net.label
                net._sign(torch.addmm(b_o, W_ho, net._sign(torch.addmm(b_h, W_ih, nxt))))
                t5 = tp()
                state = nxt
                for k, d in zip(parts, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4)):
                    parts[k] += d
                n += 1
                if n >= ncells:
                    break
            if n >= ncells:
                break
    per_cell = {k: v / n for k, v in parts.items()}
    st0 = net.initial_state.expand(net.n_roots, b)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        with torch.no_grad():
            s = st0
            for t in range(10):
                s, _, _, _ = net.cell(s, a_all[t % L])
    top = [e for e in prof.events() if e.cpu_parent is None]
    ops_per_cell = len(top) / 10
    # DFA_batch cell for comparison
    from methods import DFABatch

    formula, _ = bpic_model()
    d = DFABatch(formula, BPIC_ATOMS, "onehot")
    letters = torch.from_numpy(__import__("monitors").decode_letters(bits, "onehot"))
    q = torch.zeros(b, dtype=torch.int64)
    out = torch.empty((b, L), dtype=torch.bool)
    t0 = tp()
    reps = max(1, ncells // L)
    for _ in range(reps):
        for t in range(L):
            q = d.delta[q * d.nl + letters[:, t]]
            out[:, t] = d.acc[q]
    dfa_cell = (tp() - t0) / (reps * L)
    with profile(activities=[ProfilerActivity.CPU]) as prof2:
        for t in range(10):
            q = d.delta[q * d.nl + letters[:, t % L]]
            out[:, t % L] = d.acc[q]
    dfa_ops = len([e for e in prof2.events() if e.cpu_parent is None]) / 10
    return {**cfg, "status": "ok", "cells_timed": n, "root_vec_s_per_cell": per_cell,
            "root_vec_cell_total_s": sum(per_cell.values()), "root_vec_torch_ops_per_cell": ops_per_cell,
            "dfa_batch_s_per_cell": dfa_cell, "dfa_batch_torch_ops_per_cell": dfa_ops,
            "stats": net.stats(), "fingerprint": fingerprint()}


TASKS = {"bpic": task_bpic, "breakdown": task_breakdown, "syn": task_syn, "gate_syn": task_gate_syn,
         "gate_bpic_lockstep": task_gate_bpic_lockstep, "gate_bpic_full": task_gate_bpic_full,
         "gate_formula": task_gate_formula, "spot_ref": task_spot_ref}


def main():
    cfg = json.loads(sys.argv[1])
    try:
        out = TASKS[cfg["task"]](cfg)
    except Exception as exc:  # noqa: BLE001
        import traceback

        status = "cap" if isinstance(exc, (TimeoutError, MemoryError)) else "error"
        try:
            import spot_dfa

            if isinstance(exc, spot_dfa.SpotFailure):
                status = "cap"
        except ImportError:
            pass
        out = {**cfg, "status": status, "failure_reason": f"{type(exc).__name__}: {exc}"[:800],
               "traceback": traceback.format_exc()[-2000:]}
    print(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
