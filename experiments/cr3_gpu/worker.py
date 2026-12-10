"""CR3 fresh-process worker: python worker.py '<json config>'.

Tasks
- bpic_ref: Spot stop-now reference on every BPIC 2017 prefix (Spot table +
            CR2 TableLoop), saved once to cache/ref/ and reused.
- gate:     equivalence gate on one workload at a small size: (1) every CR3
            runner on CPU against the CR1/CR2 adapter it restates, every cell;
            (2) every runner on every device and arm against the reference;
            (3) root_vec on CUDA (eager and CUDA graphs) against root_vec on CPU,
            every cell including padding; (4) DeepDFA tensors loaded by
            scatter == tensors written by the released initFromDfa.
- build:    one timed construction (workload, group, rep) on CPU with CUDA
            hidden, as CR2 (Spot 2.16.3 table, local tables, CR1 DeepDFA
            adapter, CR1 RootVec), under the driver's 2.5 GiB RSS cap and a
            900 s alarm. Rep 0 saves the artifact to cache/art/<workload>/.
- timing:   one unit (workload, method, device, arm, threads, rep): load the
            artifact, build the runner on the device (timed), then one cell per
            batch size b: warm/capture pass, end-to-end first + steady
            replays, on-device first + steady replays, output checks
            (untimed). Each cell is appended to raw/timing.jsonl (flush +
            fsync) as soon as it finishes.

The last stdout line is a JSON result.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import signal
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_cr3 as C  # noqa: E402  (paths, protocol)

CFG = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
T_IMPORT0 = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(int(CFG.get("threads", 1)))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import families_cr2 as fam2  # noqa: E402
import methods_cr2 as m2  # noqa: E402
import spot_dfa  # noqa: E402  (experiments/crisp)
from monitors import letters_of  # noqa: E402

import runners as R  # noqa: E402

# Same construction limits as CR2: 900 s, Spot child with only a machine
# safety net on its address space (the RSS watchdog is the memory criterion).
spot_dfa.run_spot.__defaults__ = (C.BUILD_TIMEOUT_S, C.TOOL_AS_SAFETY)
IMPORT_S = time.perf_counter() - T_IMPORT0

MODELS = C.REPO / "results/winkler_pm/models_i0.75__s0.8.json"
MODEL_ID = "bpic2017_loan__i0.75__s0.8"
BPIC_ATOMS = tuple(f"a{i}" for i in range(9))
CODES = C.REPO / "data/crisp/bpic2017_codes.npz"
BPIC_REF = "bpic_stopnow.npz"
# sha256 of the frozen arrays (data/crisp/bpic2017_codes.npz used by WS-A, CR1)
CODES_SHA = "53223f73d1ff005b2a038af585e3ff28317c7f7728d9446c72f21870e4667ef3"
LENGTHS_SHA = "efd7b5561a1cecdbc51a7652cd0d13036b4fe323e075b895bd3b20f3e4409fc3"


class CellTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise CellTimeout("alarm")


def rss() -> int:
    for row in Path("/proc/self/status").read_text().splitlines():
        if row.startswith("VmRSS:"):
            return int(row.split()[1]) * 1024
    return 0


def peak_rss() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


# --------------------------------------------------------------- workloads --
def spec(wl):
    """-> (formula, atoms, alphabet, constraints, L or None)."""
    fam, size = C.split(wl)
    if fam == "bpic":
        m = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
        return m["formula"], BPIC_ATOMS, "onehot", [c for _, c in m["constraints"]], None
    return fam2.spec(fam, size)


def single_formula(formula, cons):
    return len(cons) == 1 and cons[0] == formula


def bpic_codes():
    z = np.load(CODES)
    codes, lens = z["codes"], z["lengths"]
    assert len(lens) == C.BPIC_CASES
    assert hashlib.sha256(codes.tobytes()).hexdigest() == CODES_SHA, "BPIC codes differ from the frozen ones"
    assert hashlib.sha256(lens.tobytes()).hexdigest() == LENGTHS_SHA, "BPIC lengths differ from the frozen ones"
    return codes, lens


def onehot(codes, lens, n):
    """CR1 worker.onehot (frozen WS-A projection)."""
    Lmax = int(lens.max())
    c = codes[:, :Lmax]
    bits = np.zeros((c.shape[0], Lmax, n), dtype=bool)
    rows, cols = np.nonzero((c >= 0) & (c < n))
    bits[rows, cols, c[rows, cols]] = True
    return bits, lens.astype(np.int64)


def bpic_traces(seed, K):
    """CR1/WS-A frozen selection: seeded permutation of the cases, first K."""
    codes, lens = bpic_codes()
    ids = np.random.default_rng(seed).permutation(len(lens))[:K]
    bits, lengths = onehot(codes[ids], lens[ids], len(BPIC_ATOMS))
    return ids, bits, lengths


def traces_and_ref(wl, seed, N):
    """-> bits, lengths, ref_stopnow (N, Lmax) bool, ref_final (N,) bool, ref_s."""
    t = time.perf_counter()
    if wl == "bpic":
        ids, bits, lengths = bpic_traces(seed, N)
        z = np.load(C.ref_dir() / BPIC_REF)
        return bits, lengths, z["stopnow"][ids], z["final"][ids], time.perf_counter() - t
    fam, size = C.split(wl)
    formula, atoms, alphabet, cons, L = spec(wl)
    bits, lengths = fam2.timing_traces(fam, size, atoms, C.N_TOTAL, L, seed)
    path = C.ref_dir() / f"{wl}_s{seed}_n{C.N_TOTAL}.npz"
    if path.exists():
        z = np.load(path)
        stop, final = z["stopnow"], z["final"]
    else:
        lab = fam2.reference(fam, size, formula, atoms).labels(bits, lengths)
        stop, final = np.asarray(lab.stopnow, dtype=bool), np.asarray(lab.final, dtype=bool)
        C.atomic_save_npz(path, stopnow=stop, final=final)
    return bits[:N], lengths[:N], stop[:N], final[:N], time.perf_counter() - t


def batches_of(bits, lengths, b):
    """Batches of b traces in order, padding trimmed to each batch's maximum
    length (CR1 chunks_of; synthetic traces all have length L)."""
    out = []
    for i in range(0, len(lengths), b):
        lb = lengths[i:i + b]
        out.append((bits[i:i + b, : int(lb.max())], lb))
    return out


def compare(outs, batches, ref_stop, ref_final):
    fm = pm = n = 0
    i = 0
    for (xb, lb), (final, pref) in zip(batches, outs):
        k, Lb = len(lb), xb.shape[1]
        valid = np.arange(Lb)[None, :] < lb[:, None]
        fm += int((np.asarray(final, dtype=bool) != ref_final[i:i + k]).sum())
        pm += int(((np.asarray(pref)[:, :Lb] != ref_stop[i:i + k, :Lb]) & valid).sum())
        n += int(valid.sum())
        i += k
    return {"final_mismatch": fm, "stopnow_mismatch": pm, "prefixes": n}


def bad(chk):
    return bool(chk["final_mismatch"] or chk["stopnow_mismatch"])


# --------------------------------------------------------------- artifacts --
def art_path(wl, group):
    return C.artifact_dir(wl) / f"{group}.pkl"


def save_art(path, obj):
    data = pickle.dumps(obj, protocol=5)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return {"path": str(path.relative_to(C.OUT)), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def load_art(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def artifact_for(wl, method):
    """(path, group) of the artifact a method's runner is built from. For a
    one-formula workload the local automaton is the global table (same Spot
    call on the same formula)."""
    g = C.GROUP_OF[method]
    if g == "local" and not art_path(wl, "local").exists():
        formula, _, _, cons, _ = spec(wl)
        if single_formula(formula, cons):
            g = "global"
    return art_path(wl, g), g


def make_runner(method, art, wl, device):
    formula, atoms, alphabet, cons, _ = spec(wl)
    if method == "DFA":
        return R.PyLoopRunner(art, alphabet)
    if method == "DFA_batch":
        return R.TableRunner(art, alphabet, device)
    if method == "local_batch":
        return R.LocalRunner(art if isinstance(art, list) else [art], alphabet, device)
    if method == "DeepDFA":
        return R.DeepDFARunner(art, alphabet, device)
    if method == "root_vec":
        graph, _ = art
        return R.NetRunner(graph, atoms, device)
    raise ValueError(method)


# -------------------------------------------------------------------- tasks --
def task_bpic_ref(cfg):
    path = C.ref_dir() / BPIC_REF
    formula, atoms, alphabet, cons, _ = spec("bpic")
    table = spot_dfa.build_table(formula, letters_of(atoms, alphabet))
    codes, lens = bpic_codes()
    bits, lengths = onehot(codes, lens, len(BPIC_ATOMS))
    t = time.perf_counter()
    final, pref, _ = m2.TableLoop(table, alphabet).run(bits, lengths, "prefix")
    run_s = time.perf_counter() - t
    final = np.asarray(final, dtype=bool)
    C.atomic_save_npz(path, stopnow=pref, final=final, lengths=lengths)
    valid = np.arange(pref.shape[1])[None, :] < lengths[:, None]
    return {**cfg, "status": "ok", "prefixes": int(lengths.sum()), "traces": int(len(lengths)),
            "dfa_states": table.n_states, "replay_s": run_s,
            "stopnow_valid_sha256": hashlib.sha256(np.packbits(pref[valid]).tobytes()).hexdigest(),
            "final_true": int(final.sum()), "fingerprint": C.fingerprint("cpu")}


def task_build(cfg):
    wl, group, rep = cfg["workload"], cfg["group"], cfg["rep"]
    formula, atoms, alphabet, cons, L = spec(wl)
    letters = letters_of(atoms, alphabet)
    base = rss()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(C.BUILD_TIMEOUT_S)
    t0 = time.perf_counter()
    stages, stats = {}, {}
    try:
        if group == "global":
            table = spot_dfa.build_table(formula, letters)
            shared = time.perf_counter() - t0
            init = {"DFA": m2.TableLoop(table, alphabet).init_s,
                    "DFA_batch": m2.TableGather(table, alphabet).init_s}
            if single_formula(formula, cons):
                init["local_batch"] = m2.LocalGather([table], alphabet).init_s
            art = table
            stages.update(table.stages)
            stats.update(dfa_states=table.n_states, spot_states=table.spot_states,
                         letters=table.n_letters, table_bytes=table.table_bytes())
        elif group == "local":
            tables = [spot_dfa.build_table(c, letters) for c in cons]
            shared = time.perf_counter() - t0
            init = {"local_batch": m2.LocalGather(tables, alphabet).init_s}
            art = tables
            for k in ("spot", "hoa_parse", "split_minimize", "flags"):
                stages[k] = sum(tb.stages.get(k, 0.0) for tb in tables)
            stats.update(automata=len(tables), local_states_total=int(sum(tb.n_states for tb in tables)),
                         local_states_max=int(max(tb.n_states for tb in tables)))
        elif group == "deepdfa":
            from methods import DeepDFA  # CR1 adapter: Spot table + released initFromDfa (CPU)

            m = DeepDFA(formula, atoms, alphabet, cons)
            shared = time.perf_counter() - t0
            init = {"DeepDFA": 0.0}
            art = m.table
            stages.update(m.stages)
            stats.update(m.stats())
        elif group == "root_vec":
            from methods import RootVec  # CR1 adapter: progression graph + vectorized net (CPU)

            m = RootVec(formula, atoms, alphabet, cons)
            shared = time.perf_counter() - t0
            init = {"root_vec": 0.0}
            art = (m.graph, m.max_rel)
            stages.update(m.stages)
            stats.update(m.stats())
            stats["storage_bytes"] = m.storage_bytes()
        else:
            raise ValueError(group)
    except CellTimeout:
        return {**cfg, "status": "cap", "failure_reason": f"construction exceeded {C.BUILD_TIMEOUT_S} s",
                "fingerprint": C.fingerprint("cpu")}
    except (MemoryError, spot_dfa.SpotFailure, RuntimeError) as exc:
        msg = str(exc)
        mem = isinstance(exc, MemoryError) or any(s in msg for s in ("alloc", "memory", "Memory"))
        if not mem:
            raise
        return {**cfg, "status": "cap", "failure_reason": f"{type(exc).__name__}: {msg[:300]}",
                "fingerprint": C.fingerprint("cpu")}
    finally:
        signal.alarm(0)
    build_s = time.perf_counter() - t0
    path = art_path(wl, group)
    saved = None
    if rep == 0 or not path.exists():
        t = time.perf_counter()
        saved = save_art(path, art)
        saved["save_s"] = time.perf_counter() - t
    return {**cfg, "status": "ok", "construction_s": {k: shared + v for k, v in init.items()},
            "shared_construction_s": shared, "init_s": init, "build_s": build_s, "stages": stages,
            "stats": stats, "artifact": saved, "single_formula": single_formula(formula, cons),
            "n_constraints": len(cons), "rss_before_build": base, "rss_after_build": rss(),
            "peak_rss": peak_rss(), "import_s": IMPORT_S, "fingerprint": C.fingerprint("cpu")}


# ------------------------------------------------------------------- timing --
def timed(call, sync, first_call=None):
    """First call, then the frozen WS-A steady-state rule (CR1 ``measure``).
    ``call`` synchronises the device before returning. ``first_call`` (same
    work, also keeps the outputs for the untimed check) replaces the first."""
    sync()
    w0, s0 = time.time(), time.perf_counter()
    (first_call or call)()
    first = time.perf_counter() - s0
    drift = (time.time() - w0) - first
    samples, inner = C.measure(call, first)
    steady = float(np.median(samples)) if samples else None
    return {"first_s": first, "first_clock_drift_s": drift, "samples_s": samples, "inner": inner,
            "steady_s": steady, "steady_measured": bool(samples)}


def time_cell(ex, runner, bits, lengths, ref_stop, ref_final, b, sync, cuda):
    N = C.n_traces(b)
    bl = batches_of(bits[:N], lengths[:N], b)
    rec = {"n_traces": N, "n_batches": len(bl), "n_shapes": len({x.shape for x, _ in bl}),
           "offered_cells": int(lengths[:N].sum()),
           "processed_cells": int(sum(len(lb) * x.shape[1] for x, lb in bl))}
    rec["padding_ratio"] = rec["processed_cells"] / rec["offered_cells"]
    if isinstance(runner, R.DeepDFARunner):
        rec["deepdfa_step_bytes"] = runner.step_bytes(b)
        if not runner.feasible(b):
            where = "90% of the device memory" if cuda else "the 2.5 GiB cap (+600 MB, CR1 rule)"
            return {**rec, "status": "cap", "failure_reason": f"DeepDFA step working set exceeds {where}"}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    # warm-up pass (eager) / capture pass (graphs): one call per distinct
    # input shape, untimed
    cap0 = ex.capture_s
    t = time.perf_counter()
    if ex.has_device_path:
        dev_in = [ex.to_device(x, lb) for x, lb in bl]
        sync()
        seen = set()
        for d in dev_in:
            key = tuple(tuple(z.shape) for z in d)
            if key not in seen:
                seen.add(key)
                ex.dev(*d)
        sync()
    else:
        dev_in = None
        ex.e2e(*bl[0])
    rec["warm_s"] = time.perf_counter() - t
    rec["capture_s"] = ex.capture_s - cap0
    rec["graphs"] = len(ex.graph.graphs) if ex.graph is not None else 0

    def e2e():
        for x, lb in bl:
            ex.e2e(x, lb)
        sync()

    first_outs = []

    def e2e_first():  # the first timed replay keeps its outputs for the check
        for x, lb in bl:
            first_outs.append(ex.e2e(x, lb))
        sync()

    rec["e2e"] = timed(e2e, sync, e2e_first)
    rec["e2e"]["per_trace_s"] = (rec["e2e"]["steady_s"] or rec["e2e"]["first_s"]) / N
    chk = {"e2e": compare(first_outs, bl, ref_stop, ref_final)}  # untimed comparison
    first_outs.clear()
    if dev_in is not None and rec["e2e"]["first_s"] > C.ONDEVICE_SKIP_E2E_FIRST_S:
        rec["ondevice_skipped"] = f"end-to-end first replay > {C.ONDEVICE_SKIP_E2E_FIRST_S} s (slow-cell rule)"
    elif dev_in is not None:
        def ondev():
            for d in dev_in:
                ex.dev(*d)
            sync()

        rec["ondevice"] = timed(ondev, sync)
        rec["ondevice"]["per_trace_s"] = (rec["ondevice"]["steady_s"] or rec["ondevice"]["first_s"]) / N
        if rec["ondevice"]["first_s"] <= C.ONDEVICE_CHECK_MAX_S:
            chk["ondevice"] = compare([runner.decode(ex.dev(*d)) for d in dev_in], bl, ref_stop, ref_final)
        else:
            rec["ondevice_check_skipped"] = f"on-device first replay > {C.ONDEVICE_CHECK_MAX_S} s (slow-cell rule)"
    rec["check"] = chk
    if cuda:
        rec["peak_device_mem"] = int(torch.cuda.max_memory_allocated())
    rec["status"] = "output_mismatch" if any(bad(v) for v in chk.values()) else "ok"
    return rec


def task_timing(cfg):
    dev, arm, method, wl = cfg["device"], cfg["arm"], cfg["method"], cfg["workload"]
    cuda = dev == "cuda"
    sync = R.sync_for(dev)
    info = {"import_s": IMPORT_S}
    if cuda:
        if not torch.cuda.is_available():
            return {**cfg, "status": "error", "failure_reason": "CUDA not available"}
        t = time.perf_counter()
        torch.cuda.init()
        torch.zeros(1, device="cuda")
        torch.cuda.synchronize()
        info["cuda_init_s"] = time.perf_counter() - t
        info["device_name"] = torch.cuda.get_device_name(0)
        info["device_total_mem"] = torch.cuda.get_device_properties(0).total_memory
        info["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
    fp = C.fingerprint(dev, cfg["threads"])
    path, agroup = artifact_for(wl, method)
    if not path.exists():
        return {**cfg, "status": "error", "failure_reason": f"artifact missing: {path}"}
    t = time.perf_counter()
    art = load_art(path)
    info["artifact_load_s"] = time.perf_counter() - t
    info["artifact_group"] = agroup
    sync()
    t = time.perf_counter()
    runner = make_runner(method, art, wl, dev)
    sync()
    info["device_init_s"] = time.perf_counter() - t
    if hasattr(runner, "storage_bytes"):
        info["storage_bytes"] = runner.storage_bytes()
    ex = R.Exec(runner, arm)
    Nmax = max(C.n_traces(b) for b in cfg["batches"])
    bits, lengths, ref_stop, ref_final, ref_s = traces_and_ref(wl, cfg["seed"], Nmax)
    info["traces_ref_s"] = ref_s
    out_path = C.OUT / "raw" / "timing.jsonl"
    cells, stop_reason = [], None
    signal.signal(signal.SIGALRM, _alarm)
    for b in sorted(cfg["batches"]):
        base = {k: cfg[k] for k in ("workload", "method", "device", "arm", "threads", "threads_label",
                                    "rep", "seed", "unit_id")}
        base.update(task="cell", b=b, cell_id=cfg["cell_ids"][str(b)], group=C.GROUP_OF[method],
                    family=C.split(wl)[0], size=C.split(wl)[1])
        t0, la0 = time.time(), list(os.getloadavg())
        fatal = False
        if stop_reason:
            row = {**base, "status": "not_run", "failure_reason": stop_reason}
        else:
            signal.alarm(C.CELL_TIMEOUT_S)
            try:
                row = {**base, **time_cell(ex, runner, bits, lengths, ref_stop, ref_final, b, sync, cuda)}
                if row["status"] == "cap":
                    stop_reason = f"not run: b={b} capped in this unit ({row['failure_reason']})"
            except CellTimeout:
                row = {**base, "status": "timeout", "failure_reason": f"cell exceeded {C.CELL_TIMEOUT_S} s"}
            except R.CaptureError as exc:
                row = {**base, "status": "capture_error", "failure_reason": str(exc)[:600]}
                stop_reason = "not run: CUDA graph capture failed in this unit"
            except torch.cuda.OutOfMemoryError as exc:
                row = {**base, "status": "cap", "failure_reason": f"CUDA OOM: {str(exc)[:300]}"}
                stop_reason = f"not run: b={b} ran out of device memory in this unit"
                torch.cuda.empty_cache()
            except MemoryError as exc:
                row = {**base, "status": "cap", "failure_reason": f"MemoryError: {exc}"}
                stop_reason = f"not run: b={b} ran out of host memory in this unit"
            except Exception as exc:  # a bug, not a result: record and stop
                row = {**base, "status": "error", "failure_reason": f"{type(exc).__name__}: {exc}"[:600],
                       "traceback": traceback.format_exc()[-3000:]}
                fatal = True
            finally:
                signal.alarm(0)
        row.update(info)
        row.update(fingerprint=fp, cfg_hash=C.cfg_hash({**base, "batches": None}), started_utc=C.utc(t0),
                   finished_utc=C.utc(), loadavg_start=la0, loadavg_end=list(os.getloadavg()),
                   rss=rss(), peak_rss=peak_rss())
        C.append_record(out_path, row)
        cells.append({"b": b, "status": row["status"]})
        if row["status"] in ("output_mismatch",) or fatal:
            return {**cfg, "status": row["status"], "cells": cells, "failure_reason": row.get("failure_reason")}
    return {**cfg, "status": "ok", "cells": cells, **info, "peak_rss": peak_rss()}


# --------------------------------------------------------------------- gate --
def task_gate(cfg):
    wl = cfg["workload"]
    use_cuda = bool(cfg.get("cuda"))
    if use_cuda and not torch.cuda.is_available():
        return {**cfg, "status": "gate_fail", "failure_reason": "CUDA requested but not available"}
    formula, atoms, alphabet, cons, L = spec(wl)
    fam, size = C.split(wl)
    letters = letters_of(atoms, alphabet)
    if wl == "bpic":
        ids, bits, lengths = bpic_traces(C.SEEDS[0], C.GATE_BPIC_TRACES)
        z = np.load(C.ref_dir() / BPIC_REF)
        sets = [("bpic", bits, lengths, z["stopnow"][ids], z["final"][ids])]
        bs = (128, len(lengths))
    else:
        ref = fam2.reference(fam, size, formula, atoms)
        tb, tl = fam2.timing_traces(fam, size, atoms, C.N_MIN, L, C.SEEDS[0])
        gb, gl = fam2.gate_traces(fam, size, atoms, L, C.SEEDS[0])
        sets = []
        for name, x, lb in (("timing", tb, tl), ("gate", gb, gl)):
            lab = ref.labels(x, lb)
            sets.append((name, x, lb, np.asarray(lab.stopnow, dtype=bool), np.asarray(lab.final, dtype=bool)))
        bs = (16, max(len(s[2]) for s in sets))
    table = spot_dfa.build_table(formula, letters)
    tables = [table] if single_formula(formula, cons) else [spot_dfa.build_table(c, letters) for c in cons]
    from methods import RootVec

    rv = RootVec(formula, atoms, alphabet, cons)  # CR1 adapter (CPU)
    has_deepdfa = wl == "bpic" or size <= C.DEEPDFA_MAX[fam]
    res = {"fidelity_cpu": {}, "reference": {}, "cuda_vs_cpu_root_vec": {}, "deepdfa_loader": {},
           "capture_errors": []}
    ok = True

    # (4) DeepDFA loader identity and exactness
    DA = R.deepautoma()
    if has_deepdfa:
        rel = R.deepdfa_released(table, "cpu")
        tp, fm = R.deepdfa_tensors(table)
        same = bool(torch.equal(rel.trans_prob.detach().cpu(), tp)) and \
            bool(torch.equal(rel.fin_matrix.detach().cpu(), fm))
        res["deepdfa_loader"] = {"identical": same, "released_module_device": str(DA.device)}
        ok &= same

    def runners_on(device):
        out = {"DFA_batch": R.TableRunner(table, alphabet, device),
               "local_batch": R.LocalRunner(tables, alphabet, device),
               "root_vec": R.NetRunner(rv.graph, atoms, device)}
        if has_deepdfa:
            out["DeepDFA"] = R.DeepDFARunner(table, alphabet, device)
        return out

    # (1) CR3 runners on CPU vs the CR1/CR2 adapters they restate (every cell)
    adapters = {"DFA_batch": m2.TableGather(table, alphabet), "local_batch": m2.LocalGather(tables, alphabet),
                "root_vec": rv}
    if has_deepdfa:
        if str(DA.device) == "cpu":
            from methods import DeepDFA

            adapters["DeepDFA"] = DeepDFA(formula, atoms, alphabet, cons)  # CR1 adapter, released init
        else:  # released module bound to CUDA here: released construction + CR3 loop on CPU
            adapters["DeepDFA"] = None
    cpu_runners = runners_on("cpu")
    for name, run in cpu_runners.items():
        mism = 0
        n = 0
        ad = adapters.get(name)
        if ad is None:
            res["fidelity_cpu"][name] = {"skipped": "released DeepDFA module is bound to CUDA in this process; "
                                                    "loader identity (4) and reference (2) checks apply"}
            continue
        for sname, x, lb, _, _ in sets:
            for b in bs:
                for xb, lbb in batches_of(x, lb, b):
                    f1, p1, _ = ad.run(xb, lbb, "prefix")
                    f2, p2 = R.Exec(run, "eager").e2e(xb, lbb)
                    mism += int((np.asarray(f1, dtype=bool) != f2).sum()) + int((np.asarray(p1) != p2).sum())
                    n += p2.size
        res["fidelity_cpu"][name] = {"cells": n, "mismatch": mism}
        ok &= mism == 0
    py = R.Exec(R.PyLoopRunner(table, alphabet), "eager")
    res["reference"]["DFA|cpu|eager"] = _ref_check(py, sets, bs, device_path=False)
    ok &= not res["reference"]["DFA|cpu|eager"]["bad"]

    # (2) every runner / device / arm vs the reference; (3) root_vec CUDA vs CPU
    configs = [("cpu", "eager")] + ([("cuda", "eager"), ("cuda", "cudagraphs")] if use_cuda else [])
    net_bits = {}
    poisoned = None
    for device, arm in configs:
        rs = cpu_runners if device == "cpu" else runners_on(device)
        for name, run in rs.items():
            key = f"{name}|{device}|{arm}"
            if poisoned:
                res["reference"][key] = {"untested": f"after capture error in {poisoned}"}
                continue
            try:
                ex = R.Exec(run, arm)
                res["reference"][key] = _ref_check(ex, sets, bs, device_path=True)
                ok &= not res["reference"][key]["bad"]
                if name == "root_vec":
                    net_bits[(device, arm)] = _all_bits(ex, sets, bs)
            except R.CaptureError as exc:
                res["capture_errors"].append({"config": key, "error": str(exc)[:600]})
                res["reference"][key] = {"capture_error": str(exc)[:600]}
                poisoned = key
    if use_cuda:
        cpu_bits = net_bits[("cpu", "eager")]
        for k, v in net_bits.items():
            if k == ("cpu", "eager"):
                continue
            mism = sum(int((a != c).sum()) for a, c in zip(v, cpu_bits))
            res["cuda_vs_cpu_root_vec"]["|".join(k)] = {"cells_compared": int(sum(a.size for a in v)),
                                                        "mismatch": mism, "padding_included": True}
            ok &= mism == 0
    if has_deepdfa:
        res["deepdfa_exact"] = {}
        for device in ["cpu"] + (["cuda"] if use_cuda else []):
            r = R.DeepDFARunner(table, alphabet, device)
            from common import DEEPDFA_TEMP

            with torch.no_grad():
                tp = DA.sftmx_with_temp(r.model.trans_prob, DEEPDFA_TEMP)
                fmx = DA.sftmx_with_temp(r.model.fin_matrix, DEEPDFA_TEMP)
                ex_ok = bool(((tp == 0) | (tp == 1)).all()) and bool(((fmx == 0) | (fmx == 1)).all())
            res["deepdfa_exact"][device] = ex_ok
            ok &= ex_ok
    return {**cfg, "status": "ok" if ok else "gate_fail", **res, "batches_checked": list(bs),
            "sets": [(s[0], int(len(s[2])), int(s[2].sum())) for s in sets],
            "fingerprint": C.fingerprint("cuda" if use_cuda else "cpu"),
            "device_name": torch.cuda.get_device_name(0) if use_cuda else None}


def _ref_check(ex, sets, bs, device_path):
    tot = {"final_mismatch": 0, "stopnow_mismatch": 0, "prefixes": 0}
    for _, x, lb, rs, rf in sets:
        for b in bs:
            bl = batches_of(x, lb, b)
            outs = [ex.e2e(xb, lbb) for xb, lbb in bl]
            c = compare(outs, bl, rs, rf)
            if device_path and ex.has_device_path:
                outs2 = [ex.r.decode(ex.dev(*ex.to_device(xb, lbb))) for xb, lbb in bl]
                c2 = compare(outs2, bl, rs, rf)
                for k in tot:
                    tot[k] += c2[k]
            for k in tot:
                tot[k] += c[k]
    return {**tot, "bad": bad(tot)}


def _all_bits(ex, sets, bs):
    out = []
    for _, x, lb, _, _ in sets:
        for b in bs:
            for xb, lbb in batches_of(x, lb, b):
                f, p = ex.e2e(xb, lbb)
                out += [np.asarray(f, dtype=bool).copy(), np.asarray(p).copy()]
    return out


TASKS = {"bpic_ref": task_bpic_ref, "gate": task_gate, "build": task_build, "timing": task_timing}


def main():
    cfg = CFG
    try:
        res = TASKS[cfg["task"]](cfg)
    except Exception as exc:  # noqa: BLE001
        res = {**cfg, "status": "error", "failure_reason": f"{type(exc).__name__}: {exc}"[:800],
               "traceback": traceback.format_exc()[-3000:]}
    res.setdefault("peak_rss", peak_rss())
    print(C.json_line(res), flush=True)


if __name__ == "__main__":
    main()
