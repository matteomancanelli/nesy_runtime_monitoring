"""CR1 driver: resumable grids, one fresh pinned worker per unit.

    python experiments/cr1_vectorized/driver.py run [--phases gate bpic syn ablation]
    python experiments/cr1_vectorized/driver.py status
    python experiments/cr1_vectorized/driver.py plan            # list units, no run

Units run strictly one at a time, each in a fresh process pinned with
``taskset -c CORE`` and one thread, under a process-tree RSS watchdog. Every
finished unit appends one record (flush + fsync) to
results/cr1_vectorized/raw/<phase>.jsonl; recorded units are skipped on restart.
A timing record whose fingerprint (code hash, versions, threads, affinity,
device, CPU) differs from the current one is re-run and the discrepancy is
logged in raw/discrepancies.jsonl. A unit during which the wall clock and the
monotonic clock diverge by more than 5 s (suspend/resume of Windows/WSL) is
re-run once and flagged. Heartbeat: a line in driver.log every 60 s and
heartbeat.json (atomic). If any gate unit fails, the driver stops.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_cr1 import (  # noqa: E402
    BATCHES, BPIC_CASES, CORE, HERE, K_GRID, L_SYN, MEM_CAP, OUT, PYTHON, REPO, SEEDS, SYN_TRACES,
    THREAD_ENV, append_record, atomic_write_text, cfg_hash, manifest, read_records, same_env, utc,
)

PHASES = ("gate", "bpic", "syn", "ablation")
TIMED = ("bpic", "syn", "ablation")  # clock-drift reruns
CHECKED = ("gate",) + TIMED  # fingerprint-checked on restart
HEARTBEAT_S = 60
OLD_REF_UNIT = "bpic|root_old|b128|K31509|prefix|r0"

# P1 synthetic formulas (same list as experiments/crisp/run.py SYN).
SYN_FORMULAS = [
    ("nested_next_control", "X X a", ("a",)),
    ("ijcnn_balanced_n4", "F(((a & b) | ((a & c) | (a & d))))", ("a", "b", "c", "d")),
    ("eventual_next_alias", "F (a & X b)", ("a", "b")),
    ("next_offset_alias", "(X a) & X (X a)", ("a",)),
    ("globally_next_alias", "G X a", ("a",)),
    ("until_next_alias", "a U (b & X c)", ("a", "b", "c")),
    ("response", "G(a -> F b)", ("a", "b")),
]
GATE_SIZES = {"resp": list(range(2, 33, 2)), "delayG": list(range(1, 33)), "delayF": list(range(1, 12))}
SYN_SIZES = {
    "resp": [2, 4, 6, 8, 10, 16, 24, 32],
    "delayG": [1, 4, 8, 12, 16, 20, 21, 24, 28, 32],
    "delayF": [1, 2, 4, 6, 8, 10, 11, 12, 13, 14],
}
SYN_METHODS = ("DFA", "DFA_batch", "DeepDFA", "root_old", "root_vec")
BPIC_METHODS = ("DFA", "DFA_batch", "DeepDFA", "root_vec")

# root_old (the "before") on BPIC: explicit cells; everything else is recorded
# as not run with the estimate. The frozen driver records every cell's bit in
# both modes, so final mode is timed only where it is cheap.
ROOT_OLD_CELLS = (
    [(b, 1, m, r) for b in BATCHES for m in ("final", "prefix") for r in range(5)]
    + [(b, 100, m, 0) for b in BATCHES for m in ("final", "prefix")]
    + [(b, 1000, "prefix", 0) for b in BATCHES]
    + [(128, 10000, "prefix", 0)]
)


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


# ----------------------------------------------------------------- units ----
def uid(*parts) -> str:
    return "|".join(str(p) for p in parts)


def bpic_cell(method, b, K, mode, rep, **extra):
    return {"task": "bpic", "unit_id": uid("bpic", method, f"b{b}", f"K{K}", mode, f"r{rep}"),
            "method": method, "b": b, "K": K, "mode": mode, "rep": rep, "seed": SEEDS[rep], **extra}


def units_gate():
    yield {"task": "gate_tests", "unit_id": "gate_tests"}
    yield {"task": "spot_ref", "unit_id": "spot_ref"}
    for fid, f, atoms in SYN_FORMULAS:
        yield {"task": "gate_formula", "unit_id": uid("gate_formula", fid), "formula_id": fid,
               "formula": f, "atoms": list(atoms), "L": L_SYN, "seed": SEEDS[0]}
    for fam, sizes in GATE_SIZES.items():
        for s in sizes:
            yield {"task": "gate_syn", "unit_id": uid("gate_syn", fam, s), "family": fam, "size": s,
                   "L": L_SYN, "seed": SEEDS[0]}
    for lo in (0, 1024):
        yield {"task": "gate_bpic_lockstep", "unit_id": uid("gate_bpic_lockstep", lo),
               "trace_lo": lo, "trace_hi": lo + 1024}


def units_bpic():
    import random

    # The root_old reference run first (it provides the full-log gate), then the gate.
    yield bpic_cell("root_old", 128, BPIC_CASES, "prefix", 0, save_bits=True)
    yield {"task": "gate_bpic_full", "unit_id": "gate_bpic_full", "old_unit": OLD_REF_UNIT}
    cells = []
    for m in BPIC_METHODS:
        for b in BATCHES:
            for K in K_GRID:
                for mode in ("final", "prefix"):
                    for rep in range(5 if K <= 1000 else 3):
                        cells.append(bpic_cell(m, b, K, mode, rep))
    for b, K, mode, rep in ROOT_OLD_CELLS:
        cells.append(bpic_cell("root_old", b, K, mode, rep))
    for b in BATCHES:
        for K in K_GRID:
            for mode in ("final", "prefix"):
                c = bpic_cell("root_old", b, K, mode, 0)
                if (b, K, mode, 0) not in ROOT_OLD_CELLS and c["unit_id"] != OLD_REF_UNIT:
                    c["not_run"] = (f"not run: root_old estimate {estimate(c) / 3600:.1f} h "
                                    f"(explicit cell list in the protocol)")
                    cells.append(c)
    random.Random(0).shuffle(cells)  # interleave methods over the night
    yield from cells


def units_syn():
    for fam, sizes in SYN_SIZES.items():
        for s in sizes:
            for m in SYN_METHODS:
                for rep in range(5):
                    yield {"task": "syn", "unit_id": uid("syn", fam, s, m, f"r{rep}"), "family": fam,
                           "size": s, "method": m, "rep": rep, "seed": SEEDS[rep], "L": L_SYN,
                           "n_traces": SYN_TRACES, "batches": list(BATCHES)}


def units_ablation():
    for b in BATCHES:
        for rep in range(3):
            yield {"task": "breakdown", "unit_id": uid("breakdown", f"b{b}", f"r{rep}"), "b": b,
                   "cells": 2000, "rep": rep, "seed": SEEDS[rep]}
    for m in ("root_vec_ell", "root_vec_dense"):
        for b in BATCHES:
            for rep in range(3):
                yield bpic_cell(m, b, 1000, "prefix", rep)


UNITS = {"gate": units_gate, "bpic": units_bpic, "syn": units_syn, "ablation": units_ablation}


# -------------------------------------------------------------- estimates ---
PER_TRACE = {  # s per BPIC trace in the first replay (pilot, 2026-12-08)
    "root_old": {1: 2.0, 16: 0.35, 128: 0.30},
    "root_vec": {1: 0.018, 16: 0.003, 128: 0.0022},
    "root_vec_ell": {1: 0.032, 16: 0.006, 128: 0.004},
    "root_vec_dense": {1: 0.05, 16: 0.02, 128: 0.012},
    "DeepDFA": {1: 0.0017, 16: 0.0003, 128: 0.00006},
    "DFA": {1: 1e-5, 16: 1e-5, 128: 1e-5},
    "DFA_batch": {1: 6e-4, 16: 8e-5, 128: 1.5e-5},
}
CONSTRUCTION = {"root_old": 10, "root_vec": 10, "root_vec_ell": 10, "root_vec_dense": 10}


def estimate(cfg, observed=None) -> float:
    if observed and cfg.get("_group") in observed:
        return observed[cfg["_group"]]
    t = cfg["task"]
    if t == "bpic":
        if cfg.get("not_run"):
            return cfg["K"] * PER_TRACE[cfg["method"]][cfg["b"]]
        first = cfg["K"] * PER_TRACE[cfg["method"]][cfg["b"]]
        steady = 0 if first > 120 else (first if first > 60 else (3 * first if first > 5 else
                                                                    9 * max(first, 0.03)))
        return 5 + CONSTRUCTION.get(cfg["method"], 0.2) + first + steady
    if t == "syn":
        return 120 if cfg["method"] == "root_old" else 20
    return {"gate_tests": 60, "spot_ref": 10, "gate_formula": 15, "gate_syn": 30,
            "gate_bpic_lockstep": 600, "gate_bpic_full": 900}.get(t, 30)


def group_of(cfg) -> str:
    keys = ("task", "method", "b", "K", "mode", "family", "size")
    return "|".join(str(cfg.get(k)) for k in keys)


# ---------------------------------------------------------------- worker ----
def tree_rss(pid: int) -> int:
    total, stack, seen = 0, [pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        try:
            for row in Path(f"/proc/{p}/status").read_text().splitlines():
                if row.startswith("VmRSS:"):
                    total += int(row.split()[1]) * 1024
            for task in Path(f"/proc/{p}/task").iterdir():
                stack.extend(int(x) for x in (task / "children").read_text().split())
        except (OSError, ValueError):
            pass
    return total


def run_subprocess(cmd, cfg, timeout, hb_path):
    env = {**os.environ, **THREAD_ENV}
    if cfg["task"] == "gate_tests":
        env.pop("CUDA_VISIBLE_DEVICES", None)  # the CUDA tests run if a GPU is present
    t_wall, t_mono = time.time(), time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            cwd=str(REPO), start_new_session=True)
    peak, killed, next_hb = 0, "", time.monotonic() + HEARTBEAT_S
    while proc.poll() is None:
        r = tree_rss(proc.pid)
        peak = max(peak, r)
        el = time.monotonic() - t_mono
        if r > MEM_CAP:
            killed = f"memory cap: process tree RSS {r} > {MEM_CAP} B"
        elif el > timeout:
            killed = f"timeout: {timeout:.0f} s"
        if killed:
            os.killpg(proc.pid, signal.SIGKILL)
            break
        if time.monotonic() >= next_hb:
            next_hb += HEARTBEAT_S
            la = os.getloadavg()
            log(f"[hb] {cfg['unit_id']} elapsed={el:.0f}s rss={r / 2**20:.0f}MiB load={la[0]:.2f}")
            atomic_write_text(hb_path, json.dumps({"unit_id": cfg["unit_id"], "pid": proc.pid,
                                                   "elapsed_s": el, "rss": r, "load": la,
                                                   "time_utc": utc()}))
        time.sleep(0.2)
    out, err = proc.communicate()
    wall = time.monotonic() - t_mono
    drift = (time.time() - t_wall) - wall
    meta = {"worker_wall_s": wall, "watchdog_peak_tree_rss": peak, "clock_drift_s": drift}
    if killed:
        return {**cfg, "status": "cap", "failure_reason": killed, "stderr_tail": err[-800:], **meta}
    if cfg["task"] == "gate_tests":
        tail = (out.strip().splitlines() or [""])[-1]
        return {**cfg, "status": "ok" if proc.returncode == 0 else "gate_fail", "pytest_summary": tail,
                "returncode": proc.returncode, **meta}
    try:
        res = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {**cfg, "status": "error", "failure_reason": f"rc={proc.returncode}",
                "stderr_tail": err[-1500:], **meta}
    res.update(meta)
    return res


def worker_cmd(cfg):
    if cfg["task"] == "gate_tests":
        return [str(PYTHON), "-m", "pytest", "-q", "-p", "no:cacheprovider",
                "tests/test_progression_vectorized.py", "tests/test_progression_structured.py",
                "tests/test_root_factorization.py"]
    return ["taskset", "-c", str(CORE), str(PYTHON), str(HERE / "worker.py"), json.dumps(cfg)]


def current_fingerprint() -> dict:
    code = ("import sys; sys.path.insert(0, %r); from common_cr1 import setup_worker_env; "
            "setup_worker_env(); import torch; torch.set_num_threads(1); import json; "
            "from common_cr1 import fingerprint; print(json.dumps(fingerprint()))" % str(HERE))
    env = {**os.environ, **THREAD_ENV}
    out = subprocess.run(["taskset", "-c", str(CORE), str(PYTHON), "-c", code], capture_output=True,
                         text=True, env=env, cwd=str(REPO))
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- driver ----
def stop_rule(cfg, rows):
    """syn: once (family, method) fails at rep 0 for some size, larger sizes
    are not run; reps 1-4 are cut to 1-2 when rep 0 took > 300 s / > 1200 s."""
    if cfg["task"] != "syn":
        return None
    same = [r for r in rows if r.get("family") == cfg["family"] and r.get("method") == cfg["method"]]
    bad = [r["size"] for r in same if r.get("rep") == 0 and r["status"] not in ("ok", "not_run")]
    if bad and (cfg["size"] > min(bad) or (cfg["size"] == min(bad) and cfg["rep"] > 0)):
        return f"not run: stop rule, rep 0 failed at size {min(bad)}"
    r0 = [r for r in same if r.get("size") == cfg["size"] and r.get("rep") == 0 and r["status"] == "ok"]
    if r0 and cfg["rep"] > 0:
        w = r0[-1].get("worker_wall_s", 0)
        if (w > 1200 and cfg["rep"] >= 1) or (w > 300 and cfg["rep"] >= 3):
            return f"not run: rep budget (rep 0 took {w:.0f} s; protocol: 3 reps > 300 s, 1 rep > 1200 s)"
    return None


def done_map(phase):
    rec = {}
    for r in read_records(OUT / "raw" / f"{phase}.jsonl"):
        rec[r["unit_id"]] = r  # last record per unit wins
    return rec


def run(phases, retry_status=()):
    OUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUT / "driver.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another driver holds the lock; exiting")
        return 3
    fp = current_fingerprint()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    atomic_write_text(OUT / "manifests" / f"run_{stamp}.json",
                      json.dumps({**manifest(), "worker_fingerprint": fp, "phases": phases}, indent=1))
    log(f"driver start phases={phases} code_hash={fp['code_hash']} affinity={fp['affinity']}")
    hb = OUT / "heartbeat.json"
    for phase in phases:
        path = OUT / "raw" / f"{phase}.jsonl"
        units = list(UNITS[phase]())
        log(f"[{phase}] {len(units)} units")
        for i, cfg in enumerate(units):
            done = done_map(phase)
            prev = done.get(cfg["unit_id"])
            if prev is not None:
                stale = phase in CHECKED and prev.get("fingerprint") and prev["status"] == "ok" and \
                    same_env(prev["fingerprint"], fp)
                if prev["status"] in retry_status:
                    log(f"[{phase}] retry {cfg['unit_id']} (status {prev['status']})")
                elif stale:
                    append_record(OUT / "raw" / "discrepancies.jsonl",
                                  {"unit_id": cfg["unit_id"], "differs": same_env(prev["fingerprint"], fp),
                                   "old": prev["fingerprint"], "new": fp, "time_utc": utc()})
                    log(f"[{phase}] environment changed for {cfg['unit_id']}: rerun")
                else:
                    continue
            if cfg["unit_id"] == "gate_bpic_full":
                ref = done.get(OLD_REF_UNIT)
                if ref is None or ref["status"] != "ok":
                    log("[bpic] gate_bpic_full waits for the root_old reference; stopping")
                    return 2
            rows = list(done.values())
            reason = cfg.get("not_run") or stop_rule(cfg, rows)
            la0, t0 = list(os.getloadavg()), time.time()
            if reason:
                res = {**cfg, "status": "not_run", "failure_reason": reason}
            else:
                timeout = max(1800.0, 3 * estimate(cfg)) if cfg["task"] != "gate_tests" else 1800.0
                log(f"[{phase}] {i + 1}/{len(units)} start {cfg['unit_id']} (est {estimate(cfg):.0f}s)")
                res = run_subprocess(worker_cmd(cfg), cfg, timeout, hb)
                if abs(res.get("clock_drift_s", 0)) > 5 and phase in TIMED:
                    log(f"[{phase}] clock drift {res['clock_drift_s']:.1f}s (suspend?): rerun once")
                    append_record(OUT / "raw" / "discrepancies.jsonl",
                                  {"unit_id": cfg["unit_id"], "clock_drift_s": res["clock_drift_s"],
                                   "time_utc": utc()})
                    res = run_subprocess(worker_cmd(cfg), cfg, timeout, hb)
                    res["rerun_after_clock_drift"] = True
            res.pop("formula", None) if cfg["task"] == "syn" else None
            res.update(_cfg_keys=sorted(cfg), cfg_hash=cfg_hash(cfg), _group=group_of(cfg),
                       loadavg_start=la0, loadavg_end=list(os.getloadavg()),
                       started_utc=utc(t0), finished_utc=utc())
            res.setdefault("fingerprint", fp)
            append_record(path, res)
            log(f"[{phase}] {i + 1}/{len(units)} {cfg['unit_id']} -> {res['status']} "
                f"{res.get('failure_reason', '')[:120]} ({res.get('worker_wall_s', 0):.1f}s)")
            if res["status"] in ("gate_fail", "output_mismatch"):
                log(f"[{phase}] CORRECTNESS FAILURE in {cfg['unit_id']}: stopping (bug, not a result)")
                return 2
        log(f"[{phase}] PHASE_DONE")
    log("ALL_DONE")
    return 0


def status(phases):
    tot_done = tot = 0
    eta = 0.0
    for phase in phases:
        units = list(UNITS[phase]())
        done = done_map(phase)
        obs = {}
        for r in done.values():
            if r.get("status") not in ("not_run",) and "worker_wall_s" in r:
                obs.setdefault(r.get("_group"), []).append(r["worker_wall_s"])
        obs = {k: sum(v) / len(v) for k, v in obs.items()}
        n_done = sum(1 for u in units if u["unit_id"] in done)
        rem = [u for u in units if u["unit_id"] not in done]
        e = sum(0 if u.get("not_run") else estimate({**u, "_group": group_of(u)}, obs) for u in rem)
        by = {}
        for r in done.values():
            by[r["status"]] = by.get(r["status"], 0) + 1
        print(f"{phase:9s} {n_done:5d}/{len(units):5d} done  remaining ~{e / 3600:.1f} h  {by}")
        tot_done, tot, eta = tot_done + n_done, tot + len(units), eta + e
    print(f"{'total':9s} {tot_done:5d}/{tot:5d} done  remaining ~{eta / 3600:.1f} h")
    hb = OUT / "heartbeat.json"
    if hb.exists():
        h = json.loads(hb.read_text())
        print(f"last heartbeat {h['time_utc']}: {h['unit_id']} elapsed {h['elapsed_s']:.0f}s")
    lock = OUT / "driver.lock"
    if lock.exists():
        with open(lock) as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                print("driver: not running")
                fcntl.flock(fh, fcntl.LOCK_UN)
            except BlockingIOError:
                print("driver: running")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "status", "plan"))
    ap.add_argument("--phases", nargs="+", default=list(PHASES), choices=PHASES)
    ap.add_argument("--retry-status", nargs="*", default=[], help="re-run units recorded with these statuses")
    a = ap.parse_args()
    if a.cmd == "status":
        status(a.phases)
        return 0
    if a.cmd == "plan":
        for ph in a.phases:
            us = list(UNITS[ph]())
            est = sum(0 if u.get("not_run") else estimate(u) for u in us)
            print(f"{ph}: {len(us)} units, static estimate {est / 3600:.1f} h")
        return 0
    return run(a.phases, tuple(a.retry_status))


if __name__ == "__main__":
    sys.exit(main())
