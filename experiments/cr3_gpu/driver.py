"""CR3 driver: resumable grid, one fresh worker process per unit.

    python experiments/cr3_gpu/driver.py --out DIR --part gate            # first
    python experiments/cr3_gpu/driver.py --out DIR --part bpic --resume   # GPU
    python experiments/cr3_gpu/driver.py --out DIR --part synth --resume  # GPU
    python experiments/cr3_gpu/driver.py --out DIR --part cpu-ref --resume
    python experiments/cr3_gpu/driver.py --out DIR --status [--part ...]
    python experiments/cr3_gpu/driver.py --out DIR --plan   [--part ...]
    python experiments/cr3_gpu/driver.py --out DIR --derive

Options: ``--device cuda|cpu`` overrides a part's device (local smoke test),
``--arm eager cudagraphs`` restricts the arms, ``--smoke`` selects the tiny
local grid (CR3_SMOKE=1, never a result).

Parts. ``gate``: pytest of the vectorized net (CUDA tests included when a GPU
is visible), the BPIC Spot reference, and the equivalence gate (worker.py).
``bpic`` / ``synth``: timed constructions on this machine's CPU (CR2 caps),
then GPU timing units (eager and CUDA graphs). ``cpu-ref``: the same timing
units on this machine's CPU, 1 pinned thread (all batches) and all vCPUs
(torch methods, b >= 128). Units run strictly one at a time, cheapest first
(constructions before the timing units that need them).

Resume. Records are append-only JSONL (flush + fsync) under DIR/raw/: a unit
or cell already recorded with a final status and an unchanged environment
(code hash, versions, CPU, GPU, driver, Spot) is skipped. A record whose
environment differs is re-run and the difference logged in
raw/discrepancies.jsonl. Without ``--resume`` the driver refuses to touch an
output folder that already holds records.

Stops (a bug, not a result): gate_fail, output_mismatch, error.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARTS = ("gate", "bpic", "synth", "cpu-ref")
PART_DEVICE = {"bpic": "cuda", "synth": "cuda", "cpu-ref": "cpu"}
FINAL = ("ok", "cap", "timeout", "not_run", "capture_error")
STOP_STATUSES = ("gate_fail", "output_mismatch", "error")
HEARTBEAT_S = 60

C = None  # common_cr3, imported after the environment is set


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    try:
        with open(C.OUT / "driver.log", "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def uid(*parts) -> str:
    return "|".join(str(p) for p in parts)


# ------------------------------------------------------------------- units --
def nproc() -> int:
    return os.cpu_count() or 1


def single_formula_wl(wl: str) -> bool:
    return wl != "bpic"  # every synthetic CR3 family is one formula (CR2 families_cr2.spec)


def groups_for(wl: str):
    gs = []
    for m in C.methods_for(wl):
        g = C.GROUP_OF[m]
        if g == "local" and single_formula_wl(wl):
            g = "global"  # local automaton = global table: one Spot call, one build unit
        if g not in gs:
            gs.append(g)
    return gs


def units_gate(cuda: bool):
    yield {"task": "gate_tests", "unit_id": "gate|pytest", "cuda": cuda}
    yield {"task": "bpic_ref", "unit_id": "gate|bpic_ref"}
    yield {"task": "gate", "workload": "bpic", "cuda": cuda, "unit_id": uid("gate", "bpic", "cuda" if cuda else "cpu")}
    for fam, sizes in C.GATE_SIZES.items():
        for s in sizes:
            wl = f"{fam}-{s}"
            yield {"task": "gate", "workload": wl, "cuda": cuda, "unit_id": uid("gate", wl, "cuda" if cuda else "cpu")}


def units_build(wls):
    for wl in wls:
        for g in groups_for(wl):
            for rep in range(C.REPS):
                yield {"task": "build", "workload": wl, "group": g, "rep": rep, "seed": C.SEEDS[rep],
                       "unit_id": uid("build", wl, g, f"r{rep}")}


def units_timing(wls, device, arms, cpu_threads):
    for wl in wls:
        for m in C.methods_for(wl):
            if device == "cuda" and m not in C.TORCH_METHODS:
                continue
            for arm in arms:
                for tl in cpu_threads:
                    if tl != "1" and m not in C.TORCH_METHODS:
                        continue
                    bs = list(C.BATCHES) if tl == "1" else [b for b in C.BATCHES if b >= C.CPU_ALL_THREADS_MIN_B]
                    if not bs:
                        continue
                    threads = 1 if tl == "1" else nproc()
                    for rep in range(C.REPS):
                        u = uid("unit", wl, m, device, arm, f"t{tl}", f"r{rep}")
                        yield {"task": "timing", "workload": wl, "method": m, "device": device, "arm": arm,
                               "threads": threads, "threads_label": tl, "rep": rep, "seed": C.SEEDS[rep],
                               "batches": bs, "unit_id": u,
                               "cell_ids": {str(b): uid("cell", wl, m, device, arm, f"t{tl}", f"b{b}", f"r{rep}")
                                            for b in bs}}


def part_units(part, device_override, arms_override):
    if part == "gate":
        cuda = (device_override or "cuda") == "cuda"
        return list(units_gate(cuda)), [], "cuda" if cuda else "cpu"
    device = device_override or PART_DEVICE[part]
    wls = {"bpic": ["bpic"], "synth": [w for w in C.workloads() if w != "bpic"],
           "cpu-ref": C.workloads()}[part]
    arms = [a for a in C.ARMS[device] if not arms_override or a in arms_override]
    threads = ["1", "all"] if part == "cpu-ref" and device == "cpu" else ["1"]
    builds = sorted(units_build(wls), key=est_build)
    timing = sorted(units_timing(wls, device, arms, threads), key=est_timing)
    return builds, timing, device


# --------------------------------------------------------------- estimates --
# CR2 construction medians on the laptop CPU (s), used only to order units and
# for the ETA (derived/construction.csv of CR2).
EST_BUILD = {("delayG", 16): 1.7, ("delayG", 18): 8.4, ("delayG", 20): 38, ("delayG", 21): 78,
             ("nestedG", 12): 0.8, ("nestedG", 16): 21, ("nestedG", 17): 46, ("nestedG", 18): 107}
EST_DEEPDFA = {("delayG", 8): 1, ("delayG", 12): 248, ("nestedG", 4): 0.5, ("nestedG", 8): 120,
               ("delayF", 8): 1, ("delayF", 10): 18, ("delayF", 12): 246}
EST_NET = {("delayF", 8): 15, ("delayF", 10): 108, ("delayF", 12): 418}


def wl_dims(wl):
    """(mean trace length, DFA states, letters) for the estimates."""
    fam, k = C.split(wl)
    if fam == "bpic":
        return 38.0, 24, 10
    L = 2 * (k + 3) + 10 if fam == "nestedG" else 2 * k + 10
    n = {"delayG": 2 ** k + 2, "nestedG": 2 ** (k + 3) + 2, "delayF": 2 ** k + 1}[fam]
    return float(L), n, 8 if fam == "nestedG" else 4


def est_build(cfg) -> float:
    fam, k = C.split(cfg["workload"])
    g = cfg["group"]
    base = 8.0  # process start and imports
    if fam == "bpic":
        return base + {"global": 0.2, "local": 40, "deepdfa": 0.3, "root_vec": 8}[g]
    if g == "global":
        return base + EST_BUILD.get((fam, k), 0.1)
    if g == "deepdfa":
        return base + EST_DEEPDFA.get((fam, k), 0.5)
    return base + EST_NET.get((fam, k), 0.2)


def est_timing(cfg) -> float:
    """Rough seconds for one timing unit (ordering and ETA only). DeepDFA CPU
    coefficients from CR2 (delayG 12: 0.14 s per step at b=1, 0.36 s at b=16)."""
    wl, m, dev, arm = cfg["workload"], cfg["method"], cfg["device"], cfg["arm"]
    L, n, nl = wl_dims(wl)
    gpu = dev == "cuda"
    over = {"DFA": 0.0, "DFA_batch": 5e-5, "local_batch": 7e-5, "DeepDFA": 1e-4,
            "root_vec": 8e-4 if wl == "bpic" else 4e-4}[m]
    if arm == "cudagraphs":
        over /= 4
    work = {"DFA": 1.2e-7, "DFA_batch": 2e-8, "local_batch": 2e-8 * (478 if wl == "bpic" else 1),
            "DeepDFA": 8e-10 * n * n, "root_vec": 1e-5 if wl == "bpic" else 1.5e-6}[m]
    soft = 2.1e-9 * nl * n * n if m == "DeepDFA" else 0.0  # released step: softmax over all transitions
    threads = cfg["threads"]
    if gpu:
        work, soft = work / 50, soft / 100
    elif threads > 1:
        work, soft = work / max(1, threads * 0.6), soft / max(1, threads * 0.6)
    total = 12.0 + (30.0 if m == "DeepDFA" and n > 1000 else 0.0)
    for b in cfg["batches"]:
        if m == "DeepDFA":
            step = 4 * (2 * nl * n * n + b * n * n + 4 * b * n)
            if (gpu and step > 0.9 * 22e9) or (not gpu and step + 600 * 2**20 > C.BUILD_MEM_CAP):
                continue  # recorded as cap at once
        N = C.n_traces(b)
        Lb = L if wl != "bpic" else (L if b == 1 else min(180.0, L * (1.5 + 0.4 * len(str(b)))))
        call = (N / b) * Lb * (over + soft + b * work)
        reps = 9 if call < 5 else (3 if call < 60 else (1 if call < 120 else 0))
        cost = call * (1 + reps)  # end-to-end
        if m != "DFA" and call <= C.ONDEVICE_SKIP_E2E_FIRST_S:
            cost += call * (1 + reps) + (call if call <= C.ONDEVICE_CHECK_MAX_S else 0)
        total += cost
    return total


def est(cfg) -> float:
    return est_build(cfg) if cfg["task"] == "build" else (est_timing(cfg) if cfg["task"] == "timing" else 60.0)


# ---------------------------------------------------------------- records ---
def raw(name):
    return C.OUT / "raw" / f"{name}.jsonl"


def latest(name, key="unit_id"):
    out = {}
    for r in C.read_records(raw(name)):
        if key in r:
            out[r[key]] = r
    return out


def current_fp(device="cpu", threads=1):
    import torch  # noqa: F401  (versions only; CUDA is not initialised)

    return C.fingerprint(device, threads)


def fresh(rec, fp):
    """Recorded with a final status and an unchanged environment?"""
    if rec is None or rec.get("status") not in FINAL + ("ok",):
        return False
    diff = C.same_env(rec.get("fingerprint") or {}, fp)
    if diff:
        C.append_record(raw("discrepancies"), {"id": rec.get("cell_id") or rec.get("unit_id"),
                                               "differs": diff, "old": {k: rec["fingerprint"].get(k) for k in diff},
                                               "new": {k: fp.get(k) for k in diff}, "time_utc": C.utc()})
        return False
    return True


# ---------------------------------------------------------------- watchdog --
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


def worker_env(device, threads):
    env = dict(os.environ)
    t = str(threads)
    env.update(OMP_NUM_THREADS=t, MKL_NUM_THREADS=t, OPENBLAS_NUM_THREADS=t, PYTHONHASHSEED="0",
               PYTHONWARNINGS="ignore", CR3_OUT=str(C.OUT), CR3_SMOKE="1" if C.SMOKE else "0")
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def worker_cmd(cfg):
    py = sys.executable
    if cfg["task"] == "gate_tests":
        return [py, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_progression_vectorized.py"]
    cmd = [py, str(HERE / "worker.py"), json.dumps(cfg)]
    if cfg.get("threads", 1) == 1 and shutil.which("taskset") and nproc() > C.CORE:
        cmd = ["taskset", "-c", str(C.CORE)] + cmd
    return cmd


def unit_device(cfg):
    if cfg["task"] in ("gate_tests", "gate"):
        return "cuda" if cfg.get("cuda") else "cpu"
    if cfg["task"] == "timing":
        return cfg["device"]
    return "cpu"  # bpic_ref, build: CPU with CUDA hidden


def mem_cap(cfg):
    if cfg["task"] == "build":
        return C.BUILD_MEM_CAP
    total = next((int(r.split()[1]) * 1024 for r in Path("/proc/meminfo").read_text().splitlines()
                  if r.startswith("MemTotal")), C.TIMING_MEM_CAP)
    return int(min(C.TIMING_MEM_CAP, 0.6 * total))


def run_subprocess(cfg):
    env = worker_env(unit_device(cfg), cfg.get("threads", 1))
    cap = mem_cap(cfg)
    timeout = C.BUILD_TIMEOUT_S + 300 if cfg["task"] == "build" else C.UNIT_TIMEOUT_S
    t_wall, t_mono = time.time(), time.monotonic()
    # stdout/stderr go to local files, never to pipes: a chatty worker (Spot
    # prints its stages) must not block on a full pipe.
    logdir = Path("/tmp") / "cr3_worker_io"
    logdir.mkdir(exist_ok=True)
    stem = logdir / hashlib.sha256(f"{cfg['unit_id']}{t_wall}".encode()).hexdigest()[:16]
    fo, fe = open(f"{stem}.out", "w+"), open(f"{stem}.err", "w+")
    proc = subprocess.Popen(worker_cmd(cfg), stdout=fo, stderr=fe, text=True, env=env,
                            cwd=str(C.REPO), start_new_session=True)
    peak, killed, next_hb = 0, "", time.monotonic() + HEARTBEAT_S
    while proc.poll() is None:
        r = tree_rss(proc.pid)
        peak = max(peak, r)
        el = time.monotonic() - t_mono
        if r > cap:
            killed = f"memory cap: process tree RSS {r} > {cap} B"
        elif el > timeout:
            killed = f"timeout: {timeout:.0f} s"
        if killed:
            os.killpg(proc.pid, signal.SIGKILL)
            break
        if time.monotonic() >= next_hb:
            next_hb += HEARTBEAT_S
            la = os.getloadavg()
            log(f"[hb] {cfg['unit_id']} elapsed={el:.0f}s rss={r / 2**20:.0f}MiB load={la[0]:.2f}")
            C.atomic_write_text(C.OUT / "heartbeat.json", json.dumps(
                {"unit_id": cfg["unit_id"], "pid": proc.pid, "elapsed_s": el, "rss": r, "load": la,
                 "time_utc": C.utc()}))
        time.sleep(0.2)
    proc.wait()
    wall = time.monotonic() - t_mono
    fo.seek(0)
    fe.seek(0)
    out, err = fo.read(), fe.read()
    fo.close()
    fe.close()
    for f in (f"{stem}.out", f"{stem}.err"):
        Path(f).unlink(missing_ok=True)
    meta = {"worker_wall_s": wall, "watchdog_peak_tree_rss": peak, "clock_drift_s": (time.time() - t_wall) - wall,
            "mem_cap": cap}
    if killed:
        return {**cfg, "status": "cap" if killed.startswith("memory") else "timeout", "failure_reason": killed,
                "stderr_tail": err[-800:], **meta}
    if cfg["task"] == "gate_tests":
        tail = (out.strip().splitlines() or [""])[-1]
        return {**cfg, "status": "ok" if proc.returncode == 0 else "gate_fail", "pytest_summary": tail,
                "returncode": proc.returncode, "stdout_tail": out[-1500:], **meta}
    try:
        res = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {**cfg, "status": "error", "failure_reason": f"rc={proc.returncode}", "stderr_tail": err[-2000:],
                **meta}
    res.update(meta)
    return res


# ------------------------------------------------------------------ rules ---
def build_stop_rule(cfg, builds):
    """CR2 rule: a (family, group) whose rep 0 fails at some size is not run
    at larger sizes; reps cut by the rep-0 wall (REP_BUDGET)."""
    fam, size = C.split(cfg["workload"])
    same = [r for r in builds.values() if r.get("group") == cfg["group"] and r.get("workload")
            and C.split(r["workload"])[0] == fam]
    badz = [C.split(r["workload"])[1] for r in same if r.get("rep") == 0 and r["status"] not in ("ok",)]
    if badz and (size > min(badz) or (size == min(badz) and cfg["rep"] > 0)):
        return f"not run: stop rule, rep 0 failed at size {min(badz)}"
    return rep_budget(cfg, [r for r in same if r["workload"] == cfg["workload"] and r.get("rep") == 0
                            and r["status"] == "ok"])


def rep_budget(cfg, rep0):
    if cfg["rep"] > 0 and rep0:
        w = rep0[-1].get("worker_wall_s", 0)
        for limit, reps in C.REP_BUDGET:
            if w > limit and cfg["rep"] >= reps:
                return f"not run: rep budget (rep 0 took {w:.0f} s > {limit} s: {reps} rep(s))"
    return None


def artifact_state(cfg, builds):
    """None if the artifact is ready, else a not_run reason (or 'rebuild')."""
    wl, m = cfg["workload"], cfg["method"]
    g = C.GROUP_OF[m]
    if g == "local" and single_formula_wl(wl):
        g = "global"
    r0 = builds.get(uid("build", wl, g, "r0"))
    if r0 is None:
        return f"not run: no construction record for {wl}/{g}"
    if r0["status"] != "ok":
        return f"not run: construction {r0['status']} ({str(r0.get('failure_reason', ''))[:120]})"
    if not (C.artifact_dir(wl) / f"{g}.pkl").exists():
        return "rebuild"
    return None


# ------------------------------------------------------------------ driver --
def gate_ok(device, fp):
    """Gate units not passed with the current code and machine. A CUDA gate
    also covers the CPU (it checks CPU runners too); a CPU-only gate (local
    smoke) covers only the CPU."""
    g = latest("gate")

    def passed(r):
        return r is not None and r.get("status") == "ok" and not C.same_env(r.get("fingerprint") or {}, fp)

    def missing(cuda):
        return [u["unit_id"] for u in units_gate(cuda) if not passed(g.get(u["unit_id"]))]

    m_cuda = missing(True)
    if device == "cuda" or not m_cuda:
        return m_cuda
    return missing(False)


def run_parts(parts, args):
    C.OUT.mkdir(parents=True, exist_ok=True)
    lockp = Path("/tmp") / f"cr3_driver_{hashlib.sha256(str(C.OUT).encode()).hexdigest()[:12]}.lock"
    lock = open(lockp, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another driver holds the lock for this output folder; exiting")
        return 3
    has_records = any(raw(n).exists() and raw(n).stat().st_size for n in ("gate", "build", "timing"))
    if has_records and not args.resume:
        log(f"{C.OUT} already holds records: pass --resume to continue it, or use a new --out")
        return 4
    stamp = time.strftime("%Y%m%dT%H%M%S")
    fp_cpu = current_fp("cpu")
    C.atomic_write_text(C.OUT / "manifests" / f"run_{stamp}.json", json.dumps(
        C.manifest({"parts": parts, "argv": sys.argv, "driver_fingerprint": fp_cpu}), indent=1, default=str))
    log(f"driver start parts={parts} out={C.OUT} code_hash={fp_cpu['code_hash']} gpu={fp_cpu['gpu']} "
        f"cpu={fp_cpu['cpu']} nproc={fp_cpu['nproc']} smoke={C.SMOKE}")
    for part in parts:
        builds_u, timing_u, device = part_units(part, args.device, args.arm)
        if part == "gate":
            rc = run_gate(builds_u, fp_cpu)
            if rc:
                return rc
            continue
        missing = gate_ok(device, fp_cpu)
        if missing:
            log(f"[{part}] the gate has not passed on this machine for device={device}: {missing[:4]} "
                f"(run --part gate{' --device cpu' if device == 'cpu' else ''} first)")
            return 5
        if device == "cuda" and not fp_cpu.get("gpu"):
            log(f"[{part}] no GPU visible (nvidia-smi); use --device cpu only for a local smoke test")
            return 6
        rc = run_builds(part, builds_u, fp_cpu)
        if rc:
            return rc
        rc = run_timing(part, timing_u, device)
        if rc:
            return rc
        log(f"[{part}] PART_DONE")
    log("ALL_DONE")
    return 0


def record(name, cfg, res, t0, la0):
    res.update(cfg_hash=C.cfg_hash({k: v for k, v in cfg.items() if k != "cell_ids"}),
               started_utc=C.utc(t0), finished_utc=C.utc(), loadavg_start=la0, loadavg_end=list(os.getloadavg()))
    C.append_record(raw(name), res)


def run_gate(units, fp):
    for i, cfg in enumerate(units):
        prev = latest("gate").get(cfg["unit_id"])
        if prev is not None and prev["status"] == "ok" and fresh(prev, fp):
            continue
        log(f"[gate] {i + 1}/{len(units)} start {cfg['unit_id']}")
        t0, la0 = time.time(), list(os.getloadavg())
        res = run_subprocess(cfg)
        res.setdefault("fingerprint", fp)
        record("gate", cfg, res, t0, la0)
        log(f"[gate] {cfg['unit_id']} -> {res['status']} {str(res.get('failure_reason', ''))[:160]} "
            f"({res.get('worker_wall_s', 0):.1f}s){' ' + res.get('pytest_summary', '') if 'pytest_summary' in res else ''}")
        if res.get("capture_errors"):
            log(f"[gate] CUDA graph capture errors (recorded, not a gate failure): {res['capture_errors']}")
        if res["status"] != "ok":
            log(f"[gate] STOP: {res['status']} in {cfg['unit_id']}")
            return 2
    log("[gate] PART_DONE")
    return 0


def run_builds(part, units, fp):
    for i, cfg in enumerate(units):
        builds = latest("build")
        if fresh(builds.get(cfg["unit_id"]), fp):
            continue
        t0, la0 = time.time(), list(os.getloadavg())
        reason = build_stop_rule(cfg, builds)
        if reason:
            res = {**cfg, "status": "not_run", "failure_reason": reason, "fingerprint": fp}
        else:
            log(f"[{part}:build] {i + 1}/{len(units)} start {cfg['unit_id']} (est {est_build(cfg):.0f}s)")
            res = run_subprocess(cfg)
            res.setdefault("fingerprint", fp)
        record("build", cfg, res, t0, la0)
        log(f"[{part}:build] {cfg['unit_id']} -> {res['status']} {str(res.get('failure_reason', ''))[:120]} "
            f"({res.get('worker_wall_s', 0):.1f}s)")
        if res["status"] in STOP_STATUSES:
            log(f"[{part}:build] STOP: {res['status']} {res.get('stderr_tail', '')[-600:]} "
                f"{res.get('traceback', '')[-1200:]}")
            return 2
    return 0


def run_timing(part, units, device):
    fp = current_fp(device)
    for i, cfg in enumerate(units):
        cells = latest("timing", "cell_id")
        todo = [b for b in cfg["batches"] if not fresh(cells.get(cfg["cell_ids"][str(b)]), fp)]
        if not todo:
            continue
        units_done = latest("units")
        builds = latest("build")
        t0, la0 = time.time(), list(os.getloadavg())
        r0 = units_done.get(cfg["unit_id"].replace(f"|r{cfg['rep']}", "|r0"))
        reason = rep_budget(cfg, [r0] if r0 and r0.get("status") == "ok" else [])
        state = artifact_state(cfg, builds)
        if state == "rebuild":
            g = C.GROUP_OF[cfg["method"]]
            g = "global" if g == "local" and single_formula_wl(cfg["workload"]) else g
            bcfg = {"task": "build", "workload": cfg["workload"], "group": g, "rep": 0, "seed": C.SEEDS[0],
                    "unit_id": uid("build", cfg["workload"], g, "r0")}
            log(f"[{part}] artifact missing for {cfg['workload']}/{g}: rebuilding (rep 0)")
            res = run_subprocess(bcfg)
            res.setdefault("fingerprint", current_fp("cpu"))
            record("build", bcfg, res, time.time(), list(os.getloadavg()))
            state = None if res["status"] == "ok" else f"not run: rebuild {res['status']}"
        reason = reason or state
        if reason:
            for b in todo:
                row = {k: cfg[k] for k in ("workload", "method", "device", "arm", "threads", "threads_label",
                                           "rep", "seed", "unit_id")}
                row.update(task="cell", b=b, cell_id=cfg["cell_ids"][str(b)], status="not_run",
                           failure_reason=reason, fingerprint=fp, group=C.GROUP_OF[cfg["method"]])
                record("timing", cfg, row, t0, la0)
            log(f"[{part}] {i + 1}/{len(units)} {cfg['unit_id']} -> not_run ({reason[:100]})")
            continue
        run_cfg = {**cfg, "batches": todo}
        log(f"[{part}] {i + 1}/{len(units)} start {cfg['unit_id']} b={todo} (est {est_timing(run_cfg):.0f}s)")
        res = run_subprocess(run_cfg)
        if abs(res.get("clock_drift_s", 0)) > 5:
            log(f"[{part}] clock drift {res['clock_drift_s']:.1f}s: rerun once")
            C.append_record(raw("discrepancies"), {"unit_id": cfg["unit_id"], "clock_drift_s": res["clock_drift_s"],
                                                   "time_utc": C.utc()})
            res = run_subprocess(run_cfg)
            res["rerun_after_clock_drift"] = True
        # cells the worker did not record (killed, crashed): first one gets the failure, the rest not_run
        cells = latest("timing", "cell_id")
        missing = [b for b in todo if cells.get(cfg["cell_ids"][str(b)], {}).get("started_utc", "") < C.utc(t0)
                   or cfg["cell_ids"][str(b)] not in cells]
        status = res["status"]
        for j, b in enumerate(missing):
            row = {k: cfg[k] for k in ("workload", "method", "device", "arm", "threads", "threads_label",
                                       "rep", "seed", "unit_id")}
            row.update(task="cell", b=b, cell_id=cfg["cell_ids"][str(b)], group=C.GROUP_OF[cfg["method"]],
                       fingerprint=fp)
            if j == 0 and status != "ok":
                row.update(status=status, failure_reason=res.get("failure_reason", ""),
                           stderr_tail=res.get("stderr_tail", "")[-800:], traceback=res.get("traceback", "")[-2000:])
            else:
                row.update(status="not_run", failure_reason=f"not run: the unit ended with {status} at an earlier b")
            record("timing", cfg, row, t0, la0)
        unit_rec = {k: v for k, v in res.items() if k not in ("cell_ids",)}
        unit_rec.setdefault("fingerprint", fp)
        record("units", cfg, unit_rec, t0, la0)
        summary = ", ".join(f"b{c['b']}:{c['status']}" for c in res.get("cells", []))
        log(f"[{part}] {cfg['unit_id']} -> {status} [{summary}] {str(res.get('failure_reason', ''))[:160]} "
            f"({res.get('worker_wall_s', 0):.1f}s)")
        if status in STOP_STATUSES:
            log(f"[{part}] STOP: {status} in {cfg['unit_id']} (bug, not a result) "
                f"{res.get('stderr_tail', '')[-600:]} {res.get('traceback', '')[-1500:]}")
            return 2
    return 0


# ------------------------------------------------------------------ status --
def status(parts, args):
    builds = latest("build")
    cells = latest("timing", "cell_id")
    units = latest("units")
    gate = latest("gate")
    ratio = {}
    for r in units.values():
        if r.get("status") == "ok" and r.get("worker_wall_s") and r.get("task") == "timing":
            e = est_timing(r)
            ratio.setdefault((r["method"], r["device"]), []).append(r["worker_wall_s"] / max(e, 1e-6))
    cal = {k: sorted(v)[len(v) // 2] for k, v in ratio.items()}
    grand = 0.0
    print(f"output: {C.OUT}  smoke={C.SMOKE}")
    for part in parts:
        if part == "gate":
            for device in ("cuda", "cpu"):
                us = list(units_gate(device == "cuda"))
                done = [u for u in us if gate.get(u["unit_id"], {}).get("status") == "ok"]
                if done or device == "cuda":
                    print(f"[gate/{device}] {len(done)}/{len(us)} ok")
            continue
        b_u, t_u, device = part_units(part, args.device, args.arm)
        b_done = [u for u in b_u if builds.get(u["unit_id"], {}).get("status") in FINAL]
        b_left = sum(est_build(u) for u in b_u if u not in b_done)
        n_cells = sum(len(u["batches"]) for u in t_u)
        st = {}
        left = 0.0
        for u in t_u:
            todo = [b for b in u["batches"] if cells.get(u["cell_ids"][str(b)], {}).get("status") not in FINAL]
            for b in u["batches"]:
                s = cells.get(u["cell_ids"][str(b)], {}).get("status", "todo")
                st[s] = st.get(s, 0) + 1
            if todo:
                left += est_timing({**u, "batches": todo}) * cal.get((u["method"], u["device"]), 1.0)
        grand += left + b_left
        done_cells = sum(v for k, v in st.items() if k in FINAL)
        print(f"[{part}/{device}] builds {len(b_done)}/{len(b_u)}  cells {done_cells}/{n_cells}  {st}  "
              f"ETA {(left + b_left) / 3600:.2f} h")
    print(f"total ETA {grand / 3600:.2f} h (calibrated on finished units where available)")
    hb = C.OUT / "heartbeat.json"
    if hb.exists():
        print("heartbeat:", hb.read_text()[:300])
    return 0


def plan(parts, args):
    tot = 0.0
    for part in parts:
        if part == "gate":
            print("[gate] units:", len(list(units_gate(True))))
            continue
        b_u, t_u, device = part_units(part, args.device, args.arm)
        eb = sum(est_build(u) for u in b_u)
        et = sum(est_timing(u) for u in t_u)
        tot += eb + et
        cells = sum(len(u["batches"]) for u in t_u)
        print(f"[{part}/{device}] build units {len(b_u)} (~{eb / 3600:.2f} h), timing units {len(t_u)}, "
              f"cells {cells} (~{et / 3600:.2f} h)")
        by = {}
        for u in t_u:
            by[u["method"]] = by.get(u["method"], 0) + est_timing(u)
        print("   by method (h):", {k: round(v / 3600, 2) for k, v in by.items()})
    print(f"total ~{tot / 3600:.1f} h (static estimate, uncalibrated)")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", nargs="+", choices=PARTS)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--device", choices=("cuda", "cpu"))
    ap.add_argument("--arm", nargs="+", choices=("eager", "cudagraphs"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    os.environ["CR3_OUT"] = str(Path(args.out).resolve())
    os.environ["CR3_SMOKE"] = "1" if args.smoke else "0"
    global C
    sys.path.insert(0, str(HERE))
    import common_cr3

    C = common_cr3
    parts = args.part or list(PARTS)
    if args.status:
        return status(parts, args)
    if args.plan:
        return plan(parts, args)
    if args.derive:
        import importlib.util  # by path: CR1/CR2/crisp also have a derive.py on sys.path

        spec = importlib.util.spec_from_file_location("derive_cr3", HERE / "derive.py")
        derive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(derive)
        return derive.main(C.OUT)
    if not args.part:
        ap.error("--part is required to run")
    return run_parts(parts, args)


if __name__ == "__main__":
    sys.exit(main())
