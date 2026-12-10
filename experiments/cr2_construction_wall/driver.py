"""CR2 driver: resumable grid, one fresh pinned worker per unit.

    python experiments/cr2_construction_wall/driver.py run [--phases gate grid sens]
    python experiments/cr2_construction_wall/driver.py status
    python experiments/cr2_construction_wall/driver.py plan

Same harness as CR1 (experiments/cr1_vectorized/driver.py): units strictly one
at a time, each in a fresh process pinned with ``taskset -c CORE``, one thread,
under a process-tree RSS watchdog (the same memory criterion for every method,
Spot and Lydia children included). Each finished unit appends one record
(flush + fsync) to results/cr2_construction_wall/raw/<phase>.jsonl with unit
id, config hash, fingerprint (git SHA, code hash, versions, threads, affinity,
CPU), load averages and timestamps; recorded units are skipped on restart.
Records whose fingerprint differs from the current one are re-run (logged in
raw/discrepancies.jsonl). A unit whose wall and monotonic clocks diverge by
more than 5 s (WSL suspend) is re-run once. Heartbeat every 60 s in driver.log
and heartbeat.json. The driver stops on gate_fail, output_mismatch or error
(a bug, not a result).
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
from common_cr2 import (  # noqa: E402
    BATCHES, CORE, GATE_SIZES, HERE, MEM_CAP, N_TRACES, OUT, PYTHON, REP_BUDGET, REPO, REPS, SEEDS,
    SENS_MEM_CAP, SENS_TIMEOUT_S, SIZES, THREAD_ENV, UNIT_TIMEOUT_S, append_record, atomic_write_text,
    cfg_hash, manifest, read_records, same_env, utc,
)

PHASES = ("gate", "grid", "sens")
TIMED = ("grid", "sens")
CHECKED = PHASES
HEARTBEAT_S = 60
STOP_STATUSES = ("gate_fail", "output_mismatch", "error")
DELAY = ("delayG", "delayF", "nestedG")
# Sensitivity cap actually used (2026-12-10): the protocol's 5 GiB (SENS_MEM_CAP)
# is above what the machine can give with the editor open: the kernel OOM
# killer killed ltlf2dfa at 4.8 GB RSS (dmesg) before the watchdog. 4 GiB keeps
# the watchdog in charge. A tool child killed by SIGKILL is a memory event (cap).
SENS_CAP_EFFECTIVE = 4 * 1024**3
assert SENS_CAP_EFFECTIVE < SENS_MEM_CAP


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def uid(*parts) -> str:
    return "|".join(str(p) for p in parts)


def groups_of(fam):
    g = ["global", "deepdfa", "local", "lydia", "root_vec"]
    return g + (["buffer"] if fam in DELAY else [])


# ----------------------------------------------------------------- units ----
def units_gate():
    yield {"task": "gate_tests", "unit_id": "gate_tests"}
    for fam, sizes in GATE_SIZES.items():
        for s in sizes:
            yield {"task": "gate_ref", "unit_id": uid("gate_ref", fam, s), "family": fam, "size": s,
                   "seed": SEEDS[0]}


def units_grid():
    for fam, sizes in SIZES.items():
        for s in sizes:
            for g in groups_of(fam):
                for rep in range(REPS):
                    c = {"unit_id": uid("grid", fam, s, g, f"r{rep}"), "family": fam, "size": s,
                         "group": g, "rep": rep, "seed": SEEDS[rep]}
                    if g == "lydia":
                        c["task"] = "lydia"
                    else:
                        c.update(task="cell", n_traces=N_TRACES, batches=list(BATCHES))
                    yield c


def units_sens():
    """One tool alone at a raised cap at its first failing size per family
    (known only after the grid)."""
    rows = list(done_map("grid").values())
    for fam in SIZES:
        for tool, group in (("spot", "global"), ("lydia", "lydia")):
            bad = sorted(r["size"] for r in rows if r.get("family") == fam and r.get("group") == group
                         and r.get("rep") == 0 and r["status"] == "cap")
            if bad:
                yield {"task": "tool_alone", "unit_id": uid("sens", fam, bad[0], tool), "family": fam,
                       "size": bad[0], "tool": tool, "mem_cap": SENS_CAP_EFFECTIVE, "timeout": SENS_TIMEOUT_S}


UNITS = {"gate": units_gate, "grid": units_grid, "sens": units_sens}


# -------------------------------------------------------------- estimates ---
def estimate(cfg, observed=None) -> float:
    if observed and cfg.get("_group") in observed:
        return observed[cfg["_group"]]
    t = cfg["task"]
    if t == "cell":
        return 60 if cfg["group"] in ("root_vec", "deepdfa") else 25
    return {"gate_tests": 120, "gate_ref": 20, "lydia": 5, "tool_alone": 600}.get(t, 30)


def group_of(cfg) -> str:
    keys = ("task", "family", "size", "group", "tool")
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
        env.pop("CUDA_VISIBLE_DEVICES", None)
    cap = cfg.get("mem_cap", MEM_CAP)
    t_wall, t_mono = time.time(), time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
                            cwd=str(REPO), start_new_session=True)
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
            atomic_write_text(hb_path, json.dumps({"unit_id": cfg["unit_id"], "pid": proc.pid,
                                                   "elapsed_s": el, "rss": r, "load": la,
                                                   "time_utc": utc()}))
        time.sleep(0.2)
    out, err = proc.communicate()
    wall = time.monotonic() - t_mono
    drift = (time.time() - t_wall) - wall
    meta = {"worker_wall_s": wall, "watchdog_peak_tree_rss": peak, "clock_drift_s": drift,
            "mem_cap": cap}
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
                "tests/test_progression_vectorized.py"]
    return ["taskset", "-c", str(CORE), str(PYTHON), str(HERE / "worker.py"), json.dumps(cfg)]


def current_fingerprint() -> dict:
    code = ("import sys; sys.path.insert(0, %r); from common_cr2 import setup_worker_env; "
            "setup_worker_env(); import torch; torch.set_num_threads(1); import json; "
            "from common_cr2 import fingerprint; print(json.dumps(fingerprint()))" % str(HERE))
    env = {**os.environ, **THREAD_ENV}
    out = subprocess.run(["taskset", "-c", str(CORE), str(PYTHON), "-c", code], capture_output=True,
                         text=True, env=env, cwd=str(REPO))
    return json.loads(out.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- driver ----
def stop_rule(cfg, rows):
    """A (family, group) that fails (cap/timeout) at rep 0 of some size is not
    run at larger sizes; reps are cut by the rep-0 wall (REP_BUDGET)."""
    if cfg["task"] not in ("cell", "lydia"):
        return None
    same = [r for r in rows if r.get("family") == cfg["family"] and r.get("group") == cfg["group"]
            and r.get("unit_id", "").startswith("grid|")]
    bad = [r["size"] for r in same if r.get("rep") == 0 and r["status"] not in ("ok", "not_run")]
    if bad and (cfg["size"] > min(bad) or (cfg["size"] == min(bad) and cfg["rep"] > 0)):
        return f"not run: stop rule, rep 0 failed at size {min(bad)}"
    r0 = [r for r in same if r.get("size") == cfg["size"] and r.get("rep") == 0 and r["status"] == "ok"]
    if r0 and cfg["rep"] > 0:
        w = r0[-1].get("worker_wall_s", 0)
        for limit, reps in REP_BUDGET:
            if w > limit and cfg["rep"] >= reps:
                return f"not run: rep budget (rep 0 took {w:.0f} s > {limit} s: {reps} rep(s))"
    return None


def done_map(phase):
    rec = {}
    for r in read_records(OUT / "raw" / f"{phase}.jsonl"):
        rec[r["unit_id"]] = r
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
            rows = list(done.values())
            reason = stop_rule(cfg, rows)
            la0, t0 = list(os.getloadavg()), time.time()
            if reason:
                res = {**cfg, "status": "not_run", "failure_reason": reason}
            else:
                timeout = SENS_TIMEOUT_S + 300 if cfg["task"] == "tool_alone" else UNIT_TIMEOUT_S
                log(f"[{phase}] {i + 1}/{len(units)} start {cfg['unit_id']} (est {estimate(cfg):.0f}s)")
                res = run_subprocess(worker_cmd(cfg), cfg, timeout, hb)
                if abs(res.get("clock_drift_s", 0)) > 5 and phase in TIMED:
                    log(f"[{phase}] clock drift {res['clock_drift_s']:.1f}s (suspend?): rerun once")
                    append_record(OUT / "raw" / "discrepancies.jsonl",
                                  {"unit_id": cfg["unit_id"], "clock_drift_s": res["clock_drift_s"],
                                   "time_utc": utc()})
                    res = run_subprocess(worker_cmd(cfg), cfg, timeout, hb)
                    res["rerun_after_clock_drift"] = True
            if cfg["task"] == "tool_alone" and res["status"] == "error" and \
                    str(res.get("failure_reason", "")).startswith("rc=-9"):
                res["status"] = "cap"
                res["failure_reason"] = "tool killed by SIGKILL (kernel OOM killer): " + res["failure_reason"]
            res.update(_cfg_keys=sorted(cfg), cfg_hash=cfg_hash(cfg), _group=group_of(cfg),
                       loadavg_start=la0, loadavg_end=list(os.getloadavg()),
                       started_utc=utc(t0), finished_utc=utc())
            res.setdefault("fingerprint", fp)
            append_record(path, res)
            log(f"[{phase}] {i + 1}/{len(units)} {cfg['unit_id']} -> {res['status']} "
                f"{res.get('failure_reason', '')[:120]} ({res.get('worker_wall_s', 0):.1f}s)")
            if res["status"] in STOP_STATUSES:
                log(f"[{phase}] STOP: {res['status']} in {cfg['unit_id']} (bug, not a result)")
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
            if r.get("status") != "not_run" and "worker_wall_s" in r:
                obs.setdefault(r.get("_group"), []).append(r["worker_wall_s"])
        obs = {k: sum(v) / len(v) for k, v in obs.items()}
        n_done = sum(1 for u in units if u["unit_id"] in done)
        rem = [u for u in units if u["unit_id"] not in done]
        e = sum(estimate({**u, "_group": group_of(u)}, obs) for u in rem)
        by = {}
        for r in done.values():
            by[r["status"]] = by.get(r["status"], 0) + 1
        print(f"{phase:6s} {n_done:5d}/{len(units):5d} done  remaining <= ~{e / 3600:.1f} h  {by}")
        tot_done, tot, eta = tot_done + n_done, tot + len(units), eta + e
    print(f"{'total':6s} {tot_done:5d}/{tot:5d} done  remaining <= ~{eta / 3600:.1f} h "
          f"(upper bound: units cut by the stop rule are counted)")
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
    ap.add_argument("--retry-status", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "status":
        status(a.phases)
        return 0
    if a.cmd == "plan":
        for ph in a.phases:
            us = list(UNITS[ph]())
            print(f"{ph}: {len(us)} units, static estimate {sum(estimate(u) for u in us) / 3600:.1f} h")
        return 0
    return run(a.phases, tuple(a.retry_status))


if __name__ == "__main__":
    sys.exit(main())
