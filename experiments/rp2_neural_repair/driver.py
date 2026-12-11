"""RP2 driver (adapted from the RP1 driver): resumable, parallel, append-only JSONL.

    python driver.py run [--limit-tasks N] [--methods A,B]   # N = first N tasks per cell (pilot)
    python driver.py status

Units = (task, arm, method): first the replication set E2 (hard cells, seeds
8000-8009; NR, NR-bb and the grammar baselines), then E1 (the frozen RP1
benchmark; NR and NR-bb). Within a set, ordered by task index first. A unit
already in raw/units.jsonl with the current code hash is skipped. Each unit runs
`worker.py` in its own session, pinned with taskset to one CPU of CPUS, under
a process-tree RSS cap (MEM_CAP, polled every 0.5 s) and a wall cap
(UNIT_TIMEOUT_S). Outcomes: the worker's status, or cap / timeout / error.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import TASKS_PER_CELL, cells  # noqa: E402
from experiments.rp2_neural_repair.common_rp2 import (ARMS1, ARMS2, BENCH1, BENCH2, CPUS, HARD,  # noqa: E402
                                                      MEM_CAP, METHODS1, METHODS2, OUT, PYTHON,
                                                      SEEDS_REP, UNIT_TIMEOUT_S, code_hash)

METHODS = tuple(dict.fromkeys(METHODS2 + METHODS1))

RAW = OUT / "raw"
UNITS = RAW / "units.jsonl"
LOG = OUT / "driver.log"
TMP = OUT / "tmp"
WORKER = Path(__file__).with_name("worker.py")
PAGE = os.sysconf("SC_PAGE_SIZE")


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def all_units(limit=None):
    out = []
    n2 = len(SEEDS_REP) if limit is None else min(limit, len(SEEDS_REP))
    for i in range(n2):
        for name in HARD:
            for arm in ARMS2:
                for m in METHODS2:
                    out.append((f"{name}|rep{i}", arm, m))
    n1 = TASKS_PER_CELL if limit is None else min(limit, TASKS_PER_CELL)
    for i in range(n1):
        for name, _d in cells():
            for arm in ARMS1:
                for m in METHODS1:
                    out.append((f"{name}|{i}", arm, m))
    return out


def done_units(h):
    done = set()
    if UNITS.exists():
        for line in open(UNITS):
            r = json.loads(line)
            if r.get("code_hash") == h:
                done.add((r["task_id"], r["arm"], r["method"]))
    return done


def group_pids(pgid):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as fh:
                if int(fh.read().rsplit(")", 1)[1].split()[2]) == pgid:
                    out.append(int(p))
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
    return out


def tree_rss(pgid):
    tot = 0
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            with open(f"/proc/{p}/stat") as fh:
                st = fh.read().rsplit(")", 1)[1].split()
            if int(st[2]) != pgid:
                continue
            with open(f"/proc/{p}/statm") as fh:
                tot += int(fh.read().split()[1]) * PAGE
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
    return tot


def append(rec):
    with open(UNITS, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def run(limit=None, methods=None):
    RAW.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    if not (BENCH1.exists() and BENCH2.exists()):
        sys.exit("benchmark missing: run build_rep.py first")
    h = code_hash()
    (OUT / "driver.pid").write_text(str(os.getpid()))
    todo = [u for u in all_units(limit) if u not in done_units(h) and (methods is None or u[2] in methods)]
    log(f"driver start code_hash={h} todo={len(todo)} cpus={CPUS} limit={limit} methods={methods}")
    free = list(CPUS)
    running = {}   # cpu -> dict
    last_beat = 0.0
    k = 0
    while todo or running:
        while free and todo:
            cpu = free.pop(0)
            u = todo.pop(0)
            k += 1
            out = str(TMP / f"unit_{cpu}.json")
            if os.path.exists(out):
                os.unlink(out)
            errf = open(TMP / f"unit_{cpu}.err", "w")
            p = subprocess.Popen(["taskset", "-c", str(cpu), str(PYTHON), str(WORKER), *u, out],
                                 stdout=subprocess.DEVNULL, stderr=errf, start_new_session=True,
                                 env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                                      "OPENBLAS_NUM_THREADS": "1"})
            running[cpu] = {"u": u, "p": p, "t0": time.time(), "out": out, "errf": errf, "peak": 0,
                            "kill": None}
        time.sleep(0.5)
        for cpu in list(running):
            r = running[cpu]
            p = r["p"]
            if p.poll() is None:
                rss = tree_rss(p.pid)
                r["peak"] = max(r["peak"], rss)
                why = None
                if rss > MEM_CAP:
                    why = f"cap: process tree RSS {rss} > {MEM_CAP}"
                elif time.time() - r["t0"] > UNIT_TIMEOUT_S:
                    why = f"timeout: wall > {UNIT_TIMEOUT_S} s"
                if why:
                    r["kill"] = why
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
                else:
                    continue
            # Reap anything the unit left behind in its group (e.g. a tool's solver child),
            # so it cannot keep running on this CPU during later units.
            left = [] if r["kill"] else group_pids(p.pid)   # after a kill the group is already dying
            if left or r["kill"]:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            r["errf"].close()
            task_id, arm, m = r["u"]
            wall = time.time() - r["t0"]
            if r["kill"]:
                rec = {"task_id": task_id, "cell": task_id.split("|")[0], "arm": arm, "method": m,
                       "code_hash": h, "status": r["kill"].split(":")[0], "failure": r["kill"]}
            elif os.path.exists(r["out"]):
                rec = json.load(open(r["out"]))
            else:
                tail = open(TMP / f"unit_{cpu}.err").read()[-600:]
                rec = {"task_id": task_id, "cell": task_id.split("|")[0], "arm": arm, "method": m,
                       "code_hash": h, "status": "error", "failure": f"rc={p.returncode}: {tail}"}
            rec.update(driver_wall_s=wall, peak_tree_rss=r["peak"], cpu=cpu, leftover_procs=len(left),
                       finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            append(rec)
            log(f"[{k - len(running) + 1}] {task_id} {arm} {m} -> {rec.get('status')} "
                f"({wall:.1f}s, succ={rec.get('score', {}).get('objective_success')})")
            del running[cpu]
            free.append(cpu)
        if time.time() - last_beat > 60:
            (OUT / "heartbeat").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            last_beat = time.time()
    log("ALL_DONE")


def status():
    h = code_hash()
    recs = [json.loads(l) for l in open(UNITS)] if UNITS.exists() else []
    recs = [r for r in recs if r.get("code_hash") == h]
    total = len(all_units())
    by = {}
    for r in recs:
        by.setdefault(r["method"], []).append(r)
    print(f"code_hash {h}: {len(recs)}/{total} units")
    rem = 0.0
    done = {(r["task_id"], r["arm"], r["method"]) for r in recs}
    todo = [u for u in all_units() if u not in done]
    for m in METHODS:
        rs = by.get(m, [])
        st = {}
        for r in rs:
            st[r.get("status")] = st.get(r.get("status"), 0) + 1
        mean = sum(r.get("driver_wall_s", 0) for r in rs) / len(rs) if rs else 30.0
        left = sum(1 for u in todo if u[2] == m)
        rem += mean * left
        print(f"  {m:10s} done {len(rs):5d} left {left:5d} mean {mean:6.1f}s  {st}")
    print(f"ETA ~ {rem / len(CPUS) / 3600:.1f} h with {len(CPUS)} workers")
    if (OUT / "heartbeat").exists():
        print("heartbeat", (OUT / "heartbeat").read_text())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        lim = int(sys.argv[sys.argv.index("--limit-tasks") + 1]) if "--limit-tasks" in sys.argv else None
        mets = (set(sys.argv[sys.argv.index("--methods") + 1].split(","))
                if "--methods" in sys.argv else None)
        run(lim, mets)
    else:
        status()
