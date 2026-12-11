"""RP1 sensitivity phase: the two released lasso tools in settings more favourable to them.

Declared in docs/reports/RP1-protocol.md, section 10, after the main grid
(results/rp1_repair, hash 02f3ef4459467c69), which stays the as-released result.

- S-SK  LTL-Sketcher with its solution-size bound (`global_variables.maximumSize`,
        released default 30) raised to SK_MAXSIZE.  Run on every task whose
        translated target t(phi*) has >= 30 nodes: on the others the target fits
        under the default bound, so the default cannot change the outcome.
- S-AT  ATLAS with the scope enlarged so that t(phi*) fits (oracle knowledge of
        the target size, like LTL-Sketcher's oracle sketch).  Run on every task
        whose target does not fit the main-grid scope.

Both are applied by patching module attributes at run time, so the main grid's
fingerprinted files are unchanged.  Same benchmark, arms, budget, CPUs, RSS cap
and wall cap as the main grid; one unit per worker process.

    RP1_OUT=results/rp1_repair python sens.py run
    RP1_OUT=results/rp1_repair python sens.py status
    (internal) python sens.py unit TASK ARM VARIANT OUT.json
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair import tools  # noqa: E402
from experiments.rp1_repair.common_rp1 import (ARMS, BENCH, BUDGET_S, CPUS, MEM_CAP, PYTHON,  # noqa: E402
                                               UNIT_TIMEOUT_S, code_hash)
from experiments.rp1_repair.core import from_str, size, to_lasso_ltl  # noqa: E402
from experiments.rp1_repair.driver import group_pids, tree_rss  # noqa: E402

SK_MAXSIZE = 200
SOUT = Path(__file__).resolve().parents[2] / "results" / "rp1_repair_sens"
UNITS = SOUT / "units.jsonl"
LOG = SOUT / "sens.log"
TMP = SOUT / "tmp"


def sens_hash():
    h = hashlib.sha256((code_hash() + Path(__file__).read_text()).encode())
    return h.hexdigest()[:16]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def tasks():
    with open(BENCH / "tasks.jsonl") as fh:
        return [json.loads(l) for l in fh]


def atlas_needs(t):
    """Scope slack that makes t(phi*) fit, or None if the main-grid scope already fits."""
    t0 = to_lasso_ltl(from_str(t["phi0"]))
    ts = to_lasso_ltl(from_str(t["phi_star"]))
    m = len(t["acts"])
    base = tools._nonliteral(t0) + (m + 1) + tools.ATLAS_SLACK
    need = tools._nonliteral(ts) + (m + 1)
    if need <= base:
        return None
    return need - tools._nonliteral(t0) - (m + 1) + tools.ATLAS_SLACK


def all_units():
    out = []
    for t in tasks():
        big = size(to_lasso_ltl(from_str(t["phi_star"]))) >= 30
        for arm in ARMS:
            if big:
                out.append((t["task_id"], arm, "S-SK"))
            if atlas_needs(t) is not None:
                out.append((t["task_id"], arm, "S-AT"))
    return out


def unit(task_id, arm, variant, out):
    from experiments.rp1_repair.score import score
    from experiments.rp1_repair.tasks import arms
    from experiments.rp1_repair.worker import load_task

    t0 = time.perf_counter()
    task = load_task(task_id)
    pos, neg = arms(task)[arm]
    phi0, phis = from_str(task["phi0"]), from_str(task["phi_star"])
    res = {"task_id": task_id, "cell": task["cell"], "arm": arm, "method": variant,
           "sens_hash": sens_hash(), "main_code_hash": code_hash(), "budget_s": BUDGET_S}
    with tempfile.TemporaryDirectory() as d:
        if variant == "S-SK":
            tools.SKETCH_DRIVER = tools.SKETCH_DRIVER.replace(
                "gv.print_output = False", f"gv.print_output = False\ngv.maximumSize = {SK_MAXSIZE}")
            assert f"gv.maximumSize = {SK_MAXSIZE}" in tools.SKETCH_DRIVER
            r = tools.run_sketcher(phi0, phis, task["acts"], pos, neg, BUDGET_S, d,
                                   sketch_ltlf=task["oracle_sketch"])
            r["sk_maxsize"] = SK_MAXSIZE
        elif variant == "S-AT":
            slack = atlas_needs(task)
            tools.ATLAS_SLACK = slack
            r = tools.run_atlas(phi0, phis, task["acts"], pos, neg, BUDGET_S, d)
            r["atlas_slack"] = slack
        else:
            raise ValueError(variant)
    f = r.pop("formula", None)
    if r.get("status") != "error":
        r.pop("raw_tail", None)
    res["method_result"] = r
    res["status"] = r.get("status")
    ts = time.perf_counter()
    res["score"] = score(task, pos, neg, f, "lasso")
    res["score_s"] = time.perf_counter() - ts
    res["wall_s"] = time.perf_counter() - t0
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def append(rec):
    with open(UNITS, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def done(h):
    if not UNITS.exists():
        return set()
    return {(r["task_id"], r["arm"], r["method"]) for r in map(json.loads, open(UNITS))
            if r.get("sens_hash") == h}


def run():
    SOUT.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(exist_ok=True)
    (SOUT / "sens.pid").write_text(str(os.getpid()))
    h = sens_hash()
    todo = [u for u in all_units() if u not in done(h)]
    log(f"sens start sens_hash={h} main_code_hash={code_hash()} todo={len(todo)} cpus={CPUS}")
    free, running, k = list(CPUS), {}, 0
    while todo or running:
        while free and todo:
            cpu, u = free.pop(0), todo.pop(0)
            k += 1
            out = str(TMP / f"unit_{cpu}.json")
            if os.path.exists(out):
                os.unlink(out)
            errf = open(TMP / f"unit_{cpu}.err", "w")
            p = subprocess.Popen(["taskset", "-c", str(cpu), str(PYTHON), __file__, "unit", *u, out],
                                 stdout=subprocess.DEVNULL, stderr=errf, start_new_session=True,
                                 env={**os.environ, "OMP_NUM_THREADS": "1"})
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
                if not why:
                    continue
                r["kill"] = why
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            left = [] if r["kill"] else group_pids(p.pid)
            if left or r["kill"]:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            r["errf"].close()
            task_id, arm, m = r["u"]
            wall = time.time() - r["t0"]
            base = {"task_id": task_id, "cell": task_id.split("|")[0], "arm": arm, "method": m,
                    "sens_hash": h}
            if r["kill"]:
                rec = {**base, "status": r["kill"].split(":")[0], "failure": r["kill"]}
            elif os.path.exists(r["out"]):
                rec = json.load(open(r["out"]))
            else:
                tail = open(TMP / f"unit_{cpu}.err").read()[-600:]
                rec = {**base, "status": "error", "failure": f"rc={p.returncode}: {tail}"}
            rec.update(driver_wall_s=wall, peak_tree_rss=r["peak"], cpu=cpu, leftover_procs=len(left),
                       finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            append(rec)
            log(f"[{k - len(running) + 1}] {task_id} {arm} {m} -> {rec.get('status')} ({wall:.1f}s, "
                f"eq={rec.get('score', {}).get('equiv_target')})")
            del running[cpu]
            free.append(cpu)
        (SOUT / "heartbeat").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("ALL_DONE")


def status():
    h = sens_hash()
    units = all_units()
    d = done(h)
    by = {}
    for u in units:
        by.setdefault(u[2], [0, 0])[0] += 1
        by[u[2]][1] += u in d
    print(f"sens_hash {h}: {len(d)}/{len(units)} units", {k: f"{v[1]}/{v[0]}" for k, v in by.items()})


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run()
    elif sys.argv[1] == "unit":
        unit(*sys.argv[2:6])
    else:
        status()
