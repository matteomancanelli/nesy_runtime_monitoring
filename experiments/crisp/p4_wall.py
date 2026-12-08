"""Phase 4 (WS-A, author decision 2.2, confirmed 2026-12-05): extend the wall points.

(a) Root network on G(a -> X^k b), k = 25..32: the Phase 2 E3 timing task
    unchanged (fresh worker, 1 thread, 2.5 GB process-tree RSS watchdog,
    1,800 s worker cap, 5 reps, capacity mode, L = 32, b in {1, 128}). It
    gates stop-now and final bits against the direct family evaluator
    (families.FamilyReference) on the timed traces and the gate traces. Spot
    cross-check off, because Spot fails at k = 22. Stop rule as in Phase 2: a
    rep-0 failure marks larger k not run.
(b) One Spot build (ltlf2dfa -H, Spot 2.16.3, its default MTDFA pipeline) on
    n = 11 disjoint responses, alone, under the Phase 2 caps (ulimit -v 2.5 GB,
    900 s). Records ok or failure (bad_alloc / BDD out of memory), peak RSS
    (/usr/bin/time) and wall time. This is the only memory-heavy unit.

Order and isolation: with --wait the script first polls every 60 s for
ALL_DONE in results/crisp/p3_multilog/driver.log, so nothing here overlaps
Phase 3. Then it runs (a), then (b). One JSONL record per unit in
results/crisp/p4_wall/raw/{root,spot}.jsonl; recorded units are skipped on
restart.

Resume (or start) from the repo root:
    setsid nohup data/venv-deepdfa/bin/python experiments/crisp/p4_wall.py --wait \\
        >> results/crisp/p4_wall/p4.log 2>&1 < /dev/null &
Test (a) at one k without waiting and without touching the results:
    data/venv-deepdfa/bin/python experiments/crisp/p4_wall.py --test-k 25 --out <scratch dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPETITIONS, REPO, SEEDS, WORKER_TIMEOUT_S, append_jsonl, loadavg, read_jsonl, run_worker  # noqa: E402
from e3_families import BATCHES_P2, base_cfg, key_of, spot_once  # noqa: E402

OUT = REPO / "results/crisp/p4_wall"
P3_LOG = REPO / "results/crisp/p3_multilog/driver.log"
ROOT_K = list(range(25, 33))
SPOT_UNITS = [("resp", 11)]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def recorded(path):
    return {key_of({k: r[k] for k in r.get("_cfg_keys", []) if k in r}) for r in read_jsonl(path)}


def run_root(out: Path, ks):
    path = out / "raw" / "root.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    for k in ks:
        for rep in range(REPETITIONS):
            cfg = {**base_cfg("delayG", k), "task": "timing", "monitor": "root", "mode": "capacity",
                   "batches": list(BATCHES_P2), "seed": SEEDS[rep], "rep": rep, "spot_check": False}
            if key_of(cfg) in recorded(path):
                continue
            rows = read_jsonl(path)
            bad = [r["size"] for r in rows if r.get("rep") == 0 and r["status"] not in ("ok", "not_run")]
            la0, t0 = loadavg(), time.time()
            if bad and (k > min(bad) or (k == min(bad) and rep > 0)):
                res = {**cfg, "status": "not_run", "failure_reason": f"stopped: failed at size {min(bad)} (rep 0)"}
            else:
                res = run_worker(cfg, timeout=WORKER_TIMEOUT_S)
            res.pop("constraints", None)
            res.update(_cfg_keys=sorted(cfg), loadavg_start=la0, loadavg_end=loadavg(),
                       started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)))
            append_jsonl(path, res)
            g = res.get("gate") or {}
            log(f"[root] k={k} r{rep} -> {res['status']} roots={(res.get('stats') or {}).get('roots')} "
                f"C={res.get('construction_s', 0):.3f}s gate={g.get('ok')} "
                f"prefixes={g.get('prefixes', 0) + (g.get('gate_traces') or {}).get('prefixes', 0)} "
                f"{res.get('failure_reason', '')[:100]} ({res.get('worker_wall_s', 0):.1f}s)")
            if res["status"] == "gate_fail":
                log("[root] CORRECTNESS GATE FAILED; stopping (bug report, not a result)")
                return False
    return True


def run_spot(out: Path):
    path = out / "raw" / "spot.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    for fam, size in SPOT_UNITS:
        cfg = {**base_cfg(fam, size), "task": "spot", "rep": 0}
        if key_of(cfg) in recorded(path):
            continue
        la0, t0 = loadavg(), time.time()
        res = {**cfg, **spot_once(cfg["formula"])}
        res.pop("formula")
        res.update(_cfg_keys=sorted(cfg), loadavg_start=la0, loadavg_end=loadavg(),
                   started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)))
        append_jsonl(path, res)
        log(f"[spot] {fam} n={size} -> {res['status']} states={res.get('spot_states')} "
            f"peak={res.get('spot_maxrss_bytes', 0) / 2**20:.0f} MiB wall={res.get('spot_wall_s')} s "
            f"{res.get('failure_reason', '')[:120]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true", help="wait for Phase 3 ALL_DONE first (polls every 60 s)")
    ap.add_argument("--test-k", type=int, default=None, help="run (a) at this k only, nothing else")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.test_k is not None:
        run_root(out, [a.test_k])
        return 0
    if a.wait:
        log("waiting for ALL_DONE in " + str(P3_LOG.relative_to(REPO)))
        while not (P3_LOG.exists() and "ALL_DONE" in P3_LOG.read_text()):
            time.sleep(60)
        log("Phase 3 ALL_DONE seen")
    if not run_root(out, ROOT_K):
        return 2
    run_spot(out)
    log("P4_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
