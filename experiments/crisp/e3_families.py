"""Phase 2 (E3) driver: synthetic DFA-wall families, one released symbolic tool.

python experiments/crisp/e3_families.py <grid> [<grid> ...] [--out results/crisp/p2_e3]

Grids, in chain order:
  spot       Spot 2.16.3 `ltlf2dfa -H` alone under /usr/bin/time, address-space
             cap 2.5 GB (RLIMIT_AS, as in Phase 1) and 900 s; 5 reps. This
             places the DFA wall. F(a & X^k b) for k <= 20 is reused from Phase 1
             (results/crisp/p1/checks/spot_memory.jsonl, 3 reps) and not rerun.
  table      Spot + HOA parse + split/minimise -> int32 table, no runner (rep 0;
             a size, not a timing claim), gated against the family evaluator.
  admission  B's admission (existing MONA-based certificate inside src/, D-c),
             MONA timeout 900 s.
  timing     Phase 1 timing task (construction, gate, T(b) for b in {1, 128},
             capacity), 5 reps; 3 reps where a rep-0/1 worker exceeded 5 min.
  combined   End to end at the two largest sizes where the DFA runner built,
             K in {1, 10, 100, 1000}, b in {1, 128}, 5 reps.

Stop rule: once a (family, monitor) fails at rep 0 for some size, larger sizes
are recorded as not run. Raw rows go to <out>/raw/<grid>.jsonl (resumable;
nothing is overwritten). Workers run strictly one at a time.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BUILD_TIMEOUT_S, K_GRID, L, MEM_CAP, REPETITIONS, REPO, SEEDS, SPOT_BIN, WORKER_TIMEOUT_S,
    append_jsonl, loadavg, manifest, read_jsonl, run_worker,
)
import families  # noqa: E402
from spot_dfa import to_spot  # noqa: E402

OUT = REPO / "results/crisp/p2_e3"
P1 = REPO / "results/crisp/p1"
SIZES = {
    "resp": list(range(2, 33, 2)),
    "delayG": list(range(1, 25)),
    "delayF": list(range(1, 25)),
}
MONITORS = {
    "resp": ("DFA", "root", "B", "DeepDFA", "P"),
    "delayG": ("DFA", "root", "B", "DeepDFA", "P"),
    # delayF: DFA, B, DeepDFA, P up to k=20 are Phase 1 rows (reused, not rerun).
    "delayF": ("root", "DFA", "B"),
}
DELAYF_P1_MAX = 20
SLOW_S = 300  # 3-rep exception threshold (author-approved 2026-11-24)
BATCHES_P2 = (1, 128)


def base_cfg(fam, size):
    f, atoms, alphabet, _ = families.spec(fam, size)
    return dict(family=fam, size=size, formula_id=f"{fam}_{size}", formula=f, atoms=list(atoms),
                alphabet=alphabet, L=L, source="family", spot_timeout_s=BUILD_TIMEOUT_S)


def key_of(cfg):
    return json.dumps({k: v for k, v in cfg.items() if k != "formula"}, sort_keys=True)


def first_fail(rows, fam, mon=None):
    """Smallest size at which rep 0 failed (status not ok), or None."""
    bad = [r["size"] for r in rows if r["family"] == fam and r.get("rep") == 0
           and (mon is None or r.get("monitor") == mon)
           and r["status"] not in ("ok", "not_run", "not_admitted")]
    return min(bad) if bad else None


# ------------------------------------------------------------------ spot ----
def spot_once(formula):
    """Spot alone: wall time, peak RSS (from /usr/bin/time), states from the HOA
    header. RLIMIT_AS = 2.5 GB as in Phase 1; killed (with its process group)
    at 900 s by coreutils timeout."""
    with tempfile.TemporaryDirectory() as d:
        src, hoa = Path(d) / "f.ltlf", Path(d) / "out.hoa"
        src.write_text(to_spot(formula) + "\n")
        cmd = (f"ulimit -v {MEM_CAP // 1024}; exec timeout -s KILL {BUILD_TIMEOUT_S} "
               f"/usr/bin/time -f 'TIME %M %e %x' {SPOT_BIN} -F {src} -H > {hoa}")
        t0 = time.perf_counter()
        p = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True)
        wall = time.perf_counter() - t0
        line = [x for x in p.stderr.splitlines() if x.startswith("TIME ")]
        row = {"spot_wall_outer_s": wall, "sh_rc": p.returncode, "stderr_tail": p.stderr[-300:]}
        if line:
            _, kb, w, rc = line[-1].split()
            row.update(spot_maxrss_bytes=int(kb) * 1024, spot_wall_s=float(w), spot_rc=int(rc))
        states = None
        if hoa.exists() and hoa.stat().st_size:
            row["hoa_bytes"] = hoa.stat().st_size
            with open(hoa) as fh:
                for i, ln in enumerate(fh):
                    if ln.startswith("States:"):
                        states = int(ln.split()[1])
                        break
                    if i > 50:
                        break
        row["spot_states"] = states
    ok = line and row.get("spot_rc") == 0 and states is not None
    if ok:
        row["status"] = "ok"
    elif p.returncode in (124, 137) or wall >= BUILD_TIMEOUT_S:
        row.update(status="cap", failure_reason=f"Spot exceeded {BUILD_TIMEOUT_S} s")
    else:
        row.update(status="cap", failure_reason="Spot failed under the 2.5 GB address-space cap "
                   f"(rc={row.get('spot_rc', p.returncode)}): {p.stderr.strip()[-160:]}")
    return row


def grid_spot(out):
    path = out / "raw" / "spot.jsonl"
    for fam in ("delayG", "resp", "delayF"):
        for size in SIZES[fam]:
            if fam == "delayF" and size <= DELAYF_P1_MAX:
                continue  # Phase 1 rows reused
            for rep in range(REPETITIONS):
                cfg = {**base_cfg(fam, size), "task": "spot", "rep": rep}
                rows = read_jsonl(path)
                if key_of(cfg) in {key_of({k: r[k] for k in r.get("_cfg_keys", []) if k in r}) for r in rows}:
                    continue
                ff = first_fail(rows, fam)
                la = loadavg()
                if ff is not None and (size > ff or (size == ff and rep > 0)):
                    res = {**cfg, "status": "not_run", "failure_reason": f"stopped: Spot failed at size {ff}"}
                else:
                    res = {**cfg, **spot_once(cfg["formula"])}
                res.pop("formula")
                res.update(_cfg_keys=sorted(cfg), loadavg_start=la, loadavg_end=loadavg(),
                           started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                append_jsonl(path, res)
                print(f"[spot] {fam} {size} r{rep} -> {res['status']} "
                      f"{res.get('spot_states')} states {res.get('spot_maxrss_bytes', 0) // 2**20} MiB "
                      f"{res.get('spot_wall_s', '')} s {res.get('failure_reason', '')[:100]}", flush=True)


# ------------------------------------------------------- worker grids -------
def spot_wall(out, fam):
    """Smallest size at which Spot itself failed (Phase 2 rows), or None."""
    return first_fail(read_jsonl(out / "raw" / "spot.jsonl"), fam)


def b_admitted(out, fam, size):
    rows = [r for r in read_jsonl(out / "raw" / "admission.jsonl")
            if r["family"] == fam and r["size"] == size and r.get("rep") == 0]
    if fam == "delayF":
        return True  # admitted at every k in Phase 1 (skeleton independent of k)
    if fam == "resp":  # checked at n = 1, 2, 3; included only if admitted at every checked n
        rows = [r for r in read_jsonl(out / "raw" / "admission.jsonl")
                if r["family"] == "resp" and r.get("rep") == 0]
        return bool(rows) and all(r.get("admitted") for r in rows)
    return bool(rows) and bool(rows[0].get("admitted"))


def g_table(out):
    for fam in ("delayG", "resp", "delayF"):
        wall = spot_wall(out, fam)
        for size in SIZES[fam]:
            if fam == "delayF" and size <= DELAYF_P1_MAX:
                continue
            if wall is not None and size >= wall:
                continue  # Spot itself does not build here
            yield {**base_cfg(fam, size), "task": "table", "monitor": "table", "seed": SEEDS[0], "rep": 0}


def g_admission(out):
    for size in SIZES["delayG"]:
        for rep in range(REPETITIONS if size in (1, 4, 8, 12, 16, 20, 24) else 1):
            yield {**base_cfg("delayG", size), "task": "admission", "monitor": "B", "rep": rep,
                   "mona_timeout_s": BUILD_TIMEOUT_S}
    for n in (1, 2, 3):
        yield {**base_cfg("resp", n), "task": "admission", "monitor": "B", "rep": 0,
               "mona_timeout_s": BUILD_TIMEOUT_S}


def g_timing(out):
    for fam in ("delayG", "resp", "delayF"):
        wall = spot_wall(out, fam)
        for mon in MONITORS[fam]:
            for size in SIZES[fam]:
                if fam == "delayF" and mon != "root" and size <= DELAYF_P1_MAX:
                    continue
                for rep in range(REPETITIONS):
                    cfg = {**base_cfg(fam, size), "task": "timing", "monitor": mon, "mode": "capacity",
                           "batches": list(BATCHES_P2), "seed": SEEDS[rep], "rep": rep,
                           "spot_check": size <= 12}
                    cfg["_skip"] = None
                    if mon in ("DFA", "DeepDFA") and wall is not None and size >= wall:
                        cfg["_skip"] = f"not run: Spot itself fails at size {wall} (DFA wall)"
                    elif mon == "B" and not b_admitted(out, fam, size):
                        cfg["_skip"] = "not run: B not admitted (existing MONA-based certificate, D-c)"
                    yield cfg


def g_combined(out):
    rows = read_jsonl(out / "raw" / "timing.jsonl")
    for fam in ("delayG", "resp", "delayF"):
        built = sorted({r["size"] for r in rows if r["family"] == fam and r["monitor"] == "DFA"
                        and r["status"] == "ok" and r.get("rep") == 0})
        if fam == "delayF":
            built = []  # Phase 1 combined_compact covers k = 12 and 20
        for size in built[-2:]:
            for mon in ("DFA", "root", "B", "DeepDFA", "P"):
                for b in BATCHES_P2:
                    for K in K_GRID:
                        for rep in range(REPETITIONS):
                            yield {**base_cfg(fam, size), "task": "combined", "monitor": mon, "b": b, "K": K,
                                   "seed": SEEDS[rep], "rep": rep, "mode": "capacity"}


def g_rootfix(out):
    """Correction (WS-A, 2026-11-24): in the timing grid, resp root at n = 12 was
    killed by the worker's optional Spot cross-check (spot_check = size <= 12, and
    Spot itself fails at n = 12), not by the root network: the stderr stage marker
    was '[stage] spot' at 0.5 GB. The stop rule then marked n >= 14 not run. This
    grid reruns the root network at and past the Spot wall without the Spot
    cross-check (gate against the direct evaluator only), into raw/rootfix.jsonl.
    The original timing rows are kept unchanged."""
    for fam in ("resp",):
        wall = spot_wall(out, fam)
        for size in SIZES[fam]:
            if wall is None or size < wall:
                continue
            for rep in range(REPETITIONS):
                yield {**base_cfg(fam, size), "task": "timing", "monitor": "root", "mode": "capacity",
                       "batches": list(BATCHES_P2), "seed": SEEDS[rep], "rep": rep,
                       "spot_check": False, "_skip": None}


GRIDS = {"table": g_table, "admission": g_admission, "timing": g_timing, "combined": g_combined,
         "rootfix": g_rootfix}


def skip_reason(grid, cfg, rows, out):
    if cfg.get("_skip"):
        return cfg["_skip"]
    same = [r for r in rows if r["family"] == cfg["family"] and r["monitor"] == cfg["monitor"]]
    if grid in ("timing", "rootfix"):
        ff = first_fail(same, cfg["family"], cfg["monitor"])
        if ff is not None and (cfg["size"] > ff or (cfg["size"] == ff and cfg["rep"] > 0)):
            return f"stopped: failed at size {ff} (rep 0)"
        slow = [r for r in same if r["size"] == cfg["size"] and r.get("rep") in (0, 1)
                and r.get("worker_wall_s", 0) > SLOW_S]
        if slow and cfg["rep"] >= 3:
            return ("not run: 3-rep exception (author-approved 2026-11-24): a rep-0/1 worker took "
                    f"{max(r['worker_wall_s'] for r in slow):.0f} s > {SLOW_S} s")
    if grid == "combined":
        t = [r for r in read_jsonl(out / "raw" / "timing.jsonl")
             if r["family"] == cfg["family"] and r["size"] == cfg["size"] and r["monitor"] == cfg["monitor"]]
        ok = [r for r in t if r["status"] == "ok"]
        if not ok:
            return "not run: monitor did not build in the timing grid" if t else "not run: no timing row"
        T = [x["s_per_trace"] for r in ok for x in r["rows"] if x["batch"] == cfg["b"] and x["status"] == "ok"]
        if not T:
            return f"not run: batch {cfg['b']} capped in the timing grid"
        C = sorted(r["construction_s"] for r in ok)[len(ok) // 2]
        est = C + cfg["K"] * sorted(T)[len(T) // 2]
        if est > 0.8 * WORKER_TIMEOUT_S:
            return f"not run: estimated C+K*T = {est:.0f} s exceeds 80% of the {WORKER_TIMEOUT_S} s cap"
        slow = [r for r in same if r["size"] == cfg["size"] and r.get("rep") in (0, 1)
                and r["b"] == cfg["b"] and r["K"] == cfg["K"] and r.get("worker_wall_s", 0) > SLOW_S]
        if slow and cfg["rep"] >= 3:
            return f"not run: 3-rep exception (author-approved 2026-11-24): worker > {SLOW_S} s"
    return None


def run_grid(grid, out):
    path = out / "raw" / f"{grid}.jsonl"
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (out / "manifests" / f"{grid}_{stamp}.json").write_text(json.dumps(manifest({"grid": grid, "phase": 2}), indent=1))
    if grid == "spot":
        return grid_spot(out)
    n = 0
    for cfg in GRIDS[grid](out):  # lazily: skip rules read rows written so far
        n += 1
        rows = read_jsonl(path)
        cfg_run = {k: v for k, v in cfg.items() if k != "_skip"}
        if key_of(cfg_run) in {key_of({k: r[k] for k in r.get("_cfg_keys", []) if k in r}) for r in rows}:
            continue
        reason = skip_reason(grid, cfg, rows, out)
        la0 = loadavg()
        t0 = time.time()
        if reason:
            res = {**cfg_run, "status": "not_run", "failure_reason": reason}
        else:
            res = run_worker(cfg_run, timeout=WORKER_TIMEOUT_S)
        if len(str(res.get("formula", ""))) > 300:
            res["formula"] = str(res["formula"])[:300] + "..."
        res.pop("constraints", None)
        res.update(_cfg_keys=sorted(cfg_run), loadavg_start=la0, loadavg_end=loadavg(),
                   started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)))
        append_jsonl(path, res)
        print(f"[{grid}] {n} {cfg['family']} n/k={cfg['size']} {cfg['monitor']} K={cfg.get('K', '')} "
              f"b={cfg.get('b', '')} r{cfg['rep']} -> {res['status']} {res.get('failure_reason', '')[:110]} "
              f"({res.get('worker_wall_s', 0):.1f}s, load {la0[0]:.2f})", flush=True)
        if res["status"] == "gate_fail":
            print(f"[{grid}] CORRECTNESS GATE FAILED; stopping. {json.dumps(res.get('gate'))[:800]}", flush=True)
            sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+", choices=["spot", *GRIDS])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--smoke", type=int, default=0,
                    help="smoke test only: cap every size grid at this value and use 1 rep")
    a = ap.parse_args()
    if a.smoke:
        global REPETITIONS
        for f in SIZES:
            SIZES[f] = [x for x in SIZES[f] if x <= a.smoke]
        REPETITIONS = 1
    for g in a.grids:
        run_grid(g, Path(a.out))


if __name__ == "__main__":
    main()
