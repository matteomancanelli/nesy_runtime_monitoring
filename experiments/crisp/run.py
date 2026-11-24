"""Phase-1 driver: python run.py <grid> [<grid> ...] [--out results/crisp/p1]

Grids: synthetic, streaming, admission, combined_syn, compact, combined_compact,
reallog_timing, reallog_attempts, reallog_combined, reallog_full_root.

Workers run strictly one at a time. Raw rows are appended to
<out>/raw/<grid>.jsonl; configurations already present are skipped (resume),
nothing is overwritten.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    BATCHES, K_GRID, L, REPETITIONS, REPO, SEEDS, WORKER_TIMEOUT_S, append_jsonl,
    loadavg, manifest, read_jsonl, run_worker,
)

SYN = [
    ("nested_next_control", "X X a", ("a",), ("O", "B", "B+", "P")),
    ("ijcnn_balanced_n4", "F(((a & b) | ((a & c) | (a & d))))", ("a", "b", "c", "d"),
     ("O", "B", "B+", "P")),
    ("eventual_next_alias", "F (a & X b)", ("a", "b"), ("B", "B+", "P")),
    ("next_offset_alias", "(X a) & X (X a)", ("a",), ("B", "B+", "P")),
    ("globally_next_alias", "G X a", ("a",), ("B", "B+", "P")),
    ("until_next_alias", "a U (b & X c)", ("a", "b", "c"), ("B", "B+", "P")),
    ("response", "G(a -> F b)", ("a", "b"), ("P",)),
]
MODELS = str(REPO / "results/winkler_pm/models_i0.75__s0.8.json")
MODEL_ID = "bpic2017_loan__i0.75__s0.8"
BPIC_ATOMS = tuple(f"a{i}" for i in range(9))
BPIC_CASES = 31509
K_MAX = 20


def delay_formula(k):
    return "F (a & " + "X " * k + "b)"


def key_of(cfg):
    drop = {"formula", "constraints_from"}
    return json.dumps({k: v for k, v in cfg.items() if k not in drop}, sort_keys=True)


def syn_cfg(fid, formula, atoms, **kw):
    return dict(formula_id=fid, formula=formula, atoms=list(atoms), alphabet="boolean",
                L=L, source="bernoulli", **kw)


def bpic_cfg(**kw):
    return dict(formula_id="bpic2017", constraints_from=[MODELS, MODEL_ID], atoms=list(BPIC_ATOMS),
                alphabet="onehot", source="bpic2017", **kw)


# ---------------------------------------------------------------- grids -----
def g_synthetic():
    for fid, f, atoms, rr in SYN:
        for mon in ("DFA", "DeepDFA") + rr:
            for mode in ("capacity", "deployment"):
                for rep in range(REPETITIONS):
                    yield syn_cfg(fid, f, atoms, task="timing", monitor=mon, mode=mode,
                                  batches=list(BATCHES), seed=SEEDS[rep], rep=rep)


def g_streaming():
    cases = [(fid, f, atoms, "bernoulli") for fid, f, atoms, rr in SYN if "B" in rr]
    cases.append(("globally_next_alias", "G X a", ("a",), "all_true"))
    for fid, f, atoms, src in cases:
        for mon in ("B", "B+"):
            for rep in range(REPETITIONS):
                c = syn_cfg(fid, f, atoms, task="streaming", monitor=mon, seed=SEEDS[rep], rep=rep)
                c["source"] = src
                yield c


def g_admission():
    for fid, f, atoms, _ in SYN:
        for mon in ("O", "B"):
            for rep in range(REPETITIONS):
                yield syn_cfg(fid, f, atoms, task="admission", monitor=mon, rep=rep)
    for k in (1, 4, 8, 12, 16, 20):
        for rep in range(REPETITIONS):
            yield syn_cfg(f"delay_k{k}", delay_formula(k), ("a", "b"), task="admission",
                          monitor="B", rep=rep, k=k)


def g_combined_syn():
    fid, f, atoms, rr = SYN[1]
    for mon in ("DFA", "DeepDFA") + rr:
        for b in (1, 128):
            for K in K_GRID:
                for rep in range(REPETITIONS):
                    yield syn_cfg(fid, f, atoms, task="combined", monitor=mon, b=b, K=K,
                                  seed=SEEDS[rep], rep=rep, mode="capacity")


COMPACT_MONITORS = ("DFA", "B", "DeepDFA", "B+", "P")


def g_compact():
    for k in range(1, K_MAX + 1):
        for mon in COMPACT_MONITORS:
            for rep in range(REPETITIONS):
                yield syn_cfg(f"delay_k{k}", delay_formula(k), ("a", "b"), task="timing",
                              monitor=mon, mode="capacity", batches=list(BATCHES),
                              seed=SEEDS[rep], rep=rep, k=k)


def g_combined_compact():
    for k in (12, K_MAX):
        for mon in COMPACT_MONITORS:
            for b in (1, 128):
                for K in K_GRID:
                    for rep in range(REPETITIONS):
                        yield syn_cfg(f"delay_k{k}", delay_formula(k), ("a", "b"), task="combined",
                                      monitor=mon, b=b, K=K, seed=SEEDS[rep], rep=rep, k=k,
                                      mode="capacity")


def g_reallog_timing():
    for mon in ("DFA", "DeepDFA", "root"):
        for rep in range(REPETITIONS):
            yield bpic_cfg(task="timing", monitor=mon, mode="capacity", batches=list(BATCHES),
                           seed=SEEDS[rep], rep=rep)


def g_reallog_attempts():
    # Whole conjunction with the constructions that need admission or eager search.
    yield bpic_cfg(task="admission", monitor="O", rep=0)
    yield bpic_cfg(task="admission", monitor="B", rep=0)
    # Released ltlf2dfa caps MONA at 30 s (rows above); retry with 1,500 s,
    # inside the 1,800 s worker timeout.
    yield bpic_cfg(task="admission", monitor="O", rep=0, mona_timeout_s=1500)
    yield bpic_cfg(task="admission", monitor="B", rep=0, mona_timeout_s=1500)
    yield bpic_cfg(task="timing", monitor="P", mode="capacity", batches=[128], seed=SEEDS[0], rep=0)
    yield bpic_cfg(task="timing", monitor="O", mode="capacity", batches=[128], seed=SEEDS[0], rep=0)


def g_reallog_combined():
    for mon, bs in (("DFA", (1, 128)), ("DeepDFA", (1, 128)), ("root", (128,))):
        for b in bs:
            for K in K_GRID + ((BPIC_CASES,) if mon != "root" else ()):
                for rep in range(REPETITIONS):
                    yield bpic_cfg(task="combined", monitor=mon, b=b, K=K, seed=SEEDS[rep], rep=rep,
                                   mode="capacity")


def g_reallog_full_root():
    yield bpic_cfg(task="combined", monitor="root", b=128, K=BPIC_CASES, seed=SEEDS[0], rep=0,
                   mode="capacity", single_measurement=True)


GRIDS = {
    "synthetic": g_synthetic, "streaming": g_streaming, "admission": g_admission,
    "combined_syn": g_combined_syn, "compact": g_compact, "combined_compact": g_combined_compact,
    "reallog_timing": g_reallog_timing, "reallog_attempts": g_reallog_attempts,
    "reallog_combined": g_reallog_combined, "reallog_full_root": g_reallog_full_root,
}
TIMEOUT = {"reallog_full_root": 6 * 3600, "reallog_combined": 3600}


# ----------------------------------------------------------- skip rules -----
def stopped(grid, cfg, rows):
    """Stop rule: once a (monitor) fails to build at some k in the compact
    grid, larger k are recorded as not run (the cap and stage are in the
    failing row)."""
    if grid not in ("compact", "combined_compact"):
        return None
    src = rows if grid == "compact" else None
    if src is None:
        return None
    for r in src:
        if r["monitor"] != cfg["monitor"] or r.get("rep") != 0 or "rows" in r:
            continue
        if r["status"] not in ("cap", "error", "not_run"):
            continue
        if r.get("k", 0) < cfg["k"] or (r.get("k") == cfg["k"] and cfg["rep"] > 0):
            return f"stopped: build failed at k={r['k']} ({r.get('failure_reason', '')[:120]})"
    return None


def audit_cut(grid, cfg):
    """Dashboard audit 2026-11-23 (author approved), item 8: the P block of
    combined_compact at k=12 is reduced to rep 0 and K in {1, 1000}."""
    if (grid == "combined_compact" and cfg["monitor"] == "P" and cfg.get("k") == 12
            and (cfg["rep"] != 0 or cfg["K"] not in (1, 1000))):
        return ("not run: cut by dashboard audit 2026-11-23 (author approved); P block at k=12 "
                "reduced to rep 0 and K in {1, 1000} (each run rebuilds P, about 450 s)")
    return None


def estimate_exceeds(grid, cfg, out):
    """Skip combined cells whose estimate C + K*T(b) from the timing grid exceeds the cap."""
    if grid not in ("combined_compact", "combined_syn", "reallog_combined"):
        return None
    src = {"combined_compact": "compact", "combined_syn": "synthetic",
           "reallog_combined": "reallog_timing"}[grid]
    rows = [r for r in read_jsonl(out / "raw" / f"{src}.jsonl")
            if r.get("formula_id") == cfg["formula_id"] and r["monitor"] == cfg["monitor"]
            and r.get("mode", "capacity") == "capacity"]
    built = [r for r in rows if r["status"] == "ok"]
    if not built:
        return "not run: monitor did not build in the timing grid" if rows else None
    T = [x["s_per_trace"] for r in built for x in r["rows"] if x["batch"] == cfg["b"] and x["status"] == "ok"]
    if not T:
        return f"not run: batch {cfg['b']} capped in the timing grid"
    C = sorted(r["construction_s"] for r in built)[len(built) // 2]
    est = C + cfg["K"] * sorted(T)[len(T) // 2]
    limit = TIMEOUT.get(grid, WORKER_TIMEOUT_S)
    if est > 0.8 * limit:
        return f"not run: estimated C+K*T = {est:.0f} s exceeds 80% of the {limit} s cap"
    return None


def run_grid(grid, out, defer=()):
    """defer: monitors skipped in this invocation and NOT recorded, so a later
    invocation without --defer runs them (used only to reorder work)."""
    path = out / "raw" / f"{grid}.jsonl"
    done = {key_of({k: v for k, v in r.items() if k in r.get("_cfg_keys", [])}) for r in read_jsonl(path)}
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    (out / "manifests" / f"{grid}_{stamp}.json").write_text(json.dumps(manifest({"grid": grid}), indent=1))
    configs = list(GRIDS[grid]())
    print(f"[{grid}] {len(configs)} configs, {len(done)} done", flush=True)
    for i, cfg in enumerate(configs):
        key = key_of(cfg)
        if key in done or cfg["monitor"] in defer:
            continue
        rows = read_jsonl(path)
        reason = audit_cut(grid, cfg) or stopped(grid, cfg, rows) or estimate_exceeds(grid, cfg, out)
        la0 = loadavg()
        t0 = time.time()
        if reason:
            res = {**cfg, "status": "not_run", "failure_reason": reason}
        else:
            res = run_worker(cfg, timeout=TIMEOUT.get(grid, WORKER_TIMEOUT_S))
        res.pop("constraints", None)
        if "formula" in res and len(str(res["formula"])) > 300:
            res["formula"] = str(res["formula"])[:300] + "..."
        res.update(_cfg_keys=sorted(cfg), loadavg_start=la0, loadavg_end=loadavg(),
                   started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)))
        append_jsonl(path, res)
        print(f"[{grid}] {i + 1}/{len(configs)} {cfg.get('formula_id')} {cfg['monitor']} "
              f"{cfg.get('mode', '')} k={cfg.get('k', '')} K={cfg.get('K', '')} b={cfg.get('b', '')} "
              f"r{cfg.get('rep')} -> {res['status']} {res.get('failure_reason', '')[:100]} "
              f"({res.get('worker_wall_s', 0):.1f}s, load {la0[0]:.2f})", flush=True)
        if res["status"] == "gate_fail" and grid != "reallog_attempts":
            print(f"[{grid}] CORRECTNESS GATE FAILED; stopping. {json.dumps(res.get('gate'))[:600]}",
                  flush=True)
            sys.exit(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+", choices=list(GRIDS))
    ap.add_argument("--out", default=str(REPO / "results/crisp/p1"))
    ap.add_argument("--defer", nargs="*", default=[],
                    help="monitors to skip without recording (run them later)")
    a = ap.parse_args()
    for g in a.grids:
        run_grid(g, Path(a.out), defer=tuple(a.defer))


if __name__ == "__main__":
    main()
