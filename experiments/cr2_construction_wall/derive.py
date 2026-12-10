"""CR2 derived tables (atomic writes). Reads results/cr2_construction_wall/raw.

    python experiments/cr2_construction_wall/derive.py [--out DIR]

Writes <out>/derived/:
- gate_summary.json
- construction.csv   family, size, method: reps, statuses, construction med/min/max,
                     states / network size, peak process-tree RSS
- replay.csv         family, size, method, b: per-trace replay med/min/max (ms)
- walls.csv          family, method: largest size built, first failing size and why
- crossover.csv      family, size, b, baseline: who wins end-to-end for which K
                     (costs C + K r are linear in K; K* from medians, and a
                     conservative / optimistic K* range from min/max)
- e2e_curves.csv     cost(K) per family, size, b, method on a log grid of K
- criterion.json     the plan's criterion on delayG / nestedG (sec. 9 of the
                     protocol): sizes where root_vec beats every general
                     baseline that builds for every K in [1e2, 1e5]
Lydia's replay is not measured: its end-to-end cost uses Lydia's construction
plus the DFA table's replay (Python loop) at the same cell, a lower bound.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_cr2 import OUT, atomic_write_text, read_records  # noqa: E402

NET = "root_vec"
GENERAL = ("DFA", "DFA_batch", "DeepDFA", "local", "local_batch", "lydia")
CONTROLS = ("buffer",)
GROUP_OF = {"DFA": "global", "DFA_batch": "global", "DeepDFA": "deepdfa", "local": "local",
            "local_batch": "local", "lydia": "lydia", "root_vec": "root_vec", "buffer": "buffer"}
K_GRID = [int(round(10 ** (e / 2))) for e in range(0, 15)]  # 1 .. 1e7
REALISTIC = (100, 100_000)


def csv_text(rows, cols):
    def f(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v).replace(",", ";")
    return "\n".join([",".join(cols)] + [",".join(f(r.get(c)) for c in cols) for r in rows]) + "\n"


def med(v):
    return float(np.median(v)) if v else None


def load(out):
    grid = {}
    for r in read_records(out / "raw" / "grid.jsonl"):
        grid[r["unit_id"]] = r  # last record wins
    return list(grid.values())


def tables(rows):
    cons, rep = {}, {}
    status = {}
    for r in rows:
        fam, size, group = r["family"], r["size"], r["group"]
        status.setdefault((fam, size, group), []).append((r.get("rep"), r["status"], r.get("failure_reason", "")))
        if r["status"] != "ok":
            continue
        for m, c in (r.get("construction_s") or {}).items():
            if c is None:
                continue
            d = cons.setdefault((fam, size, m), {"c": [], "rss": [], "stats": r.get("stats", {}),
                                                 "stages": r.get("stages", {})})
            d["c"].append(c)
            d["rss"].append(r.get("watchdog_peak_tree_rss", 0))
            if m == "lydia":
                d["stats"] = {"lydia_states": r.get("lydia_states")}
        for x in r.get("rows", []):
            if x["status"] != "ok":
                continue
            d = rep.setdefault((fam, size, x["runner"], x["batch"]), {"pt": [], "steady": [], "pad": []})
            d["pt"].append(x["per_trace_s"])
            d["steady"].append(x["steady_measured"])
            d["pad"].append(x["processed_cells"] / max(1, x["offered_cells"]))
    return cons, rep, status


def construction_rows(cons, status):
    out = []
    for (fam, size, m), d in sorted(cons.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        st = d["stats"]
        out.append({"family": fam, "size": size, "method": m, "reps_ok": len(d["c"]),
                    "construction_med_s": med(d["c"]), "construction_min_s": min(d["c"]),
                    "construction_max_s": max(d["c"]), "peak_tree_rss_mib": max(d["rss"]) / 2**20,
                    "dfa_states": st.get("dfa_states"), "spot_states": st.get("spot_states"),
                    "lydia_states": st.get("lydia_states"), "local_states_total": st.get("local_states_total"),
                    "local_states_max": st.get("local_states_max"), "roots": st.get("roots"),
                    "closure": st.get("closure"), "nnz": st.get("nnz"),
                    "stage_spot_s": d["stages"].get("spot"), "stage_root_graph_s": d["stages"].get("root_graph")})
    return out


def replay_rows(rep):
    out = []
    for (fam, size, m, b), d in sorted(rep.items()):
        out.append({"family": fam, "size": size, "method": m, "b": b, "reps": len(d["pt"]),
                    "per_trace_med_ms": med(d["pt"]) * 1e3, "per_trace_min_ms": min(d["pt"]) * 1e3,
                    "per_trace_max_ms": max(d["pt"]) * 1e3, "steady_measured": all(d["steady"]),
                    "padding_ratio": med(d["pad"])})
    return out


def walls(rows, cons):
    out = []
    fams = sorted({r["family"] for r in rows})
    for fam in fams:
        for m in (NET,) + GENERAL + CONTROLS:
            g = GROUP_OF[m]
            rr = [r for r in rows if r["family"] == fam and r["group"] == g]
            if not rr:
                continue
            ok = sorted({s for (f, s, mm) in cons if f == fam and mm == m})
            bad = sorted((r["size"], r["status"], r.get("failure_reason", "")) for r in rr
                         if r.get("rep") == 0 and r["status"] not in ("ok", "not_run"))
            last = ok[-1] if ok else None
            out.append({"family": fam, "method": m, "largest_built": last,
                        "construction_at_largest_s": med(cons[(fam, last, m)]["c"]) if last is not None else None,
                        "first_failing_size": bad[0][0] if bad else None,
                        "failure": bad[0][2][:160] if bad else "",
                        "grid_max": max(r["size"] for r in rr)})
    return out


def cost_params(cons, rep, fam, size, m, b):
    """-> (C med, C min, C max, r med, r min, r max) in seconds, or None."""
    if (fam, size, m) not in cons:
        return None
    c = cons[(fam, size, m)]["c"]
    rm = "DFA" if m == "lydia" else m
    if (fam, size, rm, b) not in rep:
        return None
    r = rep[(fam, size, rm, b)]["pt"]
    return med(c), min(c), max(c), med(r), min(r), max(r)


def kstar(Cn, rn, Cx, rx):
    """Net wins for K < K* ('below'), K > K* ('above'), always, or never."""
    if Cn <= Cx and rn <= rx:
        return "always", None
    if Cn >= Cx and rn >= rx:
        return "never", None
    k = (Cx - Cn) / (rn - rx)
    return ("below" if Cn < Cx else "above"), k


def crossover(cons, rep, status):
    out = []
    keys = sorted({(f, s, b) for (f, s, m, b) in rep if m == NET})
    for fam, size, b in keys:
        net = cost_params(cons, rep, fam, size, NET, b)
        if net is None:
            continue
        Cn, Cn_lo, Cn_hi, rn, rn_lo, rn_hi = net
        for m in GENERAL + CONTROLS:
            g = GROUP_OF[m]
            st = status.get((fam, size, g))
            if st is None:
                continue
            p = cost_params(cons, rep, fam, size, m, b)
            row = {"family": fam, "size": size, "b": b, "baseline": m,
                   "net_C_s": Cn, "net_r_ms": rn * 1e3}
            if p is None:
                s0 = [x for x in st if x[0] == 0]
                why = s0[0][1] if s0 else st[0][1]
                if m == "lydia" and why == "ok":
                    row.update(verdict="unknown", note="Lydia built but the DFA table replay is unavailable")
                elif any(x[1] == "ok" for x in st):  # built, but no replay at this b (DeepDFA cap)
                    row.update(verdict="net_only_at_b", note="baseline infeasible at this b (memory)")
                else:
                    row.update(verdict="net_only", note=f"baseline {why}: {(s0[0][2] if s0 else '')[:80]}")
                out.append(row)
                continue
            Cx, Cx_lo, Cx_hi, rx, rx_lo, rx_hi = p
            v, k = kstar(Cn, rn, Cx, rx)
            vc, kc = kstar(Cn_hi, rn_hi, Cx_lo, rx_lo)  # conservative for the net
            vo, ko = kstar(Cn_lo, rn_lo, Cx_hi, rx_hi)  # optimistic for the net
            row.update(base_C_s=Cx, base_r_ms=rx * 1e3, verdict=v, k_star=k,
                       verdict_conservative=vc, k_star_conservative=kc,
                       verdict_optimistic=vo, k_star_optimistic=ko,
                       note="lydia replay = DFA table replay (lower bound)" if m == "lydia" else "")
            out.append(row)
    return out


def wins_interval(row, lo, hi):
    """Conservative: does the net win for every K in [lo, hi]?"""
    v = row.get("verdict_conservative") or row["verdict"]
    k = row.get("k_star_conservative")
    if row["verdict"] in ("net_only", "net_only_at_b"):
        return True
    if row["verdict"] == "unknown":
        return None
    if v == "always":
        return True
    if v == "never":
        return False
    if v == "below":
        return k is not None and k > hi
    return k is not None and k < lo  # above


def criterion(cross):
    res = {}
    for fam in ("delayG", "nestedG"):
        per = {}
        for r in cross:
            if r["family"] != fam or r["baseline"] in CONTROLS:
                continue
            per.setdefault((r["size"], r["b"]), []).append(r)
        sizes = {}
        for (size, b), rs in sorted(per.items()):
            ok = [wins_interval(r, *REALISTIC) for r in rs]
            sizes.setdefault(str(size), {})[str(b)] = {
                "net_wins_all_baselines_on_[1e2,1e5]": all(x is True for x in ok),
                "undetermined": [r["baseline"] for r, x in zip(rs, ok) if x is None],
                "losing_to": [r["baseline"] for r, x in zip(rs, ok) if x is False]}
        res[fam] = {"sizes": sizes,
                    "satisfied_at": sorted({(int(s), int(b)) for s, d in sizes.items() for b, v in d.items()
                                            if v["net_wins_all_baselines_on_[1e2,1e5]"]})}
    res["criterion_met"] = any(res[f]["satisfied_at"] for f in ("delayG", "nestedG"))
    return res


def curves(cons, rep):
    out = []
    for (fam, size, m, b) in sorted(rep):
        p = cost_params(cons, rep, fam, size, m, b)
        if p is None:
            continue
        for K in K_GRID:
            out.append({"family": fam, "size": size, "b": b, "method": m, "K": K, "cost_s": p[0] + K * p[3]})
    for (fam, size, m) in sorted(cons):
        if m != "lydia":
            continue
        for b in (1, 16, 128):
            p = cost_params(cons, rep, fam, size, "lydia", b)
            if p is None:
                continue
            for K in K_GRID:
                out.append({"family": fam, "size": size, "b": b, "method": "lydia+DFA_replay", "K": K,
                            "cost_s": p[0] + K * p[3]})
    return out


def gate_summary(out):
    g = read_records(out / "raw" / "gate.jsonl")
    return {"units": len(g), "by_status": {s: sum(1 for r in g if r["status"] == s) for s in {r["status"] for r in g}},
            "mismatch_total": sum(sum((r.get("mismatch") or {}).values()) for r in g),
            "prefixes": sum(r.get("prefixes", 0) for r in g),
            "pytest": [r.get("pytest_summary") for r in g if r["unit_id"] == "gate_tests"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args().out)
    d = out / "derived"
    rows = load(out)
    cons, rep, status = tables(rows)
    checks = [r for r in rows if r["status"] == "ok"]
    mism = sum(v.get("final_mismatch", 0) + v.get("stopnow_mismatch", 0)
               for r in checks for v in (r.get("check") or {}).values())
    pref = sum(v.get("prefixes", 0) for r in checks for v in (r.get("check") or {}).values())
    gs = gate_summary(out)
    gs.update(grid_output_mismatch=mism, grid_prefixes_checked=pref,
              grid_status={s: sum(1 for r in rows if r["status"] == s) for s in {r["status"] for r in rows}},
              clock_drift_reruns=sum(1 for r in rows if r.get("rerun_after_clock_drift")))
    sens = read_records(out / "raw" / "sens.jsonl")
    gs["sens"] = [{k: r.get(k) for k in ("unit_id", "status", "failure_reason", "spot_wall_s", "spot_states",
                                         "lydia_wall_s", "lydia_states", "watchdog_peak_tree_rss")} for r in sens]
    atomic_write_text(d / "gate_summary.json", json.dumps(gs, indent=1, default=str))
    cr = construction_rows(cons, status)
    atomic_write_text(d / "construction.csv", csv_text(cr, list(cr[0].keys()) if cr else ["family"]))
    rr = replay_rows(rep)
    atomic_write_text(d / "replay.csv", csv_text(rr, list(rr[0].keys()) if rr else ["family"]))
    w = walls(rows, cons)
    atomic_write_text(d / "walls.csv", csv_text(w, list(w[0].keys()) if w else ["family"]))
    x = crossover(cons, rep, status)
    cols = ["family", "size", "b", "baseline", "verdict", "k_star", "verdict_conservative", "k_star_conservative",
            "verdict_optimistic", "k_star_optimistic", "net_C_s", "net_r_ms", "base_C_s", "base_r_ms", "note"]
    atomic_write_text(d / "crossover.csv", csv_text(x, cols))
    cu = curves(cons, rep)
    atomic_write_text(d / "e2e_curves.csv", csv_text(cu, ["family", "size", "b", "method", "K", "cost_s"]))
    crit = criterion(x)
    atomic_write_text(d / "criterion.json", json.dumps(crit, indent=1))
    print(json.dumps({k: v for k, v in gs.items() if k != "sens"}, indent=1, default=str))
    print("criterion met:", crit["criterion_met"],
          {f: crit[f]["satisfied_at"][:10] for f in ("delayG", "nestedG")})


if __name__ == "__main__":
    main()
