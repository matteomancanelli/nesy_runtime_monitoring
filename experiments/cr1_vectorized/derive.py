"""CR1 derived tables (atomic writes) from results/cr1_vectorized/raw/*.jsonl.

    python experiments/cr1_vectorized/derive.py [--out results/cr1_vectorized]

Outputs in <out>/derived/:
- gate_summary.json       every gate unit: status and mismatch totals
- bpic_cells.csv          per (method, b, K, mode): construction, first replay,
                          steady replay (median, min, max over reps), per-trace
                          costs, offered/processed cells, storage, peak RSS
- bpic_compare.csv        root_vec against root_old (before/after) and against
                          DeepDFA, DFA, DFA_batch, per (b, K, mode): ratio of
                          medians and a win/lose/tie label
- syn_cells.csv           per (family, size, method, b, mode)
- syn_compare.csv         the same comparisons on the synthetic grid
- regime_map.csv          one row per regime and comparator (both grids)

A ratio is comparator / root_vec (> 1: root_vec faster). Label: "win" if
root_vec's max < comparator's min, "lose" if root_vec's min > comparator's
max, otherwise "tie" (ranges overlap); with one rep on either side, a factor
1.1 band replaces the range test.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_cr1 import OUT, atomic_write_text, read_records  # noqa: E402


def last_by_unit(rows):
    d = {}
    for r in rows:
        d[r["unit_id"]] = r
    return list(d.values())


def agg(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None, 0
    return st.median(xs), min(xs), max(xs), len(xs)


def label(rv, cmp_):
    """rv, cmp_: (median, min, max, n). -> (ratio, label)."""
    if rv[0] is None or cmp_[0] is None or rv[0] == 0:
        return None, "n/a"
    ratio = cmp_[0] / rv[0]
    if rv[3] >= 2 and cmp_[3] >= 2:
        if rv[2] < cmp_[1]:
            return ratio, "win"
        if rv[1] > cmp_[2]:
            return ratio, "lose"
        return ratio, "tie"
    return ratio, "win" if ratio > 1.1 else ("lose" if ratio < 1 / 1.1 else "tie")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        atomic_write_text(path, "")
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def gate_summary(out: Path):
    rows = last_by_unit(read_records(out / "raw" / "gate.jsonl"))
    rows += [r for r in last_by_unit(read_records(out / "raw" / "bpic.jsonl"))
             if r["unit_id"] == "gate_bpic_full"]
    summ = {"units": len(rows), "by_status": defaultdict(int), "lockstep_cells": 0,
            "lockstep_mismatch_cells": 0, "ref_mismatch": 0, "prefixes_vs_reference": 0, "units_detail": []}
    for r in rows:
        summ["by_status"][r["status"]] += 1
        lm = 0
        for blob in [r] + [r[k] for k in ("root_local", "full") if isinstance(r.get(k), dict)]:
            for m in (blob.get("lockstep_mismatch_cells") or {}).values():
                lm += sum(m.values())
            summ["lockstep_cells"] += blob.get("lockstep_cells", 0)
        rm = sum(r.get(k, 0) or 0 for k in ("ref_stopnow_mismatch", "ref_final_mismatch",
                                             "spot_stopnow_mismatch", "root_old_vs_spot"))
        rm += (r.get("root_local") or {}).get("spot_stopnow_mismatch", 0)
        for v in (r.get("per_backend") or {}).values():
            rm += sum(v.values())
        summ["lockstep_mismatch_cells"] += lm
        summ["ref_mismatch"] += rm
        summ["prefixes_vs_reference"] += r.get("prefixes", 0) or (r.get("root_local") or {}).get("prefixes", 0)
        summ["units_detail"].append({"unit_id": r["unit_id"], "status": r["status"], "lockstep_mismatch": lm,
                                     "reference_mismatch": rm, "pytest": r.get("pytest_summary")})
    summ["by_status"] = dict(summ["by_status"])
    atomic_write_text(out / "derived" / "gate_summary.json", json.dumps(summ, indent=1))
    return summ


def bpic_tables(out: Path):
    rows = [r for r in last_by_unit(read_records(out / "raw" / "bpic.jsonl")) if r.get("task") == "bpic"]
    rows += [r for r in last_by_unit(read_records(out / "raw" / "ablation.jsonl")) if r.get("task") == "bpic"]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["b"], r["K"], r["mode"])].append(r)
    cells, A = [], {}
    for (m, b, K, mode), rs in sorted(groups.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        c = agg([r.get("construction_s") for r in ok])
        f = agg([r.get("first_replay_s") for r in ok])
        s = agg([r.get("steady_s") for r in ok])
        e2e = agg([r["construction_s"] + r["first_replay_s"] for r in ok])
        A[(m, b, K, mode)] = {"first": f, "steady": s, "e2e": e2e, "construction": c}
        off = [r.get("offered_cells") for r in ok]
        proc = [r.get("processed_cells") for r in ok]
        cells.append({
            "method": m, "b": b, "K": K, "mode": mode, "reps_ok": len(ok),
            "statuses": ";".join(sorted({r["status"] for r in rs})),
            "reason": ";".join(sorted({r.get("failure_reason", "")[:120] for r in rs if r["status"] != "ok"})),
            "construction_med_s": c[0], "first_med_s": f[0], "first_min_s": f[1], "first_max_s": f[2],
            "steady_med_s": s[0], "steady_min_s": s[1], "steady_max_s": s[2],
            "first_per_trace_ms": f[0] / K * 1e3 if f[0] is not None else None,
            "steady_per_trace_ms": s[0] / K * 1e3 if s[0] is not None else None,
            "e2e_med_s": e2e[0],
            "offered_cells_med": st.median(off) if off else None,
            "processed_cells_med": st.median(proc) if proc else None,
            "padding_ratio": (st.median(proc) / st.median(off)) if off and st.median(off) else None,
            "storage_bytes": ok[0].get("storage_bytes") if ok else None,
            "peak_rss_mib": max(r.get("peak_rss", 0) for r in ok) / 2**20 if ok else None,
            "final_mismatch": sum(r.get("final_mismatch", 0) for r in rs),
            "stopnow_mismatch": sum(r.get("stopnow_mismatch", 0) for r in rs),
            "prefixes_checked": sum(r.get("prefixes_checked", 0) for r in ok),
            "segments_max": max((r.get("segments", 1) for r in ok), default=None),
        })
    write_csv(out / "derived" / "bpic_cells.csv", cells)
    comp = []
    for (m, b, K, mode), v in sorted(A.items()):
        if m != "root_vec":
            continue
        for other in ("root_old", "DeepDFA", "DFA", "DFA_batch", "root_vec_ell", "root_vec_dense"):
            o = A.get((other, b, K, mode))
            if o is None:
                continue
            row = {"grid": "bpic", "regime": f"b={b} K={K}", "b": b, "K": K, "mode": mode, "comparator": other}
            for metric in ("first", "steady", "e2e"):
                ratio, lab = label(v[metric], o[metric])
                row[f"{metric}_ratio"] = ratio
                row[f"{metric}_label"] = lab
            comp.append(row)
    write_csv(out / "derived" / "bpic_compare.csv", comp)
    return cells, comp


def syn_tables(out: Path):
    rows = last_by_unit(read_records(out / "raw" / "syn.jsonl"))
    groups = defaultdict(list)
    cons = defaultdict(list)
    status = defaultdict(set)
    for r in rows:
        status[(r["family"], r["size"], r["method"])].add(
            r["status"] + (":" + r.get("failure_reason", "")[:80] if r["status"] != "ok" else ""))
        if r["status"] != "ok":
            continue
        cons[(r["family"], r["size"], r["method"])].append(r["construction_s"])
        for x in r.get("rows", []):
            if x["status"] == "ok":
                groups[(r["family"], r["size"], r["method"], x["batch"], x["mode"])].append(x)
    cells, A = [], {}
    for key in sorted(set(groups) | {(f, s, m, None, None) for (f, s, m) in status},
                     key=lambda k: (k[0], k[1], k[2], -1 if k[3] is None else k[3], str(k[4]))):
        f, s, m, b, mode = key
        if b is None:
            if any(k[:3] == (f, s, m) for k in groups):
                continue
            cells.append({"family": f, "size": s, "method": m, "b": None, "mode": None,
                          "statuses": ";".join(sorted(status[(f, s, m)]))})
            continue
        xs = groups[key]
        steady = agg([x["s_per_batch"] / x["batch"] for x in xs])
        first = agg([x["first_call_s"] / x["batch"] for x in xs])
        c = agg(cons[(f, s, m)])
        A[key] = {"steady": steady, "first": first, "construction": c}
        cells.append({"family": f, "size": s, "method": m, "b": b, "mode": mode, "reps_ok": len(xs),
                      "statuses": ";".join(sorted(status[(f, s, m)])),
                      "construction_med_s": c[0], "steady_per_trace_ms": steady[0] * 1e3,
                      "steady_min_ms": steady[1] * 1e3, "steady_max_ms": steady[2] * 1e3,
                      "first_call_per_trace_ms": first[0] * 1e3,
                      "steady_measured": all(x["steady_measured"] for x in xs),
                      "padding_ratio": xs[0]["processed_cells"] / xs[0]["offered_cells"]})
    write_csv(out / "derived" / "syn_cells.csv", cells)
    comp = []
    for (f, s, m, b, mode), v in sorted(A.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if m != "root_vec":
            continue
        for other in ("root_old", "DeepDFA", "DFA", "DFA_batch"):
            o = A.get((f, s, other, b, mode))
            row = {"grid": "syn", "regime": f"{f} size={s} b={b}", "family": f, "size": s, "b": b,
                   "mode": mode, "comparator": other}
            if o is None:
                st_ = ";".join(sorted(status.get((f, s, other), {"absent"})))
                row.update(steady_ratio=None, steady_label=f"comparator unavailable ({st_})"[:160])
            else:
                for metric in ("steady", "construction"):
                    ratio, lab = label(v[metric], o[metric])
                    row[f"{metric}_ratio"] = ratio
                    row[f"{metric}_label"] = lab
            comp.append(row)
    write_csv(out / "derived" / "syn_compare.csv", comp)
    return cells, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out = Path(ap.parse_args().out)
    (out / "derived").mkdir(parents=True, exist_ok=True)
    g = gate_summary(out)
    _, bc = bpic_tables(out)
    _, sc = syn_tables(out)
    write_csv(out / "derived" / "regime_map.csv", bc + sc)
    print(json.dumps({k: v for k, v in g.items() if k != "units_detail"}, indent=1))
    print(f"bpic comparisons: {len(bc)}, syn comparisons: {len(sc)}")


if __name__ == "__main__":
    main()
