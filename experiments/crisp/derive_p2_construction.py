"""Author decision 2.1 (2026-11-30): Phase 2 combined cost under both DFA
construction definitions, derived from existing rows only (no rerun).

- full:       the DFA total as measured end to end (Spot + our pure-Python HOA
              parser + Moore minimiser + table runner init, plus monitoring of K traces);
- Spot alone: Spot's own construction time, run alone (raw/spot.jsonl, median
              of 5 reps, /usr/bin/time wall), plus the same measured monitoring
              time. The Spot stage inside the timing workers (stages["spot"]) is
              reported as a cross-check.

Break-even K against the root network (and B where admitted):
K* = (C_DFA - C_other) / (T_other - T_DFA), with C the median construction and
T the median per-trace cost at batch b from the timing grid.

Output: results/crisp/p2_e3/derived/combined_two_constructions.csv and .json.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, read_jsonl  # noqa: E402
from derive_p2 import write_csv  # noqa: E402

E3 = REPO / "results/crisp/p2_e3"


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def main():
    spot = read_jsonl(E3 / "raw/spot.jsonl")
    timing = read_jsonl(E3 / "raw/timing.jsonl") + read_jsonl(E3 / "raw/rootfix.jsonl")
    comb = read_jsonl(E3 / "raw/combined.jsonl")
    spot_alone = {(f, s): med([r["spot_wall_s"] for r in spot if r["family"] == f and r["size"] == s
                                and r["status"] == "ok"])
                  for f, s in {(r["family"], r["size"]) for r in comb}}
    spot_stage = {(f, s): med([r["stages"].get("spot") for r in timing if r["family"] == f and r["size"] == s
                                and r["monitor"] == "DFA" and r["status"] == "ok"])
                  for f, s in spot_alone}

    def C_T(fam, size, mon, b):
        ok = [r for r in timing if r["family"] == fam and r["size"] == size and r["monitor"] == mon
              and r["status"] == "ok"]
        T = med([x["s_per_trace"] for r in ok for x in r.get("rows", []) if x["batch"] == b and x["status"] == "ok"])
        return med([r["construction_s"] for r in ok]), T

    grp = defaultdict(list)
    for r in comb:
        if r["status"] == "ok":
            grp[(r["family"], r["size"], r["b"], r["K"], r["monitor"])].append(r)
    rows = []
    for fam, size, b, K in sorted({k[:4] for k in grp}):
        d = grp.get((fam, size, b, K, "DFA"), [])
        if not d:
            continue
        sa = spot_alone[(fam, size)]
        mon_s = med([r["monitoring_s"] for r in d])
        row = {"family": fam, "size": size, "b": b, "K": K, "DFA_workers": len(d),
               "DFA_full_total_s": med([r["total_s"] for r in d]),
               "DFA_full_construction_s": med([r["construction_s"] for r in d]),
               "DFA_spot_alone_construction_s": sa,
               "DFA_spot_stage_in_worker_s": spot_stage[(fam, size)],
               "DFA_monitoring_s": mon_s,
               "DFA_spot_alone_total_s": sa + mon_s}
        for m in ("root", "B", "DeepDFA"):
            rs = grp.get((fam, size, b, K, m), [])
            row[f"{m}_total_s"] = med([r["total_s"] for r in rs]) if rs else None
            row[f"{m}_workers"] = len(rs)
        for m in ("root", "B"):
            if row[f"{m}_total_s"] is None:
                continue
            row[f"cheaper_vs_{m}_full"] = "DFA" if row["DFA_full_total_s"] < row[f"{m}_total_s"] else m
            row[f"cheaper_vs_{m}_spot_alone"] = "DFA" if row["DFA_spot_alone_total_s"] < row[f"{m}_total_s"] else m
            Cd, Td = C_T(fam, size, "DFA", b)
            Co, To = C_T(fam, size, m, b)
            if None not in (Cd, Td, Co, To) and To > Td:
                row[f"breakeven_K_vs_{m}_full"] = (Cd - Co) / (To - Td)
                row[f"breakeven_K_vs_{m}_spot_alone"] = (sa - Co) / (To - Td)
        rows.append(row)
    out = E3 / "derived/combined_two_constructions.csv"
    write_csv(out, rows)
    out.with_suffix(".json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["family"], r["size"], "b", r["b"], "K", r["K"],
              "DFA full %.1f / Spot-alone %.2f" % (r["DFA_full_total_s"], r["DFA_spot_alone_total_s"]),
              "root %s B %s" % (r["root_total_s"] and round(r["root_total_s"], 2), r["B_total_s"] and round(r["B_total_s"], 2)),
              "K* root full/spot: %s / %s" % (r.get("breakeven_K_vs_root_full") and round(r["breakeven_K_vs_root_full"]),
                                               r.get("breakeven_K_vs_root_spot_alone") and round(r["breakeven_K_vs_root_spot_alone"])),
              "K* B: %s / %s" % (r.get("breakeven_K_vs_B_full") and round(r["breakeven_K_vs_B_full"]),
                                 r.get("breakeven_K_vs_B_spot_alone") and round(r["breakeven_K_vs_B_spot_alone"])))


if __name__ == "__main__":
    main()
