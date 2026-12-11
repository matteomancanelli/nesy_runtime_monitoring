"""RP1 derived tables from raw/units.jsonl (current code hash only).

Writes to <OUT>/derived/:
- cells.csv    one row per (cell, arm, method): status counts, rates, medians;
- regime.csv   the declared regime labels per (cell, arm, method):
               explodes      >= half the tasks without a feasible output in budget
               loses_quality  feasible outputs exist, but over the tasks with an output
                              equivalence to phi* < 50% or median test accuracy < 0.9
               ok             otherwise
- arms.csv     paired A2 vs A3 per (cell, method): target equivalence and test accuracy;
- revtype.csv  target equivalence by whether phi* contains a strengthening
               revision (insert or bounded window), per arm and method;
- summary.json headline counts.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import ARMS, BENCH, METHODS, OUT, cells, code_hash  # noqa: E402

FAIL = ("budget", "cap", "timeout", "error", "exhausted")


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def rate(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    h = code_hash()
    recs = [json.loads(l) for l in open(OUT / "raw" / "units.jsonl")]
    recs = [r for r in recs if r.get("code_hash") == h]
    tasks = {}
    for line in open(BENCH / "tasks.jsonl"):
        t = json.loads(line)
        tasks[t["task_id"]] = t
    der = OUT / "derived"
    der.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for r in recs:
        groups[(r["cell"], r["arm"], r["method"])].append(r)

    rows, regime = [], []
    for name, _d in cells():
        for arm in ARMS:
            for m in METHODS:
                rs = groups.get((name, arm, m), [])
                if not rs:
                    continue
                sc = [r.get("score", {}) for r in rs]
                has = [s for s in sc if s.get("has_output")]
                feas = [bool(s.get("feasible")) for s in sc]
                statuses = defaultdict(int)
                for r in rs:
                    statuses[r.get("status")] += 1
                eq = [s.get("equiv_target") == "equal" for s in has]
                row = {
                    "cell": name, "arm": arm, "method": m, "n": len(rs),
                    "status": dict(statuses),
                    "feasible_rate": rate(feas),
                    "objective_success_rate": rate([bool(s.get("objective_success")) for s in sc]),
                    "equiv_rate_all": rate([s.get("equiv_target") == "equal" for s in sc]),
                    "equiv_rate_outputs": rate(eq),
                    "test_acc_median": med([s.get("test_acc") for s in has]),
                    "test_tnr_median": med([s.get("test_tnr") for s in has]),
                    "J_over_Jtarget_median": med([s["J"] / s["J_target"] for s in has
                                                  if s.get("J") is not None and s.get("J_target")]),
                    "ted_median": med([s.get("ted") for s in has]),
                    "W_median": med([s.get("W") for s in has]),
                    "first_feasible_s_median": med([r.get("method_result", {}).get("first_feasible_s")
                                                    for r in rs if r.get("score", {}).get("feasible")]),
                    "peak_rss_mib_max": max(r.get("peak_tree_rss", 0) for r in rs) / 2**20,
                }
                rows.append(row)
                n_feas_out = sum(feas)
                if m in ("unchanged", "tautology"):
                    lab = "control"
                elif n_feas_out < len(rs) / 2:
                    lab = "explodes" if sum(statuses[s] for s in ("budget", "cap", "timeout", "error"))\
                        >= len(rs) / 2 else "no_feasible"
                # Declared rule (protocol, section 1): over the tasks where the method returned
                # a candidate, target equivalence < 50% or median test accuracy < 0.9.
                elif (row["equiv_rate_outputs"] or 0) < 0.5 or (row["test_acc_median"] or 0) < 0.9:
                    lab = "loses_quality"
                else:
                    lab = "ok"
                regime.append({"cell": name, "arm": arm, "method": m, "label": lab,
                               "feasible": n_feas_out, "n": len(rs)})

    def write(fn, rs):
        if not rs:
            return
        with open(der / fn, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0].keys()))
            w.writeheader()
            for r in rs:
                w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()})

    write("cells.csv", rows)
    write("regime.csv", regime)

    # paired arms
    arms_rows = []
    by_task = defaultdict(dict)
    for r in recs:
        by_task[(r["task_id"], r["method"])][r["arm"]] = r.get("score", {})
    for name, _d in cells():
        for m in METHODS:
            pairs = [(v["A2"], v["A3"]) for (tid, mm), v in by_task.items()
                     if mm == m and tid.split("|")[0] == name and "A2" in v and "A3" in v]
            if not pairs:
                continue
            arms_rows.append({
                "cell": name, "method": m, "n_pairs": len(pairs),
                "equiv_A2": rate([a.get("equiv_target") == "equal" for a, _ in pairs]),
                "equiv_A3": rate([b.get("equiv_target") == "equal" for _, b in pairs]),
                "test_acc_A2_median": med([a.get("test_acc") for a, _ in pairs]),
                "test_acc_A3_median": med([b.get("test_acc") for _, b in pairs]),
            })
    write("arms.csv", arms_rows)

    # revision type
    rev_rows = []
    for arm in ARMS:
        for m in METHODS:
            for strong in (False, True):
                sc = [r.get("score", {}) for r in recs if r["arm"] == arm and r["method"] == m and
                      any(x["type"] == "insert" or "bounded3" in x["desc"]
                          for x in tasks[r["task_id"]]["revisions"]) == strong]
                if sc:
                    rev_rows.append({"arm": arm, "method": m, "has_strengthening": strong, "n": len(sc),
                                     "equiv_rate": rate([s.get("equiv_target") == "equal" for s in sc]),
                                     "objective_success_rate": rate([bool(s.get("objective_success"))
                                                                     for s in sc])})
    write("revtype.csv", rev_rows)
    summ = {"code_hash": h, "units": len(recs),
            "status": dict(sorted(defaultdict(int, {s: sum(1 for r in recs if r.get("status") == s)
                                                     for s in {r.get("status") for r in recs}}).items(),
                                  key=lambda kv: str(kv[0]))),
            "regime_counts": {lab: sum(1 for r in regime if r["label"] == lab)
                              for lab in {r["label"] for r in regime}}}
    (der / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
