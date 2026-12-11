"""RP2 derived tables and the preregistered criterion (docs/reports/RP2-protocol.md, section 2).

Units: (task, arm). E1 = frozen RP1 benchmark: NR and NR-bb from this run, S0/S1/MaxSAT
from RP1's main run (hash RP1_HASH). E2 = replication set: every method from this run.

- J of a unit = J of the best feasible output, +inf if none (errors, caps: +inf).
- phi0 is available to every method: if phi0 is feasible on the arm, J = 0 for all.
- NR beats B in (set, cell): wins > losses, one-sided sign test p < 0.05 on non-tied units,
  feasible share of NR >= B's, median W of NR <= B's on units where both are feasible.
  Arms A1 and A2 (criterion); A3 (E1 only) is reported separately.
- Best grammar baseline per (set, cell): most pairwise wins among S0, S1, MaxSAT; ties by
  lower median J.

Writes results/rp2_neural_repair/derived/{criterion.csv, cells_e1.csv, summary.json}.
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import cells  # noqa: E402
from experiments.rp1_repair.core import FiniteEval, from_str  # noqa: E402
from experiments.rp1_repair.tasks import arms  # noqa: E402
from experiments.rp2_neural_repair.common_rp2 import (BENCH1, BENCH2, GRAMMAR_BASELINES, HARD, OUT,  # noqa: E402
                                                      RP1_HASH, RP1_UNITS, code_hash)

INF = float("inf")
METHODS = ("NR", "NR-bb") + GRAMMAR_BASELINES


def sign_p(w, l):
    n = w + l
    return 1.0 if n == 0 else sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n


def phi0_feasible(task, arm):
    pos, neg = arms(task)[arm]
    f = from_str(task["phi0"])
    tau = task["tau"]
    needP = int(np.ceil((1 - tau) * len(pos) - 1e-9))
    needN = int(np.ceil((1 - tau) * len(neg) - 1e-9))
    v = FiniteEval(pos + neg, task["acts"]).verdict(f)
    return int(v[:len(pos)].sum()) >= needP and int((~v[len(pos):]).sum()) >= needN


def load():
    h = code_hash()
    tasks = {}
    for path in (BENCH1, BENCH2):
        for line in open(path):
            t = json.loads(line)
            tasks[t["task_id"]] = t
    U = defaultdict(dict)
    for line in open(OUT / "raw" / "units.jsonl"):
        r = json.loads(line)
        if r.get("code_hash") == h:
            U[(r["task_id"], r["arm"])][r["method"]] = r
    for line in open(RP1_UNITS):
        r = json.loads(line)
        if r.get("code_hash") == RP1_HASH and r["method"] in GRAMMAR_BASELINES:
            U[(r["task_id"], r["arm"])][r["method"]] = r
    return h, tasks, U


def main():
    h, tasks, U = load()
    ok0 = {k: phi0_feasible(tasks[k[0]], k[1]) for k in U}

    def sc(d, m):
        return (d.get(m) or {}).get("score") or {}

    def J(k, m):
        if ok0[k]:
            return 0.0
        s = sc(U[k], m)
        return s["J"] if s.get("feasible") else INF

    def W(k, m):
        if ok0[k]:
            return 0.0
        return sc(U[k], m).get("W")

    def compare(keys, a, b):
        w = sum(J(k, a) < J(k, b) - 1e-9 for k in keys)
        l = sum(J(k, b) < J(k, a) - 1e-9 for k in keys)
        fa = sum(J(k, a) < INF for k in keys)
        fb = sum(J(k, b) < INF for k in keys)
        both = [k for k in keys if J(k, a) < INF and J(k, b) < INF]
        wa = st.median([W(k, a) for k in both]) if both else None
        wb = st.median([W(k, b) for k in both]) if both else None
        p = sign_p(w, l)
        ok = w > l and p < 0.05 and fa >= fb and (wa is None or wa <= wb + 1e-12)
        return {"wins": w, "losses": l, "ties": len(keys) - w - l, "p": p, "feasible_a": fa,
                "feasible_b": fb, "W_med_a": wa, "W_med_b": wb, "beats": ok}

    def best_baseline(keys):
        score = {}
        for b in GRAMMAR_BASELINES:
            wins = sum(compare(keys, b, o)["wins"] for o in GRAMMAR_BASELINES if o != b)
            js = [J(k, b) for k in keys]
            score[b] = (wins, -st.median(js))
        return max(score, key=score.get)

    rows = []
    for setname in ("E1", "E2"):
        for cell, _d in cells():
            keys = [k for k in U if k[0].split("|")[0] == cell and k[1] in ("A1", "A2")
                    and (("|rep" in k[0]) == (setname == "E2")) and all(m in U[k] for m in METHODS)]
            if not keys:
                continue
            best = best_baseline(keys)
            row = {"set": setname, "cell": cell, "hard": cell in HARD, "n": len(keys), "best": best,
                   "phi0_feasible": sum(ok0[k] for k in keys)}
            for tag, b in (("S1", "S1"), ("best", best), ("NRbb", "NR-bb"), ("S0", "S0"), ("MaxSAT", "MaxSAT")):
                c = compare(keys, "NR", b)
                for f in ("wins", "losses", "ties", "p", "feasible_a", "feasible_b", "W_med_a", "W_med_b", "beats"):
                    row[f"{tag}_{f}"] = c[f]
            c = compare(keys, "NR-bb", best)
            row["NRbb_vs_best_beats"], row["NRbb_vs_best_wins"], row["NRbb_vs_best_losses"] = \
                c["beats"], c["wins"], c["losses"]
            row["H1"] = row["S1_beats"] and row["best_beats"]
            rows.append(row)
    der = OUT / "derived"
    der.mkdir(exist_ok=True)
    with open(der / "criterion.csv.tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (der / "criterion.csv.tmp").rename(der / "criterion.csv")

    # descriptive, per method and arm on E1 (all cells) and E2
    desc = []
    for setname in ("E1", "E2"):
        for arm in ("A1", "A2", "A3"):
            keys = [k for k in U if k[1] == arm and (("|rep" in k[0]) == (setname == "E2"))
                    and all(m in U[k] for m in METHODS)]
            if not keys:
                continue
            for m in METHODS:
                ss = [sc(U[k], m) for k in keys]
                desc.append({"set": setname, "arm": arm, "method": m, "n": len(keys),
                             "feasible": sum(J(k, m) < INF for k in keys),
                             "equiv": sum(s.get("equiv_target") == "equal" for s in ss),
                             "test_acc_median": st.median([s["test_acc"] for s in ss if s.get("test_acc") is not None])
                             if any(s.get("test_acc") is not None for s in ss) else None,
                             "J_median_feasible": st.median([J(k, m) for k in keys if J(k, m) < INF])
                             if any(J(k, m) < INF for k in keys) else None})
    with open(der / "methods.csv.tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(desc[0]))
        w.writeheader()
        w.writerows(desc)
    (der / "methods.csv.tmp").rename(der / "methods.csv")

    hard_e1 = {r["cell"]: r for r in rows if r["set"] == "E1" and r["hard"]}
    hard_e2 = {r["cell"]: r for r in rows if r["set"] == "E2"}
    positive = [c for c in HARD if hard_e1[c]["H1"] and hard_e2[c]["H1"]]
    summ = {"code_hash": h, "rp1_hash": RP1_HASH,
            "units": sum(len(d) for d in U.values()),
            "H1_cells_E1": [c for c in HARD if hard_e1[c]["H1"]],
            "H1_cells_E2": [c for c in HARD if hard_e2[c]["H1"]],
            "H1_positive_cells": positive,
            "outcome": "positive" if positive else "negative",
            "H2_cells": [c for c in positive if hard_e1[c]["NRbb_beats"] and hard_e2[c]["NRbb_beats"]]}
    (der / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
