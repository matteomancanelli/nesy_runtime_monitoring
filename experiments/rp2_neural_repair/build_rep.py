"""Build the RP2 replication set E2 (refuses to overwrite).

Hard-cell rule (protocol, section 3), applied to RP1's frozen results only. A cell
outside SMALL is hard if at least one of:
  (a) a grammar baseline (S0, S1, MaxSAT) is labelled `explodes` in some arm
      (results/rp1_repair/derived/regime.csv);
  (b) S0 stops at the budget in at least 10 of its 30 units;
  (c) S1's J is worse than the per-unit best grammar baseline's in at least 10 of 30
      units (infeasible = +inf; a unit where no grammar baseline is feasible is skipped).
E2: every hard cell, seeds 8000-8009, same generator (rp1_repair.tasks.make_task).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import cells  # noqa: E402
from experiments.rp1_repair.tasks import make_task  # noqa: E402
from experiments.rp2_neural_repair.common_rp2 import (BENCH2, GRAMMAR_BASELINES, HARD, OUT,  # noqa: E402
                                                      RP1_HASH, RP1_UNITS, SEEDS_REP, SMALL)

INF = float("inf")


def hard_cells():
    regime = list(csv.DictReader(open(OUT.parents[0] / "rp1_repair" / "derived" / "regime.csv")))
    explode = {r["cell"] for r in regime if r["method"] in GRAMMAR_BASELINES and r["label"] == "explodes"}
    U = defaultdict(dict)
    for line in open(RP1_UNITS):
        r = json.loads(line)
        if r.get("code_hash") == RP1_HASH and r["method"] in GRAMMAR_BASELINES:
            U[(r["task_id"], r["arm"])][r["method"]] = r
    s0_budget, s1_worse = defaultdict(int), defaultdict(int)
    for (tid, _arm), d in U.items():
        cell = tid.split("|")[0]
        s0_budget[cell] += d["S0"].get("status") == "budget"
        J = {m: (d[m].get("score") or {}).get("J") if (d[m].get("score") or {}).get("feasible") else INF
             for m in GRAMMAR_BASELINES}
        best = min(J.values())
        if best < INF and J["S1"] > best + 1e-9:
            s1_worse[cell] += 1
    out, why = [], {}
    for name, _d in cells():
        if name in SMALL:
            continue
        reasons = [x for x, ok in (("a", name in explode), ("b", s0_budget[name] >= 10),
                                   ("c", s1_worse[name] >= 10)) if ok]
        if reasons:
            out.append(name)
            why[name] = {"rules": reasons, "S0_budget": s0_budget[name], "S1_worse": s1_worse[name]}
    return out, why


def main():
    hard, why = hard_cells()
    if tuple(hard) != HARD:
        sys.exit(f"hard-cell rule gives {hard}, common_rp2.HARD is {HARD}")
    if BENCH2.exists():
        sys.exit(f"{BENCH2} exists: frozen")
    BENCH2.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    params = dict(cells())
    tmp = BENCH2.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for name in hard:
            d = params[name]
            for i, seed in enumerate(SEEDS_REP):
                t = make_task(seed, d["k"], d["m"], d["r"], d["P"], d["Lmin"], d["Lmax"], d["nu"])
                t["cell"], t["task_id"] = name, f"{name}|rep{i}"
                fh.write(json.dumps(t) + "\n")
            print(name, why[name], f"({time.time() - t0:.1f}s)", flush=True)
    tmp.rename(BENCH2)
    (BENCH2.parent / "manifest.json").write_text(json.dumps(
        {"hard_cells": hard, "why": why, "seeds": list(SEEDS_REP),
         "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        print(hard_cells())
    else:
        main()
