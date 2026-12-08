"""Derived tables for the WS-D repair desk check.

    python -m experiments.repair.summarize results/repair/desk_v1 > results/repair/desk_v1/summary.txt
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out, seen = [], set()
    for x in path.read_text().splitlines():
        if x.strip():
            r = json.loads(x)
            if r["unit"] in seen:  # a unit can be drawn twice by the sampler; keep the first
                continue
            seen.add(r["unit"])
            out.append(r)
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else float("nan")


def main(out: Path) -> None:
    check = load(out / "check.jsonl")
    print("== check: table evaluator vs lazy progression oracle")
    print(f"units {len(check)}  trace verdicts {sum(r['n_trace_evals'] for r in check)}"
          f"  mismatches {sum(r['mismatches'] for r in check)}")

    reuse = load(out / "reuse.jsonl")
    base = {r["unit"].split(":")[1]: r for r in reuse if r["unit"].startswith("base:")}
    edits = defaultdict(list)
    for r in reuse:
        if r["unit"].startswith("edit:"):
            edits[r["target"]].append(r)
    print("\n== reuse after one edit (all single edits of each target)")
    print("target | size | edits | table cols inc/full (median) | table t inc/full ms (median)"
          " | roots orig | roots shared frac (mean) | edits sharing no root"
          " | states orig | states shared frac (mean) | root build ms (median) | eager build ms (median)")
    for name, rs in edits.items():
        b = base.get(name, {})
        inc = med([r["table_cols_incremental"] for r in rs])
        full = med([r["table_cols_full"] for r in rs])
        ti = med([r["t_table_inc_s"] * 1e3 for r in rs])
        tf = med([r["t_table_full_s"] * 1e3 for r in rs])
        rf = [r["roots_shared"] / r["n_roots"] for r in rs if r.get("n_roots")]
        zero = sum(1 for r in rs if r.get("n_roots") and r["roots_shared"] == 0)
        sf = [r["states_shared"] / r["n_states"] for r in rs if r.get("n_states")]
        tr = med([r.get("t_roots_s", None) and r["t_roots_s"] * 1e3 for r in rs])
        ts = med([r.get("t_states_s", None) and r["t_states_s"] * 1e3 for r in rs])
        print(f"{name} | {b.get('size')} | {len(rs)} | {inc:.0f}/{full:.0f} | {ti:.2f}/{tf:.2f}"
              f" | {b.get('n_roots')} | {np.mean(rf) if rf else float('nan'):.3f} | {zero}/{len(rf)}"
              f" | {b.get('n_states')} | {np.mean(sf) if sf else float('nan'):.3f} | {tr:.1f} | {ts:.1f}")
    # Root sharing restricted to edits strictly inside one conjunct of a conjunction.
    print("\n== conjunctions: root sharing split by where the edit lands")
    for name in ("conj3", "conj6"):
        rs = edits.get(name, [])
        inside = [r for r in rs if r["depth"] >= 1 and not r["edit"].startswith("add_conj")]
        addc = [r for r in rs if r["edit"].startswith("add_conj")]
        for lab, grp in (("edit inside a conjunct", inside), ("add_conj", addc)):
            rf = [r["roots_shared"] / r["n_roots"] for r in grp if r.get("n_roots")]
            new = [r["n_roots"] - r["roots_shared"] for r in grp if r.get("n_roots")]
            print(f"{name} {lab}: n={len(grp)} shared frac mean {np.mean(rf) if rf else float('nan'):.3f}"
                  f"  new roots median {med(new):.0f}")

    timing = load(out / "timing.jsonl")
    print("\n== per-candidate wall time on 200 traces (ms, median over sampled edits)")
    by = defaultdict(list)
    for r in timing:
        by[r["target"]].append(r)
    keys = ["t_table_inc_s", "t_lazy_progression_s", "t_eager_build_s", "t_eager_run_s",
            "t_spot_build_s"]
    print("target | n | " + " | ".join(k[2:-2] for k in keys))
    for name, rs in by.items():
        vals = [med([r.get(k) and r[k] * 1e3 for r in rs]) for k in keys]
        print(f"{name} | {len(rs)} | " + " | ".join(f"{v:.2f}" for v in vals))

    search = load(out / "search.jsonl")
    single = [r for r in search if r["unit"].startswith("single:")]
    double = [r for r in search if r["unit"].startswith("double:")]
    print("\n== exhaustive single-edit search, planted single corruptions"
          " (200 train traces, 1000 test traces)")
    print("target | tasks | neighbourhood (median) | evals to first consistent (median, max)"
          " | consistent (median) | >1 consistent | exact in consistent | first consistent test-perfect"
          " | search ms (median)")
    bys = defaultdict(list)
    for r in single:
        bys[r["target"]].append(r)
    tot = defaultdict(int)
    for name, rs in list(bys.items()) + [("ALL", single)]:
        fc = [r["first_consistent"] for r in rs if r["first_consistent"]]
        print(f"{name} | {len(rs)} | {med([r['neighbourhood'] for r in rs]):.0f}"
              f" | {med(fc):.0f}, {max(fc) if fc else 'nan'}"
              f" | {med([r['n_consistent'] for r in rs]):.0f}"
              f" | {sum(r['n_consistent'] > 1 for r in rs)}"
              f" | {sum(r['exact_in_consistent'] for r in rs)}"
              f" | {sum(bool(r['first_consistent_is_test_perfect']) for r in rs)}"
              f" | {med([r['t_search_s'] * 1e3 for r in rs]):.1f}")
    print("\n== two-edit search (level 1 then level 2, cost order), planted double corruptions")
    print("unit | corruption | level1 | evals | first consistent | consistent | exact | first test-perfect | s")
    for r in double:
        print(f"{r['unit']} | {r['corruption']} | {r['level1']} | {r['n_eval']}"
              f" | {r['first_consistent']} | {r['n_consistent']} | {r['exact_in_consistent']}"
              f" | {r['first_consistent_is_test_perfect']} | {r['t_search_s']:.1f}")
    if double:
        fc = [r["first_consistent"] for r in double if r["first_consistent"]]
        lvl1 = [r for r in double if r["first_consistent"] and r["first_consistent"] <= r["level1"]]
        print(f"double tasks {len(double)}; solved within budget {len(fc)}; solved at level 1 "
              f"(a single edit suffices on train) {len(lvl1)}; median evals to first {med(fc):.0f};"
              f" exact {sum(r['exact_in_consistent'] for r in double)};"
              f" first consistent test-perfect {sum(bool(r['first_consistent_is_test_perfect']) for r in double)};"
              f" median time {med([r['t_search_s'] for r in double]):.1f} s")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
