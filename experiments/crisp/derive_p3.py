"""Phase 3 derived tables: the C1 per-constraint study on every real log.

Reads results/crisp/p3_multilog/<model_id>/constraints.jsonl (and, as the
reference row, the frozen Phase 1 BPIC 2017 rows in results/crisp/p1/reallog/).
Writes results/crisp/p3_multilog/derived/{per_log.csv, per_template.csv, summary.json}.

Definitions (as Phase 1, derive.py):
- admitted: MONA answered yes (D-c). "not admitted": MONA answered no.
  "not certified": the check raised or did not finish (timeout or cap at an
  admission stage). Constraints killed elsewhere are "unfinished".
- an admitted construction agrees with Spot when final verdicts on every
  distinct projected case, stop-now bits and three-valued labels on the
  sampled prefixes all match (B: permanent labels sound).
- O wrong on a non-admitted constraint: final verdict differs on at least one
  case (case-weighted counts reported), or only stop-now bits differ.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO  # noqa: E402
from derive_p2 import write_csv  # noqa: E402
from p3_multilog import QUEUE, SUFFIX, model_of, read_rows  # noqa: E402

ROOT = REPO / "results/crisp/p3_multilog"
P1 = REPO / "results/crisp/p1/reallog/constraints.jsonl"
MONS = ("O", "B", "B+", "P")


def o_status(r):
    if r.get("O_admission"):
        return r["O_admission"]
    if r.get("status", "ok") != "ok":
        return "unfinished"
    return "admitted" if r["O"]["admitted"] else "not admitted"


def agrees(res, mon):
    return (res.get("final_mismatch_cases") == 0 and res.get("stopnow_mismatch") == 0
            and res.get("three_mismatch", res.get("three_unsound", 0)) == 0)


def summarize(rows, cases_in_log):
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    s = {"constraints_recorded": len(rows), "ok": len(ok),
         "timeout": sum(r.get("status") == "timeout" for r in rows),
         "cap": sum(r.get("status") == "cap" for r in rows),
         "error": sum(r.get("status") == "error" for r in rows)}
    for m in MONS:
        adm = [r for r in ok if r[m]["admitted"]]
        s[f"{m}_admitted"] = len(adm)
        s[f"{m}_admitted_agree"] = sum(agrees(r[m], m) for r in adm)
        s[f"{m}_admitted_disagree"] = len(adm) - s[f"{m}_admitted_agree"]
    st = [o_status(r) for r in rows]
    s["O_not_certified"] = st.count("not certified")
    s["unfinished_other_stage"] = st.count("unfinished")
    non = [r for r in ok if o_status(r) == "not admitted"]
    s["O_not_admitted"] = len(non)
    wf = [r for r in non if r["O"].get("final_mismatch_cases", 0) > 0]
    ws = [r for r in non if r["O"].get("final_mismatch_cases", 0) == 0 and r["O"].get("stopnow_mismatch", 0) > 0]
    s["O_not_admitted_wrong"] = len(wf) + len(ws)
    s["O_not_admitted_wrong_final"] = len(wf)
    s["O_not_admitted_wrong_stopnow_only"] = len(ws)
    s["O_not_admitted_agree_on_log"] = len(non) - len(wf) - len(ws)
    s["O_not_admitted_build_error"] = sum("build_error" in r["O"] for r in non)
    cw = [r["O"]["final_mismatch_cases"] for r in wf]
    s["O_wrong_final_cases_median"] = float(np.median(cw)) if cw else 0
    s["O_wrong_final_cases_max"] = max(cw, default=0)
    s["O_wrong_final_cases_median_fraction"] = float(np.median([c / cases_in_log for c in cw])) if cw else 0
    s["O_wrong_final_constraint_case_pairs"] = int(sum(cw))
    return s


def main():
    per_log, all_rows = [], []
    p1 = read_rows(P1)
    p1_stats = json.loads((P1.parent / "log_stats.json").read_text())
    sources = [("bpic2017_loan" + SUFFIX, p1, p1_stats["cases"], "Phase 1 (frozen)")]
    for name in ["bpic2012_loan"] + QUEUE:
        mid = name + SUFFIX
        out = ROOT / mid
        rows = read_rows(out / "constraints.jsonl")
        stats = json.loads((out / "log_stats.json").read_text()) if (out / "log_stats.json").exists() else {}
        sources.append((mid, rows, stats.get("cases"), "Phase 3"))
    for mid, rows, cases, src in sources:
        model = model_of(mid)
        by_idx = {}
        for r in rows:
            by_idx[r["index"]] = r  # one record per index (a rerun after a kill never duplicates)
        rows = list(by_idx.values())
        out = ROOT / mid
        s = {"model_id": mid, "source": src, "constraints": len(model["constraints"]),
             "activities": len(model["activity_names"]), "cases": cases,
             "bug": (out / "BUG.json").exists() if src == "Phase 3" else False,
             "failed": (out / "FAILED.json").exists() if src == "Phase 3" else False}
        if rows:
            s.update(summarize(rows, cases or 1))
        per_log.append(s)
        for r in rows:
            all_rows.append({**r, "_model": mid, "_cases": cases})
    write_csv(ROOT / "derived/per_log.csv", per_log)
    grp = defaultdict(list)
    for r in all_rows:
        grp[r["template"]].append(r)
    per_t = []
    for t, rs in sorted(grp.items(), key=lambda kv: -len(kv[1])):
        s = {"template": t, "logs": len({r["_model"] for r in rs})}
        s.update(summarize(rs, 1))
        s.pop("O_wrong_final_cases_median_fraction")
        per_t.append(s)
    write_csv(ROOT / "derived/per_template.csv", per_t)

    def pooled(rows_):
        keys = [k for k in rows_[0] if isinstance(rows_[0][k], (int, np.integer)) and not isinstance(rows_[0][k], bool)
                and not k.endswith(("_max", "_median", "_fraction")) and k not in ("activities", "cases")]
        return {k: int(sum(r.get(k, 0) or 0 for r in rows_)) for k in keys}

    done = [r for r in per_log if r.get("constraints_recorded")]
    summ = {"logs_with_rows": len(done),
            "pooled_all": pooled(done),
            "pooled_excluding_bpic2017": pooled([r for r in done if not r["model_id"].startswith("bpic2017")]),
            "logs_with_bug": [r["model_id"] for r in per_log if r["bug"]],
            "logs_failed": [r["model_id"] for r in per_log if r["failed"]],
            "logs_incomplete": [r["model_id"] for r in per_log
                                if r.get("constraints_recorded", 0) < r["constraints"]]}
    (ROOT / "derived/summary.json").write_text(json.dumps(summ, indent=1, default=int))
    for r in per_log:
        if r.get("constraints_recorded"):
            print(f"{r['model_id'][:38]:38s} {r['constraints_recorded']:4d}/{r['constraints']:4d} "
                  f"adm O/B/B+/P {r['O_admitted']}/{r['B_admitted']}/{r['B+_admitted']}/{r['P_admitted']} "
                  f"disagree {r['O_admitted_disagree']}/{r['B_admitted_disagree']}/{r['B+_admitted_disagree']}/"
                  f"{r['P_admitted_disagree']} | O not adm {r['O_not_admitted']} wrong {r['O_not_admitted_wrong']} "
                  f"(final {r['O_not_admitted_wrong_final']}, stop-now only {r['O_not_admitted_wrong_stopnow_only']}) "
                  f"not cert {r['O_not_certified']} t/o {r['timeout']} cap {r['cap']} err {r['error']}")
    print(json.dumps(summ, indent=1, default=int)[:2500])


if __name__ == "__main__":
    main()
