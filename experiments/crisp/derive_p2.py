"""Phase 2 derived outputs: DFA-wall table, figure, combined cost, replay summary.

python experiments/crisp/derive_p2.py [--e3 results/crisp/p2_e3] [--replay results/crisp/p2_replay]

Reads only raw rows (plus the Phase 1 rows reused for F(a & X^k b), k <= 20).
Every wall statement is under this host's caps: 2.5 GB per worker (Spot:
RLIMIT_AS 2.5 GB), 900 s per construction, 7.6 GB host.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, read_jsonl  # noqa: E402

P1 = REPO / "results/crisp/p1"
FAM_LABEL = {"resp": "n disjoint responses", "delayG": "G(a → X^k b)", "delayF": "F(a ∧ X^k b)"}
MONS = ("DFA", "root", "B", "DeepDFA", "P")


def med(v):
    v = [x for x in v if x is not None]
    return float(np.median(v)) if v else None


def boot(v, n=10_000, seed=0):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if v.size == 0:
        return (None, None, None)
    if v.size == 1:
        return (float(v[0]), float(v[0]), float(v[0]))
    rng = np.random.default_rng(seed)
    d = np.median(rng.choice(v, size=(n, v.size)), axis=1)
    return (float(np.median(v)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def write_csv(path, rows):
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def p1_delayF():
    """Phase 1 rows reused for F(a & X^k b), k <= 20 (not rerun)."""
    spot = defaultdict(list)
    for r in read_jsonl(P1 / "checks/spot_memory.jsonl"):
        if r["formula_id"].startswith("delay_k"):
            spot[int(r["formula_id"][7:])].append(r)
    timing = [r for r in read_jsonl(P1 / "raw/compact.jsonl") if "k" in r]
    return spot, timing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", default=str(REPO / "results/crisp/p2_e3"))
    ap.add_argument("--replay", default=str(REPO / "results/crisp/p2_replay"))
    a = ap.parse_args()
    E3, RP = Path(a.e3), Path(a.replay)
    DER = E3 / "derived"
    claims = {}

    spot = read_jsonl(E3 / "raw/spot.jsonl")
    table = read_jsonl(E3 / "raw/table.jsonl")
    adm = read_jsonl(E3 / "raw/admission.jsonl")
    timing = read_jsonl(E3 / "raw/timing.jsonl")
    comb = read_jsonl(E3 / "raw/combined.jsonl")
    p1_spot, p1_timing = p1_delayF()
    # Correction: resp root at and past the Spot wall comes from raw/rootfix.jsonl
    # (same task, Spot cross-check off). The original timing rows there were
    # capped by the cross-check, not by the root network; they stay in the raw
    # file and are listed under claims["rootfix_superseded"].
    rootfix = read_jsonl(E3 / "raw/rootfix.jsonl") if (E3 / "raw/rootfix.jsonl").exists() else []
    fixed = {(r["family"], r["size"], r["monitor"]) for r in rootfix}
    claims["rootfix_superseded"] = [
        {"family": r["family"], "size": r["size"], "rep": r["rep"], "status": r["status"],
         "reason": (r.get("failure_reason") or "")[:160]}
        for r in timing if (r["family"], r["size"], r["monitor"]) in fixed and r.get("rep") == 0]
    timing = [r for r in timing if (r["family"], r["size"], r["monitor"]) not in fixed] + rootfix

    # ---------------------------------------------------------- wall table --
    rows = []
    sizes = defaultdict(set)
    for r in spot + table + timing:
        sizes[r["family"]].add(r["size"])
    for k in p1_spot:
        sizes["delayF"].add(k)
    wall = {}
    for fam in ("delayG", "resp", "delayF"):
        for s in sorted(sizes[fam]):
            row = {"family": fam, "size": s}
            sp = [r for r in spot if r["family"] == fam and r["size"] == s]
            src = "p2"
            if fam == "delayF" and s in p1_spot and not sp:
                sp = [{"status": "ok" if x["spot_rc"] == 0 else "cap", "spot_wall_s": x["spot_wall_s"],
                       "spot_maxrss_bytes": x["spot_maxrss_bytes"], "spot_states": None} for x in p1_spot[s]]
                src = "p1 (3 reps, reused)"
            ok = [r for r in sp if r["status"] == "ok"]
            row["spot_source"] = src if sp else ""
            row["spot_status"] = ("ok" if ok and len(ok) == len([r for r in sp if r["status"] != "not_run"])
                                  else (sp[0]["status"] if sp else "")) if sp else ""
            row["spot_reason"] = next((r.get("failure_reason", "") for r in sp if r["status"] != "ok"), "")
            w = boot([r["spot_wall_s"] for r in ok])
            row.update(spot_states=med([r.get("spot_states") for r in ok]), spot_s=w[0], spot_s_lo=w[1],
                       spot_s_hi=w[2], spot_maxrss_MiB=(med([r["spot_maxrss_bytes"] for r in ok]) or 0) / 2**20 or None,
                       spot_reps=len(ok))
            if sp and not ok and fam not in wall:
                fails = [r for r in sp if r["status"] == "cap"]
                if fails:
                    wall[fam] = {"size": s, "reason": fails[0].get("failure_reason", ""),
                                 "maxrss_MiB": (fails[0].get("spot_maxrss_bytes") or 0) / 2**20,
                                 "spot_s": fails[0].get("spot_wall_s")}
            tb = [r for r in table if r["family"] == fam and r["size"] == s]
            if tb:
                t = tb[0]
                row.update(table_status=t["status"], dfa_states=t.get("n_states"), letters=t.get("n_letters"),
                           table_bytes=t.get("table_bytes"),
                           table_rss_growth_MiB=((t["rss_after_table"] - t["baseline_rss"]) / 2**20)
                           if t["status"] == "ok" else None,
                           table_reason=t.get("failure_reason", ""))
            for mon in MONS:
                src_rows = timing
                if fam == "delayF" and mon != "root" and s <= 20:
                    src_rows = [dict(x, family="delayF", size=x["k"]) for x in p1_timing
                                if x["monitor"] == mon and x.get("mode", "capacity") == "capacity"]
                rs = [r for r in src_rows if r["family"] == fam and r["size"] == s and r["monitor"] == mon]
                okr = [r for r in rs if r["status"] == "ok"]
                if not rs:
                    continue
                c = boot([r["construction_s"] for r in okr])
                row[f"{mon}_status"] = "ok" if okr else rs[0]["status"]
                row[f"{mon}_reps"] = len(okr)
                row[f"{mon}_reason"] = "" if okr else (rs[0].get("failure_reason") or "")[:160]
                row[f"{mon}_C_s"] = c[0]
                row[f"{mon}_C_lo"], row[f"{mon}_C_hi"] = c[1], c[2]
                row[f"{mon}_storage_B"] = med([r.get("storage_bytes") for r in okr])
                row[f"{mon}_rss_growth_MiB"] = (med([r["rss_after_build"] - r["baseline_rss"] for r in okr]) or 0) / 2**20 if okr else None
                for b in (1, 128):
                    T = [x["s_per_trace"] for r in okr for x in r.get("rows", []) if x["batch"] == b and x["status"] == "ok"]
                    row[f"{mon}_T{b}_ms"] = 1e3 * med(T) if T else None
                if mon == "root" and okr:
                    row["roots"] = okr[0]["stats"].get("roots")
                if mon == "DFA" and okr:
                    row["DFA_spot_only_s"] = med([r["stages"].get("spot") for r in okr])
                gates = [r.get("gate", {}) for r in okr]
                row[f"{mon}_gate_ok"] = all(g.get("ok") for g in gates) if okr else None
                row[f"{mon}_gate_prefixes"] = (sum(g.get("prefixes", 0) + g.get("gate_traces", {}).get("prefixes", 0)
                                                   for g in gates) if okr else None)
                row[f"{mon}_vs_spot_checked"] = any("vs_spot" in g for g in gates) if okr else None
            rows.append(row)
    write_csv(DER / "wall.csv", rows)

    # ---------------------------------------------------------- per family --
    fam_summary = {}
    for fam in ("delayG", "resp", "delayF"):
        fr = [r for r in rows if r["family"] == fam]
        built = lambda m: [r["size"] for r in fr if r.get(f"{m}_status") == "ok"]  # noqa: E731
        first_fail = lambda m: next((r["size"] for r in fr if r.get(f"{m}_status") not in (None, "ok", "not_run")), None)  # noqa: E731
        last_spot = max([r["size"] for r in fr if r.get("spot_status") == "ok"], default=None)
        lt = next((r for r in fr if r["size"] == last_spot), {})
        fam_summary[fam] = {
            "family": FAM_LABEL[fam],
            "spot_wall": wall.get(fam),
            "last_size_spot_builds": last_spot,
            "at_last_spot_size": {k: lt.get(k) for k in ("spot_states", "spot_s", "spot_maxrss_MiB", "dfa_states",
                                                          "letters", "table_bytes", "table_rss_growth_MiB",
                                                          "DFA_status", "DFA_rss_growth_MiB", "DFA_C_s",
                                                          "DFA_spot_only_s", "DFA_reason")},
            "largest_built": {m: max(built(m), default=None) for m in MONS},
            "first_failure": {m: first_fail(m) for m in MONS},
            "first_failure_reason": {m: next((r.get(f"{m}_reason") for r in fr if r["size"] == first_fail(m)), None)
                                     for m in MONS if first_fail(m) is not None},
            "root_past_wall": [{"size": r["size"], "roots": r.get("roots"), "storage_B": r.get("root_storage_B"),
                                "C_s": r.get("root_C_s"), "gate_ok": r.get("root_gate_ok"),
                                "gate_prefixes": r.get("root_gate_prefixes")}
                               for r in fr if wall.get(fam) and r["size"] >= wall[fam]["size"]
                               and r.get("root_status") == "ok"],
            "all_built_gates_ok": all(r.get(f"{m}_gate_ok") in (True, None) for r in fr for m in MONS),
            "runner_capped_while_spot_ok": [r["size"] for r in fr if r.get("spot_status") == "ok"
                                            and r.get("DFA_status") not in (None, "ok", "not_run")],
        }
    claims["families"] = fam_summary
    claims["caps"] = ("2.5 GB per worker (Spot: RLIMIT_AS 2.5 GB address space; Python workers: process-tree RSS "
                      "watchdog 2.5 GB), 900 s per construction, 7.6 GB host; Winkler et al. used 32 GB")

    # ---------------------------------------------------------- admission ---
    claims["B_admission"] = [{"family": r["family"], "size": r["size"], "rep": r["rep"], "admitted": r.get("admitted"),
                              "skeleton": r.get("skeleton"), "admission_s": r.get("admission_s"),
                              "status": r["status"]} for r in adm if r["rep"] == 0]

    # ------------------------------------------------------------ combined --
    grp = defaultdict(list)
    for r in comb:
        grp[(r["family"], r["size"], r["monitor"], r["b"], r["K"])].append(r)
    crow = []
    for (fam, s, m, b, K), rs in sorted(grp.items()):
        ok = [r for r in rs if r["status"] == "ok"]
        t = boot([r["total_s"] for r in ok])
        crow.append({"family": fam, "size": s, "monitor": m, "b": b, "K": K, "workers_ok": len(ok),
                     "total_s": t[0], "lo": t[1], "hi": t[2],
                     "construction_s": med([r["construction_s"] for r in ok]),
                     "monitoring_s": med([r["monitoring_s"] for r in ok]),
                     "gate_ok": all(r["gate"]["ok"] for r in ok) if ok else None,
                     "status": json.dumps(sorted({r["status"] for r in rs})),
                     "reason": next((r.get("failure_reason") for r in rs if r.get("failure_reason")), "")})
    write_csv(DER / "combined.csv", crow)
    cheapest = []
    for (fam, s, b, K) in sorted({(r["family"], r["size"], r["b"], r["K"]) for r in crow}):
        cand = [r for r in crow if (r["family"], r["size"], r["b"], r["K"]) == (fam, s, b, K) and r["total_s"] is not None]
        if cand:
            best = min(cand, key=lambda r: r["total_s"])
            cheapest.append({"family": fam, "size": s, "b": b, "K": K, "cheapest": best["monitor"],
                             "total_s": best["total_s"],
                             "others": {r["monitor"]: r["total_s"] for r in cand if r is not best}})
    claims["combined_cheapest"] = cheapest

    # -------------------------------------------------------------- figure --
    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                             "pdf.fonttype": 42})
        style = {"DFA": ("#1f6fd1", "o"), "root": ("#c2410c", "s"), "B": ("#e0a100", "v"),
                 "DeepDFA": ("#7c3aed", "D"), "P": ("#15803d", "P"), "Spot": ("#334155", "x")}
        fams = [f for f in ("delayG", "resp", "delayF") if any(r["family"] == f for r in rows)]
        fig, ax = plt.subplots(len(fams), 3, figsize=(7.2, 1.9 * len(fams)), squeeze=False)
        for i, fam in enumerate(fams):
            fr = [r for r in rows if r["family"] == fam]
            xs = lambda key: [(r["size"], r[key]) for r in fr if r.get(key) is not None]  # noqa: E731

            def line(axx, key, mon, label=None, **kw):
                d = xs(key)
                if d:
                    c, mk = style[mon]
                    axx.plot([x for x, _ in d], [y for _, y in d], color=c, marker=mk, markersize=3,
                             linewidth=1.2, label=label or mon, **kw)

            # (a) memory: Spot peak RSS, table bytes, DFA runner RSS growth, root storage.
            line(ax[i, 0], "spot_maxrss_MiB", "Spot", "Spot peak RSS")
            d = [(r["size"], r["table_bytes"] / 2**20) for r in fr if r.get("table_bytes")]
            if d:
                ax[i, 0].plot(*zip(*d), color=style["DFA"][0], marker="o", markersize=3, linewidth=1.2,
                              label="DFA int32 table")
            line(ax[i, 0], "DFA_rss_growth_MiB", "DFA", "DFA runner RSS growth", linestyle="--")
            d = [(r["size"], r["root_storage_B"] / 2**20) for r in fr if r.get("root_storage_B")]
            if d:
                ax[i, 0].plot(*zip(*d), color=style["root"][0], marker="s", markersize=3, linewidth=1.2,
                              label="root network tensors")
            d = [(r["size"], r["B_storage_B"] / 2**20) for r in fr if r.get("B_storage_B")]
            if d:
                ax[i, 0].plot(*zip(*d), color=style["B"][0], marker="v", markersize=3, linewidth=1.2,
                              label="B tensors")
            ax[i, 0].set_yscale("log")
            ax[i, 0].set_ylabel("MiB")
            # (b) construction.
            line(ax[i, 1], "spot_s", "Spot", "Spot alone")
            for m in MONS:
                line(ax[i, 1], f"{m}_C_s", m)
            ax[i, 1].set_yscale("log")
            ax[i, 1].set_ylabel("construction (s)")
            # (c) execution at b = 1.
            for m in MONS:
                line(ax[i, 2], f"{m}_T1_ms", m)
            ax[i, 2].set_yscale("log")
            ax[i, 2].set_ylabel("ms/trace, b = 1")
            for j in range(3):
                if fam in wall:
                    ax[i, j].axvline(wall[fam]["size"], color="0.4", linestyle=":", linewidth=1)
                ax[i, j].set_xlabel("n" if fam == "resp" else "k")
            ax[i, 0].set_title(f"{FAM_LABEL[fam]}: memory", loc="left")
            ax[i, 1].set_title("construction", loc="left")
            ax[i, 2].set_title("execution", loc="left")
        h, lab = [], []
        for axx in ax.ravel():
            for hh, ll in zip(*axx.get_legend_handles_labels()):
                if ll not in lab:
                    h.append(hh)
                    lab.append(ll)
        fig.legend(h, lab, loc="lower center", ncol=5, fontsize=6.5, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        (DER / "figures").mkdir(parents=True, exist_ok=True)
        fig.savefig(DER / "figures/e3_wall.pdf")
        plt.close(fig)

    # -------------------------------------------------------------- replay --
    rp = read_jsonl(RP / "raw/replay.jsonl")
    # Two-step rows (Spot run alone, then parsed by the worker) replace the
    # replay rows capped by the shared process-tree watchdog; originals kept.
    two = {r["model_id"]: r for r in read_jsonl(RP / "raw/replay_two_step.jsonl")} \
        if (RP / "raw/replay_two_step.jsonl").exists() else {}
    claims["replay_two_step"] = [{"model_id": m, "first_status": r0["status"],
                                  "first_reason": (r0.get("failure_reason") or "")[:120],
                                  "two_step_status": two[m]["status"],
                                  "spot_alone_maxrss_MiB": (two[m].get("spot_alone_maxrss_bytes") or 0) / 2**20}
                                 for r0 in rp for m in [r0["model_id"]] if r0["status"] != "ok" and m in two]
    rp = [two[r["model_id"]] if r["status"] != "ok" and r["model_id"] in two else r for r in rp]
    if rp:
        out = []
        for r in rp:
            out.append({k: r.get(k) for k in ("setting", "model_id", "status", "dfa_states", "letters",
                                              "language_empty", "tests", "prefixes", "accepted_prefixes",
                                              "stopnow_mismatch", "final_mismatch", "traces_with_mismatch",
                                              "length_mismatch", "bits_file_equal", "frozen_ref_prefix_mismatches",
                                              "spot_build_s", "failure_reason", "two_step")})
        write_csv(RP / "derived/replay.csv", out)
        summ = {}
        for st in sorted({r["setting"] for r in out}):
            rs = [r for r in out if r["setting"] == st]
            ok = [r for r in rs if r["status"] == "ok"]
            summ[st] = {"frozen_runs": len(rs), "replayed": len(ok),
                        "not_replayed": [(r["model_id"], r["status"], (r["failure_reason"] or "")[:120])
                                         for r in rs if r["status"] != "ok"],
                        "nonempty_language": sum(1 for r in ok if not r["language_empty"]),
                        "prefixes": sum(r["prefixes"] for r in ok),
                        "prefixes_nonempty": sum(r["prefixes"] for r in ok if not r["language_empty"]),
                        "accepted_prefixes": sum(r["accepted_prefixes"] for r in ok),
                        "stopnow_mismatch": sum(r["stopnow_mismatch"] for r in ok),
                        "final_mismatch": sum(r["final_mismatch"] for r in ok),
                        "models_with_mismatch": [r["model_id"] for r in ok if r["stopnow_mismatch"]],
                        "length_mismatch": sum(r["length_mismatch"] for r in ok),
                        "bits_files_equal": all(r["bits_file_equal"] in (True, None) for r in ok)}
        (RP / "derived").mkdir(parents=True, exist_ok=True)
        (RP / "derived/summary.json").write_text(json.dumps(summ, indent=1))
        claims["replay"] = summ

    DER.mkdir(parents=True, exist_ok=True)
    (DER / "claims.json").write_text(json.dumps(claims, indent=1, default=float))
    print(json.dumps({k: v for k, v in claims.items() if k != "combined_cheapest"}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
