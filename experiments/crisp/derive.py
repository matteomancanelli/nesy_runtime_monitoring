"""Derive tables, figures and claim checks from results/crisp/<run>/raw/*.jsonl.

python derive.py [results/crisp/p1]

Raw records are read only; everything under <run>/derived/ is regenerated.
Intervals: 95% percentile bootstrap over the five workers (10,000 resamples).
"""

from __future__ import annotations

import csv
import io
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, read_jsonl  # noqa: E402

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results/crisp/p1"
RAW, DER = RUN / "raw", RUN / "derived"
TAB, FIG = DER / "tables", DER / "figures"
NBOOT = 10_000
RNG = np.random.default_rng(823)

# Fixed entity -> colour (reference categorical order) and marker (secondary encoding).
STYLE = {
    "DFA": ("#2a78d6", "o"), "DeepDFA": ("#eb6834", "s"), "O": ("#1baf7a", "^"),
    "B": ("#eda100", "v"), "B+": ("#e87ba4", "D"), "P": ("#008300", "P"), "root": ("#6250d6", "X"),
}
MONS = ["DFA", "DeepDFA", "O", "B", "B+", "P"]
LATEX_F = {
    "nested_next_control": r"$X(Xa)$",
    "ijcnn_balanced_n4": r"$F((a\land b)\lor((a\land c)\lor(a\land d)))$",
    "eventual_next_alias": r"$F(a\land Xb)$",
    "next_offset_alias": r"$(Xa)\land X(Xa)$",
    "globally_next_alias": r"$G(Xa)$",
    "until_next_alias": r"$a\,U\,(b\land Xc)$",
    "response": r"$G(a\to Fb)$",
}
ORDER = list(LATEX_F)


def boot_median(v):
    v = np.asarray(v, float)
    if v.size == 0:
        return (math.nan,) * 3
    if v.size == 1:
        return (float(v[0]),) * 3
    b = np.median(v[RNG.integers(0, v.size, (NBOOT, v.size))], axis=1)
    return float(np.median(v)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_draws(v):
    v = np.asarray(v, float)
    return np.median(v[RNG.integers(0, v.size, (NBOOT, v.size))], axis=1)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def git_csv(path):
    out = subprocess.run(["git", "show", f"831de90:{path}"], capture_output=True, text=True, cwd=REPO).stdout
    return list(csv.DictReader(io.StringIO(out)))


def fmt(x, nd=1):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "---"
    return f"{x:,.{nd}f}".replace(",", r"\,")


def fmt_ci(t, scale, nd):
    m, lo, hi = (x * scale for x in t)
    return f"{fmt(m, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


# ------------------------------------------------------------- timing ------
def timing_index(grid):
    """-> {(formula_id, monitor, mode): {"C": [...], "rss": [...], "storage": x,
    "T": {b: [...]}, "proc": {b: [...]}, "rows": [...], "status": Counter}}"""
    idx = defaultdict(lambda: {"C": [], "C_spot": [], "rss": [], "storage": None, "T": defaultdict(list),
                               "proc": defaultdict(list), "offered": defaultdict(list),
                               "decode": defaultdict(list), "raw": [], "caps": {}})
    for r in read_jsonl(RAW / f"{grid}.jsonl"):
        k = (r.get("formula_id"), r["monitor"], r.get("mode", "capacity"))
        e = idx[k]
        e["raw"].append(r)
        if r["status"] != "ok":
            continue
        e["C"].append(r["construction_s"])
        if (r.get("stages") or {}).get("spot") is not None:  # DFA: Spot process only (audit item 1)
            e["C_spot"].append(r["stages"]["spot"])
        e["rss"].append(max(0, r["rss_after_build"] - r["baseline_rss"]))
        e["storage"] = r["storage_bytes"]
        e["stats"] = r.get("stats")
        e["stages"] = r.get("stages")
        for x in r["rows"]:
            if x["status"] == "ok":
                e["T"][x["batch"]].append(x["s_per_trace"])
                e["proc"][x["batch"]].append(x["processed_cells"])
                e["offered"][x["batch"]].append(x["offered_cells"])
                if x.get("decode_s_per_batch") is not None:
                    e["decode"][x["batch"]].append(x["decode_s_per_batch"] / x["batch"])
            else:
                e["caps"][x["batch"]] = x.get("failure_reason")
    return idx


def summary_rows(idx):
    rows = []
    for (fid, mon, mode), e in sorted(idx.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        base = {"formula_id": fid, "monitor": mon, "mode": mode, "workers_ok": len(e["C"]),
                "statuses": json.dumps(sorted({r["status"] for r in e["raw"]})),
                "storage_bytes": e["storage"]}
        if not e["C"]:
            fr = next((r.get("failure_reason") for r in e["raw"] if r.get("failure_reason")), "")
            rows.append({**base, "failure": fr})
            continue
        c = boot_median(e["C"])
        cs = boot_median(e["C_spot"]) if e["C_spot"] else (math.nan,) * 3
        rss = boot_median(e["rss"])
        for b in sorted(set(e["T"]) | set(e["caps"])):
            t = boot_median(e["T"].get(b, []))
            d = boot_median(e["decode"].get(b, []))
            rows.append({**base, "batch": b, "C_s": c[0], "C_lo": c[1], "C_hi": c[2],
                         "T_s_per_trace": t[0], "T_lo": t[1], "T_hi": t[2],
                         "decode_s_per_trace": d[0],
                         "processed_cells": np.median(e["proc"][b]) if e["proc"].get(b) else None,
                         "offered_cells": np.median(e["offered"][b]) if e["offered"].get(b) else None,
                         "processed_over_offered": (float(np.median([p / o for p, o in zip(e["proc"][b], e["offered"][b])]))
                                                    if e["proc"].get(b) and e["offered"].get(b) else None),
                         "C_spot_s": cs[0], "C_spot_lo": cs[1], "C_spot_hi": cs[2],
                         "rss_growth_bytes": rss[0], "rss_lo": rss[1], "rss_hi": rss[2],
                         "cap": e["caps"].get(b, "")})
    return rows


def pareto(points):
    """points: {name: tuple of objectives (minimise)} -> set of non-dominated names."""
    front = set()
    for a, pa in points.items():
        dom = any(all(x <= y for x, y in zip(pb, pa)) and any(x < y for x, y in zip(pb, pa))
                  for b, pb in points.items() if b != a)
        if not dom:
            front.add(a)
    return front


def spot_total(m, measured_total, e):
    """DFA only: measured end-to-end total minus the non-Spot part of construction
    (median full - median Spot stage, from the timing grid). Derived, not measured."""
    if m != "DFA" or not e or not e.get("C_spot") or measured_total is None or math.isnan(measured_total):
        return None
    return float(measured_total - (np.median(e["C"]) - np.median(e["C_spot"])))


def spot_only(e):
    """Same entry with construction = Spot process only (DFA rows); None otherwise."""
    return {**e, "C": e["C_spot"]} if e and e.get("C_spot") else None


def ci_overlap(a, b):
    """True when the 95% bootstrap intervals of the two medians overlap."""
    _, alo, ahi = boot_median(a)
    _, blo, bhi = boot_median(b)
    return bool(alo <= bhi and blo <= ahi)


def break_even(ea, eb, b):
    """Traces K* at which C_a + K T_a = C_b + K T_b (a cheaper build, b faster)."""
    Ca, Cb = boot_draws(ea["C"]), boot_draws(eb["C"])
    Ta, Tb = boot_draws(ea["T"][b]), boot_draws(eb["T"][b])
    with np.errstate(divide="ignore", invalid="ignore"):
        k = (Cb - Ca) / (Ta - Tb)
    pt = (np.median(eb["C"]) - np.median(ea["C"])) / (np.median(ea["T"][b]) - np.median(eb["T"][b]))
    k = k[np.isfinite(k)]
    frac_valid = float(np.mean(k > 0)) if k.size else 0.0
    return float(pt), float(np.percentile(k, 2.5)), float(np.percentile(k, 97.5)), frac_valid


# -------------------------------------------------------------- figures -----
def plt_setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.5,
                         "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "legend.frameon": False, "lines.linewidth": 1.5, "lines.markersize": 4})
    return plt


def series(ax, x, y, lo, hi, mon, label=None):
    col, mk = STYLE[mon]
    ax.plot(x, y, color=col, marker=mk, label=label or mon)
    if lo is not None:
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, linewidth=0)


# =================================================================== main ===
def main():
    TAB.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    claims = {}
    report = {}

    # ---------------------------------------------------- unified grid -----
    syn = timing_index("synthetic")
    rows = summary_rows(syn)
    write_csv(DER / "synthetic_summary.csv", rows)
    if rows:
        S = {(r["formula_id"], r["monitor"], r["mode"], r.get("batch")): r for r in rows if "batch" in r}
        # Claim: DFA lowest execution time in every mode and batch size.
        viol, cells = [], 0
        rr_viol = []
        for fid in ORDER:
            for mode in ("capacity", "deployment"):
                for b in (1, 16, 128):
                    present = {m: S[(fid, m, mode, b)]["T_s_per_trace"] for m in MONS
                               if (fid, m, mode, b) in S and not math.isnan(S[(fid, m, mode, b)]["T_s_per_trace"])}
                    if "DFA" not in present:
                        continue
                    cells += 1
                    best = min(present, key=present.get)
                    if best != "DFA":
                        viol.append({"formula_id": fid, "mode": mode, "batch": b, "fastest": best,
                                     "dfa_over_fastest": present["DFA"] / present[best]})
                    rr = {m: v for m, v in present.items() if m in ("O", "B", "B+", "P")}
                    if len(rr) > 1 and "P" in rr and min(rr, key=rr.get) != "P":
                        rr_viol.append({"formula_id": fid, "mode": mode, "batch": b,
                                        "fastest_rr": min(rr, key=rr.get),
                                        "P_over_fastest": rr["P"] / min(rr.values())})
        claims["dfa_fastest"] = {"cells": cells, "violations": viol}
        claims["progression_fastest_rr"] = {"violations": rr_viol}
        # Pareto at b=128 (and b=1, 16) on IJCNN-4, capacity: latency, construction, RSS growth.
        par = {}
        for b in (1, 16, 128):
            pts = {m: (S[(ORDER[1], m, "capacity", b)]["T_s_per_trace"], S[(ORDER[1], m, "capacity", b)]["C_s"],
                       S[(ORDER[1], m, "capacity", b)]["rss_growth_bytes"])
                   for m in MONS if (ORDER[1], m, "capacity", b) in S
                   and not math.isnan(S[(ORDER[1], m, "capacity", b)]["T_s_per_trace"])}
            par[b] = {"front": sorted(pareto(pts)), "points": pts}
        # Audit item 3: is the DFA's construction / RSS growth separable from the others at all?
        e_dfa = syn.get((ORDER[1], "DFA", "capacity"))
        ties = {}
        for m in MONS:
            e_m = syn.get((ORDER[1], m, "capacity"))
            if m == "DFA" or not e_dfa or not e_m or not e_m["C"]:
                continue
            ties[m] = {"construction_ci_overlap": ci_overlap(e_dfa["C"], e_m["C"]),
                       "rss_growth_ci_overlap": ci_overlap(e_dfa["rss"], e_m["rss"]),
                       "latency_b128_ci_overlap": (ci_overlap(e_dfa["T"][128], e_m["T"][128])
                                                   if e_m["T"].get(128) else None)}
        par["ties_with_DFA"] = ties
        claims["pareto_ijcnn4"] = par
        # Break-even on IJCNN-4 capacity: every pair where one builds faster and the other runs faster.
        be = []
        for dfa_c in ("full", "spot_only"):
            get = lambda m: (spot_only(syn.get((ORDER[1], m, "capacity")))  # noqa: E731
                             if (m == "DFA" and dfa_c == "spot_only") else syn.get((ORDER[1], m, "capacity")))
            for b in (1, 16, 128):
                for a in MONS:
                    for c in MONS:
                        if dfa_c == "spot_only" and "DFA" not in (a, c):
                            continue
                        ea, ec = get(a), get(c)
                        if a == c or not ea or not ec or not ea["C"] or not ec["C"] or b not in ea["T"] or b not in ec["T"]:
                            continue
                        if np.median(ea["C"]) < np.median(ec["C"]) and np.median(ea["T"][b]) > np.median(ec["T"][b]):
                            k, lo, hi, fv = break_even(ea, ec, b)
                            be.append({"dfa_construction": dfa_c, "batch": b, "cheaper_build": a, "faster_run": c,
                                       "break_even_traces": k, "ci_lo": lo, "ci_hi": hi,
                                       "bootstrap_fraction_positive": fv,
                                       "on_front": a in par[b]["front"] and c in par[b]["front"]})
        write_csv(DER / "break_even_ijcnn4.csv", be)
        claims["break_even_ijcnn4"] = be
        # One batch of 128: estimated total.
        claims["one_batch_128_estimate_ms"] = {
            m: 1e3 * (S[(ORDER[1], m, "capacity", 128)]["C_s"] + 128 * S[(ORDER[1], m, "capacity", 128)]["T_s_per_trace"])
            for m in MONS if (ORDER[1], m, "capacity", 128) in S}
        r = S.get((ORDER[1], "DFA", "capacity", 128))
        if r:
            claims["one_batch_128_estimate_ms"]["DFA_spot_only"] = 1e3 * (r["C_spot_s"] + 128 * r["T_s_per_trace"])
            claims["dfa_construction_ijcnn4_ms"] = {"full": 1e3 * r["C_s"], "spot_only": 1e3 * r["C_spot_s"],
                                                    "archived_ltlf2dfa_mona": 114.0}

        # tab:cost-repairs (RR on 7 formulas) and old-vs-new comparison.
        lines = []
        old = {(r["formula_id"], r["monitor_id"], r["batch_size"]): r for r in git_csv("results/rq2/rq2_summary.csv")}
        oldmap = {"O": "rulerunner_original_flat", "B": "rulerunner_bounded_flat_default",
                  "B+": "rulerunner_bounded_flat_exact", "P": "rulerunner_progression_flat"}
        comp = []
        for fid in ORDER:
            first = True
            for m in ("O", "B", "B+", "P"):
                k1, k16, k128 = ((fid, m, "capacity", b) for b in (1, 16, 128))
                if k1 not in S:
                    continue
                r1, r16, r128 = S[k1], S.get(k16), S.get(k128)
                lines.append(f"{LATEX_F[fid] if first else ''} & {m} & {fmt(1e3 * r1['C_s'])} & "
                             f"{fmt(1e3 * r1['T_s_per_trace'], 2)} & {fmt(1e6 * r16['T_s_per_trace'], 1)} & "
                             f"{fmt(1e6 * r128['T_s_per_trace'], 1)} & {fmt(r1['storage_bytes'], 0)} \\\\")
                first = False
                o1, o64 = old.get((fid, oldmap[m], "1")), old.get((fid, oldmap[m], "64"))
                comp.append({"formula_id": fid, "monitor": m,
                             "old_C_ms": 1e3 * float(o1["compile_s_median"]) if o1 else None,
                             "new_C_ms": 1e3 * r1["C_s"],
                             "old_b1_ms_per_trace": 1e3 * float(o1["latency_s_per_trace_median"]) if o1 else None,
                             "new_b1_ms_per_trace": 1e3 * r1["T_s_per_trace"],
                             "old_b64_us_per_trace": 1e6 * float(o64["latency_s_per_trace_median"]) if o64 else None,
                             "new_b16_us_per_trace": 1e6 * r16["T_s_per_trace"],
                             "new_b128_us_per_trace": 1e6 * r128["T_s_per_trace"],
                             "old_storage": float(o1["persistent_bytes_median"]) if o1 else None,
                             "new_storage": r1["storage_bytes"],
                             "storage_equal": (o1 is not None and float(o1["persistent_bytes_median"]) == r1["storage_bytes"])})
            lines.append(r"\midrule")
        (TAB / "cost_repairs_rows.tex").write_text("\n".join(lines[:-1]) + "\n")
        write_csv(DER / "cost_repairs_old_vs_new.csv", comp)
        report["storage_all_equal_archive"] = all(c["storage_equal"] for c in comp)

        # tab:cpu-automata on IJCNN-4, plus the same table for every formula (CSV).
        lines = []
        for m in MONS:
            g = lambda mode, b: S.get((ORDER[1], m, mode, b))  # noqa: E731
            if not g("capacity", 1):
                continue
            lines.append(f"{m} & {fmt(1e3 * g('capacity', 1)['C_s'])} & "
                         + " & ".join(fmt(1e3 * g(mo, b)["T_s_per_trace"], 3) if g(mo, b) else "---"
                                      for mo, b in (("capacity", 1), ("capacity", 128), ("deployment", 1),
                                                    ("deployment", 128))) + r" \\")
        (TAB / "cpu_automata_rows.tex").write_text("\n".join(lines) + "\n")

        # Figure: IJCNN-4 capacity costs (construction / execution vs b / combined cost).
        plt = plt_setup()
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
        ms = [m for m in MONS if (ORDER[1], m, "capacity", 1) in S]
        for i, m in enumerate(ms):
            r = S[(ORDER[1], m, "capacity", 1)]
            col, mk = STYLE[m]
            ax[0].errorbar([i], [1e3 * r["C_s"]], yerr=[[1e3 * (r["C_s"] - r["C_lo"])], [1e3 * (r["C_hi"] - r["C_s"])]],
                           color=col, marker=mk, linestyle="none")
            bs = [b for b in (1, 16, 128) if (ORDER[1], m, "capacity", b) in S]
            y = [1e3 * S[(ORDER[1], m, "capacity", b)]["T_s_per_trace"] for b in bs]
            lo = [1e3 * S[(ORDER[1], m, "capacity", b)]["T_lo"] for b in bs]
            hi = [1e3 * S[(ORDER[1], m, "capacity", b)]["T_hi"] for b in bs]
            series(ax[1], bs, y, lo, hi, m)
        ax[0].set_xticks(range(len(ms)), ms, rotation=45, ha="right", rotation_mode="anchor")
        ax[0].set_ylabel("construction (ms)")
        ax[0].set_title("(a) construction", loc="left")
        ax[1].set_xscale("log", base=2)
        ax[1].set_yscale("log")
        ax[1].set_xlabel("batch size b")
        ax[1].set_ylabel("execution (ms/trace)")
        ax[1].set_title("(b) execution, capacity", loc="left")
        comb = read_jsonl(RAW / "combined_syn.jsonl")
        Ks = sorted({r["K"] for r in comb})
        for m in ms:
            meas = defaultdict(list)
            for r in comb:
                if r["monitor"] == m and r["b"] == 128 and r["status"] == "ok":
                    meas[r["K"]].append(r["total_s"])
            if meas:
                kk = sorted(meas)
                t = [boot_median(meas[k]) for k in kk]
                series(ax[2], kk, [1e3 * x[0] for x in t], [1e3 * x[1] for x in t], [1e3 * x[2] for x in t], m)
            r = S.get((ORDER[1], m, "capacity", 128))
            if r and Ks:
                kk = np.logspace(0, 3, 50)
                ax[2].plot(kk, 1e3 * (r["C_s"] + kk * r["T_s_per_trace"]), color=STYLE[m][0], linestyle=":",
                           linewidth=1)
        ax[2].set_xscale("log")
        ax[2].set_yscale("log")
        ax[2].set_xlabel("traces K (b = 128)")
        ax[2].set_ylabel("total (ms)")
        ax[2].set_title("(c) construction + K traces", loc="left")
        from matplotlib.lines import Line2D
        h, lab = ax[1].get_legend_handles_labels()
        h += [Line2D([], [], color="0.3", linewidth=1.2), Line2D([], [], color="0.3", linestyle=":", linewidth=1)]
        lab += ["(c) measured end to end", "(c) estimate C + K·T"]
        fig.legend(h, lab, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
        fig.set_size_inches(7.2, 2.7)
        fig.tight_layout(rect=(0, 0.16, 1, 1))
        fig.savefig(FIG / "ijcnn4_cpu_costs.pdf")
        plt.close(fig)

    # ------------------------------------------------------ combined syn ---
    comb = read_jsonl(RAW / "combined_syn.jsonl")
    if comb:
        out = []
        grp = defaultdict(list)
        for r in comb:
            grp[(r["monitor"], r["b"], r["K"])].append(r)
        for (m, b, K), rs in sorted(grp.items()):
            ok = [r for r in rs if r["status"] == "ok"]
            t = boot_median([r["total_s"] for r in ok])
            est = None
            e = syn.get((ORDER[1], m, "capacity"))
            if e and e["C"] and e["T"].get(b):
                est = float(np.median(e["C"]) + K * np.median(e["T"][b]))
            out.append({"monitor": m, "b": b, "K": K, "workers_ok": len(ok),
                        "status": json.dumps(sorted({r["status"] for r in rs})),
                        "measured_total_s": t[0], "lo": t[1], "hi": t[2],
                        "measured_construction_s": float(np.median([r["construction_s"] for r in ok])) if ok else None,
                        "measured_monitoring_s": float(np.median([r["monitoring_s"] for r in ok])) if ok else None,
                        "estimate_C_plus_KT_s": est,
                        "spot_only_total_s": spot_total(m, t[0], e),
                        "gate_all_ok": all(r.get("gate", {}).get("ok") for r in ok),
                        "reason": next((r.get("failure_reason") for r in rs if r.get("failure_reason")), "")})
        write_csv(DER / "combined_ijcnn4.csv", out)
        # Measured crossovers between grid points.
        cross = []
        for b in (1, 128):
            tot = {(r["monitor"], r["K"]): r["measured_total_s"] for r in out if r["b"] == b}
            for a in MONS:
                for c in MONS:
                    if a >= c:
                        continue
                    seq = [(K, tot.get((a, K)), tot.get((c, K))) for K in sorted({r["K"] for r in out})]
                    seq = [s for s in seq if s[1] is not None and s[2] is not None
                           and not math.isnan(s[1]) and not math.isnan(s[2])]
                    for (K0, a0, c0), (K1, a1, c1) in zip(seq, seq[1:]):
                        if (a0 - c0) * (a1 - c1) < 0:
                            cross.append({"b": b, "pair": f"{a}/{c}", "between_K": [K0, K1],
                                          "cheaper_at_small_K": a if a0 < c0 else c})
        claims["combined_measured_crossovers"] = cross
        cross = []
        for b in (1, 128):
            tot = {(r["monitor"], r["K"]): (r["spot_only_total_s"] if r["monitor"] == "DFA" else r["measured_total_s"])
                   for r in out if r["b"] == b}
            for c in MONS:
                seq = [(K, tot.get(("DFA", K)), tot.get((c, K))) for K in sorted({r["K"] for r in out})]
                seq = [s for s in seq if c != "DFA" and s[1] is not None and s[2] is not None
                       and not math.isnan(s[1]) and not math.isnan(s[2])]
                for (K0, a0, c0), (K1, a1, c1) in zip(seq, seq[1:]):
                    if (a0 - c0) * (a1 - c1) < 0:
                        cross.append({"b": b, "pair": f"DFA(spot only)/{c}", "between_K": [K0, K1]})
        claims["combined_measured_crossovers_dfa_spot_only"] = cross

    # ----------------------------------------------------------- streaming -
    st = read_jsonl(RAW / "streaming.jsonl")
    if st:
        old = git_csv("results/rq2_streaming/streaming.csv")
        oldmap = {"B": "default", "B+": "exact"}
        oldc = {(r["formula_id"], r["profile"], r["mode"], int(r["repetition"])): r for r in old}
        rows, lines, exact = [], [], True
        grp = defaultdict(list)
        for r in st:
            prof = "all_true" if r.get("source") == "all_true" else "random"
            grp[(r["formula_id"], prof, r["monitor"])].append(r)
            o = oldc.get((r["formula_id"], prof, oldmap[r["monitor"]], r["rep"]))
            same = o is not None and r["status"] == "ok" and int(o["processed_cells"]) == r["processed_cells"]
            exact &= same
            rows.append({"formula_id": r["formula_id"], "profile": prof, "monitor": r["monitor"], "rep": r["rep"],
                         "status": r["status"], "new_processed": r.get("processed_cells"),
                         "old_processed": int(o["processed_cells"]) if o else None, "equal": same,
                         "new_s_per_trace": r.get("s_per_trace"),
                         "old_s_per_trace": float(o["duration_s_per_trace"]) if o else None})
        write_csv(DER / "streaming_old_vs_new.csv", rows)
        report["streaming_counts_equal_archive"] = exact
        for fid, prof in [(f, "random") for f in ORDER[:6]] + [("globally_next_alias", "all_true")]:
            cells = []
            for m in ("B", "B+"):
                ok = [r for r in grp[(fid, prof, m)] if r["status"] == "ok"]
                cells.append((np.median([r["obs_per_trace"] for r in ok]) if ok else math.nan,
                              boot_median([r["s_per_trace"] for r in ok])))
            name = LATEX_F[fid] + (r" on $\{a\}^{32}$" if prof == "all_true" else "")
            lines.append(f"{name} & {cells[0][0]:.2f} & {cells[1][0]:.2f} & {fmt(1e3 * cells[0][1][0], 2)} & "
                         f"{fmt(1e3 * cells[1][1][0], 2)} \\\\")
        (TAB / "streaming_rows.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------------------------ admission -
    ad = read_jsonl(RAW / "admission.jsonl")
    if ad:
        grp = defaultdict(list)
        for r in ad:
            grp[(r["formula_id"], r["monitor"])].append(r)
        rows = []
        for (fid, m), rs in sorted(grp.items()):
            t = boot_median([r["admission_s"] for r in rs])
            rows.append({"formula_id": fid, "construction": m, "admitted": rs[0].get("admitted"),
                         "online_equivalent": rs[0].get("online_equivalent"), "skeleton": rs[0].get("skeleton"),
                         "admission_s": t[0], "lo": t[1], "hi": t[2], "workers": len(rs),
                         "reason": rs[0].get("failure_reason", "")})
        write_csv(DER / "admission.csv", rows)

    # -------------------------------------------------------------- compact -
    cp = timing_index("compact")
    if cp:
        rows = summary_rows(cp)
        write_csv(DER / "compact_summary.csv", rows)
        K = lambda fid: int(fid.split("k")[-1])  # noqa: E731
        per = defaultdict(dict)  # mon -> k -> entry
        for (fid, m, _), e in cp.items():
            per[m][K(fid)] = e
        ks = sorted({k for m in per for k in per[m]})
        # Storage crossover DFA table vs B (deterministic).
        stor = {m: {k: per[m][k]["storage"] for k in per[m] if per[m][k]["storage"] is not None} for m in per}
        sx = next((k for k in ks if k in stor.get("DFA", {}) and k in stor.get("B", {})
                   and stor["DFA"][k] > stor["B"][k]), None)
        # Construction crossover with bootstrap over workers at each k, for the full
        # DFA construction and for the Spot process only (audit item 1).
        def crossover(key_a, key_b="C"):
            common = [k for k in ks if per.get("DFA", {}).get(k, {}).get(key_a) and per.get("B", {}).get(k, {}).get(key_b)]
            pt = next((k for k in common if np.median(per["DFA"][k][key_a]) > np.median(per["B"][k][key_b])), None)
            draws = np.full(NBOOT, np.inf)
            for k in reversed(common):  # scanning large -> small keeps the smallest k per draw
                d = boot_draws(per["DFA"][k][key_a]) > boot_draws(per["B"][k][key_b])
                draws[d] = k
            fin = draws[np.isfinite(draws)]
            return {"point": pt, "ci_lo": float(np.percentile(fin, 2.5)) if fin.size else None,
                    "ci_hi": float(np.percentile(fin, 97.5)) if fin.size else None,
                    "bootstrap_fraction_with_crossover": float(fin.size / NBOOT)}
        cx = crossover("C")
        cx_spot = crossover("C_spot")
        cx_rss = crossover("rss", "rss")  # runner footprint: RSS growth of DFA vs RSS growth of B
        claims["compact_crossovers"] = {
            "storage_DFA_table_exceeds_B_from_k": sx,
            "storage_bytes": {m: stor[m] for m in ("DFA", "B", "DeepDFA", "B+", "P") if m in stor},
            "construction_DFA_slower_than_B_from_k": cx,
            "construction_spot_only_slower_than_B_from_k": cx_spot,
            "rss_growth_DFA_runner_exceeds_B_from_k": cx_rss,
            "dfa_runner_rss_growth_median_bytes": {k: float(np.median(per["DFA"][k]["rss"])) for k in per.get("DFA", {})
                                                   if per["DFA"][k]["rss"]},
            "B_rss_growth_median_bytes": {k: float(np.median(per["B"][k]["rss"])) for k in per.get("B", {})
                                          if per["B"][k]["rss"]},
            "construction_spot_only_median_s": {k: float(np.median(per["DFA"][k]["C_spot"])) for k in per.get("DFA", {})
                                                if per["DFA"][k]["C_spot"]},
            "construction_median_s": {m: {k: float(np.median(per[m][k]["C"])) for k in per[m] if per[m][k]["C"]}
                                      for m in per},
            "stops": {m: {k: next((r.get("failure_reason") for r in per[m][k]["raw"] if r["status"] != "ok"), None)
                          for k in per[m] if not per[m][k]["C"]} for m in per},
        }
        at = {}
        for k in (10, 12, 13, 16, 20):
            if k in per.get("DFA", {}) and k in per.get("B", {}) and per["DFA"][k]["C"] and per["B"][k]["C"]:
                d, b_ = per["DFA"][k], per["B"][k]
                at[k] = {"storage_DFA_over_B": d["storage"] / b_["storage"],
                         "DFA_table_bytes": d["storage"], "B_storage_bytes": b_["storage"],
                         "DFA_runner_rss_growth_bytes": float(np.median(d["rss"])),
                         "B_rss_growth_bytes": float(np.median(b_["rss"])),
                         "construction_DFA_over_B": float(np.median(d["C"]) / np.median(b_["C"])),
                         "construction_spot_only_over_B": (float(np.median(d["C_spot"]) / np.median(b_["C"]))
                                                           if d["C_spot"] else None),
                         "latency_B_over_DFA": {b: float(np.median(b_["T"][b]) / np.median(d["T"][b]))
                                                for b in (1, 16, 128) if d["T"].get(b) and b_["T"].get(b)},
                         "DFA_states": (d.get("stats") or {}).get("dfa_states"),
                         "DeepDFA_storage_bytes": per.get("DeepDFA", {}).get(k, {}).get("storage")}
        claims["compact_at_k"] = at
        # Break-even DFA vs B per k (B builds faster from the construction crossover on,
        # the DFA always runs faster), for both DFA construction definitions (audit item 1).
        cbe = []
        for k in ks:
            d, b_ = per.get("DFA", {}).get(k), per.get("B", {}).get(k)
            if not d or not b_ or not d["C"] or not b_["C"]:
                continue
            for dfa_c, dd in (("full", d), ("spot_only", spot_only(d))):
                if not dd:
                    continue
                for b in (1, 128):
                    if not dd["T"].get(b) or not b_["T"].get(b):
                        continue
                    if np.median(b_["C"]) < np.median(dd["C"]) and np.median(b_["T"][b]) > np.median(dd["T"][b]):
                        kk_, lo, hi, fv = break_even(b_, dd, b)
                        cbe.append({"k": k, "dfa_construction": dfa_c, "batch": b, "break_even_traces": kk_,
                                    "ci_lo": lo, "ci_hi": hi, "bootstrap_fraction_positive": fv})
        write_csv(DER / "compact_break_even.csv", cbe)
        claims["compact_break_even_B_vs_DFA"] = cbe
        # Figure.
        plt = plt_setup()
        fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.4))
        for m in ("DFA", "DeepDFA", "B", "B+", "P"):
            if m not in per:
                continue
            kk = [k for k in ks if per[m].get(k, {}).get("C")]
            if not kk:
                continue
            series(ax[0], kk, [per[m][k]["storage"] for k in kk], None, None, m)
            c = [boot_median(per[m][k]["C"]) for k in kk]
            series(ax[1], kk, [x[0] for x in c], [x[1] for x in c], [x[2] for x in c], m)
            if m == "DFA":  # audit items 1-2: runner footprint and Spot-only construction (dashed)
                ax[0].plot(kk, [np.median(per[m][k]["rss"]) for k in kk], color=STYLE[m][0], linestyle="--",
                           linewidth=1, label="(a) DFA runner, RSS growth")
                ks_ = [k for k in kk if per[m][k]["C_spot"]]
                ax[1].plot(ks_, [np.median(per[m][k]["C_spot"]) for k in ks_], color=STYLE[m][0], linestyle="--",
                           linewidth=1, label="(b) DFA, Spot only")
            for j, b in enumerate((1, 128)):
                kb = [k for k in kk if per[m][k]["T"].get(b)]
                t = [boot_median(per[m][k]["T"][b]) for k in kb]
                ax[2 + j].plot(kb, [1e3 * x[0] for x in t], color=STYLE[m][0], marker=STYLE[m][1], label=m)
                ax[2 + j].fill_between(kb, [1e3 * x[1] for x in t], [1e3 * x[2] for x in t],
                                       color=STYLE[m][0], alpha=0.18, linewidth=0)
        for a, yl, t in zip(ax, ("storage (bytes)", "construction (s)", "execution (ms/trace)", "execution (ms/trace)"),
                            ("(a) storage", "(b) construction", "(c) b = 1", "(d) b = 128")):
            a.set_yscale("log")
            a.set_xlabel("k")
            a.set_ylabel(yl)
            a.set_title(t, loc="left")
        h0, l0 = ax[0].get_legend_handles_labels()
        h1, l1 = ax[1].get_legend_handles_labels()
        extra = [(h, lab) for h, lab in zip(h1, l1) if lab == "(b) DFA, Spot only"]
        hs = h0 + [h for h, _ in extra]
        ls_ = [{"DFA": "DFA (int32 table)"}.get(lab, lab) for lab in l0] + [lab for _, lab in extra]
        fig.legend(hs, ls_, loc="lower center", ncol=len(hs), fontsize=6.5, handlelength=2.2,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.savefig(FIG / "compact_costs.pdf")
        plt.close(fig)

    cc = read_jsonl(RAW / "combined_compact.jsonl")
    if cc:
        grp = defaultdict(list)
        for r in cc:
            grp[(r["k"], r["monitor"], r["b"], r["K"])].append(r)
        out = []
        for (k, m, b, Kt), rs in sorted(grp.items()):
            ok = [r for r in rs if r["status"] == "ok"]
            t = boot_median([r["total_s"] for r in ok])
            out.append({"k": k, "monitor": m, "b": b, "K": Kt, "workers_ok": len(ok), "measured_total_s": t[0],
                        "lo": t[1], "hi": t[2],
                        "spot_only_total_s": spot_total(m, t[0], cp.get((f"delay_k{k}", m, "capacity"))),
                        "construction_s": float(np.median([r["construction_s"] for r in ok])) if ok else None,
                        "status": json.dumps(sorted({r["status"] for r in rs})),
                        "reason": next((r.get("failure_reason") for r in rs if r.get("failure_reason")), "")})
        write_csv(DER / "combined_compact.csv", out)
        cross = []
        for dfa_c in ("full", "spot_only"):
            for k in sorted({r["k"] for r in out}):
                for b in (1, 128):
                    tot = {}
                    for r in out:
                        if r["k"] == k and r["b"] == b and r["workers_ok"]:
                            v = r["spot_only_total_s"] if (r["monitor"] == "DFA" and dfa_c == "spot_only") else r["measured_total_s"]
                            tot[(r["monitor"], r["K"])] = v
                    for c in ("B", "DeepDFA", "P"):
                        seq = [(Kt, tot.get(("DFA", Kt)), tot.get((c, Kt))) for Kt in sorted({r["K"] for r in out})]
                        seq = [x for x in seq if x[1] is not None and x[2] is not None]
                        for (K0, a0, c0), (K1, a1, c1) in zip(seq, seq[1:]):
                            if (a0 - c0) * (a1 - c1) < 0:
                                cross.append({"dfa_construction": dfa_c, "k": k, "b": b, "pair": f"DFA/{c}",
                                              "between_K": [K0, K1], "cheaper_at_small_K": "DFA" if a0 < c0 else c})
                        if seq and all(x[1] > x[2] for x in seq):
                            cross.append({"dfa_construction": dfa_c, "k": k, "b": b, "pair": f"DFA/{c}",
                                          "between_K": None, "cheaper_at_every_measured_K": c})
                        elif seq and all(x[1] < x[2] for x in seq):
                            cross.append({"dfa_construction": dfa_c, "k": k, "b": b, "pair": f"DFA/{c}",
                                          "between_K": None, "cheaper_at_every_measured_K": "DFA"})
        claims["combined_compact_measured_crossovers"] = cross

    # ------------------------------------------------------------- real log -
    rl = timing_index("reallog_timing")
    if rl:
        rows = summary_rows(rl)
        write_csv(DER / "reallog_timing.csv", rows)
        S = {(r["monitor"], r.get("batch")): r for r in rows if "batch" in r}
        be = []
        for dfa_c in ("full", "spot_only"):
            for b in (1, 16, 128):
                for a in ("DFA", "DeepDFA", "root"):
                    for c in ("DFA", "DeepDFA", "root"):
                        if dfa_c == "spot_only" and "DFA" not in (a, c):
                            continue
                        ea, ec = (rl.get(("bpic2017", x, "capacity")) for x in (a, c))
                        if dfa_c == "spot_only":
                            ea, ec = (spot_only(e) if x == "DFA" else e for x, e in ((a, ea), (c, ec)))
                        if a == c or not ea or not ec or not ea["C"] or not ec["C"] or not ea["T"].get(b) or not ec["T"].get(b):
                            continue
                        if np.median(ea["C"]) < np.median(ec["C"]) and np.median(ea["T"][b]) > np.median(ec["T"][b]):
                            k, lo, hi, fv = break_even(ea, ec, b)
                            be.append({"dfa_construction": dfa_c, "batch": b, "cheaper_build": a, "faster_run": c,
                                       "break_even_traces": k, "ci_lo": lo, "ci_hi": hi})
        write_csv(DER / "reallog_break_even.csv", be)
        claims["reallog_padding_processed_over_offered"] = {
            f"{m}@b={b}": S[(m, b)]["processed_over_offered"] for m in ("DFA", "DeepDFA", "root") for b in (1, 16, 128)
            if (m, b) in S}
        claims["reallog_break_even"] = be
        lines = []
        for m in ("DFA", "DeepDFA", "root"):
            if (m, 1) not in S:
                continue
            r = S[(m, 1)]
            lines.append(f"{m} & {fmt(r['C_s'], 3)} & {fmt(r['storage_bytes'], 0)} & "
                         + " & ".join(fmt(1e3 * S[(m, b)]["T_s_per_trace"], 3) if (m, b) in S else "---"
                                      for b in (1, 16, 128)) + r" \\")
        (TAB / "reallog_timing_rows.tex").write_text("\n".join(lines) + "\n")
    rc = read_jsonl(RAW / "reallog_combined.jsonl") + read_jsonl(RAW / "reallog_full_root.jsonl")
    if rc:
        grp = defaultdict(list)
        for r in rc:
            grp[(r["monitor"], r["b"], r["K"])].append(r)
        out = []
        for (m, b, Kt), rs in sorted(grp.items()):
            ok = [r for r in rs if r["status"] == "ok"]
            t = boot_median([r["total_s"] for r in ok])
            g = ok[0].get("gate", {}) if ok else {}
            out.append({"monitor": m, "b": b, "K": Kt, "workers_ok": len(ok), "measured_total_s": t[0],
                        "lo": t[1], "hi": t[2],
                        "construction_s": float(np.median([r["construction_s"] for r in ok])) if ok else None,
                        "monitoring_s": float(np.median([r["monitoring_s"] for r in ok])) if ok else None,
                        "spot_only_total_s": spot_total(m, t[0], rl.get(("bpic2017", m, "capacity")) if rl else None),
                        "accepted": g.get("accepted"), "gate_ok": all(r["gate"]["ok"] for r in ok) if ok else None,
                        "prefixes_checked": g.get("prefixes"), "stopnow_mismatch": g.get("stopnow_mismatch"),
                        "single_measurement": any(r.get("single_measurement") for r in rs),
                        "status": json.dumps(sorted({r["status"] for r in rs})),
                        "reason": next((r.get("failure_reason") for r in rs if r.get("failure_reason")), "")})
        write_csv(DER / "reallog_combined.csv", out)
    att = read_jsonl(RAW / "reallog_attempts.jsonl")
    if att:
        def superseded(r):  # audit item 5
            if "argument of type 'bool' is not iterable" in (r.get("failure_reason") or ""):
                return ("superseded: ltlf2dfa 1.0.2 hit its hard-coded 30 s MONA timeout (invoke_mona returned "
                        "False); not a non-admission. See the mona_timeout_s=1500 row.")
            return ""
        write_csv(DER / "reallog_attempts.csv", [
            {k: r.get(k) for k in ("task", "monitor", "mona_timeout_s", "status", "failure_reason", "admitted",
                                   "admission_s", "construction_s", "product_states", "worker_wall_s",
                                   "watchdog_peak_tree_rss")}
            | {"superseded": superseded(r), "gate": json.dumps(r.get("gate"))[:400]} for r in att])
    cons = read_jsonl(RUN / "reallog" / "constraints.jsonl")
    if cons:
        grp = defaultdict(list)
        for r in cons:
            grp[r["template"]].append(r)
        rows = []
        for t, rs in sorted(grp.items(), key=lambda kv: -len(kv[1])):
            row = {"template": t, "constraints": len(rs)}
            for m in ("O", "B", "B+", "P"):
                adm = [r for r in rs if r[m]["admitted"]]
                row[f"{m}_admitted"] = len(adm)
                row[f"{m}_admitted_agree"] = sum(1 for r in adm if r[m].get("final_mismatch_cases") == 0
                                                 and r[m].get("stopnow_mismatch") == 0
                                                 and r[m].get("three_mismatch", r[m].get("three_unsound", 0)) == 0)
            nonadm = [r for r in rs if not r["O"]["admitted"]]
            row["O_not_admitted_disagree_on_log"] = sum(1 for r in nonadm if r["O"].get("final_mismatch_cases", 0) > 0
                                                       or r["O"].get("stopnow_mismatch", 0) > 0)
            row["O_not_admitted_cases_wrong_max"] = max((r["O"].get("final_mismatch_cases", 0) for r in nonadm), default=0)
            row["O_not_admitted_cases_wrong_median"] = float(np.median([r["O"].get("final_mismatch_cases", 0)
                                                                        for r in nonadm])) if nonadm else 0
            rows.append(row)
        write_csv(DER / "reallog_per_template.csv", rows)
        tot = {k: sum(r[k] for r in rows) for k in rows[0]
               if k != "template" and isinstance(rows[0][k], int) and not k.endswith(("_max", "_median"))}
        tot["O_not_admitted_constraints"] = sum(1 for r in cons if not r["O"]["admitted"])
        tot["O_not_admitted_agree_on_log"] = tot["O_not_admitted_constraints"] - tot["O_not_admitted_disagree_on_log"]
        claims["reallog_per_constraint_totals"] = tot
        lines = [f"{r['template']} & {r['constraints']} & {r['O_admitted']} & {r['B_admitted']} & "
                 f"{r['B+_admitted']} & {r['P_admitted']} & {r['O_not_admitted_disagree_on_log']} \\\\" for r in rows]
        (TAB / "reallog_per_template_rows.tex").write_text("\n".join(lines) + "\n")

    # ------------------------------------------- Spot's own memory (item 4) -
    sm = read_jsonl(RUN / "checks" / "spot_memory.jsonl")
    if sm:
        grp = defaultdict(list)
        for r in sm:
            grp[r["formula_id"]].append(r)
        write_csv(DER / "spot_memory.csv", [
            {"formula_id": f, "reps": len(rs), "spot_maxrss_MiB_median": float(np.median([r["spot_maxrss_bytes"] for r in rs])) / 2**20,
             "spot_wall_s_median": float(np.median([r["spot_wall_s"] for r in rs])),
             "all_rc_zero": all(r["spot_rc"] == 0 for r in rs)} for f, rs in grp.items()])

    # ------------------------------------------------- tab:rq2-delay (reuse) -
    lag = git_csv("results/rq2/rq2_decision_lag.csv")
    if lag:
        from spot_dfa import boolean_alphabet  # noqa: F401
        from monitors import DFAMonitor
        from src.monitors.rulerunner.bounded import eventize_bounded_islands

        F = {"eventual_next_alias": ("F (a & X b)", ("a", "b")), "next_offset_alias": ("(X a) & X (X a)", ("a",)),
             "globally_next_alias": ("G X a", ("a",)), "until_next_alias": ("a U (b & X c)", ("a", "b", "c"))}
        out, agree, total = [], 0, 0
        for fid, (f, atoms) in F.items():
            rs = [r for r in lag if r["formula_id"] == fid and r["online_label_mode"] == "sound_default"]
            dfa = DFAMonitor(f, atoms, "boolean")
            L = int(rs[0]["trace_length"])
            bits = np.zeros((len(rs), L, len(atoms)), dtype=bool)
            for i, r in enumerate(rs):
                for t, cell in enumerate(json.loads(r["trace_json"])):
                    for a in cell:
                        bits[i, t, atoms.index(a)] = True
            three = dfa.labels(bits, np.full(len(rs), L)).three
            dA = [int(np.flatnonzero(row != 0)[0]) if (row != 0).any() else L for row in three]
            sem = [int(r["semantic_decision_index"]) for r in rs]
            agree += sum(a == b for a, b in zip(dA, sem))
            total += len(rs)
            lags = [int(r["reported_decision_index"]) - a for r, a in zip(rs, dA)]
            out.append({"formula_id": fid, "H": eventize_bounded_islands(f).horizon, "L": L, "traces": len(rs),
                        "delayed_pct": 100 * float(np.mean([x > 0 for x in lags])), "max_lag": max(lags),
                        "archived_delayed_pct": 100 * float(np.mean([int(r["decision_lag_cells"]) > 0 for r in rs])),
                        "archived_max_lag": max(int(r["decision_lag_cells"]) for r in rs)})
        write_csv(DER / "rq2_delay.csv", out)
        report["rq2_delay_spot_vs_mona_reference_agree"] = f"{agree}/{total}"
        (TAB / "rq2_delay_rows.tex").write_text("\n".join(
            f"{LATEX_F[r['formula_id']]} & {r['H']} & {r['L']} & {fmt(r['traces'], 0)} & {r['delayed_pct']:.1f}\\% & "
            f"{r['max_lag']} \\\\" for r in out) + "\n")

    (DER / "claims.json").write_text(json.dumps(claims, indent=1, default=float))
    (DER / "checks.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(report, indent=1, default=float))


if __name__ == "__main__":
    main()
