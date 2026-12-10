"""CR3 derived tables (atomic writes) from raw/{gate,build,timing}.jsonl.

- gate_summary.json  gate units, mismatch totals, CUDA-graph capture errors.
- construction.csv   per (workload, method): construction on this machine's
                     CPU (median/min/max over reps), as CR2.
- replay.csv         per (workload, method, device, arm, threads, b): per-trace
                     cost end-to-end and on-device (median/min/max over reps),
                     cold first replay, device init, capture, padding, peak
                     device memory.
- speedup.csv        per (workload, method, b): GPU (eager, graphs) vs the CPU
                     of the same VM (1 thread, all vCPUs), both measurements.
- crossover.csv      per (workload, b): every net configuration against every
                     baseline configuration, end-to-end cost C + K r, K* and
                     verdict (CR2 rule), conservative and optimistic.
- kstar_shift.csv    main question: for each workload and b (and "best b"),
                     the K range where the net is the cheapest end-to-end
                     (a) with CPU configurations only, (b) with GPU allowed;
                     separately against the main baselines and with the
                     standard-technique controls added.
- regime_map.csv     winner at K in {1e2..1e7} (and the whole BPIC log) with
                     CPU only vs GPU allowed; ``gpu_changes_winner``.
- summary.md         short text summary.
"""

from __future__ import annotations

import csv
import io
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_cr3 as C  # noqa: E402

K_GRID = sorted(set(np.unique(np.round(np.logspace(0, 8, 161))).tolist()))
K_REPORT = [100, 1000, 10_000, 100_000, 1_000_000, 10_000_000]


def med(v):
    v = sorted(v)
    n = len(v)
    return None if not n else (v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2]))


def write_csv(path, rows, cols=None):
    cols = cols or sorted({k for r in rows for k in r})
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    C.atomic_write_text(path, buf.getvalue())


def latest(path, key):
    out = {}
    for r in C.read_records(path):
        if key in r:
            out[r[key]] = r
    return out


def cfg_name(method, device, arm, tl):
    return f"{method}|{device}|{arm}|t{tl}"


# ------------------------------------------------------------------ tables --
def construction(builds):
    acc = {}
    for r in builds.values():
        if r.get("status") != "ok":
            continue
        for m, c in (r.get("construction_s") or {}).items():
            acc.setdefault((r["workload"], m), []).append(c)
    rows = [{"workload": wl, "method": m, "reps_ok": len(v), "construction_med_s": med(v),
             "construction_min_s": min(v), "construction_max_s": max(v)} for (wl, m), v in sorted(acc.items())]
    return acc, rows


def replay(cells):
    acc = {}
    for r in cells.values():
        if r.get("status") != "ok":
            continue
        k = (r["workload"], r["method"], r["device"], r["arm"], r["threads_label"], r["b"])
        acc.setdefault(k, []).append(r)
    rows, rep = [], {}
    for k, rs in sorted(acc.items(), key=lambda x: tuple(str(y) for y in x[0])):
        e2e = [r["e2e"]["per_trace_s"] for r in rs]
        ond = [r["ondevice"]["per_trace_s"] for r in rs if r.get("ondevice")]
        cold = [r["e2e"]["first_s"] / r["n_traces"] for r in rs]
        init = [r.get("device_init_s", 0.0) for r in rs]
        cap = [r.get("capture_s", 0.0) if r["arm"] == "cudagraphs" else 0.0 for r in rs]
        rep[k] = {"e2e": e2e, "ond": ond, "init": init, "cap": cap}
        rows.append({"workload": k[0], "method": k[1], "device": k[2], "arm": k[3], "threads": k[4], "b": k[5],
                     "reps": len(rs), "e2e_ms_med": med(e2e) * 1e3, "e2e_ms_min": min(e2e) * 1e3,
                     "e2e_ms_max": max(e2e) * 1e3,
                     "ondevice_ms_med": med(ond) * 1e3 if ond else None,
                     "ondevice_ms_min": min(ond) * 1e3 if ond else None,
                     "ondevice_ms_max": max(ond) * 1e3 if ond else None,
                     "cold_first_ms_med": med(cold) * 1e3, "device_init_s_med": med(init),
                     "capture_s_med": med(cap), "padding_ratio": rs[0].get("padding_ratio"),
                     "n_shapes": rs[0].get("n_shapes"), "steady_measured": all(r["e2e"]["steady_measured"] for r in rs),
                     "peak_device_mem_mib": max((r.get("peak_device_mem") or 0) for r in rs) / 2**20,
                     "device_name": rs[0].get("device_name")})
    return rep, rows


def speedup(rep):
    rows = []
    keys = {(k[0], k[1], k[5]) for k in rep}
    for wl, m, b in sorted(keys, key=lambda x: (x[0], x[1], x[2])):
        def get(dev, arm, tl, what):
            v = rep.get((wl, m, dev, arm, tl, b), {}).get(what)
            return med(v) if v else None

        for what in ("e2e", "ond"):
            row = {"workload": wl, "method": m, "b": b, "measure": "end-to-end" if what == "e2e" else "on-device"}
            cpu1, cpua = get("cpu", "eager", "1", what), get("cpu", "eager", "all", what)
            for arm in ("eager", "cudagraphs"):
                g = get("cuda", arm, "1", what)
                row[f"gpu_{arm}_ms"] = g * 1e3 if g else None
                row[f"speedup_{arm}_vs_cpu1"] = cpu1 / g if g and cpu1 else None
                row[f"speedup_{arm}_vs_cpuall"] = cpua / g if g and cpua else None
            row["cpu1_ms"] = cpu1 * 1e3 if cpu1 else None
            row["cpuall_ms"] = cpua * 1e3 if cpua else None
            if any(row.get(f"gpu_{a}_ms") for a in ("eager", "cudagraphs")) or cpu1:
                rows.append(row)
    return rows


def configs(cons, rep, wl, b, methods):
    """End-to-end cost lines at batch b: {name: (method, device, C med/lo/hi, r med/lo/hi)}."""
    out = {}
    for (w, m, dev, arm, tl, bb), v in rep.items():
        if w != wl or bb != b or m not in methods or (wl, m) not in cons:
            continue
        c = cons[(wl, m)]
        extra = [i + p for i, p in zip(v["init"], v["cap"])]
        out[cfg_name(m, dev, arm, tl)] = {
            "method": m, "device": dev, "arm": arm, "threads": tl,
            "C": med(c) + med(extra), "C_lo": min(c) + min(extra), "C_hi": max(c) + max(extra),
            "r": med(v["e2e"]), "r_lo": min(v["e2e"]), "r_hi": max(v["e2e"])}
    return out


def kstar(Cn, rn, Cx, rx):
    """CR2 rule: the net wins for K < K* ('below'), K > K* ('above'), always, or never."""
    if Cn <= Cx and rn <= rx:
        return "always", None
    if Cn >= Cx and rn >= rx:
        return "never", None
    k = (Cx - Cn) / (rn - rx)
    return ("below" if Cn < Cx else "above"), k


def crossover(cons, rep, builds_status):
    rows = []
    keys = sorted({(k[0], k[5]) for k in rep if k[1] == C.NET}, key=lambda x: (x[0], x[1]))
    for wl, b in keys:
        cf = configs(cons, rep, wl, b, C.METHODS)
        nets = {k: v for k, v in cf.items() if v["method"] == C.NET}
        bases = {k: v for k, v in cf.items() if v["method"] != C.NET}
        for nk, n in nets.items():
            for m in C.METHODS:
                if m == C.NET:
                    continue
                mine = {k: v for k, v in bases.items() if v["method"] == m}
                if not mine:
                    rows.append({"workload": wl, "b": b, "net": nk, "baseline": m, "role": role(m),
                                 "verdict": "net_only" if m not in C.methods_for(wl) else "no_data",
                                 "note": "beyond the CR2 wall: not built" if m not in C.methods_for(wl)
                                 else builds_status.get((wl, m), "no replay at this b")})
                    continue
                for xk, x in mine.items():
                    v, k = kstar(n["C"], n["r"], x["C"], x["r"])
                    vc, kc = kstar(n["C_hi"], n["r_hi"], x["C_lo"], x["r_lo"])
                    vo, ko = kstar(n["C_lo"], n["r_lo"], x["C_hi"], x["r_hi"])
                    rows.append({"workload": wl, "b": b, "net": nk, "baseline": xk, "role": role(m),
                                 "net_C_s": n["C"], "net_r_ms": n["r"] * 1e3, "base_C_s": x["C"],
                                 "base_r_ms": x["r"] * 1e3, "verdict": v, "k_star": k,
                                 "verdict_conservative": vc, "k_star_conservative": kc,
                                 "verdict_optimistic": vo, "k_star_optimistic": ko})
    return rows


def role(m):
    return "main" if m in C.MAIN_BASELINES else ("control" if m in C.CONTROLS else "net")


def envelope(cf, K, robust=None):
    """Cheapest configuration at K (median costs); robust='net' -> the net's
    worst case against the others' best case (conservative for the net)."""
    best, bestc = None, math.inf
    for k, v in cf.items():
        if robust == "net":
            c = (v["C_hi"] + K * v["r_hi"]) if v["method"] == C.NET else (v["C_lo"] + K * v["r_lo"])
        else:
            c = v["C"] + K * v["r"]
        if c < bestc:
            best, bestc = k, c
    return best, bestc


def net_range(cf, robust=None):
    wins = [K for K in K_GRID if (envelope(cf, K, robust)[0] or "").startswith(C.NET + "|")]
    return (min(wins), max(wins)) if wins else (None, None)


def select(cf, cpu_only, controls):
    keep = {}
    for k, v in cf.items():
        if cpu_only and v["device"] != "cpu":
            continue
        if not controls and v["method"] in C.CONTROLS:
            continue
        keep[k] = v
    return keep


def kstar_shift(cons, rep):
    rows, regime = [], []
    wls = sorted({k[0] for k in rep})
    for wl in wls:
        bs = sorted({k[5] for k in rep if k[0] == wl})
        for b in bs + ["best"]:
            if b == "best":  # every (configuration, b) is a separate cost line
                cf = {}
                for bb in bs:
                    for k, v in configs(cons, rep, wl, bb, C.METHODS).items():
                        cf[f"{k}|b{bb}"] = v
            else:
                cf = configs(cons, rep, wl, b, C.METHODS)
            if not any(v["method"] == C.NET for v in cf.values()):
                continue
            for controls in (False, True):
                cpu = select(cf, True, controls)
                allc = select(cf, False, controls)
                lo_c, hi_c = net_range(cpu)
                lo_a, hi_a = net_range(allc)
                lo_cc, hi_cc = net_range(cpu, "net")
                lo_ac, hi_ac = net_range(allc, "net")
                alone = all(v["method"] == C.NET for v in allc.values())
                rows.append({"workload": wl, "b": b, "baselines": "main+controls" if controls else "main",
                             "net_alone": alone,
                             "cpu_only_net_wins_K_min": lo_c, "cpu_only_net_wins_K_max": hi_c,
                             "gpu_allowed_net_wins_K_min": lo_a, "gpu_allowed_net_wins_K_max": hi_a,
                             "cpu_only_conservative_K_max": hi_cc, "gpu_allowed_conservative_K_max": hi_ac,
                             "shift_factor": (hi_a / hi_c) if hi_a and hi_c else None,
                             "best_net_config_gpu_allowed": envelope({k: v for k, v in allc.items()
                                                                      if v["method"] == C.NET}, hi_a or 1)[0]})
                Ks = K_REPORT + ([C.BPIC_CASES] if wl == "bpic" else [])
                for K in Ks:
                    wc, cc = envelope(cpu, K)
                    wa, ca = envelope(allc, K)
                    wac, _ = envelope(allc, K, "net")
                    wcc, _ = envelope(cpu, K, "net")
                    regime.append({"workload": wl, "b": b, "baselines": "main+controls" if controls else "main",
                                   "K": K, "winner_cpu_only": wc, "cost_cpu_only_s": cc, "winner_gpu_allowed": wa,
                                   "cost_gpu_allowed_s": ca,
                                   "gpu_changes_winner": (wc or "").split("|")[0] != (wa or "").split("|")[0],
                                   "net_wins_cpu_only": (wc or "").startswith(C.NET + "|"),
                                   "net_wins_gpu_allowed": (wa or "").startswith(C.NET + "|"),
                                   "net_wins_gpu_allowed_conservative": (wac or "").startswith(C.NET + "|"),
                                   "net_wins_cpu_only_conservative": (wcc or "").startswith(C.NET + "|")})
    return rows, regime


def gate_summary(gate):
    out = {"units": {}, "capture_errors": [], "all_ok": True}
    for u, r in sorted(gate.items()):
        out["units"][u] = {k: r.get(k) for k in ("status", "pytest_summary", "fidelity_cpu", "cuda_vs_cpu_root_vec",
                                                  "deepdfa_loader", "deepdfa_exact", "device_name", "prefixes",
                                                  "stopnow_valid_sha256") if k in r}
        out["capture_errors"] += r.get("capture_errors", []) or []
        out["all_ok"] &= r.get("status") == "ok"
    return out


def summary_md(gs, cons_rows, sp, ks, regime, cells):
    st = {}
    for r in cells.values():
        st[r.get("status")] = st.get(r.get("status"), 0) + 1
    L = ["# CR3 derived summary (automatic; the report is written by hand)", "",
         f"- gate all ok: {gs['all_ok']}; CUDA-graph capture errors: {len(gs['capture_errors'])}",
         f"- timing cells by status: {st}", ""]
    L += ["## GPU vs CPU of the same VM, end-to-end, root_vec (ms per trace)", "",
          "| workload | b | CPU 1 thr | CPU all | GPU eager | GPU graphs | x vs CPU1 (eager) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in sp:
        if r["method"] == C.NET and r["measure"] == "end-to-end":
            f = lambda v: "—" if v is None else f"{v:.4g}"  # noqa: E731
            L.append(f"| {r['workload']} | {r['b']} | {f(r['cpu1_ms'])} | {f(r['cpuall_ms'])} | "
                     f"{f(r['gpu_eager_ms'])} | {f(r['gpu_cudagraphs_ms'])} | {f(r['speedup_eager_vs_cpu1'])} |")
    L += ["", "## K range where the net is cheapest end-to-end (main baselines + controls)", "",
          "| workload | b | CPU only: K max | GPU allowed: K max | shift | net alone |", "|---|---|---:|---:|---:|---|"]
    for r in ks:
        if r["baselines"] == "main+controls":
            f = lambda v: "—" if v is None else f"{v:.3g}"  # noqa: E731
            L.append(f"| {r['workload']} | {r['b']} | {f(r['cpu_only_net_wins_K_max'])} | "
                     f"{f(r['gpu_allowed_net_wins_K_max'])} | {f(r['shift_factor'])} | {r['net_alone']} |")
    ch = [r for r in regime if r["gpu_changes_winner"] and r["baselines"] == "main+controls"]
    L += ["", f"## Regimes where the GPU changes the winner (main+controls): {len(ch)}", ""]
    for r in ch[:60]:
        L.append(f"- {r['workload']} b={r['b']} K={r['K']}: {r['winner_cpu_only']} -> {r['winner_gpu_allowed']}"
                 f" (net conservative: {r['net_wins_gpu_allowed_conservative']})")
    return "\n".join(L) + "\n"


def main(out=None):
    out = Path(out or C.OUT)
    raw = out / "raw"
    gate = latest(raw / "gate.jsonl", "unit_id")
    builds = latest(raw / "build.jsonl", "unit_id")
    cells = latest(raw / "timing.jsonl", "cell_id")
    d = out / "derived"
    gs = gate_summary(gate)
    C.atomic_write_text(d / "gate_summary.json", json.dumps(gs, indent=1, default=str))
    cons, cons_rows = construction(builds)
    write_csv(d / "construction.csv", cons_rows)
    rep, rep_rows = replay(cells)
    write_csv(d / "replay.csv", rep_rows)
    sp = speedup(rep)
    write_csv(d / "speedup.csv", sp)
    bstat = {}
    for r in builds.values():
        for m in C.METHODS:
            if C.GROUP_OF[m] == r.get("group") or (r.get("group") == "global" and m == "local_batch"):
                if r.get("status") != "ok":
                    bstat[(r["workload"], m)] = f"construction {r.get('status')}"
    write_csv(d / "crossover.csv", crossover(cons, rep, bstat))
    ks, regime = kstar_shift(cons, rep)
    write_csv(d / "kstar_shift.csv", ks)
    write_csv(d / "regime_map.csv", regime)
    C.atomic_write_text(d / "summary.md", summary_md(gs, cons_rows, sp, ks, regime, cells))
    print(f"derived -> {d}: construction {len(cons_rows)}, replay {len(rep_rows)}, kstar {len(ks)}, "
          f"regime {len(regime)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
