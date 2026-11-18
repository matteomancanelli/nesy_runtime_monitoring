"""Derived CPU tables: bootstrap, paired ratios, and lifetime estimates."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MONITORS = {
    "symbolic_guarded": "DFA",
    "rulerunner_original_flat": "O-F",
    "rulerunner_original_structured": "O-S",
    "rulerunner_bounded_flat_default": "B-F",
    "rulerunner_bounded_flat_exact": "B+-F",
    "rulerunner_bounded_structured_default": "B-S",
    "rulerunner_bounded_structured_exact": "B+-S",
    "rulerunner_progression_flat": "P-F",
    "rulerunner_progression_structured": "P-S",
    "deepdfa_dense": "D-D",
    "deepdfa_factored": "D-C",
}
NAMES = {
    "atomic_control": "$a$",
    "nested_next_control": "$X(Xa)$",
    "ijcnn_balanced_n4": "IJCNN-4",
    "eventual_next_alias": "$F(a\\land Xb)$",
    "next_offset_alias": "$(Xa)\\land X(Xa)$",
    "globally_next_alias": "$G(Xa)$",
    "until_next_alias": "$a\\,U\\,(b\\land Xc)$",
    "response": "$G(a\\to Fb)$",
}
MODES = {
    ("capacity", "end_to_end"): "CE",
    ("capacity", "core_native"): "CN",
    ("deployment", "end_to_end"): "DE",
}


def read(relative):
    with (ROOT / relative).open(newline="") as handle:
        return list(csv.DictReader(handle))


def line(cells):
    return " & ".join(map(str, cells)) + r" \\" + "\n"


def interval(values):
    values = np.asarray(values, dtype=float)
    assert len(values) == 5
    indices = np.random.default_rng(20261003).integers(0, 5, size=(10000, 5))
    boot = np.median(values[indices], axis=1)
    return float(np.median(values)), *map(float, np.quantile(boot, [0.025, 0.975]))


def show(values, scale=1, digits=2):
    centre, low, high = (v * scale for v in values)
    return f"{centre:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def summary_ci(row, field):
    return tuple(
        float(row[f"{field}_{key}"]) for key in ["median", "ci95_low", "ci95_high"]
    )


def selected(rows, **fields):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in fields.items())]


def one(rows, **fields):
    matches = selected(rows, **fields)
    assert len(matches) == 1, fields
    return matches[0]


def paired_ratio(rows, numerator, denominator, field, **fields):
    left = {
        int(r["repetition"]): r for r in selected(rows, monitor_id=numerator, **fields)
    }
    right = {
        int(r["repetition"]): r
        for r in selected(rows, monitor_id=denominator, **fields)
    }
    assert left.keys() == right.keys() == set(range(5))
    a = np.array([float(left[i][field]) for i in range(5)])
    b = np.array([float(right[i][field]) for i in range(5)])
    indices = np.random.default_rng(20261003).integers(0, 5, size=(10000, 5))
    boot = np.median(a[indices], axis=1) / np.median(b[indices], axis=1)
    return float(np.median(a) / np.median(b)), *map(
        float, np.quantile(boot, [0.025, 0.975])
    )


def cold_start(comp, run, summary):
    """Bootstrap matched worker repetitions, preserving comp/runtime covariance.

    A fixed-batch lifetime is C + K*T_batch. Positive finite N*=B*K*
    only exists when setup and steady-state differences have opposite signs.
    Interval endpoints are conditional on the stated crossover regime; its
    bootstrap frequency is reported so a mixed regime is never hidden.
    """
    records = []
    for row in summary:
        if row["monitor_id"] == "symbolic_guarded":
            continue
        fields = {
            k: row[k]
            for k in [
                "formula_id",
                "workload_mode",
                "timing_boundary",
                "batch_size",
                "trace_length",
            ]
        }
        parts = []
        for monitor in [row["monitor_id"], "symbolic_guarded"]:
            cr = {
                int(r["repetition"]): float(r["compile_total_s"])
                for r in selected(
                    comp,
                    monitor_id=monitor,
                    **{
                        k: fields[k]
                        for k in ["formula_id", "workload_mode", "timing_boundary"]
                    },
                )
            }
            rr = {
                int(r["repetition"]): float(r["median_duration_s_per_batch"])
                for r in selected(run, monitor_id=monitor, **fields)
            }
            assert cr.keys() == rr.keys() == set(range(5))
            parts.append(
                (
                    np.array([cr[i] for i in range(5)]),
                    np.array([rr[i] for i in range(5)]),
                )
            )
        cm, tm = parts[0]
        cs, ts = parts[1]
        dc = float(np.median(cm) - np.median(cs))
        dt = float(np.median(tm) - np.median(ts))
        regime = (
            "monitor_wins_before"
            if dc < 0 < dt
            else "monitor_wins_after"
            if dt < 0 < dc
            else "symbolic_always"
            if dc >= 0 and dt >= 0
            else "monitor_always"
        )
        indices = np.random.default_rng(20261003).integers(0, 5, size=(10000, 5))
        dcb = np.median(cm[indices], axis=1) - np.median(cs[indices], axis=1)
        dtb = np.median(tm[indices], axis=1) - np.median(ts[indices], axis=1)
        mask = (
            (dcb < 0) & (dtb > 0)
            if regime == "monitor_wins_before"
            else (dtb < 0) & (dcb > 0)
            if regime == "monitor_wins_after"
            else (dcb >= 0) & (dtb >= 0)
            if regime == "symbolic_always"
            else (dcb <= 0) & (dtb <= 0)
        )
        n = int(row["batch_size"])
        threshold = (
            -dc / dt * n
            if regime.startswith("monitor_wins_b") or regime == "monitor_wins_after"
            else None
        )
        bounds = (
            np.quantile(-dcb[mask] / dtb[mask] * n, [0.025, 0.975])
            if threshold is not None and mask.any()
            else (None, None)
        )
        records.append(
            {
                **fields,
                "monitor_id": row["monitor_id"],
                "regime": regime,
                "native_crossover_traces": threshold,
                "ci95_low_conditional": bounds[0],
                "ci95_high_conditional": bounds[1],
                "bootstrap_regime_fraction": float(mask.mean()),
                "last_cheaper_full_batch_traces": n
                * max(0, math.ceil(threshold / n) - 1)
                if threshold is not None and regime == "monitor_wins_before"
                else None,
                "compile_delta_s": dc,
                "batch_runtime_delta_s": dt,
                "admission_certification_included": False,
            }
        )
    return records


def pareto(rows):
    # Zero measured RSS growth is a valid value, not missing data.
    result = []
    for row in rows:
        peers = selected(
            rows,
            **{
                k: row[k]
                for k in [
                    "formula_id",
                    "workload_mode",
                    "timing_boundary",
                    "trace_length",
                    "batch_size",
                ]
            },
        )
        fields = [
            "latency_s_per_trace_median",
            "compile_s_median",
            "persistent_host_rss_delta_bytes_median",
        ]
        metrics = tuple(
            float(row[k]) if row[k] not in (None, "") else math.inf for k in fields
        )
        dominating = []
        for peer in peers:
            values = tuple(
                float(peer[k]) if peer[k] not in (None, "") else math.inf
                for k in fields
            )
            if all(a <= b for a, b in zip(values, metrics)) and any(
                a < b for a, b in zip(values, metrics)
            ):
                dominating.append(peer["monitor_id"])
        result.append(
            {
                **{
                    k: row[k]
                    for k in [
                        "formula_id",
                        "monitor_id",
                        "workload_mode",
                        "timing_boundary",
                        "trace_length",
                        "batch_size",
                    ]
                },
                "pareto_optimal": not dominating,
                "dominated_by_json": json.dumps(dominating),
            }
        )
    return result


def render():
    outputs = {}
    rq2 = read("results/rq2/rq2_summary.csv")
    raw2 = read("results/rq2/rq2_runtime.csv")
    ids = list(dict.fromkeys(r["formula_id"] for r in rq2))
    flat = ""
    full = ""
    for identity in ids:
        for mode in [
            "rulerunner_original_flat",
            "rulerunner_bounded_flat_default",
            "rulerunner_bounded_flat_exact",
            "rulerunner_progression_flat",
        ]:
            a = selected(rq2, formula_id=identity, monitor_id=mode, batch_size=1)
            if a:
                b = one(rq2, formula_id=identity, monitor_id=mode, batch_size=64)
                flat += line(
                    [
                        NAMES[identity],
                        MONITORS[mode],
                        show(summary_ci(a[0], "compile_s"), 1e3, 1),
                        show(summary_ci(a[0], "latency_s_per_trace"), 1e3),
                        show(summary_ci(b, "latency_s_per_trace"), 1e6, 1),
                    ]
                )
        for mode in MONITORS:
            a = selected(rq2, formula_id=identity, monitor_id=mode, batch_size=1)
            if not a:
                continue
            b = one(rq2, formula_id=identity, monitor_id=mode, batch_size=64)
            full += line(
                [
                    NAMES[identity],
                    MONITORS[mode],
                    show(summary_ci(a[0], "compile_s"), 1e3, 1),
                    show(summary_ci(a[0], "latency_s_per_trace"), 1e3),
                    show(summary_ci(b, "latency_s_per_trace"), 1e6, 1),
                ]
            )
    outputs["rq2_flat_cost_rows.tex"] = flat
    outputs["rq2_full_cost_rows.tex"] = full
    enc = ""
    for identity in ids:
        for flat_mode in [
            "rulerunner_original_flat",
            "rulerunner_bounded_flat_default",
            "rulerunner_bounded_flat_exact",
            "rulerunner_progression_flat",
        ]:
            structured = flat_mode.replace("_flat", "_structured")
            if not selected(raw2, formula_id=identity, monitor_id=flat_mode):
                continue
            ratios = [
                paired_ratio(
                    raw2,
                    structured,
                    flat_mode,
                    "duration_s_per_trace",
                    formula_id=identity,
                    batch_size=b,
                )
                for b in [1, 64]
            ]
            enc += line(
                [
                    NAMES[identity],
                    MONITORS[flat_mode].replace("-F", ""),
                    *[show(r) for r in ratios],
                ]
            )
    outputs["rq2_encoding_rows.tex"] = enc
    cert = ""
    certificates = read("results/rq2/rq2_certificate_generation.csv")
    for identity in ids:
        rows = selected(certificates, formula_id=identity)
        if rows:
            cert += line(
                [
                    NAMES[identity],
                    *[
                        show(interval([float(r[k]) for r in rows]), 1e3, 1)
                        for k in [
                            "eventization_s",
                            "certificate_generation_s",
                            "total_s",
                        ]
                    ],
                ]
            )
    outputs["rq2_certificate_rows.tex"] = cert
    stream = ""
    raw = read("results/rq2_streaming/streaming.csv")
    for identity, profile in dict.fromkeys(
        (r["formula_id"], r["profile"]) for r in raw
    ):
        groups = [
            selected(raw, formula_id=identity, profile=profile, mode=m)
            for m in ["default", "exact"]
        ]
        latency = [
            show(interval([float(r["duration_s_per_trace"]) for r in g]), 1e3)
            for g in groups
        ]
        counts = [
            float(np.median([int(r["processed_cells"]) / 16 for r in g]))
            for g in groups
        ]
        readout = show(
            interval([float(r["readout_s_per_state"]) for r in groups[0]]), 1e6, 1
        )
        stream += line(
            [
                NAMES[identity] + (" (all $a$)" if profile == "all_true" else ""),
                *latency,
                readout,
                f"{counts[0]:.2f}/{counts[1]:.2f}",
            ]
        )
    outputs["rq2_streaming_rows.tex"] = stream
    rq3 = read("results/rq3/rq3_summary.csv")
    raw3 = read("results/rq3/rq3_runtime.csv")
    tree = ""
    for n in [4, 8, 16, 32]:
        balanced = one(
            rq3,
            panel="tree_shape",
            formula_id=f"ijcnn_balanced_n{n}",
            monitor_id="rulerunner_original_flat",
            batch_size=64,
        )
        deep = one(
            rq3,
            panel="tree_shape",
            formula_id=f"ijcnn_left_deep_n{n}",
            monitor_id="rulerunner_original_flat",
            batch_size=64,
        )
        ratios = []
        for mode, batch in [
            ("rulerunner_original_flat", 1),
            ("rulerunner_original_flat", 64),
            ("rulerunner_original_structured", 64),
        ]:
            a = sorted(
                selected(
                    raw3,
                    panel="tree_shape",
                    formula_id=f"ijcnn_left_deep_n{n}",
                    monitor_id=mode,
                    batch_size=batch,
                ),
                key=lambda r: int(r["repetition"]),
            )
            b = sorted(
                selected(
                    raw3,
                    panel="tree_shape",
                    formula_id=f"ijcnn_balanced_n{n}",
                    monitor_id=mode,
                    batch_size=batch,
                ),
                key=lambda r: int(r["repetition"]),
            )
            assert [r["trace_seed"] for r in a] == [r["trace_seed"] for r in b]
            # Relabel identity only for grouping the already paired observations.
            ratios.append(
                paired_ratio(
                    [{**r, "monitor_id": "left"} for r in a]
                    + [{**r, "monitor_id": "balanced"} for r in b],
                    "left",
                    "balanced",
                    "duration_s_per_trace",
                )
            )
        tree += line(
            [
                n,
                f"{balanced['ast_depth']}/{deep['ast_depth']}",
                f"{balanced['total_rules']}/{deep['total_rules']}",
                *[show(r) for r in ratios],
            ]
        )
    outputs["rq3_tree_rows.tex"] = tree
    complete_tree = ""
    for n in [4, 8, 16, 32]:
        for shape in ["balanced", "left_deep"]:
            for mode in ["rulerunner_original_flat", "rulerunner_original_structured"]:
                a = one(
                    rq3,
                    panel="tree_shape",
                    formula_id=f"ijcnn_{shape}_n{n}",
                    monitor_id=mode,
                    batch_size=1,
                )
                b = one(
                    rq3,
                    panel="tree_shape",
                    formula_id=f"ijcnn_{shape}_n{n}",
                    monitor_id=mode,
                    batch_size=64,
                )
                complete_tree += line(
                    [
                        n,
                        shape.replace("_", "-"),
                        a["ast_depth"],
                        MONITORS[mode],
                        show(summary_ci(a, "compile_s"), 1e3, 1),
                        show(summary_ci(a, "latency_s_per_trace"), 1e3),
                        show(summary_ci(b, "latency_s_per_trace"), 1e6, 1),
                    ]
                )
    outputs["rq3_tree_full_rows.tex"] = complete_tree

    states = ""
    for panel, prefix, ks in [
        ("linear_state", "boundedresp", [2, 6, 10, 14]),
        ("exponential_state", "kthlast", [2, 4, 6, 8, 10]),
    ]:
        for k in ks:
            rows = [
                one(rq3, panel=panel, formula_id=f"{prefix}_k{k}", monitor_id=m)
                for m in ["symbolic_guarded", "deepdfa_dense", "deepdfa_factored"]
            ]
            states += line(
                [
                    "linear" if panel == "linear_state" else "exponential",
                    k,
                    rows[0]["dfa_states"],
                    *[show(summary_ci(r, "latency_s_per_trace"), 1e6, 1) for r in rows],
                ]
            )
    outputs["rq3_runtime_rows.tex"] = states
    rq4 = selected(
        read("results/rq4/rq4_absolute_summary.csv"),
        requested_device="cpu",
        effective_device="cpu",
    )
    comp4 = selected(read("results/rq4/rq4_compilation.csv"), requested_device="cpu")
    run4 = selected(read("results/rq4/rq4_runtime.csv"), requested_device="cpu")
    representatives = ""
    for mode in [
        "symbolic_guarded",
        "rulerunner_original_flat",
        "rulerunner_bounded_flat_default",
        "rulerunner_bounded_flat_exact",
        "rulerunner_progression_flat",
        "deepdfa_dense",
        "deepdfa_factored",
    ]:
        rows = [
            one(
                rq4,
                formula_id="ijcnn_balanced_n4",
                monitor_id=mode,
                workload_mode=w,
                timing_boundary="end_to_end",
                batch_size=b,
            )
            for w, b in [("capacity", 1), ("capacity", 128), ("deployment", 64)]
        ]
        representatives += line(
            [
                MONITORS[mode],
                show(summary_ci(rows[0], "compile_s"), 1e3, 1),
                *[show(summary_ci(r, "latency_s_per_trace"), 1e3, 3) for r in rows],
            ]
        )
    outputs["rq4_cpu_rows.tex"] = representatives
    fronts = pareto(rq4)
    complete = ""
    for r, p in zip(rq4, fronts):
        complete += line(
            [
                NAMES[r["formula_id"]],
                MODES[r["workload_mode"], r["timing_boundary"]],
                r["batch_size"],
                MONITORS[r["monitor_id"]],
                show(summary_ci(r, "compile_s"), 1e3, 1),
                show(summary_ci(r, "latency_s_per_trace"), 1e3, 3),
                f"{float(r['persistent_host_rss_delta_bytes_median']) / 2**20:.2f}",
                "yes" if p["pareto_optimal"] else "---",
            ]
        )
    outputs["rq4_full_cpu_rows.tex"] = complete
    relative = []
    relative_table = ""
    for r in rq4:
        if r["monitor_id"] == "symbolic_guarded":
            continue
        fields = {
            k: r[k]
            for k in [
                "formula_id",
                "workload_mode",
                "timing_boundary",
                "trace_length",
                "batch_size",
            ]
        }
        ci = paired_ratio(
            run4,
            r["monitor_id"],
            "symbolic_guarded",
            "median_duration_s_per_trace",
            **fields,
        )
        relative.append(
            {
                **fields,
                "monitor_id": r["monitor_id"],
                "latency_ratio": ci[0],
                "ci95_low": ci[1],
                "ci95_high": ci[2],
            }
        )
    for mode in [
        "rulerunner_original_flat",
        "rulerunner_bounded_flat_default",
        "rulerunner_bounded_flat_exact",
        "rulerunner_progression_flat",
        "deepdfa_dense",
        "deepdfa_factored",
    ]:
        values = [
            one(
                relative,
                formula_id="ijcnn_balanced_n4",
                monitor_id=mode,
                workload_mode=w,
                timing_boundary="end_to_end",
                batch_size=b,
            )
            for w, b in [("capacity", 1), ("capacity", 128), ("deployment", 64)]
        ]
        relative_table += line(
            [
                MONITORS[mode],
                *[
                    show((r["latency_ratio"], r["ci95_low"], r["ci95_high"]))
                    for r in values
                ],
            ]
        )
    outputs["rq4_relative_rows.tex"] = relative_table
    cold = cold_start(comp4, run4, rq4)
    thresholds = ""
    for r in cold:
        if (
            r["workload_mode"] != "capacity"
            or r["timing_boundary"] != "end_to_end"
            or r["monitor_id"]
            not in ["rulerunner_original_flat", "rulerunner_progression_flat"]
        ):
            continue
        valid = r["native_crossover_traces"] is not None
        thresholds += line(
            [
                NAMES[r["formula_id"]],
                MONITORS[r["monitor_id"]],
                r["batch_size"],
                r["regime"]
                .replace("monitor_wins_before", "before")
                .replace("symbolic_always", "DFA throughout"),
                show(
                    (
                        r["native_crossover_traces"],
                        r["ci95_low_conditional"],
                        r["ci95_high_conditional"],
                    ),
                    digits=1,
                )
                if valid
                else "---",
                r["last_cheaper_full_batch_traces"] if valid else "---",
                f"{100 * r['bootstrap_regime_fraction']:.1f}\\%",
            ]
        )
    outputs["rq4_cold_start_rows.tex"] = thresholds
    return outputs, cold, fronts, relative


def write_derived():
    outputs, cold, fronts, relative = render()
    destination = ROOT / "results/paper_cpu"
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("cold_start.csv", cold),
        ("pareto.csv", fronts),
        ("relative_latency.csv", relative),
    ]:
        with (destination / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return outputs
