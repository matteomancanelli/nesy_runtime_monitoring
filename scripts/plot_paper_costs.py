"""Plot RuleRunner CPU costs, keeping construction and lifetime explicit.

Only derive figures/models from recorded measurements; never rerun monitors.
--check recomputes the modeled costs and checks input/output hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import matplotlib
import numpy as np
from paper_cpu_tables import interval, read, selected

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/paper_cpu"
GENERATED = ROOT / "latex/generated"
INPUTS = (
    "results/rq4/rq4_compilation.csv",
    "results/rq4/rq4_runtime.csv",
    "results/q1_followup/compact.csv",
    "results/q1_followup/compact_summary.csv",
)
RQ4 = (
    ("symbolic_guarded", "DFA", "#0072B2", "o"),
    ("rulerunner_original_flat", "Original RR", "#E69F00", "s"),
    ("rulerunner_bounded_flat_default", "Bounded RR", "#009E73", "^"),
    ("rulerunner_bounded_flat_exact", "Bounded RR + head", "#CC79A7", "v"),
    ("rulerunner_progression_flat", "Progression RR", "#D55E00", "D"),
    ("deepdfa_dense", "DeepDFA dense", "#666666", "P"),
    ("deepdfa_factored", "DeepDFA cubes", "#56B4E9", "X"),
)
FOLLOWUP = (
    ("symbolic_dfa", "DFA", "#0072B2", "o"),
    ("bounded_default", "Bounded RR", "#009E73", "^"),
    ("bounded_exact", "Bounded RR + head", "#CC79A7", "v"),
    ("progression_flat", "Progression RR", "#D55E00", "D"),
    ("progression_lazy", "Lazy progression", "#E69F00", "s"),
    ("symbolic_pipeline", "Symbolic pipeline", "#666666", "P"),
    ("symbolic_circuit", "Specialized circuit", "#56B4E9", "X"),
)


def cpu(rows):
    return selected(
        rows, status="success", requested_device="cpu", effective_device="cpu"
    )


def ordered(rows):
    pairs = {int(r["repetition"]): r for r in rows}
    assert len(rows) == 5 and pairs.keys() == set(range(5))
    return [pairs[i] for i in range(5)]


def curve(experiment, monitor, construction, execution, batch, length, batches):
    """Bootstrap worker pairs; totals are estimates, not lifetime timings."""
    c, t = np.asarray(construction), np.asarray(execution)
    assert c.shape == t.shape == (5,) and np.all(c > 0) and np.all(t > 0)
    indices = np.random.default_rng(20261003).integers(0, 5, size=(10_000, 5))
    totals = np.median(c) + np.asarray(batches) * np.median(t)
    assert np.all(np.diff(totals) > 0)
    boot_c = np.median(c[indices], axis=1)
    boot_t = np.median(t[indices], axis=1)
    rows = []
    # Chunking keeps bootstrap working memory independent of lifetime-grid size.
    for start in range(0, len(batches), 32):
        values = totals[start : start + 32]
        chunk = np.asarray(batches[start : start + 32])
        boot = boot_c + chunk[:, None] * boot_t
        bounds = np.quantile(boot, [0.025, 0.975], axis=1)
        for j, costs in enumerate(values):
            k = int(batches[start + j])
            rows.append(
                {
                    "experiment": experiment,
                    "monitor": monitor,
                    "batch_size": batch,
                    "trace_length": length,
                    "complete_batches": k,
                    "traces": k * batch,
                    "native_compile_s_median": float(np.median(c)),
                    "execution_s_per_batch_median": float(np.median(t)),
                    "estimated_native_total_s_median": float(costs),
                    "ci95_low": float(bounds[0, j]),
                    "ci95_high": float(bounds[1, j]),
                    "offline_admission_included": False,
                }
            )
    return rows


def derive():
    fields = {
        "formula_id": "ijcnn_balanced_n4",
        "workload_mode": "capacity",
        "timing_boundary": "end_to_end",
    }
    compilation = selected(cpu(read(INPUTS[0])), **fields)
    runtime = selected(cpu(read(INPUTS[1])), **fields)
    compact = selected(read(INPUTS[2]), status="success")
    records = []
    rq4_values = {}
    for identity, *_ in RQ4:
        comp = ordered(selected(compilation, monitor_id=identity))
        c = [float(r["compile_total_s"]) for r in comp]
        times = {}
        for batch in (1, 32, 128):
            runs = ordered(selected(runtime, monitor_id=identity, batch_size=batch))
            assert all(int(r["trace_length"]) == 64 for r in runs)
            times[batch] = [float(r["median_duration_s_per_batch"]) for r in runs]
        rq4_values[identity] = c, times
        records.extend(
            curve("rq4_ijcnn4", identity, c, times[128], 128, 64, list(range(1, 81)))
        )
    for identity, *_ in FOLLOWUP:
        rows = selected(compact, monitor=identity, k=12)
        if not rows:
            continue  # Exact-head/eager-flat cells beyond their recorded grid caps.
        rows = ordered(rows)
        assert all(
            int(r["traces_per_call"]) == 4 and int(r["trace_length"]) == 32
            for r in rows
        )
        c = [float(r["compile_s"]) for r in rows]
        t = [float(r["capacity_s_per_trace"]) * 4 for r in rows]
        records.extend(
            curve("followup_k12", identity, c, t, 4, 32, list(range(1, 251)))
        )
    return records, rq4_values


def band(axis, x, values, color, label, marker=None, scale=1):
    values = np.asarray(values) * scale
    axis.plot(
        x,
        values[:, 0],
        color=color,
        label=label,
        marker=marker,
        markersize=3,
        linewidth=1.3,
    )
    axis.fill_between(x, values[:, 1], values[:, 2], color=color, alpha=0.09)


def lifetime(axis, records, experiment, monitors):
    for identity, label, color, _ in monitors:
        rows = [
            r
            for r in records
            if r["experiment"] == experiment and r["monitor"] == identity
        ]
        if rows:
            band(
                axis,
                [r["traces"] for r in rows],
                [
                    (
                        r["estimated_native_total_s_median"],
                        r["ci95_low"],
                        r["ci95_high"],
                    )
                    for r in rows
                ],
                color,
                label,
            )
    axis.set(
        xscale="log",
        yscale="log",
        xlabel="Lifetime (traces, complete batches)",
        ylabel="Estimated native total (s)",
    )
    axis.grid(alpha=0.2, which="both")


def save(figure, name, handles, labels):
    figure.legend(
        handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False
    )
    figure.savefig(GENERATED / name, metadata={"CreationDate": None})
    plt.close(figure)


def plots(records, rq4_values):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 5.0), layout="constrained")
    grid = fig.add_gridspec(2, 2)
    construction = fig.add_subplot(grid[0, 0])
    execution = fig.add_subplot(grid[0, 1])
    total = fig.add_subplot(grid[1, :])
    codes = ("DFA", "O-F", "B-F", "B+-F", "P-F", "D-D", "D-C")
    for i, (identity, label, color, marker) in enumerate(RQ4):
        c, times = rq4_values[identity]
        middle, low, high = np.asarray(interval(c)) * 1000
        construction.barh(i, middle, color=color, height=0.65)
        construction.errorbar(
            middle,
            i,
            xerr=[[middle - low], [high - middle]],
            color="black",
            capsize=2,
            linewidth=0.8,
        )
        band(
            execution,
            (1, 32, 128),
            [interval(np.asarray(times[b]) / b) for b in (1, 32, 128)],
            color,
            label,
            marker,
            1000,
        )
    construction.set(
        yticks=range(7),
        yticklabels=codes,
        xlabel="Native construction (ms)",
        title="(a) Construction",
    )
    construction.invert_yaxis()
    execution.set(
        xscale="log",
        yscale="log",
        xlabel="Batch size B",
        ylabel="Execution only (ms/trace)",
        title="(b) Execution after construction",
    )
    execution.set_xticks([1, 32, 128], ["1", "32", "128"])
    execution.grid(alpha=0.2)
    lifetime(total, records, "rq4_ijcnn4", RQ4)
    total.set_title("(c) Construction + lifetime execution, B=128 (cost model)")
    handles, labels = execution.get_legend_handles_labels()
    save(fig, "rulerunner_cpu_costs.pdf", handles, labels)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), layout="constrained")
    summary = read(INPUTS[3])
    for identity, label, color, marker in FOLLOWUP:
        rows = sorted(
            [r for r in summary if r["monitor"] == identity and int(r["successes"])],
            key=lambda r: int(r["k"]),
        )
        for axis, field, scale in (
            (axes[0, 0], "accounted_storage_bytes", 1 / 1024),
            (axes[0, 1], "compile_s", 1000),
            (axes[1, 0], "capacity_s_per_trace", 1000),
        ):
            band(
                axis,
                [int(r["k"]) for r in rows],
                [
                    (
                        float(r[field + "_median"]),
                        float(r[field + "_lo"]),
                        float(r[field + "_hi"]),
                    )
                    for r in rows
                ],
                color,
                label,
                marker,
                scale,
            )
            axis.set(yscale="log", xlabel="Delay k")
            axis.grid(alpha=0.2)
    axes[0, 0].set(
        title="(a) Persistent representation", ylabel="Accounted storage (KiB)"
    )
    axes[0, 1].set(title="(b) Native construction", ylabel="Construction (ms)")
    axes[1, 0].set(
        title="(c) Execution after construction", ylabel="Execution only (ms/trace)"
    )
    lifetime(axes[1, 1], records, "followup_k12", FOLLOWUP)
    axes[1, 1].set_title(
        "(d) Construction + execution, k=12\n(cost model, four traces per batch)"
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    save(fig, "rulerunner_delay_costs.pdf", handles, labels)


def csv_text(records):
    handle = io.StringIO(newline="")
    writer = csv.DictWriter(handle, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    return handle.getvalue()


def examples(records):
    selected_rows = [r for r in records if r["complete_batches"] == 1]
    values = {}
    for name, experiment, identity in (
        ("CostRqFourDfaOneBatchMs", "rq4_ijcnn4", "symbolic_guarded"),
        ("CostRqFourOriginalOneBatchMs", "rq4_ijcnn4", "rulerunner_original_flat"),
        (
            "CostRqFourProgressionOneBatchMs",
            "rq4_ijcnn4",
            "rulerunner_progression_flat",
        ),
        ("CostDelayDfaOneBatchS", "followup_k12", "symbolic_dfa"),
        ("CostDelayBoundedOneBatchS", "followup_k12", "bounded_default"),
    ):
        row = next(
            r
            for r in selected_rows
            if r["experiment"] == experiment and r["monitor"] == identity
        )
        scale = 1000 if experiment == "rq4_ijcnn4" else 1
        values[name] = row["estimated_native_total_s_median"] * scale
    return "% Generated by scripts/plot_paper_costs.py.\n" + "".join(
        "\\newcommand{\\" + name + "}{" + f"{value:.3f}" + "}\n"
        for name, value in values.items()
    )


def digest(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    records, values = derive()
    csv_path = "results/paper_cpu/total_cost_curves.csv"
    tex_path = "latex/generated/cost_examples.tex"
    manifest_path = OUTPUT / "cost_figures_manifest.json"
    csv_data, tex_data = csv_text(records), examples(records)
    if args.check:
        manifest = json.loads(manifest_path.read_text())
        for path, expected in {
            **manifest["input_sha256"],
            **manifest["output_sha256"],
        }.items():
            assert digest(path) == expected, path
        assert (ROOT / csv_path).read_bytes() == csv_data.encode()
        assert (ROOT / tex_path).read_text() == tex_data
        print(f"Checked RuleRunner cost figures and {len(records)} modeled cost points")
        return
    (ROOT / csv_path).write_bytes(csv_data.encode())
    (ROOT / tex_path).write_text(tex_data)
    plots(records, values)
    outputs = (
        csv_path,
        tex_path,
        "latex/generated/rulerunner_cpu_costs.pdf",
        "latex/generated/rulerunner_delay_costs.pdf",
    )
    manifest = {
        "input_sha256": {
            p: digest(p)
            for p in (
                *INPUTS,
                "scripts/plot_paper_costs.py",
                "scripts/paper_cpu_tables.py",
            )
        },
        "output_sha256": {p: digest(p) for p in outputs},
        "model": (
            "median(C) + K*median(T_batch); component bootstrap preserves "
            "matched construction/execution worker pairs"
        ),
        "lifetime_bootstrap_samples": 10_000,
        "rq4_component_bootstrap_samples": 10_000,
        "followup_component_intervals": "retained from compact_summary.csv",
        "offline_admission_included": False,
        "service_startup_included": False,
        "new_lifetime_measurements": False,
        "protocols": {
            "rq4_ijcnn4": (
                "CPU IJCNN-4, L=64, B=128, input decoding included; historical run"
            ),
            "followup_k12": (
                "CPU F(a & X^12 b), L=32, four predecoded traces per call; "
                "cached admission"
            ),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("Wrote two RuleRunner cost figures and modeled lifetime curves")


if __name__ == "__main__":
    main()
