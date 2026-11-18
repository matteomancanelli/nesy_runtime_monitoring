"""Validate frozen official-NeSyA runs and generate paper tables and figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("event_stream", "official_nesya", "sparse_dfa")


def load(data, name):
    return json.loads((data / f"{name}.json").read_text())


def validate(data):
    manifest = load(data, "manifest")
    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name
    upstream = load(data, "upstream_manifest")
    assert not upstream["working_tree"]
    assert upstream["commit"] == "aa5830e12b81b9a618e52739de6de629afebd10e"
    audit = load(data, "audit")
    successes = [r for r in audit if r.get("status") != "upstream_parser_rejection"]
    assert len(successes) == 35 and len(audit) == 37
    assert all(
        r["max_probability_error"] < 1e-12
        and r["max_input_gradient_error"] < 1e-12
        and r["max_boundary_probability_error"] < 1e-12
        for r in successes
    )
    assert len([r for r in successes if r["published_pattern"]]) == 3
    learning = load(data, "learning")
    assert len(learning) == 40
    assert max(r["max_parameter_error_to_stream"] for r in learning) < 1e-8
    assert len({r["seed"] for r in learning}) == 5
    confidence = load(data, "confidence")
    assert len(confidence) == 5
    assert max(r["max_probability_error_to_stream"] for r in confidence) < 1e-12
    assert max(
        a["max_bound_difference_to_event_stream"]
        for r in confidence
        for a in r["alarms"]
    ) < 1e-12
    previous = load(ROOT / "results/q3_capabilities", "confidence")
    metrics = {
        r["seed"]: r
        for r in previous["seed_metrics"]
        if r["method"] == "exact_marginal"
    }
    alarms = {
        (r["seed"], r["threshold"]): r for r in previous["first_crossing_alarms"]
    }
    costs = {
        (r["seed"], r["false_alarm_cost"], r["missed_cost"]): r
        for r in previous["terminal_decision_costs"]
        if r["method"] == "bayes_marginal"
    }
    for row in confidence:
        for key in ("brier", "bce", "accuracy", "ece_10"):
            assert abs(row[key] - metrics[row["seed"]][key]) < 1e-12
        for alarm in row["alarms"]:
            old = alarms[(row["seed"], alarm["threshold"])]
            assert alarm["alarms"] == old["alarms"]
            for new, key in (
                ("observed_false_rate", "observed_false_declaration_rate"),
                ("expected_false_rate", "expected_false_declaration_rate"),
            ):
                assert abs(alarm[new] - old[key]) < 1e-12
        for decision in row["terminal_costs"]:
            old = costs[
                (row["seed"], decision["false_alarm_cost"], decision["missed_cost"])
            ]
            for new, key in (
                ("observed_cost", "observed_cost_per_trace"),
                ("expected_cost", "expected_cost_per_trace"),
            ):
                assert abs(decision[new] - old[key]) < 1e-12
    cost = load(data, "cost")
    repetitions = manifest["fresh_worker_repetitions"]
    assert len(cost) == 9 * 3 * repetitions
    assert len({(r["name"], r["method"], r["repetition"]) for r in cost}) == len(cost)
    for name in dict.fromkeys(r["name"] for r in cost):
        for method in METHODS:
            group = [r for r in cost if r["name"] == name and r["method"] == method]
            assert sorted(r["repetition"] for r in group) == list(range(repetitions))
    for row in cost:
        if row["status"] == "ok":
            assert row["max_probability_error"] < 1e-12
            assert row["max_input_gradient_error"] < 1e-12
    return successes, learning, confidence, cost


def cost_summary(cost):
    rows = []
    for name in dict.fromkeys(r["name"] for r in cost):
        for method in METHODS:
            group = [r for r in cost if r["name"] == name and r["method"] == method]
            ok = [r for r in group if r["status"] == "ok"]
            row = {
                "name": name,
                "method": method,
                "family": group[0]["family"],
                "delay": group[0]["delay"],
                "length": group[0]["length"],
                "successful_workers": len(ok),
                "offered_workers": len(group),
                "statuses": ";".join(r["status"] for r in group),
            }
            for key in (
                "compile_duration_s",
                "autograd_saved_storage_bytes",
                "supervisor_sampled_peak_tree_rss_bytes",
            ):
                row[key] = median(r[key] for r in ok) if ok else None
            for key in ("forward", "forward_backward"):
                row[f"{key}_s"] = (
                    median(median(r[f"{key}_samples_s"]) for r in ok) if ok else None
                )
            row["n_states"] = ok[0]["artifact"].get("n_states") if ok else None
            rows.append(row)
    return rows


def table_bodies(learning, summary):
    rows = []
    labels = {
        "delayed": "Delayed event",
        "recurrence": "Recurrence",
        "persistence": "Persistence",
        "composed": "Composed",
    }
    for family, label in labels.items():
        stream = [
            r for r in learning if r["family"] == family and r["method"] == "stream"
        ]
        native = [
            r
            for r in learning
            if r["family"] == family and r["method"] == "official_nesya"
        ]
        constant_bce = mean(
            r["controls"]["train_prevalence_constant"]["bce"] for r in stream
        )
        fields = [
            f"{mean(r['test']['bce'] for r in stream):.4f}",
            f"{mean(r['test']['bce'] for r in native):.4f}",
            f"{constant_bce:.4f}",
            f"{mean(r['controls']['known_posterior']['bce'] for r in stream):.4f}",
        ]
        rows.append(label + " & " + " & ".join(fields) + r" \\")
    result = {"q3_nesya_learning_rows.tex": "\n".join(rows) + "\n"}
    rows = []
    for k in (1, 4, 8):
        data = {r["method"]: r for r in summary if r["name"] == f"delayed_k{k}_l24"}
        fields = []
        for method in ("event_stream", "official_nesya", "sparse_dfa"):
            for key in ("forward_s", "forward_backward_s"):
                value = data[method][key]
                fields.append(f"{value * 1000:.3f}" if value is not None else "--")
        rows.append(str(k) + " & " + " & ".join(fields) + r" \\")
    result["q3_nesya_cost_rows.tex"] = "\n".join(rows) + "\n"
    rows = []
    for row in summary:
        label = {
            "event_stream": "Event stream",
            "official_nesya": "NeSyA",
            "sparse_dfa": "Sparse DFA",
        }[row["method"]]
        fields = [
            row["family"],
            str(row["delay"]),
            str(row["length"]),
            label,
            f"{row['successful_workers']}/{row['offered_workers']}",
        ]
        for key, scale in (
            ("compile_duration_s", 1000),
            ("forward_s", 1000),
            ("forward_backward_s", 1000),
            ("autograd_saved_storage_bytes", 1 / 1048576),
        ):
            fields.append(f"{row[key] * scale:.3f}" if row[key] is not None else "--")
        rows.append(" & ".join(fields) + r" \\")
    result["q3_nesya_full_cost_rows.tex"] = "\n".join(rows) + "\n"
    return result


def figures(data, summary, learning):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = data / "figures"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for method, label in (
        ("event_stream", "Event stream"),
        ("official_nesya", "Official NeSyA"),
        ("sparse_dfa", "Sparse DFA control"),
    ):
        rows = [
            r
            for r in summary
            if r["method"] == method
            and r["family"] == "delayed"
            and r["length"] == 24
            and r["successful_workers"]
        ]
        for axis, key, scale in zip(
            axes,
            ("forward_s", "forward_backward_s", "autograd_saved_storage_bytes"),
            (1000, 1000, 1 / 1048576),
            strict=True,
        ):
            axis.plot(
                [r["delay"] for r in rows],
                [r[key] * scale for r in rows],
                "o-",
                label=label,
            )
            axis.set_yscale("log")
            axis.set_xlabel("Delay k")
            axis.set_xticks([1, 2, 4, 8])
            axis.grid(alpha=0.2)
    for axis, label in zip(
        axes,
        (
            "Batch forward (ms)",
            "Forward + input backward (ms)",
            "Saved autograd storage (MiB)",
        ),
        strict=True,
    ):
        axis.set_ylabel(label)
    axes[0].legend(fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"nesya_costs.{suffix}", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    families = list(dict.fromkeys(r["family"] for r in learning))
    x = np.arange(4)
    for offset, method, label in (
        (-0.16, "stream", "Event stream"),
        (0.16, "official_nesya", "Official NeSyA"),
    ):
        groups = [
            [r for r in learning if r["family"] == f and r["method"] == method]
            for f in families
        ]
        axis.bar(
            x + offset,
            [mean(r["test"]["bce"] for r in group) for group in groups],
            width=0.3,
            yerr=[stdev(r["test"]["bce"] for r in group) for group in groups],
            label=label,
        )
    controls = [
        [r for r in learning if r["family"] == f and r["method"] == "stream"]
        for f in families
    ]
    axis.scatter(
        x,
        [
            mean(r["controls"]["train_prevalence_constant"]["bce"] for r in g)
            for g in controls
        ],
        marker="_",
        s=300,
        color="black",
        label="Training-prevalence constant",
    )
    axis.set_xticks(x, [f.capitalize() for f in families])
    axis.set_ylabel("Held-out BCE (mean and seed SD)")
    axis.set_ylim(0, 0.8)
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.2)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"nesya_learning.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/q3_nesya")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit, learning, confidence, cost = validate(args.data)
    summary = cost_summary(cost)
    bodies = table_bodies(learning, summary)
    if args.check:
        for name, body in bodies.items():
            assert (ROOT / "latex/generated" / name).read_text() == body, name
    else:
        for name, body in bodies.items():
            (ROOT / "latex/generated" / name).write_text(body)
        (args.data / "cost_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        with (args.data / "cost_summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        figures(args.data, summary, learning)
    print(
        json.dumps(
            {
                "audited_cases": len(audit),
                "learning_fits": len(learning),
                "cost_workers": len(cost),
                "successful_cost_workers": sum(r["status"] == "ok" for r in cost),
                "max_probability_error": max(r["max_probability_error"] for r in audit),
                "max_input_gradient_error": max(
                    r["max_input_gradient_error"] for r in audit
                ),
                "max_learning_parameter_error": max(
                    r["max_parameter_error_to_stream"] for r in learning
                ),
                "confidence_brier_mean": mean(r["brier"] for r in confidence),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
