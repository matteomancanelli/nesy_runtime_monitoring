"""Check frozen contract evidence and generate standalone summaries and figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def load(data, name):
    return json.loads((data / f"{name}.json").read_text())


def validate(data):
    manifest = load(data, "manifest")
    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == expected, name
    source = load(data, "source_manifest")
    assert (
        hashlib.sha256((data / source["source_archive"]).read_bytes()).hexdigest()
        == source["source_archive_sha256"]
    )
    assert len(manifest["grid"]) == 16
    audits, learning = [], []
    for contract in manifest["grid"]:
        audit = load(data, f"audit_{contract['name']}")
        rows = load(data, f"learning_{contract['name']}")
        assert audit["max_probability_error"] < 1e-12
        assert audit["max_input_gradient_error"] < 1e-12
        assert len({r["live_state_bytes"] for r in audit["no_grad_storage"]}) == 1
        expected_methods = (
            {"stream", "sparse_dfa"}
            if contract["delay"] == 2 and contract["length"] == 8
            else {"stream"}
        )
        assert {r["method"] for r in rows} == expected_methods
        assert len(rows) == len(expected_methods) * len(manifest["seeds"])
        for method in expected_methods:
            assert sorted(r["seed"] for r in rows if r["method"] == method) == sorted(
                manifest["seeds"]
            )
        assert max(r["max_parameter_error_to_stream"] for r in rows) < 1e-8
        for row in rows:
            assert row["steps"] == manifest["steps"]
            assert row["parameter_count"] == 61 * len(row["atoms"])
        # Performance failures are RESULTS: do not require improvement to validate.
        audits.append(audit)
        learning.extend(rows)
    return audits, learning


def summaries(audits, learning):
    table = []
    for audit in audits:
        rows = [
            r
            for r in learning
            if r["name"] == audit["name"] and r["method"] == "stream"
        ]
        differences = [
            r["test"]["bce"] - r["controls"]["train_prevalence_constant"]["bce"]
            for r in rows
        ]
        table.append(
            {
                "family": audit["family"],
                "delay": audit["delay"],
                "length": audit["length"],
                "name": audit["name"],
                "test_prevalence_mean": mean(r["test_prevalence"] for r in rows),
                "trained_bce_mean": mean(r["test"]["bce"] for r in rows),
                "trained_bce_seed_sd": stdev(r["test"]["bce"] for r in rows),
                "constant_bce_mean": mean(
                    r["controls"]["train_prevalence_constant"]["bce"] for r in rows
                ),
                "untrained_bce_mean": mean(
                    r["controls"]["untrained"]["bce"] for r in rows
                ),
                "oracle_bce_mean": mean(
                    r["controls"]["known_posterior"]["bce"] for r in rows
                ),
                "paired_bce_difference_mean": mean(differences),
                "paired_bce_difference_seed_sd": stdev(differences),
                "seeds_better_than_constant": sum(x < 0 for x in differences),
                "trained_brier_mean": mean(r["test"]["brier"] for r in rows),
                "naive_expected_excess_brier_mean": mean(
                    r["controls"]["naive_expected_excess_brier"] for r in rows
                ),
                "atomic_balanced_accuracy_mean": mean(
                    d["balanced_accuracy"]
                    for r in rows
                    for d in r["atomic_diagnostics_evaluation_only"]
                ),
                "atomic_posterior_mse_mean": mean(
                    d["posterior_mse"]
                    for r in rows
                    for d in r["atomic_diagnostics_evaluation_only"]
                ),
                "confidence_coverage_mean": mean(
                    r["oracle_confidence"]["coverage"] for r in rows
                ),
                "live_state_bytes": audit["no_grad_storage"][0]["live_state_bytes"],
                "sparse_states": audit["sparse_artifact"]["n_states"],
                "bdd_decision_nodes": audit["bdd_artifact"]["decision_nodes"],
            }
        )
    return table


def figures(data, table):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output = data / "figures"
    output.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for axis, family in zip(
        axes.flat, dict.fromkeys(r["family"] for r in table), strict=True
    ):
        rows = [r for r in table if r["family"] == family]
        x = np.arange(len(rows))
        axis.errorbar(
            x,
            [r["trained_bce_mean"] for r in rows],
            yerr=[r["trained_bce_seed_sd"] for r in rows],
            fmt="o-",
            label="Sequence-trained (seed SD)",
        )
        for key, label, style in (
            ("constant_bce_mean", "Training-prevalence constant", "s--"),
            ("oracle_bce_mean", "Known posterior", "^:"),
        ):
            axis.plot(x, [r[key] for r in rows], style, label=label)
        axis.set_xticks(x, [f"k={r['delay']}, L={r['length']}" for r in rows])
        axis.set_title(family.capitalize())
        axis.set_ylabel("Test BCE (lower is better)")
        axis.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"contract_learning.{suffix}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for family in dict.fromkeys(r["family"] for r in table):
        rows = [r for r in table if r["family"] == family]
        axes[0].plot(
            range(4),
            [r["naive_expected_excess_brier_mean"] for r in rows],
            "o-",
            label=family,
        )
        axes[1].plot(
            range(4), [r["live_state_bytes"] for r in rows], "o-", label=family
        )
    for axis in axes:
        axis.set_xticks(range(4), ["k=1, L=8", "k=2, L=8", "k=4, L=8", "k=2, L=16"])
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Naive witness product: expected excess Brier")
    axes[1].set_ylabel("Live no-grad state (bytes, batch 16)")
    axes[1].set_title("Same bytes at stream lengths 8, 16, 128, 2048")
    axes[0].legend(fontsize=8)
    for suffix in ("pdf", "png"):
        fig.savefig(output / f"contract_dependencies.{suffix}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "results/q3_contracts")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audits, learning = validate(args.data)
    table = summaries(audits, learning)
    if not args.check:
        with (args.data / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        (args.data / "summary.json").write_text(json.dumps(table, indent=2) + "\n")
        figures(args.data, table)
    print(
        json.dumps(
            {
                "contracts": len(audits),
                "fits": len(learning),
                "max_probability_error": max(
                    r["max_probability_error"] for r in audits
                ),
                "max_input_gradient_error": max(
                    r["max_input_gradient_error"] for r in audits
                ),
                "max_parameter_error": max(
                    r["max_parameter_error_to_stream"] for r in learning
                ),
                "cells_mean_better_than_constant": sum(
                    r["paired_bce_difference_mean"] < 0 for r in table
                ),
                "individual_stream_fits_better_than_constant": sum(
                    r["test"]["bce"] < r["controls"]["train_prevalence_constant"]["bce"]
                    for r in learning
                    if r["method"] == "stream"
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
