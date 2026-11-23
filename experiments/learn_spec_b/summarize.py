"""Derive H7b tables and paired workflow intervals from completed raw records."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from experiments.learn_spec.summarize import mean, paired_interval
from experiments.learn_spec_b.perceptor import STRENGTHS
from experiments.learn_spec_b.run import H7_CHANNELS

METHODS = ("symbolic", "hard_gates", "soft_gates", "soft_symbolic", "support_miner")
COMPARISONS = (
    ("hard_gates", "symbolic"),
    ("soft_gates", "hard_gates"),
    ("soft_gates", "symbolic"),
    ("soft_gates", "soft_symbolic"),
    ("soft_symbolic", "symbolic"),
)
ACCURACIES = ("clean_accuracy", "argmax_accuracy", "belief_product_accuracy")


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def assert_grid(rows, fields, grid):
    expected = set(product(*grid))
    actual = {tuple(row[field] for field in fields) for row in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError(f"Incomplete or duplicate cells for {fields}")


def load_run(directory):
    config = json.loads((directory / "config.json").read_text())
    rows = load_jsonl(directory / "results.jsonl")
    observations = load_jsonl(directory / "observations.jsonl")
    grid = [config[field] for field in ("seeds", "sizes", "channels")]
    fields = ("seed", "n_constraints", "channel")
    assert_grid(rows, (*fields, "label_noise"), [*grid, config["label_rates"]])
    assert_grid(observations, fields, grid)
    return config, rows, observations


def summary(group):
    metrics = ACCURACIES
    if "belief_product_auc" in group[0]["methods"]["symbolic"]:
        metrics = (*metrics, "belief_product_auc")
    for method in METHODS:
        if method not in group[0]["methods"]:
            continue
        fits = [row["methods"][method] for row in group]
        exact = sum(fit["exact_recovery"] for fit in fits)
        language = Counter(fit["language"] for fit in fits)
        scores = " ".join(f"{100 * mean(group, method, key):6.2f}" for key in metrics)
        rules = mean(group, method, "n_selected")
        precision = 100 * mean(group, method, "precision")
        recall = 100 * mean(group, method, "recall")
        print(
            f"{method:15} {exact:3} {language['equivalent']:3} "
            f"{language['capped']:3} {rules:5.2f} {precision:6.2f} "
            f"{recall:6.2f}  {scores}"
        )
    for method, reference in COMPARISONS:
        if {method, reference} <= group[0]["methods"].keys():
            for key in ("exact_recovery", *metrics):
                stats = 100 * np.array(paired_interval(group, method, reference, key))
                estimate, low, high = stats
                print(
                    f"  {method} - {reference}, {key}: "
                    f"{estimate:+.2f} [{low:+.2f}, {high:+.2f}]"
                )


def summarize_groups(rows, config):
    legacy = [row for row in rows if row["channel"] in H7_CHANNELS]
    groups = {
        "H7 all": legacy,
        "H7 noisy": [
            row for row in legacy if row["channel"] != "clean" or row["label_noise"]
        ],
        "H7 clean": [
            row
            for row in legacy
            if row["channel"] == "clean" and not row["label_noise"]
        ],
        "H7 labels only": [
            row for row in legacy if row["channel"] == "clean" and row["label_noise"]
        ],
        "H7 symbols only": [
            row
            for row in legacy
            if row["channel"] != "clean" and not row["label_noise"]
        ],
        "H7 combined": [
            row for row in legacy if row["channel"] != "clean" and row["label_noise"]
        ],
    }
    for channel in STRENGTHS:
        groups[channel] = [row for row in rows if row["channel"] == channel]
        for rate in config["label_rates"]:
            groups[f"{channel} label={rate:g}"] = [
                row for row in groups[channel] if row["label_noise"] == rate
            ]
    for name, group in groups.items():
        for size in (None, *config["sizes"]):
            selected = [
                row for row in group if size is None or row["n_constraints"] == size
            ]
            if selected:
                print(f"\n{name}, size={size or 'all'}, cells={len(selected)}")
                print(
                    "method          exact equiv cap rules   prec    rec"
                    "   clean argmax   soft  AUROC*"
                )
                summary(selected)


def summarize_optimizer(rows, sizes):
    for method in ("hard_gates", "soft_gates"):
        for size in (None, *sizes):
            fits = [
                row["methods"][method]
                for row in rows
                if (size is None or row["n_constraints"] == size)
                and not row["methods"][method].get("shared_hard_fit")
            ]
            if not fits:
                continue
            starts = [status for fit in fits for status in fit["fit_status"]]
            capped = sum(status["at_cap"] for status in starts)
            failed = sum(
                not status["converged"] and not status["at_cap"] for status in starts
            )
            selected_caps = sum(fit["optimizer_at_cap"] for fit in fits)
            selected_failures = sum(
                not fit["optimizer_at_cap"] and not fit["optimizer_converged"]
                for fit in fits
            )
            iterations = np.percentile(
                [status["iterations"] for status in starts], (50, 95, 100)
            )
            projected = np.percentile(
                [status["projected_gradient_inf"] for status in starts], (50, 95, 100)
            )
            print(
                f"{method} n={size or 'all'}: capped {capped}/{len(starts)} "
                f"({100 * capped / len(starts):.2f}%), other failures {failed}, "
                f"selected caps {selected_caps}/{len(fits)}, "
                f"other selected failures {selected_failures}. "
                f"Iterations med/p95/max {iterations.tolist()}, "
                f"projected gradient {projected.tolist()}."
            )
            print("  Stops:", dict(Counter(status["message"] for status in starts)))


def summarize_calibration(observations, config):
    for channel in config["channels"]:
        tests = [
            row["splits"]["test"] for row in observations if row["channel"] == channel
        ]
        error = np.mean([test["top_symbol_error"] for test in tests])
        ambiguity = np.mean([test["ambiguous_cell_fraction"] for test in tests])
        print(
            f"{channel}: mean per-plant error {100 * error:.2f}%, "
            f"ambiguity {100 * ambiguity:.2f}%"
        )
        if channel not in STRENGTHS:
            continue
        weights = [test["n_events"] for test in tests]
        count, correct, confidence = [
            np.sum([test["reliability"][key] for test in tests], axis=0)
            for key in ("count", "correct", "confidence_sum")
        ]
        pooled_ece = abs(correct - confidence).sum() / count.sum()
        brier = np.average(
            [test["multiclass_brier"] for test in tests], weights=weights
        )
        nll = np.average([test["per_event_nll"] for test in tests], weights=weights)
        mean_ece = np.mean([test["ece"] for test in tests])
        print(
            f"  Pooled ECE {100 * pooled_ece:.2f}%, "
            f"mean per-plant ECE {100 * mean_ece:.2f}%, "
            f"Brier {brier:.4f}, NLL {nll:.4f}; {sum(weights)} test events"
        )
        for index in np.flatnonzero(count):
            print(
                f"  {index / 10:.1f}–{(index + 1) / 10:.1f} ({count[index]}): "
                f"confidence {confidence[index] / count[index]:.3f}, "
                f"accuracy {correct[index] / count[index]:.3f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    config, rows, observations = load_run(args.directory)
    print("Gate convergence")
    summarize_optimizer(rows, config["sizes"])
    print("\nTest perceptor calibration")
    summarize_calibration(observations, config)
    print("\n* AUROC is printed when present in the raw run.")
    summarize_groups(rows, config)


if __name__ == "__main__":
    main()
