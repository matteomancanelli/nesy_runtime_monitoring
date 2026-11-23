"""Summarize a completed H7 sweep with paired intervals clustered by workflow."""

import argparse
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

METHODS = (
    "strict_miner",
    "support_miner",
    "oracle_support_miner",
    "hard_gates",
    "soft_gates",
)
REGIMES = ("Clean", "Label only", "Symbols only", "Label and symbols")


def regime(row):
    return REGIMES[bool(row["label_noise"]) + 2 * bool(row["symbol_noise"])]


def mean(rows, method, metric):
    return float(np.mean([row["methods"][method][metric] for row in rows]))


def paired_interval(rows, method, reference, metric):
    by_seed = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(
            row["methods"][method][metric] - row["methods"][reference][metric]
        )
    paired = np.array([np.mean(values) for _, values in sorted(by_seed.items())])
    rng = np.random.default_rng(94735)
    bootstrapped = rng.choice(paired, size=(10_000, len(paired))).mean(axis=1)
    return paired.mean(), *np.quantile(bootstrapped, (0.025, 0.975))


def load_results(directory):
    config = json.loads((directory / "config.json").read_text())
    records = [
        json.loads(line)
        for line in (directory / "results.jsonl").read_text().splitlines()
    ]
    keys = ("seed", "n_constraints", "label_noise", "symbol_noise")
    expected = set(
        product(
            *(config[key] for key in ("seeds", "sizes", "label_rates", "symbol_rates"))
        )
    )
    observed = {tuple(row[key] for key in keys) for row in records}
    if observed != expected or len(records) != len(expected):
        raise ValueError("Run is incomplete or contains duplicate conditions")
    return config, records


def replay_identifiability(directory, config):
    from experiments.learn_spec.data import build_plant, sample_split
    from experiments.learn_spec.modules import Library

    plants = [
        json.loads(line)
        for line in (directory / "plants.jsonl").read_text().splitlines()
    ]
    metadata = {(plant["seed"], plant["n_constraints"]): plant for plant in plants}
    library = Library(config["activities"])
    stats = defaultdict(list)
    for seed in config["seeds"]:
        proposals, planted, *_ = build_plant(library, seed, max(config["sizes"]))
        for size in config["sizes"]:
            plant = metadata[seed, size]
            target = sorted(planted[:size])
            if target != plant["candidate_ids"]:
                raise ValueError(
                    f"Replay changed the planted rules for {seed=}, {size=}"
                )
            splits = {}
            for name in ("train", "validation", "test"):
                split = sample_split(
                    library, proposals, target, config["split_sizes"][name]
                )
                if split.description["sha256"] != plant["splits"][name]["sha256"]:
                    raise ValueError(
                        f"Replay changed the {name} traces for {seed=}, {size=}"
                    )
                splits[name] = library.crisp(split.events)
            features = np.concatenate([splits["train"], splits["validation"]])
            violated = ~features[:, target]
            n_violations = violated.sum(axis=1)
            outside = np.setdiff1d(library.columns, target)
            replacement_count = 0
            for index in range(size):
                isolated = n_violations == violated[:, index]
                expected = ~violated[isolated, index]
                equivalent = features[isolated][:, outside] == expected[:, None]
                replacement_count += int(equivalent.all(axis=0).any())
            without_witness = int((~violated[n_violations == 1].any(axis=0)).sum())
            stats[size].append((without_witness, replacement_count))
    print(
        "\nPlant identifiability on the combined clean training and validation traces"
    )
    for size, pairs in sorted(stats.items()):
        missing, replaceable = np.array(pairs).T
        print(
            f"n={size}: {missing.sum()}/{size * len(pairs)} rules have no isolated "
            f"violation. {replaceable.sum()}/{size * len(pairs)} rules in "
            f"{np.count_nonzero(replaceable)}/{len(pairs)} plants have a one-rule "
            "replacement that preserves every label."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--replay-splits", action="store_true")
    args = parser.parse_args()
    config, rows = load_results(args.directory)
    for key in REGIMES:
        selected = [row for row in rows if regime(row) == key]
        if not selected:
            continue
        print(f"\n{key} ({len(selected)} paired conditions)")
        print(
            "Method | Exact | Precision | Recall | Clean acc. | Argmax acc. | "
            "Belief acc. | Language eq. | Capped"
        )
        for method in METHODS:
            values = [
                100 * mean(selected, method, metric)
                for metric in (
                    "exact_recovery",
                    "precision",
                    "recall",
                    "clean_accuracy",
                    "argmax_accuracy",
                    "belief_product_accuracy",
                )
            ]
            languages = [row["methods"][method]["language"] for row in selected]
            print(
                " | ".join(
                    [
                        method,
                        *(f"{value:.2f}" for value in values),
                        str(languages.count("equivalent")),
                        str(languages.count("capped")),
                    ]
                )
            )
        for reference in ("support_miner", "hard_gates"):
            for metric in ("exact_recovery", "clean_accuracy", "argmax_accuracy"):
                delta, lo, hi = paired_interval(
                    selected, "soft_gates", reference, metric
                )
                print(
                    f"soft_gates - {reference}, {metric}: "
                    f"{delta:.2%} [{lo:.2%}, {hi:.2%}]"
                )

    print("\nExact recovery counts by noise and size (soft/hard/support)")
    for label_rate, symbol_rate in product(
        config["label_rates"], config["symbol_rates"]
    ):
        counts = []
        for size in config["sizes"]:
            group = [
                row
                for row in rows
                if (row["label_noise"], row["symbol_noise"], row["n_constraints"])
                == (label_rate, symbol_rate, size)
            ]
            counts.append(
                "/".join(
                    str(sum(row["methods"][name]["exact_recovery"] for row in group))
                    for name in ("soft_gates", "hard_gates", "support_miner")
                )
            )
        print(f"{label_rate:.0%} | {symbol_rate:.0%} | " + " | ".join(counts))
    if args.replay_splits:
        replay_identifiability(args.directory, config)


if __name__ == "__main__":
    main()
