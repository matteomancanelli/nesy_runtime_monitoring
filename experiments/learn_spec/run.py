"""Run the WS-D H7 suite with a fresh output directory for each run."""

import argparse
import json
import platform
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import scipy
import torch

from experiments.learn_spec.data import (
    AMBIGUOUS_CONFIDENCE,
    SPLITS,
    Corruption,
    build_plant,
    sample_split,
)
from experiments.learn_spec.learn import (
    GATE_THRESHOLDS,
    PENALTIES,
    SUPPORT_THRESHOLDS,
    learn_gates,
    mine_support,
    probability,
    verify_gradient,
)
from experiments.learn_spec.modules import Library, compare_languages, crisp_network
from src.monitors.base import Verdict

SPLIT_SIZES = (800, 200, 1_000)


def metrics(library, fit, target, labels, clean, hard, belief, language_cache):
    selected = tuple(fit["selected"])
    true_positives = len(set(selected) & set(target))
    clean_prediction = clean[:, selected].all(axis=1)
    clean_accuracy = float((clean_prediction == labels).mean())
    if selected not in language_cache:
        language_cache[selected] = (
            compare_languages(library, selected, target)
            if clean_accuracy == 1
            else "different"
        )
    return {
        **fit,
        "n_selected": len(selected),
        "exact_recovery": selected == target,
        "precision": true_positives / len(selected) if selected else 0.0,
        "recall": true_positives / len(target),
        "language": language_cache[selected],
        "clean_accuracy": clean_accuracy,
        "argmax_accuracy": float((hard[:, selected].all(axis=1) == labels).mean()),
        "belief_product_accuracy": float(
            ((probability(belief, selected) >= 0.5) == labels).mean()
        ),
    }


def write_record(stream, record):
    print(json.dumps(record, sort_keys=True), file=stream, flush=True)


def audit_extraction(library, selected, split, clean_features):
    formulas = [library.modules[i].formula for i in selected]
    monitor = crisp_network(formulas)
    observations = [
        [{library.activities[event]: True} for event in row if event >= 0]
        for row in split.events[:16]
    ]
    expected = clean_features[:16, selected].all(axis=1)
    verdicts = monitor.batch_run(observations)
    if not np.array_equal(expected, [v is Verdict.SATISFY for v in verdicts]):
        raise RuntimeError(
            f"Extracted network disagrees with {library.formula(selected)}"
        )
    return len(observations)


def run_plant(library, seed, target, splits, args, results):
    train, validation, test = [splits[key] for key in SPLITS]
    clean_train, clean_validation, clean_test = [
        library.crisp(split.events) for split in (train, validation, test)
    ]
    corruption = [
        Corruption(splits[key], len(library.activities), [337821, seed, len(target), i])
        for i, key in enumerate(SPLITS)
    ]
    language_cache = {}
    checked = {}
    for symbol_rate in args.symbol_rates:
        symbol_start = time.perf_counter()
        hard_features, beliefs, symbol_stats = [], [], {}
        for key, channel, clean in zip(
            SPLITS, corruption, (clean_train, clean_validation, clean_test), strict=True
        ):
            events, probabilities, symbol_stats[key] = channel.noisy_events(symbol_rate)
            hard_features.append(clean if symbol_rate == 0 else library.crisp(events))
            belief = (
                clean
                if symbol_rate == 0
                else library.belief(probabilities, events >= 0)
            )
            beliefs.append(belief.clip(0, 1))
        for label_rate in args.label_rates:
            label_start = time.perf_counter()
            train_labels, validation_labels = [
                c.noisy_labels(label_rate) for c in corruption[:2]
            ]
            strict, support = mine_support(
                hard_features[0], train_labels, hard_features[1], validation_labels
            )
            _, oracle = mine_support(
                clean_train, train_labels, clean_validation, validation_labels
            )
            hard = learn_gates(
                hard_features[0], train_labels, hard_features[1], validation_labels
            )
            soft = (
                hard
                if symbol_rate == 0
                else learn_gates(
                    beliefs[0], train_labels, beliefs[1], validation_labels
                )
            )
            for fit in (soft, hard):
                selected = tuple(fit["selected"])
                if selected not in checked:
                    checked[selected] = audit_extraction(
                        library, selected, test, clean_test
                    )
            methods = {
                "strict_miner": strict,
                "support_miner": support,
                "oracle_support_miner": oracle,
                "hard_gates": hard,
                "soft_gates": soft,
            }
            write_record(
                results,
                {
                    "seed": seed,
                    "n_constraints": len(target),
                    "label_noise": label_rate,
                    "symbol_noise": symbol_rate,
                    "realized_train_label_error": float(
                        (train_labels != train.labels).mean()
                    ),
                    "realized_validation_label_error": float(
                        (validation_labels != validation.labels).mean()
                    ),
                    "symbol_stats": symbol_stats,
                    "fit_and_audit_seconds": time.perf_counter() - label_start,
                    "methods": {
                        name: metrics(
                            library,
                            fit,
                            target,
                            test.labels,
                            clean_test,
                            hard_features[2],
                            beliefs[2],
                            language_cache,
                        )
                        for name, fit in methods.items()
                    },
                },
            )
        print(
            f"seed={seed} n={len(target)} symbol={symbol_rate:.2f} "
            f"{time.perf_counter() - symbol_start:.2f}s",
            flush=True,
        )
    return {
        "extracted_conjunctions": len(checked),
        "crisp_checks": sum(checked.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--sizes", type=int, nargs="+", choices=(4, 8, 16), default=[4, 8, 16]
    )
    parser.add_argument("--label-rates", type=float, nargs="+", default=[0, 0.10, 0.20])
    parser.add_argument(
        "--symbol-rates", type=float, nargs="+", default=[0, 0.05, 0.10, 0.20]
    )
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Use at least one seed.")
    for values in (args.sizes, args.label_rates, args.symbol_rates):
        if len(set(values)) != len(values):
            parser.error("Grid values must be distinct.")
    if not all(0 <= rate <= 0.3 for rate in args.label_rates):
        parser.error("Label noise must fall in [0, 0.3].")
    if not all(0 <= rate <= 1 - AMBIGUOUS_CONFIDENCE for rate in args.symbol_rates):
        parser.error("Symbol noise exceeds the ambiguous-cell top-symbol error rate.")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    library = Library([f"t{i}" for i in range(6)])
    verification = library.verify()
    verify_gradient()
    verification["gradient_check"] = "passed"
    config = {
        "seeds": list(range(args.seeds)),
        "sizes": args.sizes,
        "label_rates": args.label_rates,
        "symbol_rates": args.symbol_rates,
        "split_sizes": dict(zip(SPLITS, SPLIT_SIZES, strict=True)),
        "ambiguous_confidence": AMBIGUOUS_CONFIDENCE,
        "penalties": PENALTIES,
        "gate_thresholds": GATE_THRESHOLDS,
        "support_thresholds": SUPPORT_THRESHOLDS,
        "activities": library.activities,
        "candidate_raw_count": len(library.index),
        "candidate_count": len(library.modules),
        "max_local_states": library.accepting.shape[1],
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    candidates = [
        {
            "id": i,
            "template": mod.name,
            "formula": mod.formula,
            "aliases": library.aliases[i],
        }
        for i, mod in enumerate(library.modules)
    ]
    (args.out / "candidates.json").write_text(json.dumps(candidates, indent=2) + "\n")
    with ExitStack() as stack:
        plants = stack.enter_context((args.out / "plants.jsonl").open("w"))
        results = stack.enter_context((args.out / "results.jsonl").open("w"))
        verification["plant_audits"] = []
        for seed in range(args.seeds):
            proposals, planted, screening, attempts, mined = build_plant(
                library, seed, max(args.sizes)
            )
            for n in args.sizes:
                target = tuple(sorted(planted[:n]))
                splits = {
                    split: sample_split(library, proposals, target, size)
                    for split, size in zip(SPLITS, SPLIT_SIZES, strict=True)
                }
                write_record(
                    plants,
                    {
                        "seed": seed,
                        "n_constraints": n,
                        "candidate_ids": target,
                        "formula": library.formula(target),
                        "pilot_plant_attempts": attempts,
                        "pilot_mined_candidates": mined,
                        "screening": {
                            **screening[n],
                            "single_violation_counts": dict(
                                zip(
                                    planted[:n],
                                    screening[n]["single_violation_counts"],
                                    strict=True,
                                )
                            ),
                        },
                        "splits": {
                            key: value.description for key, value in splits.items()
                        },
                    },
                )
                audits = run_plant(library, seed, target, splits, args, results)
                verification["plant_audits"].append({"seed": seed, "size": n, **audits})
    verification["wall_seconds"] = time.perf_counter() - start
    (args.out / "verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )
    print(f"Completed in {verification['wall_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
