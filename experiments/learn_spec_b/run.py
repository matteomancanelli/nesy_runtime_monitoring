"""Run H7b and write raw records to a fresh output directory."""

import argparse
import json
import multiprocessing
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path

import numpy as np
import scipy
import torch
from scipy.stats import rankdata

from experiments.learn_spec.data import (
    AMBIGUOUS_CONFIDENCE,
    SPLITS,
    Corruption,
    build_plant,
    sample_split,
)
from experiments.learn_spec.learn import (
    GATE_THRESHOLDS,
    mine_support,
    probability,
    verify_gradient,
)
from experiments.learn_spec.modules import Library
from experiments.learn_spec.run import (
    SPLIT_SIZES,
    audit_extraction,
    metrics,
    write_record,
)
from experiments.learn_spec_b.learn import (
    OPTIMIZER,
    PENALTY_ORDER,
    fit_gates,
    fit_soft_symbolic,
    fit_symbolic,
    verify_objectives,
)
from experiments.learn_spec_b.perceptor import (
    AMBIGUITY_THRESHOLD,
    CONFIDENCE_BINS,
    STRENGTHS,
    perceive,
)

H7_CHANNELS = {"clean": 0.0, "fixed_05": 0.05, "fixed_10": 0.10, "fixed_20": 0.20}
CHANNELS = (*H7_CHANNELS, *STRENGTHS)
SIZES = (4, 8, 16)
LABEL_RATES = (0.0, 0.10, 0.20)


def clocked_fit(function, *args):
    start = time.perf_counter()
    return {**function(*args), "fit_seconds": time.perf_counter() - start}


def test_metrics(library, fit, target, labels, clean, hard, belief, language_cache):
    scores = probability(belief, fit["selected"])
    ranks = rankdata(scores)
    positives = int(labels.sum())
    auc = (ranks[labels].sum() - positives * (positives + 1) / 2) / (
        positives * (len(labels) - positives)
    )
    return {
        **metrics(library, fit, target, labels, clean, hard, belief, language_cache),
        "belief_product_auc": float(auc),
    }


def run_plant(library, seed, target, splits, args):
    clean = [library.crisp(split.events) for split in splits]
    channels = [
        Corruption(split, len(library.activities), [337821, seed, len(target), index])
        for index, split in enumerate(splits)
    ]
    language_cache, checked = {}, {}
    rows, observation_records = [], []
    for channel in args.channels:
        if channel in H7_CHANNELS:
            prior = None
            observations = [c.noisy_events(H7_CHANNELS[channel]) for c in channels]
        else:
            observations, prior = perceive(
                splits, len(library.activities), channel, seed, len(target)
            )
        observation_records.append(
            {
                "seed": seed,
                "n_constraints": len(target),
                "channel": channel,
                "activity_prior": prior,
                "splits": dict(
                    zip(SPLITS, [item[2] for item in observations], strict=True)
                ),
            }
        )
        hard, soft = clean, clean
        if channel != "clean":
            hard = [library.crisp(events) for events, _, _ in observations]
            soft = [
                library.belief(probabilities, events >= 0).clip(0, 1)
                for events, probabilities, _ in observations
            ]
        for label_rate in args.label_rates:
            labels = [c.noisy_labels(label_rate) for c in channels[:2]]
            hard_inputs = (hard[0], labels[0], hard[1], labels[1])
            soft_inputs = (soft[0], labels[0], soft[1], labels[1])
            _, miner = mine_support(*hard_inputs)
            symbolic = clocked_fit(fit_symbolic, *hard_inputs)
            hard_gates = clocked_fit(fit_gates, *hard_inputs, args.optimizer)
            methods = {
                "support_miner": miner,
                "symbolic": symbolic,
                "hard_gates": hard_gates,
                "soft_gates": (
                    {**hard_gates, "fit_seconds": 0, "shared_hard_fit": True}
                    if channel == "clean"
                    else clocked_fit(fit_gates, *soft_inputs, args.optimizer)
                ),
            }
            if channel in STRENGTHS:
                methods["soft_symbolic"] = clocked_fit(
                    fit_soft_symbolic, *soft_inputs, symbolic["selected"]
                )
            for name, fit in methods.items():
                if name == "support_miner":
                    continue
                selected = tuple(fit["selected"])
                if selected not in checked:
                    checked[selected] = audit_extraction(
                        library, selected, splits[2], clean[2]
                    )
            rows.append(
                {
                    "seed": seed,
                    "n_constraints": len(target),
                    "channel": channel,
                    "label_noise": label_rate,
                    "realized_train_label_error": float(
                        (labels[0] != splits[0].labels).mean()
                    ),
                    "realized_validation_label_error": float(
                        (labels[1] != splits[1].labels).mean()
                    ),
                    "methods": {
                        name: test_metrics(
                            library,
                            fit,
                            target,
                            splits[2].labels,
                            clean[2],
                            hard[2],
                            soft[2],
                            language_cache,
                        )
                        for name, fit in methods.items()
                    },
                }
            )
    audits = {"conjunctions": len(checked), "crisp_checks": sum(checked.values())}
    return rows, observation_records, audits


def run_workflow(seed, activities, args):
    torch.set_num_threads(1)
    library = Library(activities)
    proposals, planted, screening, attempts, mined = build_plant(
        library, seed, max(SIZES)
    )
    plants, rows, observations, audits = [], [], [], []
    # Replay the earlier splits even when a pilot requests only one plant size.
    for size in SIZES:
        target = tuple(sorted(planted[:size]))
        splits = tuple(
            sample_split(library, proposals, target, count) for count in SPLIT_SIZES
        )
        if size not in args.sizes:
            continue
        plants.append(
            {
                "seed": seed,
                "n_constraints": size,
                "candidate_ids": target,
                "formula": library.formula(target),
                "pilot_plant_attempts": attempts,
                "pilot_mined_candidates": mined,
                "screening": {
                    **screening[size],
                    "single_violation_counts": dict(
                        zip(
                            planted[:size],
                            screening[size]["single_violation_counts"],
                            strict=True,
                        )
                    ),
                },
                "splits": {
                    key: value.description
                    for key, value in zip(SPLITS, splits, strict=True)
                },
            }
        )
        new_rows, new_observations, plant_audit = run_plant(
            library, seed, target, splits, args
        )
        rows.extend(new_rows)
        observations.extend(new_observations)
        audits.append({"seed": seed, "n_constraints": size, **plant_audit})
    return plants, rows, observations, audits


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    parser.add_argument(
        "--label-rates", type=float, nargs="+", choices=LABEL_RATES, default=LABEL_RATES
    )
    parser.add_argument("--channels", nargs="+", choices=CHANNELS, default=CHANNELS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--skip-library-audit", action="store_true")
    parser.add_argument("--maxiter", type=int, default=OPTIMIZER["maxiter"])
    parser.add_argument("--gtol", type=float, default=OPTIMIZER["gtol"])
    args = parser.parse_args()
    for values in (args.seeds, args.sizes, args.label_rates, args.channels):
        if len(set(values)) != len(values):
            parser.error("Grid values must be distinct.")
    if min(args.seeds) < 0 or args.jobs < 1 or args.maxiter < 1 or args.gtol <= 0:
        parser.error("Use nonnegative seeds and positive jobs, maxiter and gtol.")
    args.optimizer = {**OPTIMIZER, "maxiter": args.maxiter, "gtol": args.gtol}
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    start = time.perf_counter()
    library = Library([f"t{i}" for i in range(6)])
    verify_gradient()
    verify_objectives()
    verification = {"objectives": "passed", "gradient": "passed", "plant_audits": []}
    if not args.skip_library_audit:
        verification.update(library.verify())
    config = {
        "seeds": args.seeds,
        "sizes": args.sizes,
        "label_rates": args.label_rates,
        "channels": args.channels,
        "jobs": args.jobs,
        "split_sizes": dict(zip(SPLITS, SPLIT_SIZES, strict=True)),
        "h7_symbol_rates": H7_CHANNELS,
        "h7_ambiguous_confidence": AMBIGUOUS_CONFIDENCE,
        "gaussian_strengths": STRENGTHS,
        "ambiguity_threshold": AMBIGUITY_THRESHOLD,
        "confidence_bins": CONFIDENCE_BINS.tolist(),
        "penalties": PENALTY_ORDER,
        "gate_thresholds": GATE_THRESHOLDS,
        "optimizer": args.optimizer,
        "candidate_raw_count": len(library.index),
        "candidate_count": len(library.modules),
        "activities": library.activities,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
    }
    save_json(args.out / "config.json", config)
    save_json(
        args.out / "candidates.json",
        [
            {
                "id": i,
                "template": mod.name,
                "formula": mod.formula,
                "aliases": library.aliases[i],
            }
            for i, mod in enumerate(library.modules)
        ],
    )
    with ExitStack() as stack:
        streams = [
            stack.enter_context((args.out / name).open("w"))
            for name in ("plants.jsonl", "results.jsonl", "observations.jsonl")
        ]
        process = partial(run_workflow, activities=library.activities, args=args)
        if args.jobs == 1:
            workflows = map(process, args.seeds)
        else:
            pool = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=args.jobs,
                    mp_context=multiprocessing.get_context("fork"),
                )
            )
            workflows = pool.map(process, args.seeds)
        for seed, (plants, rows, observations, audits) in zip(
            args.seeds, workflows, strict=True
        ):
            for stream, records in zip(
                streams, (plants, rows, observations), strict=True
            ):
                for record in records:
                    write_record(stream, record)
            verification["plant_audits"].extend(audits)
            print(f"Completed workflow {seed} with {len(rows)} conditions", flush=True)
    verification["wall_seconds"] = time.perf_counter() - start
    save_json(args.out / "verification.json", verification)
    print(f"Completed in {verification['wall_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
