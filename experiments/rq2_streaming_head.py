"""Measure the bounded head on CPU, separately from final-only batch execution.

Each paired default/exact cell runs in a fresh process. Streaming measures
reset + step calls until a definite label + finalization if needed. The isolated
readout measures evaluate() on identical saved undecided pipeline states and
includes its feature encoding. Compilation and trace generation are excluded.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = (
    "nested_next_control",
    "ijcnn_balanced_n4",
    "eventual_next_alias",
    "next_offset_alias",
    "globally_next_alias",
    "until_next_alias",
)
SEEDS = (1103, 2207, 3301, 4409, 5501)
OUTPUT = ROOT / "results/rq2_streaming"


def streaming(monitor, traces):
    from src.monitors.base import Verdict

    processed = 0
    decisions = []
    finals = []
    for trace in traces:
        monitor.reset()
        verdict = Verdict.UNDECIDED
        decision = len(trace)
        for index, cell in enumerate(trace):
            processed += 1
            verdict = monitor.step(cell)
            if verdict is not Verdict.UNDECIDED:
                decision = index
                break
        if verdict is Verdict.UNDECIDED:
            verdict = monitor.final_verdict()
        decisions.append(decision)
        finals.append(verdict.name)
    return processed, decisions, finals


def measure(call, minimum=0.03, blocks=7):
    for _ in range(2):
        call()
    inner = 1
    while True:
        start = time.perf_counter()
        for _ in range(inner):
            call()
        elapsed = time.perf_counter() - start
        if elapsed >= minimum or inner >= 1024:
            break
        inner = min(1024, inner * max(2, int(minimum / max(elapsed, 1e-9))))
    samples = []
    for _ in range(blocks):
        start = time.perf_counter()
        for _ in range(inner):
            call()
        samples.append((time.perf_counter() - start) / inner)
    return samples, inner


def worker(identity, repetition, profile):
    import numpy as np
    import torch

    from src.benchmarks.rq1 import RQ1_CORPUS
    from src.monitors.base import Verdict
    from src.monitors.rulerunner.bounded_cilp import BoundedEventRuleRunnerMonitor
    from src.monitors.symbolic_dfa import SymbolicDFAMonitor

    torch.set_num_threads(10)
    torch.set_num_interop_threads(10)
    case = next(c.benchmark for c in RQ1_CORPUS if c.benchmark.formula_id == identity)
    rng = np.random.default_rng(SEEDS[repetition])
    bits = rng.integers(0, 2, size=(16, 32, len(case.atoms)), dtype=np.int8)
    if profile == "all_true":
        bits.fill(1)
    traces = [
        [dict(zip(case.atoms, map(bool, cell), strict=True)) for cell in trace]
        for trace in bits
    ]
    monitors = {
        mode: BoundedEventRuleRunnerMonitor.compile(
            case.formula, certificate="cached", exact_online=mode == "exact"
        )
        for mode in ("default", "exact")
    }
    oracle = SymbolicDFAMonitor.compile(case.formula)
    _, canonical, finals = streaming(oracle, traces)
    saved = []
    default = monitors["default"]
    head = monitors["exact"].extrapolation
    for trace in traces:
        default.reset()
        oracle.reset()
        for cell in trace:
            expected = oracle.step(cell)
            observed = default.step(cell)
            if observed is Verdict.UNDECIDED:
                state = {
                    "history": default._history.clone(),
                    "fill": default._fill,
                    "original_seen": default._seen_input,
                    "skeleton": default.skeleton.label_state(head.literal_names),
                }
                assert head.evaluate(**state) is expected
                saved.append(state)
            else:
                assert observed is expected
                break

    def readout():
        for state in saved:
            head.evaluate(**state)

    readout_samples, readout_inner = measure(readout)
    rows = []
    for mode in ("default", "exact") if repetition % 2 == 0 else ("exact", "default"):
        monitor = monitors[mode]
        processed, decisions, observed_finals = streaming(monitor, traces)
        assert observed_finals == finals
        assert all(d >= c for d, c in zip(decisions, canonical, strict=True))
        if mode == "exact":
            assert decisions == canonical
        samples, inner = measure(lambda: streaming(monitor, traces))
        rows.append(
            {
                "schema_version": "rq2_streaming.v1",
                "formula_id": identity,
                "profile": profile,
                "mode": mode,
                "repetition": repetition,
                "trace_seed": SEEDS[repetition],
                "trace_length": 32,
                "traces": 16,
                "offered_cells": 512,
                "processed_cells": processed,
                "decision_indices_json": json.dumps(decisions),
                "canonical_indices_json": json.dumps(canonical),
                "duration_s_per_trace": float(np.median(samples)) / 16,
                "timing_samples_s_per_16_traces_json": json.dumps(samples),
                "inner_iterations": inner,
                "readout_states": len(saved),
                "readout_s_per_state": float(np.median(readout_samples)) / len(saved),
                "readout_samples_s_json": json.dumps(readout_samples),
                "readout_inner_iterations": readout_inner,
                "torch_threads": torch.get_num_threads(),
                "torch_interop_threads": torch.get_num_interop_threads(),
            }
        )
    print(json.dumps(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--worker", nargs=3, metavar=("FORMULA", "REPETITION", "PROFILE")
    )
    args = parser.parse_args()
    if args.worker:
        worker(args.worker[0], int(args.worker[1]), args.worker[2])
        return
    from src.benchmarks.paper_provenance import snapshot

    provenance = snapshot(OUTPUT)
    rows = []
    for identity, profile in [(case, "random") for case in CASES] + [
        ("globally_next_alias", "all_true")
    ]:
        for repetition in range(5):
            print(f"Streaming CPU: {identity}/{profile}/r{repetition}", flush=True)
            result = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    identity,
                    str(repetition),
                    profile,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            rows.extend(json.loads(result.stdout))
    with (OUTPUT / "streaming.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "schema_version": "rq2_streaming.v1",
        "rows": len(rows),
        "provenance": provenance,
        "device": "cpu",
        "protocol": {
            "length": 32,
            "traces": 16,
            "repetitions": 5,
            "blocks": 7,
            "minimum_timed_s": 0.03,
            "torch_threads": 10,
            "torch_interop_threads": 10,
            "streaming_boundary": "reset + step until decision + END if needed",
            "readout_boundary": "evaluate on saved states, including encoding",
            "readout_compilation_and_state_capture_timed": False,
        },
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
