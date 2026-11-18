"""Fresh float32 sensitivity for the matched official-NeSyA cost comparison."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.q3_nesya import run_worker, save, upstream_snapshot  # noqa: E402
from src.benchmarks.paper_provenance import snapshot  # noqa: E402
from src.benchmarks.q3_contracts import Contract  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/nesya_dtype_sensitivity"
    )
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be empty; retain previous evidence")
    snapshot(args.output)
    upstream_snapshot(args.output)
    workers = args.output / "workers"
    workers.mkdir()
    cpu = min(os.sched_getaffinity(0))
    methods = ("event_stream", "official_nesya", "sparse_dfa")
    rows = []
    for rep in range(args.repetitions):
        order = methods[rep % 3 :] + methods[: rep % 3]
        for delay in (1, 4, 8):
            case = Contract("delayed", delay, 24)
            for method in order:
                row = run_worker(
                    {
                        **case.record(),
                        "method": method,
                        "batch": 16,
                        "repetition": rep,
                        "cpu": cpu,
                        "dtype": "float32",
                    },
                    workers,
                )
                rows.append(row)
                print(f"{case.name} {method} r{rep}: {row['status']}", flush=True)
    save(args.output / "cost.json", rows)
    artifacts = sorted(p for p in args.output.rglob("*") if p.is_file())
    save(
        args.output / "manifest.json",
        {
            "schema": "nesya_dtype_sensitivity.v1",
            "dtype": "float32",
            "device": "cpu",
            "cpu_affinity": [cpu],
            "fresh_worker_repetitions": args.repetitions,
            "reference": "../q3_nesya/manifest.json",
            "reference_manifest_sha256": hashlib.sha256(
                (ROOT / "results/q3_nesya/manifest.json").read_bytes()
            ).hexdigest(),
            "numerical_audit_tolerance": 2e-6,
            "sampling_policy": "same as float64; k8 one timed call per metric "
            "after audit/storage pass, smaller cases warm/adaptive five samples",
            "artifact_sha256": {
                p.relative_to(args.output).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in artifacts
            },
        },
    )


if __name__ == "__main__":
    main()
