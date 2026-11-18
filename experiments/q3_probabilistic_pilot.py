"""Run the scoped CPU capability pilots; preserve existing paper artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/q3_probabilistic_pilot"
    )
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=("audit", "confidence", "scaling", "learning"),
        default=["audit", "confidence", "scaling", "learning"],
    )
    args = parser.parse_args()
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_probabilistic import (
        confidence_pilot,
        learning_pilot,
        probability_audit,
        scaling_pilot,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot(args.output)
    runners = {
        "audit": probability_audit,
        "confidence": confidence_pilot,
        "scaling": scaling_pilot,
        "learning": learning_pilot,
    }
    for panel in args.panels:
        print(f"Running {panel} CPU pilot", flush=True)
        result = runners[panel]()
        (args.output / f"{panel}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved {panel}.json", flush=True)
    manifest = {
        "schema": "q3_probabilistic_pilot.v1",
        "artifact_kind": "synthetic_cpu_pilot",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "panels": args.panels,
        "device": "cpu",
        "cuda_available": torch.cuda.is_available(),
        "torch_threads": 1,
        "torch_interop_threads": 1,
        "artifact_sha256": {
            f"{panel}.json": hashlib.sha256(
                (args.output / f"{panel}.json").read_bytes()
            ).hexdigest()
            for panel in args.panels
        },
        "limitations": [
            "independent Bernoulli atom-time model",
            "conservative F/G read-once event fragment",
            "within-process timings; not final performance evidence",
            "saved autograd storage is not total or peak training memory",
            "offline circuit control is not a general PC package",
            "local DeepDFA implementation; not NeSyA",
            "synthetic logistic channels; no real-data perception",
            "no CUDA experiment",
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
