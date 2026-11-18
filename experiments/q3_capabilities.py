"""Complete scoped Q3 evidence without overwriting earlier evidence checkpoints."""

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
    parser.add_argument("--output", type=Path, default=ROOT / "results/q3_capabilities")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty; preserve previous evidence")
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_capabilities import (
        confidence_experiment,
        dependency_audit,
        learning_experiment,
        retention_experiment,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    snapshot(args.output)
    hashes = {}
    for name, run in (
        ("dependency_audit", dependency_audit),
        ("confidence", confidence_experiment),
        ("learning", learning_experiment),
        ("retention", retention_experiment),
    ):
        print(f"Running {name}", flush=True)
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"Saved {path.name}", flush=True)
    manifest = {
        "schema": "q3_capabilities.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "synthetic_cpu_capability_evidence",
        "device": "cpu",
        "dtype": "float64",
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "cuda_available": torch.cuda.is_available(),
        "artifact_sha256": hashes,
        "limitations": [
            "independent Bernoulli atom/time law required; mismatch stress is labelled",
            "restricted event/contract fragment, not general probabilistic LTLf",
            "sequence-only synthetic sensor learning, no real-data application",
            "local sparse DFA and ROBDD correctness controls, original NeSyA not run",
            "forward state and saved graph storage are separate from peak RAM",
            "no CUDA or broad circuit speed comparison",
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
