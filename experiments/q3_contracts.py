"""Extend Q3 on four synthetic sensor contracts; preserve earlier checkpoints."""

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
    parser.add_argument("--output", type=Path, default=ROOT / "results/q3_contracts")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty; preserve previous evidence")
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_contracts import (
        SEEDS,
        admission_catalogue,
        audit_contract,
        calibrated_teacher,
        contract_grid,
        learning_contract,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    snapshot(args.output)
    hashes = {}

    def save(name, value):
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()

    teacher = calibrated_teacher()
    save("teacher", teacher)
    save("admission", admission_catalogue())
    for contract in contract_grid():
        print(f"Audit {contract.name}", flush=True)
        save(f"audit_{contract.name}", audit_contract(contract, teacher))
        save(
            f"learning_{contract.name}",
            learning_contract(
                contract,
                teacher,
                paired_sparse=contract.delay == 2 and contract.length == 8,
            ),
        )
    save(
        "manifest",
        {
            "schema": "q3_contracts.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": "cpu",
            "dtype": "float64",
            "seeds": list(SEEDS),
            "grid": [c.record() for c in contract_grid()],
            "steps": 240,
            "train_traces": 2048,
            "test_traces": 4096,
            "optimizer": "Adam",
            "learning_rate": 0.015,
            "batch_size": 512,
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "artifact_sha256": dict(hashes),
            "limitations": [
                "synthetic conditional-independent input law, not real sensors",
                "restricted contracts, no specification learning",
                "all grid cells audited against sparse DFA and time-order ROBDD",
                "training parity checked only at delay 2 / length 8 per family",
                "no NeSyA or CUDA execution; no circuit performance ranking",
                "forward storage excludes full autograd, static artifacts and input",
            ],
        },
    )


if __name__ == "__main__":
    main()
