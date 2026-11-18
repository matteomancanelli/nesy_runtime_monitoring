"""Verify official NeSyA's automaton on the paper's frozen 17-formula corpus.

Exhaustive transition/acceptance correspondence establishes whole-language
equivalence, rather than accuracy on a finite sample of complete traces.
This extends final-language evidence; it does not benchmark an online API.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/nesya_semantic_corpus"
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be empty")
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_nesya import verify_native_automaton
    from src.monitors.nesya import OfficialNeSyA

    upstream = ROOT / "third_party/nesya"
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=upstream, text=True
    ).strip()
    assert commit == "aa5830e12b81b9a618e52739de6de629afebd10e"
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=upstream, text=True
    ).strip()
    torch.set_num_threads(1)
    snapshot(args.output)
    source_path = ROOT / "results/rq1/rq1_characterization.json"
    corpus = json.loads(source_path.read_text())
    cases = {r["formula_id"]: r for r in corpus["records"]}
    assert len(cases) == 17
    rows = []
    for identity, case in cases.items():
        print(identity, flush=True)
        monitor = OfficialNeSyA.compile(case["formula"])
        count = verify_native_automaton(monitor)
        rows.append(
            {
                "formula_id": identity,
                "formula": case["formula"],
                "final_language_equivalent": True,
                "verified_guard_valuations": count,
                "method": "official_nesya",
                "artifact": monitor.artifact_stats,
                "proof_method": "identity state map; exhaustive guard correspondence; "
                "same initial and accepting states",
            }
        )
    raw = args.output / "semantic.json"
    raw.write_text(json.dumps(rows, indent=2) + "\n")
    manifest = {
        "schema": "nesya_semantic_corpus.v1",
        "formula_count": len(rows),
        "corpus_artifact_id": corpus["artifact_id"],
        "corpus_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "artifact_sha256": {raw.name: hashlib.sha256(raw.read_bytes()).hexdigest()},
        "upstream_commit": commit,
        "limitations": [
            "final-language correspondence; no native online-interface timing claim"
        ],
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
