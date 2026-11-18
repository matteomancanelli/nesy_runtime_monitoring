"""Replay the shared-register counterexample in both numerical CILP encodings."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def encode(state):
    values = asdict(state)
    return {
        k: sorted(v)
        if isinstance(v, frozenset)
        else v.name
        if k == "decided" and v is not None
        else v
        for k, v in values.items()
    }


def render():
    from src.monitors.base import Verdict
    from src.monitors.rulerunner.cilp import CILPRunner
    from src.monitors.rulerunner.structured import StructuredCILPRunner
    from src.monitors.symbolic_dfa import SymbolicDFAMonitor

    traces = {"A": [{"a": True}, {}, {"b": True}], "B": [{}, {"a": True}, {"b": True}]}
    result = {"formula": "F (a & X b)", "traces": traces, "encodings": {}}
    for cls in [CILPRunner, StructuredCILPRunner]:
        runs = {}
        for name, trace in traces.items():
            net = cls.from_formula(result["formula"])
            snapshots = []
            for cell in trace:
                net.step(cell)
                snapshots.append(encode(net.label_state()))
            oracle = SymbolicDFAMonitor.compile(result["formula"]).run(trace)
            assert net.final_verdict() is Verdict.SATISFY
            assert oracle is (Verdict.VIOLATE if name == "A" else Verdict.SATISFY)
            runs[name] = {
                "states": snapshots,
                "network_final": net.final_verdict().name,
                "canonical_final": oracle.name,
            }
        assert runs["A"]["states"][1]["active"] == runs["B"]["states"][1]["active"]
        assert runs["A"]["states"][2] == runs["B"]["states"][2]
        result["encodings"][cls.__name__] = runs
    result["source_sha256"] = {
        p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
        for p in [
            "src/monitors/rulerunner/cilp.py",
            "src/monitors/rulerunner/structured.py",
            "src/monitors/rulerunner/rules.py",
        ]
    }
    return json.dumps(result, indent=2) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = render()
    target = ROOT / "results/paper_cpu/cilp_witness.json"
    if args.check:
        assert target.read_text() == content, "Stale numerical witness"
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    print(
        "Checked numerical CILP witness"
        if args.check
        else "Generated numerical CILP witness"
    )


if __name__ == "__main__":
    main()
