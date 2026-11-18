"""Check the separate float32 audit and emit its appendix table."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.summarize_q3_nesya import cost_summary  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=ROOT / "results/nesya_dtype_sensitivity"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text())
    for name, expected in manifest["artifact_sha256"].items():
        assert hashlib.sha256((args.data / name).read_bytes()).hexdigest() == expected
    assert hashlib.sha256(
        (ROOT / "results/q3_nesya/manifest.json").read_bytes()
    ).hexdigest() == manifest["reference_manifest_sha256"]
    cost = json.loads((args.data / "cost.json").read_text())
    assert len(cost) == 9 * manifest["fresh_worker_repetitions"]
    assert len({(r["name"], r["method"], r["repetition"]) for r in cost}) == len(cost)
    assert all(r["dtype"] == "float32" and r["status"] == "ok" for r in cost)
    assert all(
        r["max_probability_error"] < 2e-6 and r["max_input_gradient_error"] < 2e-6
        for r in cost
    )
    summary = cost_summary(cost)
    rows = []
    labels = {
        "event_stream": "Event stream",
        "official_nesya": "NeSyA",
        "sparse_dfa": "Sparse DFA",
    }
    for row in summary:
        fields = [str(row["delay"]), labels[row["method"]]]
        for key, scale in (
            ("forward_s", 1000),
            ("forward_backward_s", 1000),
            ("autograd_saved_storage_bytes", 1 / 1048576),
        ):
            fields.append(f"{row[key] * scale:.3f}")
        rows.append(" & ".join(fields) + r" \\")
    body = "\n".join(rows) + "\n"
    table = ROOT / "latex/generated/q3_nesya_float32_rows.tex"
    if args.check:
        assert table.read_text() == body
    else:
        table.write_text(body)
        (args.data / "cost_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
    print(
        json.dumps(
            {
                "successful_workers": len(cost),
                "max_probability_error": max(r["max_probability_error"] for r in cost),
                "max_input_gradient_error": max(
                    r["max_input_gradient_error"] for r in cost
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
