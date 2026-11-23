"""Cross-check our ∂LTLf product reimplementation against the released evaluator.

    python -m experiments.fuzzy_exact.upstream_check --output results/fuzzy_exact

Writes upstream_crosscheck.json: per formula, the max |ours - upstream| over
random inputs at lengths 1, 2, 3, 7 and 20, or the upstream error message.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from experiments.fuzzy_exact import formulas as F
from experiments.fuzzy_exact.semantics import fuzzy_values, node_atoms, parse

LENGTHS = (1, 2, 3, 7, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch", type=int, default=64)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    gen = torch.Generator().manual_seed(1234)
    items = F.corpus() + F.q3() + F.dltlf_templates() + F.dltlf_benchmark()
    items += F.mined_constraints()[::20]
    job, ours = {}, {}
    for it in items:
        root = parse(it.formula)
        atoms = node_atoms(root) or ["dummy"]
        for L in LENGTHS:
            x = torch.rand(args.batch, L, len(atoms), generator=gen)
            key = f"{it.set}|{it.id}|{L}"
            job[key] = (it.formula, atoms, x)
            vals = {a: x[:, :, i] for i, a in enumerate(atoms)}
            ours[key] = fuzzy_values(root, vals, L)[:, 0]
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = Path(tmp, "in.pt"), Path(tmp, "out.pt")
        torch.save(job, inp)
        subprocess.run(
            [
                sys.executable,
                "-I",
                str(Path(__file__).with_name("upstream_worker.py")),
                str(F.UPSTREAM),
                str(inp),
                str(outp),
            ],
            check=True,
        )
        theirs = torch.load(outp)
    per_formula: dict[str, dict] = {}
    for key, ref in theirs.items():
        s, fid, L = key.rsplit("|", 2)
        rec = per_formula.setdefault(
            f"{s}|{fid}", {"formula": job[key][0], "max_abs_diff": 0.0, "errors": []}
        )
        if isinstance(ref, str):
            rec["errors"].append(f"L={L}: {ref}")
        else:
            rec["max_abs_diff"] = max(
                rec["max_abs_diff"], (ref - ours[key]).abs().max().item()
            )
    compared = [r for r in per_formula.values() if not r["errors"]]
    summary = {
        "n_formulas": len(per_formula),
        "n_compared": len(compared),
        "n_upstream_errors": len(per_formula) - len(compared),
        "max_abs_diff": max(r["max_abs_diff"] for r in compared),
        "lengths": LENGTHS,
        "batch": args.batch,
        "upstream_commit": subprocess.run(
            ["git", "-C", str(F.UPSTREAM), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
    }
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "upstream_crosscheck.json").write_text(
        json.dumps({"summary": summary, "formulas": per_formula}, indent=1)
    )
    print(json.dumps(summary, indent=1))
    for k, r in per_formula.items():
        if r["errors"]:
            print("upstream error:", k, r["errors"][0][:120])


if __name__ == "__main__":
    main()
