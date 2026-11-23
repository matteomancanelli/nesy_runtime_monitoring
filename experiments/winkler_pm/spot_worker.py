"""Spot DFA construction for one model: python spot_worker.py spot <models.json> <id> <out> [cap]

The pipeline is Spot's documented LTLf route:
    ltlfilt --from-ltlf | ltl2tgba -D -C | autfilt --to-finite -D -C --small
Our X is strong next (ltlf2dfa), which Spot writes X[!]; in Spot's LTLf mode a
plain X is weak. The address-space cap applies to the whole pipeline.
"""

from __future__ import annotations

import json
import re
import resource
import subprocess
import sys
import tempfile
import time


def main():
    _, models_path, model_id, out = sys.argv[1:5]
    cap = int(sys.argv[5]) if len(sys.argv) > 5 else None
    model = next(m for m in json.load(open(models_path)) if m["id"] == model_id)
    formula = re.sub(r"\bX\(", "X[!](", model["formula"])

    def limit():
        if cap:
            resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    with tempfile.NamedTemporaryFile("w", suffix=".ltlf") as fh:
        fh.write(formula + "\n")
        fh.flush()
        cmd = (
            f"ltlfilt --from-ltlf -F {fh.name} | ltl2tgba -D -C "
            "| autfilt --to-finite -D -C --small --stats='%s %e %d'"
        )
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, preexec_fn=limit
        )
        dt = time.perf_counter() - t0
    parts = p.stdout.split()
    if p.returncode != 0 or len(parts) != 3:
        res = {
            "ok": False,
            "status": "error",
            "rc": p.returncode,
            "tail": (p.stderr or p.stdout)[-300:],
            "compile_s": dt,
        }
    else:
        res = {
            "ok": True,
            "compile_s": dt,
            "states": int(parts[0]),
            "edges": int(parts[1]),
            "deterministic": parts[2] == "1",
        }
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
