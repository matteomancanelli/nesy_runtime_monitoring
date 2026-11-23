"""Spot MTDFA construction for one model: python spot_mtdfa_worker.py spotmt <models.json> <id> <out> [cap]

Winkler et al. built their Spot DFAs with MTDFAs (Duret-Lutz et al. 2025), Spot's
`ltlf2dfa` tool (Spot >= 2.13). This worker runs the released Spot 2.16.3
`ltlf2dfa` with its defaults (auto = compositional translation, minimisation on)
and reads the MTDFA state count from `--mtdfa-stats`. The binary is
data/spot-2.16.3/bin/ltlf2dfa (built from the release tarball, see
third_party/README.md), or $SPOT_LTLF2DFA. Our X is strong next; in Spot's LTLf
syntax plain X is weak and X[!] is strong. The address-space cap applies to the
tool process.
"""

from __future__ import annotations

import json
import os
import re
import resource
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.environ.get(
    "SPOT_LTLF2DFA", os.path.join(REPO, "data", "spot-2.16.3", "bin", "ltlf2dfa")
)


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
        t0 = time.perf_counter()
        p = subprocess.run(
            [BIN, "-F", fh.name, "--mtdfa-stats"],
            capture_output=True,
            text=True,
            preexec_fn=limit,
        )
        dt = time.perf_counter() - t0
    m = re.search(r"states: (\d+)", p.stdout)
    if p.returncode != 0 or not m:
        res = {
            "ok": False,
            "status": "error",
            "rc": p.returncode,
            "tail": (p.stderr or p.stdout)[-300:],
            "compile_s": dt,
        }
    else:
        aps = re.search(r"aps: (\d+)", p.stdout)
        res = {
            "ok": True,
            "compile_s": dt,
            "states": int(m.group(1)),
            "aps": int(aps.group(1)) if aps else None,
        }
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
