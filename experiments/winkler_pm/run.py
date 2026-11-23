"""Driver for the Winkler PM rebuild: pilot workers unchanged, plus Spot.

    python experiments/winkler_pm/run.py <models.json> <outdir> [kind,kind,...]

Workers ``root``, ``mona``, ``lydia`` and ``agg`` are experiments/declare_pilot/
measure.py with the pilot's caps. ``spot`` is spot_worker.py (LTLf -> LTL with
``alive`` -> ltl2tgba -D -> autfilt --to-finite, determinised and minimised),
capped like Lydia: 180 s and 2.5 GB. ``spotmt`` is spot_mtdfa_worker.py (Spot
2.16.3 ``ltlf2dfa``, the MTDFA backend Winkler et al. used), same caps; it is run
as a separate column (third argument ``spotmt``). Winkler et al. used a 180 s timeout per
formula/trace pair. Unlike the pilot, models are independent logs, so there is no
skip-after-two-failures rule. Writes <outdir>/results.jsonl.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PILOT = os.path.join(REPO, "experiments", "declare_pilot", "measure.py")
SPOT = os.path.join(HERE, "spot_worker.py")
SPOT_MTDFA = os.path.join(HERE, "spot_mtdfa_worker.py")
LIMITS = {
    "root": (600, None),
    "mona": (180, 2_500_000_000),
    "lydia": (180, 2_500_000_000),
    "spot": (180, 2_500_000_000),
    "spotmt": (180, 2_500_000_000),
    "agg": (200, None),
}


def run(kind, models, mid, outdir):
    out = os.path.join(outdir, f"{mid}.{kind}.json")
    timeout, cap = LIMITS[kind]
    script = {"spot": SPOT, "spotmt": SPOT_MTDFA}.get(kind, PILOT)
    cmd = [sys.executable, script, kind, models, mid, out] + ([str(cap)] if cap else [])
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=REPO
        )
        wall = time.perf_counter() - t0
        if p.returncode == 0 and os.path.exists(out):
            res = json.load(open(out))
        else:
            res = {
                "ok": False,
                "status": "error",
                "rc": p.returncode,
                "tail": (p.stderr or p.stdout)[-400:],
            }
    except subprocess.TimeoutExpired:
        wall = time.perf_counter() - t0
        res = {"ok": False, "status": "timeout"}
    res["wall_s"] = wall
    return res


def main():
    models_path, outdir = sys.argv[1], sys.argv[2]
    kinds = (
        sys.argv[3].split(",")
        if len(sys.argv) > 3
        else ["root", "mona", "lydia", "spot", "agg"]
    )
    os.makedirs(outdir, exist_ok=False)
    models = json.load(open(models_path))
    with open(os.path.join(outdir, "results.jsonl"), "w") as fh:
        for m in models:
            for kind in kinds:
                res = run(kind, models_path, m["id"], outdir)
                bits = res.pop("bits", None)
                if bits is not None:
                    json.dump(
                        bits,
                        open(os.path.join(outdir, f"{m['id']}.{kind}.bits.json"), "w"),
                    )
                row = {
                    "id": m["id"],
                    "kind": kind,
                    "activities": m["activities"],
                    "n_constraints": m["n_constraints"],
                    "formula_chars": len(m["formula"]),
                    "n_tests": len(m["tests"]),
                    **res,
                }
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                keys = (
                    "ok",
                    "status",
                    "states",
                    "roots",
                    "aggregate_states",
                    "complete",
                    "compile_s",
                    "graph_s",
                    "wall_s",
                    "ref_prefix_mismatches",
                )
                print(
                    m["id"],
                    kind,
                    {k: v for k, v in row.items() if k in keys},
                    flush=True,
                )


if __name__ == "__main__":
    main()
