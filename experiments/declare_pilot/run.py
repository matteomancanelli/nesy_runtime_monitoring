"""Driver: runs every worker per model with timeout + address-space cap.

python run.py models.json outdir
Writes outdir/results.jsonl (one row per model/kind; bits stored separately).
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITS = {"mona": (180, 2_500_000_000), "lydia": (180, 2_500_000_000), "root": (600, None), "agg": (200, None)}


def run(kind, models, mid, outdir):
    out = os.path.join(outdir, f"{mid}.{kind}.json")
    timeout, cap = LIMITS[kind]
    cmd = [sys.executable, os.path.join(HERE, "measure.py"), kind, models, mid, out]
    if cap:
        cmd = cmd + [str(cap)]
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=os.path.dirname(os.path.dirname(HERE)))
        wall = time.perf_counter() - t0
        if p.returncode == 0 and os.path.exists(out):
            res = json.load(open(out))
        else:
            res = {"ok": False, "status": "error", "rc": p.returncode,
                   "tail": (p.stderr or p.stdout)[-400:]}
    except subprocess.TimeoutExpired:
        wall = time.perf_counter() - t0
        res = {"ok": False, "status": "timeout"}
    res["wall_s"] = wall
    return res


def main():
    models_path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=False)
    models = json.load(open(models_path))
    fails = {}  # (family, kind) -> consecutive failures
    with open(os.path.join(outdir, "results.jsonl"), "w") as fh:
        for m in models:
            fam = (m["activities"], m["process"])
            for kind in ("root", "mona", "lydia", "agg"):
                if fails.get((fam, kind), 0) >= 2:
                    res = {"ok": False, "status": "skipped_after_two_smaller_failures"}
                else:
                    res = run(kind, models_path, m["id"], outdir)
                    fails[(fam, kind)] = 0 if res.get("ok") else fails.get((fam, kind), 0) + 1
                bits = res.pop("bits", None)
                if bits is not None:
                    json.dump(bits, open(os.path.join(outdir, f"{m['id']}.{kind}.bits.json"), "w"))
                row = {"id": m["id"], "kind": kind, "activities": m["activities"],
                       "n_constraints": m["n_constraints"],
                       "formula_chars": len(m["formula"]), **res}
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                print(m["id"], kind, {k: v for k, v in row.items() if k in
                      ("ok", "status", "states", "roots", "aggregate_states", "complete",
                       "compile_s", "graph_s", "wall_s", "ref_prefix_mismatches")}, flush=True)


if __name__ == "__main__":
    main()
