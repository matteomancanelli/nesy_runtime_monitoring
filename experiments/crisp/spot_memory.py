"""Dashboard audit item 4: Spot's own peak memory, measured on the Spot process.

The worker field spot_peak_rss / peak_rss_children_build is RUSAGE_CHILDREN of
a ~280 MB Python worker. The Spot child is forked from that worker and Linux
carries the pre-exec high-water mark across exec, so the field is >= the
worker's resident size even for 23-state automata. Here Spot is started by
/usr/bin/time (a small process), so %M is the peak RSS of ltlf2dfa itself.

Usage: python experiments/crisp/spot_memory.py light|heavy [--reps 3]
  light: the 7 synthetic formulas, F(a & X^k b) for k=1..16, the BPIC 2017 model
  heavy: F(a & X^k b) for k=17..20 (about 1 GB at k=20; run alone)
Output (append, resumable): results/crisp/p1/checks/spot_memory.jsonl
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
from common import MEM_CAP, SPOT_BIN, SPOT_TIMEOUT_S, append_jsonl, loadavg, read_jsonl  # noqa: E402
from run import MODEL_ID, MODELS, SYN, delay_formula  # noqa: E402
from spot_dfa import to_spot  # noqa: E402

OUT = HERE.parents[1] / "results/crisp/p1/checks/spot_memory.jsonl"


def formulas(which):
    if which == "light":
        for fid, f, _, _ in SYN:
            yield fid, f
        for k in range(1, 17):
            yield f"delay_k{k}", delay_formula(k)
        model = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
        yield "bpic2017", model["formula"]
    else:
        for k in range(17, 21):
            yield f"delay_k{k}", delay_formula(k)


def one(formula):
    with tempfile.NamedTemporaryFile("w", suffix=".ltlf") as fh:
        fh.write(to_spot(formula) + "\n")
        fh.flush()
        cmd = (f"ulimit -v {MEM_CAP // 1024}; exec /usr/bin/time -f '%M %e %x' "
               f"{SPOT_BIN} -F {fh.name} -H > /dev/null")
        p = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True, timeout=SPOT_TIMEOUT_S)
    kb, wall, rc = p.stderr.strip().splitlines()[-1].split()
    return {"spot_maxrss_bytes": int(kb) * 1024, "spot_wall_s": float(wall), "spot_rc": int(rc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("light", "heavy"))
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    done = {(r["formula_id"], r["rep"]) for r in read_jsonl(OUT)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for fid, f in formulas(a.which):
        for rep in range(a.reps):
            if (fid, rep) in done:
                continue
            row = {"formula_id": fid, "rep": rep, "loadavg_start": loadavg(), **one(f)}
            append_jsonl(OUT, row)
            print(fid, rep, row["spot_maxrss_bytes"] // 2**20, "MiB", row["spot_wall_s"], "s", flush=True)


if __name__ == "__main__":
    main()
