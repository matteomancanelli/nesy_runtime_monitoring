"""RP2 development pilot, on tasks disjoint from the RP1 benchmark (seeds 9000+).

Used only to check and fix the RP2 methods before the protocol is frozen; never
for evaluation.

    python dev_pilot.py build                 # results/rp2_neural_repair/dev/tasks.jsonl
    python dev_pilot.py run CPU SHARD NSHARDS BUDGET [METHODS]   # appends dev/<tag>.jsonl
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import cells  # noqa: E402
from experiments.rp1_repair.core import from_str  # noqa: E402
from experiments.rp1_repair.score import score  # noqa: E402
from experiments.rp1_repair.search import Problem, run_s0, run_s1  # noqa: E402
from experiments.rp1_repair.tasks import arms, make_task  # noqa: E402
from experiments.rp2_neural_repair.methods import run as run_nr  # noqa: E402

DEV = Path(__file__).resolve().parents[2] / "results" / "rp2_neural_repair" / "dev"
DEV_CELLS = ("base", "k=4", "k=8", "m=24", "r=4")
DEV_SEEDS = (9000, 9001, 9002)
DEV_ARMS = ("A1", "A2")


def build():
    DEV.mkdir(parents=True, exist_ok=True)
    out = DEV / "tasks.jsonl"
    if out.exists():
        sys.exit(f"{out} exists")
    with open(out, "w") as fh:
        for name, d in cells():
            if name not in DEV_CELLS:
                continue
            for i, seed in enumerate(DEV_SEEDS):
                t = make_task(seed, d["k"], d["m"], d["r"], d["P"], d["Lmin"], d["Lmax"], d["nu"])
                t["cell"], t["task_id"] = name, f"{name}|dev{i}"
                fh.write(json.dumps(t) + "\n")
                print(t["task_id"], flush=True)


def run(cpu, shard, nshards, budget, methods, tag):
    tasks = [json.loads(l) for l in open(DEV / "tasks.jsonl")]
    units = [(t, a, m) for t in tasks for a in DEV_ARMS for m in methods]
    for i, (t, a, m) in enumerate(units):
        if i % nshards != shard:
            continue
        pos, neg = arms(t)[a]
        pb = Problem(from_str(t["phi0"]), t["acts"], pos, neg, t["ref"], t["tau"], t["lambda"])
        t0 = time.perf_counter()
        if m == "S0":
            r = run_s0(pb, budget)
        elif m == "S1":
            r = run_s1(pb, budget)
        else:
            r = run_nr(pb, budget, m)
        f = r.pop("formula", None)
        rec = {"task_id": t["task_id"], "cell": t["cell"], "arm": a, "method": m, "budget": budget,
               "result": r, "score": score(t, pos, neg, f, "ltlf"), "wall": time.perf_counter() - t0}
        with open(DEV / f"{tag}.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(t["task_id"], a, m, rec["score"].get("J"), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        cpu, shard, nshards, budget = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
        methods = sys.argv[6].split(",") if len(sys.argv) > 6 else ["NR", "NR-bb", "S0", "S1"]
        tag = sys.argv[7] if len(sys.argv) > 7 else "pilot"
        run(cpu, shard, nshards, budget, methods, tag)
