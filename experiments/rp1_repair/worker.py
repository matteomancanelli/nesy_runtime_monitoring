"""One RP1 unit: python worker.py <task_id> <arm> <method> <out.json>

Loads the frozen task, runs the method on the arm's training sample with the
common budget, scores the output with `score.score`, writes one JSON object.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import BENCH, BUDGET_S, code_hash  # noqa: E402
from experiments.rp1_repair.core import from_str  # noqa: E402
from experiments.rp1_repair.score import score  # noqa: E402
from experiments.rp1_repair.search import Problem  # noqa: E402
from experiments.rp1_repair.tasks import arms  # noqa: E402


def load_task(task_id):
    with open(BENCH / "tasks.jsonl") as fh:
        for line in fh:
            if f'"task_id": "{task_id}"' in line:
                t = json.loads(line)
                if t["task_id"] == task_id:
                    return t
    raise KeyError(task_id)


def main():
    task_id, arm, method, out = sys.argv[1:5]
    t0 = time.perf_counter()
    task = load_task(task_id)
    pos, neg = arms(task)[arm]
    phi0, phis = from_str(task["phi0"]), from_str(task["phi_star"])
    res = {"task_id": task_id, "cell": task["cell"], "arm": arm, "method": method,
           "code_hash": code_hash(), "budget_s": BUDGET_S, "pid": os.getpid()}
    space = "ltlf"
    if method in ("S0", "S1", "MaxSAT"):
        pb = Problem(phi0, task["acts"], pos, neg, task["ref"], task["tau"], task["lambda"])
        if method == "S0":
            from experiments.rp1_repair.search import run_s0 as fn
        elif method == "S1":
            from experiments.rp1_repair.search import run_s1 as fn
        else:
            from experiments.rp1_repair.maxsmt import run_maxsat as fn
        with tempfile.TemporaryDirectory() as d:
            r = fn(pb, BUDGET_S, d) if method == "MaxSAT" else fn(pb, BUDGET_S)
    elif method in ("ATLAS", "Sketcher"):
        space = "lasso"
        from experiments.rp1_repair.tools import run_atlas, run_sketcher

        with tempfile.TemporaryDirectory() as d:
            if method == "ATLAS":
                r = run_atlas(phi0, phis, task["acts"], pos, neg, BUDGET_S, d)
            else:
                r = run_sketcher(phi0, phis, task["acts"], pos, neg, BUDGET_S, d,
                                 sketch_ltlf=task["oracle_sketch"])
    elif method == "unchanged":
        r = {"status": "control", "formula": phi0, "elapsed_s": 0.0}
    elif method == "tautology":
        r = {"status": "control", "formula": ("true",), "elapsed_s": 0.0}
    else:
        raise ValueError(method)
    f = r.pop("formula", None)
    r.pop("raw_tail", None) if r.get("status") != "error" else None
    res["method_result"] = r
    res["status"] = r.get("status")
    ts = time.perf_counter()
    res["score"] = score(task, pos, neg, f, space)
    res["score_s"] = time.perf_counter() - ts
    res["wall_s"] = time.perf_counter() - t0
    tmp = out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(res, fh)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
