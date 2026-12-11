"""One RP2 unit: python worker.py <task_id> <arm> <method> <out.json>

Tasks come from the frozen RP1 benchmark (E1, ids like "k=8|3") or from the
replication set (E2, ids like "k=8|rep3"). Methods: NR, NR-bb (methods.py) and
the RP1 grammar baselines S0, S1, MaxSAT (unchanged RP1 code). The output is
scored with RP1's `score.score`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.core import from_str  # noqa: E402
from experiments.rp1_repair.score import score  # noqa: E402
from experiments.rp1_repair.search import Problem  # noqa: E402
from experiments.rp1_repair.tasks import arms  # noqa: E402
from experiments.rp2_neural_repair.common_rp2 import BENCH1, BENCH2, BUDGET_S, code_hash  # noqa: E402


def load_task(task_id):
    path = BENCH2 if "|rep" in task_id else BENCH1
    with open(path) as fh:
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
    pb = Problem(from_str(task["phi0"]), task["acts"], pos, neg, task["ref"], task["tau"], task["lambda"])
    res = {"task_id": task_id, "cell": task["cell"], "set": "E2" if "|rep" in task_id else "E1",
           "arm": arm, "method": method, "code_hash": code_hash(), "budget_s": BUDGET_S, "pid": os.getpid()}
    if method in ("NR", "NR-bb"):
        from experiments.rp2_neural_repair.methods import run
        seed = zlib.crc32(f"{task_id}|{arm}".encode())
        r = run(pb, BUDGET_S, method, seed)
    elif method == "S0":
        from experiments.rp1_repair.search import run_s0
        r = run_s0(pb, BUDGET_S)
    elif method == "S1":
        from experiments.rp1_repair.search import run_s1
        r = run_s1(pb, BUDGET_S)
    elif method == "MaxSAT":
        from experiments.rp1_repair.maxsmt import run_maxsat
        with tempfile.TemporaryDirectory() as d:
            r = run_maxsat(pb, BUDGET_S, d)
    else:
        raise ValueError(method)
    f = r.pop("formula", None)
    res["method_result"] = r
    res["status"] = r.get("status")
    ts = time.perf_counter()
    res["score"] = score(task, pos, neg, f, "ltlf")
    res["score_s"] = time.perf_counter() - ts
    res["wall_s"] = time.perf_counter() - t0
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()
