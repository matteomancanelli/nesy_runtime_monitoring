"""Build the frozen RP1 benchmark: results/rp1_repair/benchmark/tasks.jsonl.

Refuses to overwrite an existing benchmark. Each line: one task with
`task_id`, `cell` and every field of `tasks.make_task`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.rp1_repair.common_rp1 import BENCH, SEED0, TASKS_PER_CELL, cells, code_hash  # noqa: E402
from experiments.rp1_repair.tasks import make_task  # noqa: E402


def main():
    out = BENCH / "tasks.jsonl"
    if out.exists():
        sys.exit(f"{out} exists: the benchmark is frozen")
    BENCH.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tasks = []
    for name, d in cells():
        for i in range(TASKS_PER_CELL):
            t = make_task(SEED0 + i, d["k"], d["m"], d["r"], d["P"], d["Lmin"], d["Lmax"], d["nu"])
            t["cell"] = name
            t["task_id"] = f"{name}|{i}"
            tasks.append(t)
        print(f"{name}: {TASKS_PER_CELL} tasks ({time.time() - t0:.1f}s)", flush=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w") as fh:
        for t in tasks:
            fh.write(json.dumps(t) + "\n")
    tmp.rename(out)
    (BENCH / "manifest.json").write_text(json.dumps({
        "n_tasks": len(tasks), "cells": [c for c, _ in cells()], "code_hash": code_hash(),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_s": time.time() - t0}, indent=1))
    print(f"wrote {len(tasks)} tasks to {out}")


if __name__ == "__main__":
    main()
