"""RP1 frozen constants: grid, arms, methods, budgets, caps."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("RP1_OUT", REPO / "results" / "rp1_repair"))   # RP1_OUT: pilot only
BENCH = OUT / "benchmark"
PYTHON = REPO / "data" / "venv-rp1" / "bin" / "python"

BASE = {"k": 2, "m": 6, "r": 2, "P": 50, "Lmin": 8, "Lmax": 16, "nu": 0.0}
AXES = {
    "r": [1, 2, 3, 4, 5],
    "k": [1, 2, 4, 8],
    "m": [4, 6, 12, 24],
    "P": [10, 50, 200],
    "L": [(4, 8), (8, 16), (16, 32)],
    "nu": [0.0, 0.05, 0.1],
}
TASKS_PER_CELL = 10
SEED0 = 7000              # task i uses seed SEED0 + i in every cell (paired design)

ARMS = ("A1", "A2", "A3")
METHODS = ("S0", "S1", "MaxSAT", "ATLAS", "Sketcher", "unchanged", "tautology")
TIMED = ("S0", "S1", "MaxSAT", "ATLAS", "Sketcher")
BUDGET_S = 60             # common time budget per (task, arm, method)
UNIT_TIMEOUT_S = BUDGET_S + 120   # wall cap incl. encoding, JVM start, scoring
MEM_CAP = int(2.5 * 1024**3)      # process-tree RSS cap per unit (ATLAS alone peaks at 1.86 GiB on k=1)
CPUS = (2, 4)             # one logical CPU on each of two distinct physical cores (memory: 2 x 2.5 GiB)

CODE_FILES = ("core.py", "data.py", "tasks.py", "search.py", "maxsmt.py", "tools.py",
              "score.py", "worker.py", "common_rp1.py")


def cells():
    """Base cell plus one-at-a-time axes; duplicates of the base are dropped."""
    out, seen = [], set()

    def add(name, d):
        key = tuple(sorted(d.items()))
        if key in seen:
            return
        seen.add(key)
        out.append((name, d))

    add("base", dict(BASE))
    for ax, vals in AXES.items():
        for v in vals:
            d = dict(BASE)
            if ax == "L":
                d["Lmin"], d["Lmax"] = v
            else:
                d[ax] = v
            add(f"{ax}={v[0]}-{v[1]}" if ax == "L" else f"{ax}={v}", d)
    return out


def code_hash() -> str:
    h = hashlib.sha256()
    here = Path(__file__).parent
    for f in CODE_FILES:
        h.update((here / f).read_bytes())
    return h.hexdigest()[:16]
