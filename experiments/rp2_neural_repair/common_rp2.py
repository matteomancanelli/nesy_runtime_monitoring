"""Shared RP2 settings. See docs/reports/RP2-protocol.md."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "rp2_neural_repair"
BENCH1 = ROOT / "results" / "rp1_repair" / "benchmark" / "tasks.jsonl"      # E1: frozen RP1 benchmark
BENCH2 = OUT / "benchmark_rep" / "tasks.jsonl"                              # E2: replication set
RP1_UNITS = ROOT / "results" / "rp1_repair" / "raw" / "units.jsonl"
RP1_HASH = "02f3ef4459467c69"

# Cells where the symbolic baselines struggle, by the rule in build_rep.py, applied to RP1's
# results only (protocol, section 3). build_rep.py recomputes the rule and checks this list.
SMALL = ("k=1", "m=4", "P=10", "L=4-8")
HARD = ("r=4", "r=5", "k=4", "k=8", "m=12", "m=24", "nu=0.05", "nu=0.1")
SEEDS_REP = tuple(range(8000, 8010))

ARMS1 = ("A1", "A2", "A3")
ARMS2 = ("A1", "A2")
METHODS1 = ("NR", "NR-bb")
METHODS2 = ("NR", "NR-bb", "S0", "S1", "MaxSAT")
GRAMMAR_BASELINES = ("S0", "S1", "MaxSAT")

BUDGET_S = 60
UNIT_TIMEOUT_S = BUDGET_S + 120
MEM_CAP = int(2.5 * 1024**3)
CPUS = (2, 4)
PYTHON = ROOT / "data" / "venv-rp1" / "bin" / "python"

CODE_FILES = ("relax.py", "methods.py", "worker.py", "common_rp2.py")
RP1_FILES = ("core.py", "data.py", "tasks.py", "search.py", "maxsmt.py", "score.py")


def code_hash() -> str:
    h = hashlib.sha256()
    here = Path(__file__).parent
    for f in CODE_FILES:
        h.update((here / f).read_bytes())
    for f in RP1_FILES:
        h.update((ROOT / "experiments" / "rp1_repair" / f).read_bytes())
    return h.hexdigest()[:16]
