"""CR2 protocol values and identity. I/O and timing helpers are CR1's
(experiments/cr1_vectorized/common_cr1.py: append-only JSONL with fsync,
atomic derived files, the frozen WS-A steady-state rule), imported unchanged.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "experiments" / "cr2_construction_wall"
CR1 = REPO / "experiments" / "cr1_vectorized"
CRISP = REPO / "experiments" / "crisp"
for p in (str(REPO), str(CRISP), str(CR1), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import common_cr1 as c1  # noqa: E402
from common_cr1 import (  # noqa: E402,F401
    PYTHON, THREAD_ENV, _sh, append_record, atomic_save_npz, atomic_write_text, cfg_hash, measure,
    read_records, same_env, utc,
)

OUT = Path(os.environ.get("CR2_OUT", str(REPO / "results" / "cr2_construction_wall")))

# ---------------------------------------------------------------- protocol --
THREADS = 1
CORE = 2  # taskset pin of every worker (same core as CR1)
MEM_CAP = int(2.5 * 1024**3)  # process-tree RSS cap, the same criterion for every method
BUILD_TIMEOUT_S = 900  # every construction (Spot and Lydia included)
TOOL_AS_SAFETY = 6 * 1024**3  # RLIMIT_AS on the Spot/Lydia child: machine safety net only
UNIT_TIMEOUT_S = 3600
BATCHES = (1, 16, 128)
N_TRACES = 256  # replayed in ceil(256 / b) batches per b
SEEDS = (1103, 2207, 3301)  # frozen WS-A seeds (first three)
REPS = 3
REP_BUDGET = ((1200, 1), (400, 2))  # rep-0 wall > 1200 s -> 1 rep; > 400 s -> 2 reps
SENS_MEM_CAP = 5 * 1024**3  # wall sensitivity: one tool alone at the first failing size
SENS_TIMEOUT_S = 1800

SIZES = {
    "resp": [2, 4, 6, 8, 10, 11, 12, 16, 24, 32, 48, 64],
    "delayG": [1, 4, 8, 12, 16, 18, 20, 21, 22, 24, 28, 32, 40, 48, 64],
    "delayF": [1, 2, 4, 6, 8, 9, 10, 11, 12, 13],
    "nestedG": [1, 2, 4, 8, 12, 14, 16, 17, 18, 19, 20, 24, 32, 48, 64],
    "declare_mix": [4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64],
}
GATE_SIZES = {
    "resp": [2, 4, 6],
    "delayG": [1, 3, 8],
    "delayF": [1, 3, 6],
    "nestedG": [1, 2, 5, 8],
    "declare_mix": [4, 8, 12],
}

CODE_FILES = c1.CODE_FILES + [
    "experiments/cr2_construction_wall/families_cr2.py",
    "experiments/cr2_construction_wall/methods_cr2.py",
    "experiments/cr2_construction_wall/common_cr2.py",
    "experiments/cr2_construction_wall/worker.py",
]


def setup_worker_env() -> None:
    """Call before torch is imported."""
    os.environ.update(THREAD_ENV)


def code_hash() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode())
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()[:16]


def fingerprint(device: str = "cpu") -> dict:
    fp = c1.fingerprint(device)
    fp["code_hash"] = code_hash()
    fp["lydia"] = _sh(["/usr/local/bin/lydia", "--version"]).splitlines()[:1]
    return fp


def manifest() -> dict:
    m = c1.manifest()
    m["fingerprint"] = fingerprint()
    m["protocol"] = {k: v for k, v in globals().items() if k.isupper() and isinstance(
        v, (int, float, str, tuple, dict)) and k not in ("CODE_FILES",)} | {"code_files": CODE_FILES}
    return m
