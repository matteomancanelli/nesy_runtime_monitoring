"""CR3 protocol values, paths and identity (docs/reports/CR3-protocol.md).

I/O and timing helpers are CR1's (experiments/cr1_vectorized/common_cr1.py:
append-only JSONL with flush + fsync, atomic derived files, the frozen WS-A
steady-state rule ``measure``), imported unchanged. CR1 and CR2 files are not
modified; CR3 imports them.

Paths: every output goes under ``CR3_OUT`` (on Colab a Google Drive folder,
``MyDrive/nesy_cr3/<run_id>``). ``CR3_SMOKE=1`` selects the tiny local smoke
grid (never a result).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "experiments" / "cr3_gpu"
CR1 = REPO / "experiments" / "cr1_vectorized"
CR2 = REPO / "experiments" / "cr2_construction_wall"
CRISP = REPO / "experiments" / "crisp"
for _p in (str(REPO), str(CRISP), str(CR1), str(CR2), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common_cr1 as c1  # noqa: E402
import common_cr2 as c2  # noqa: E402
from common_cr1 import (  # noqa: E402,F401
    _sh, append_record, atomic_save_npz, atomic_write_text, cfg_hash, measure, read_records, utc,
)

OUT = Path(os.environ.get("CR3_OUT", str(REPO / "results" / "cr3_gpu")))
SMOKE = os.environ.get("CR3_SMOKE") == "1"

# ---------------------------------------------------------------- protocol --
CORE = 1  # taskset pin of every single-thread worker (GPU host thread included)
BUILD_MEM_CAP = c2.MEM_CAP  # 2.5 GiB process-tree RSS: CR2's construction criterion
BUILD_TIMEOUT_S = c2.BUILD_TIMEOUT_S  # 900 s per construction, as CR2
TOOL_AS_SAFETY = c2.TOOL_AS_SAFETY  # RLIMIT_AS on the Spot child: machine safety net only
TIMING_MEM_CAP = 8 * 1024**3  # host RSS safety cap for timing units (min with 60% of RAM)
UNIT_TIMEOUT_S = 3600
CELL_TIMEOUT_S = 1200
ONDEVICE_SKIP_E2E_FIRST_S = 300  # slow cell: no on-device measurement (CPU: ~= end-to-end)
ONDEVICE_CHECK_MAX_S = 60  # on-device output check only if its first replay is shorter
SEEDS = c2.SEEDS  # (1103, 2207, 3301): frozen WS-A seeds
REPS = 3
REP_BUDGET = c2.REP_BUDGET  # rep-0 unit wall > 1200 s -> 1 rep; > 400 s -> 2 reps
BATCHES = (1, 16, 128, 1024, 8192)
N_MIN = 256  # traces per cell: N(b) = max(N_MIN, b)
GPU_MEM_FRACTION = 0.9  # DeepDFA on the GPU: step working set must fit 90% of device memory
CPU_ALL_THREADS_MIN_B = 128  # cpu-ref: the all-vCPU arm only for throughput batches
BPIC_CASES = 31509
GATE_BPIC_TRACES = 2048

SIZES = {
    "delayG": [4, 8, 12, 16, 18, 20, 21, 24, 64],
    "nestedG": [4, 8, 12, 16, 17, 18, 24, 64],
    "delayF": [4, 8, 10, 12],
}
NEAR_WALL = {"delayG": [18, 20, 21], "nestedG": [16, 17, 18], "delayF": [10, 12]}
# Largest size built in CR2 (results/cr2_construction_wall/derived/walls.csv,
# 2.5 GiB RSS, 900 s). Beyond it a method is not in the CR3 grid.
SPOT_MAX = {"delayG": 21, "nestedG": 18, "delayF": 13}
DEEPDFA_MAX = {"delayG": 12, "nestedG": 8, "delayF": 12}
GATE_SIZES = {"delayG": [1, 3, 8], "nestedG": [1, 2, 5, 8], "delayF": [1, 3, 6]}

METHODS = ("DFA", "DFA_batch", "local_batch", "DeepDFA", "root_vec")
GROUP_OF = {"DFA": "global", "DFA_batch": "global", "local_batch": "local", "DeepDFA": "deepdfa",
            "root_vec": "root_vec"}
TORCH_METHODS = ("DFA_batch", "local_batch", "DeepDFA", "root_vec")
MAIN_BASELINES = ("DFA", "DeepDFA")  # released tools: main comparison
CONTROLS = ("DFA_batch", "local_batch")  # standard techniques: separate section
NET = "root_vec"
ARMS = {"cuda": ("eager", "cudagraphs"), "cpu": ("eager",)}

if SMOKE:  # local smoke test only: tiny grid, never a result
    SIZES = {"delayG": [4], "nestedG": [2], "delayF": [4]}
    NEAR_WALL = {"delayG": [4], "nestedG": [2], "delayF": [4]}
    GATE_SIZES = {"delayG": [3], "nestedG": [2], "delayF": [3]}
    BATCHES = (1, 16)
    N_MIN = 32
    REPS = 1
    GATE_BPIC_TRACES = 128


def n_traces(b: int) -> int:
    return max(N_MIN, b)


N_TOTAL = n_traces(max(BATCHES))  # synthetic trace set per seed (cells take its first N(b))


def workloads():
    """['bpic', 'delayG-4', ...] in protocol order."""
    return ["bpic"] + [f"{f}-{s}" for f, ss in SIZES.items() for s in ss]


def split(wl: str):
    if wl == "bpic":
        return "bpic", 0
    f, s = wl.rsplit("-", 1)
    return f, int(s)


def methods_for(wl: str):
    """Methods in the grid at this workload (CR2 walls decide buildability)."""
    fam, size = split(wl)
    if fam == "bpic":
        return list(METHODS)
    out = []
    if size <= SPOT_MAX[fam]:
        out += ["DFA", "DFA_batch", "local_batch"]
    if size <= DEEPDFA_MAX[fam]:
        out.append("DeepDFA")
    out.append("root_vec")
    return out


CODE_FILES = c2.CODE_FILES + [
    "experiments/cr3_gpu/common_cr3.py",
    "experiments/cr3_gpu/runners.py",
    "experiments/cr3_gpu/worker.py",
]


# --------------------------------------------------------------- identity ---
def code_hash() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode())
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()[:16]


@lru_cache(maxsize=1)
def vm_info() -> dict:
    """Machine identity without initialising CUDA (nvidia-smi, /proc)."""
    cpu = next((r.split(":", 1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                if r.startswith("model name")), "?")
    mem = next((int(r.split()[1]) for r in Path("/proc/meminfo").read_text().splitlines()
                if r.startswith("MemTotal")), 0)
    gpu = {"gpu": None, "gpu_driver": None, "gpu_mem_mib": None}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        if q.returncode == 0 and q.stdout.strip():
            name, drv, memg = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
            gpu = {"gpu": name, "gpu_driver": drv, "gpu_mem_mib": int(float(memg))}
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    spot = _sh([str(spot_bin()), "--version"]).splitlines()[:1]
    return {"cpu": cpu, "nproc": os.cpu_count(), "memtotal_kib": mem, **gpu, "spot": spot}


def spot_bin() -> Path:
    from common import SPOT_BIN  # experiments/crisp/common.py: data/spot-2.16.3/bin/ltlf2dfa

    return SPOT_BIN


def fingerprint(device: str = "cpu", threads: int = 1) -> dict:
    import numpy
    import torch

    return {
        "git_sha": _sh(["git", "rev-parse", "HEAD"]),
        "code_hash": code_hash(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": numpy.__version__,
        "torch_threads": torch.get_num_threads(),
        "threads": threads,
        "affinity": sorted(os.sched_getaffinity(0)),
        "device": device,
        **vm_info(),
    }


# A recorded cell is resumed only if these are unchanged (else re-run, logged).
TIMING_KEYS = ("code_hash", "python", "torch", "torch_cuda", "numpy", "cpu", "nproc", "gpu",
               "gpu_driver", "spot")


def same_env(a: dict, b: dict) -> list[str]:
    return [k for k in TIMING_KEYS if a.get(k) != b.get(k)]


def manifest(extra: dict | None = None) -> dict:
    import numpy
    import torch

    return {
        "vm": vm_info(),
        "git_sha": _sh(["git", "rev-parse", "HEAD"]),
        "git_status_porcelain": _sh(["git", "status", "--porcelain"]),
        "code_hash": code_hash(),
        "deepdfa_commit": _sh(["git", "-C", str(REPO / "third_party/DeepDFA"), "rev-parse", "HEAD"]),
        "deepdfa_dirty": _sh(["git", "-C", str(REPO / "third_party/DeepDFA"), "status", "--porcelain"]),
        "python": sys.version,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": numpy.__version__,
        "smoke": SMOKE,
        "out": str(OUT),
        "time_utc": utc(),
        "protocol": {k: v for k, v in globals().items() if k.isupper() and isinstance(
            v, (int, float, str, tuple, dict, list)) and k not in ("CODE_FILES",)} | {"code_files": CODE_FILES},
        **(extra or {}),
    }


def artifact_dir(wl: str) -> Path:
    return OUT / "cache" / "art" / wl


def ref_dir() -> Path:
    return OUT / "cache" / "ref"


def json_line(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=c1._json_default)
