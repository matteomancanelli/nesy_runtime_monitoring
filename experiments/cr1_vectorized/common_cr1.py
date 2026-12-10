"""CR1 shared protocol values and resumable-run helpers.

Record schema (one JSON object per line, append-only, flush + fsync), extending
experiments/crisp/p4_wall.py: every record carries the config keys, ``_cfg_keys``
(sorted), ``unit_id``, ``cfg_hash``, ``fingerprint`` (git SHA, code hash,
versions, threads, affinity, device), ``loadavg_start`` / ``loadavg_end``,
``started_utc`` / ``finished_utc``. A unit whose ``unit_id`` is recorded is
skipped on restart. Derived files are written atomically (tmp + rename).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "experiments" / "cr1_vectorized"
CRISP = REPO / "experiments" / "crisp"
OUT = Path(os.environ.get("CR1_OUT", str(REPO / "results" / "cr1_vectorized")))
PYTHON = REPO / "data" / "venv-deepdfa" / "bin" / "python"

# ---------------------------------------------------------------- protocol --
THREADS = 1
CORE = 2  # taskset pin for every worker (declared in the protocol)
MEM_CAP = int(2.5 * 1024**3)  # process-tree RSS cap (frozen WS-A value)
BUILD_TIMEOUT_S = 900
BATCHES = (1, 16, 128)
K_GRID = (1, 100, 1000, 10000, 31509)
BPIC_CASES = 31509
SEEDS = (1103, 2207, 3301, 4409, 5501)  # frozen WS-A seeds
L_SYN = 32
SYN_TRACES = 128  # timing trace set per synthetic cell (the largest batch)
STEADY_MAX_FIRST_S = 120.0  # steady replays only if the first replay is shorter
SEGMENT_S = float(os.environ.get("CR1_SEGMENT_S", "300"))  # long replays checkpoint this often

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
    "PYTHONWARNINGS": "ignore",
}

CODE_FILES = [
    "src/monitors/progression/vectorized.py",
    "src/monitors/progression/structured.py",
    "src/monitors/progression/formula.py",
    "src/monitors/progression/progression.py",
    "src/monitors/progression/eager.py",
    "src/monitors/rulerunner/cilp.py",
    "experiments/declare_pilot/measure.py",
    "experiments/crisp/monitors.py",
    "experiments/crisp/spot_dfa.py",
    "experiments/crisp/families.py",
    "experiments/crisp/common.py",
    "experiments/cr1_vectorized/methods.py",
    "experiments/cr1_vectorized/common_cr1.py",
    "experiments/cr1_vectorized/worker.py",
    "tests/test_progression_vectorized.py",
]


def setup_worker_env() -> None:
    """Call before torch is imported."""
    os.environ.update(THREAD_ENV)
    for p in (str(REPO), str(CRISP), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


# --------------------------------------------------------------- identity ---
def _sh(cmd, cwd=REPO):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd).stdout.strip()
    except OSError as exc:
        return f"unavailable: {exc}"


def code_hash() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode())
        h.update((REPO / rel).read_bytes())
    return h.hexdigest()[:16]


def cfg_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def fingerprint(device: str = "cpu") -> dict:
    """Everything that must be unchanged for a timing cell to be resumed."""
    import numpy
    import torch

    cpu = next((r.split(":", 1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                if r.startswith("model name")), "?")
    return {
        "git_sha": _sh(["git", "rev-parse", "HEAD"]),
        "code_hash": code_hash(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "torch_threads": torch.get_num_threads(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "device": device,
        "cpu": cpu,
    }


TIMING_KEYS = ("code_hash", "torch", "numpy", "python", "torch_threads", "affinity", "device", "cpu")


def same_env(a: dict, b: dict) -> list[str]:
    """Keys on which two fingerprints differ (timing validity)."""
    return [k for k in TIMING_KEYS if a.get(k) != b.get(k)]


def manifest() -> dict:
    import numpy
    import torch

    mem = next((r for r in Path("/proc/meminfo").read_text().splitlines() if r.startswith("MemTotal")), "?")
    try:
        import pythomata
        pyth = pythomata.__version__
    except ImportError:
        pyth = None
    return {
        "fingerprint": fingerprint(),
        "git_status_porcelain": _sh(["git", "status", "--porcelain"]),
        "deepdfa_commit": _sh(["git", "-C", str(REPO / "third_party/DeepDFA"), "rev-parse", "HEAD"]),
        "deepdfa_dirty": _sh(["git", "-C", str(REPO / "third_party/DeepDFA"), "status", "--porcelain"]),
        "spot": _sh([str(REPO / "data/spot-2.16.3/bin/ltlf2dfa"), "--version"]).splitlines()[:1],
        "pythomata": pyth,
        "torch_config": torch.__config__.show()[:2000],
        "numpy": numpy.__version__,
        "memtotal": mem,
        "nproc": os.cpu_count(),
        "platform": platform.platform(),
        "loadavg": list(os.getloadavg()),
        "time_utc": utc(),
        "protocol": {k: v for k, v in globals().items() if k.isupper() and isinstance(
            v, (int, float, str, tuple, dict)) and k not in ("CODE_FILES",)} | {"code_files": CODE_FILES},
    }


# ------------------------------------------------------------------- I/O ----
def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def append_record(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, sort_keys=True, default=_json_default) + "\n"
    with open(path, "a") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def read_records(path: Path) -> list[dict]:
    """Tolerates a truncated last line (crash during a write)."""
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def atomic_save_npz(path: Path, **arrays) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _json_default(o):
    if hasattr(o, "item"):
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


# ---------------------------------------------------------------- timing ----
def measure(call, first_s: float):
    """Steady-state samples of ``call`` after a first call that took
    ``first_s`` seconds. Frozen WS-A rule for short calls (2 warm-ups, inner
    count so a block lasts >= 30 ms, 7 blocks); 3 blocks without warm-up for
    calls of 5-60 s; 1 block for 60-120 s; none above (returns [], 0)."""
    if first_s > STEADY_MAX_FIRST_S:
        return [], 0
    if first_s > 60:
        warmup, blocks = 0, 1
    elif first_s > 5:
        warmup, blocks = 0, 3
    else:
        warmup, blocks = 2, 7
    for _ in range(warmup):
        call()
    inner = 1
    if first_s < 0.03:
        while True:
            start = time.perf_counter()
            for _ in range(inner):
                call()
            elapsed = time.perf_counter() - start
            if elapsed >= 0.03 or inner >= 1024:
                break
            inner = min(1024, inner * max(2, int(0.03 / max(elapsed, 1e-9))))
    samples = []
    for _ in range(blocks):
        start = time.perf_counter()
        for _ in range(inner):
            call()
        samples.append((time.perf_counter() - start) / inner)
    return samples, inner
