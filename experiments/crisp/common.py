"""Shared helpers for the WS-A crisp protocol (frozen 2026-11-23).

Protocol values live here so every driver and worker uses the same ones.
"""

from __future__ import annotations

import json
import os
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results" / "crisp"
PYTHON = REPO / "data" / "venv-deepdfa" / "bin" / "python"  # conda env + pythomata
SPOT_BIN = REPO / "data" / "spot-2.16.3" / "bin" / "ltlf2dfa"
DEEPDFA_DIR = REPO / "third_party" / "DeepDFA"

# Frozen protocol (D-e).
L = 32
BATCHES = (1, 16, 128)
THREADS = 1
SEEDS = (1103, 2207, 3301, 4409, 5501)  # archived rq2 / rq2_streaming seeds
REPETITIONS = 5
WARMUP = 2
BLOCKS = 7
MIN_BLOCK_S = 0.03
MAX_INNER = 1024
K_GRID = (1, 10, 100, 1000)
DEEPDFA_TEMP = 1e-3  # smallest decade at which softmax gives exact 0/1 in float32
MEM_CAP = int(2.5 * 1024**3)
SPOT_TIMEOUT_S = 180
BUILD_TIMEOUT_S = 900
WORKER_TIMEOUT_S = 1800

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
}


def setup_worker_env() -> None:
    """Must run before torch is imported."""
    os.environ.update(THREAD_ENV)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def set_torch_threads() -> None:
    import torch

    torch.set_num_threads(THREADS)
    try:
        torch.set_num_interop_threads(THREADS)
    except RuntimeError:
        pass


# ---------------------------------------------------------------- memory ----
def _rss_of(pid: int) -> int:
    try:
        for row in Path(f"/proc/{pid}/status").read_text().splitlines():
            if row.startswith("VmRSS:"):
                return int(row.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _children(pid: int) -> list[int]:
    out = []
    try:
        for task in Path(f"/proc/{pid}/task").iterdir():
            text = (task / "children").read_text().split()
            out.extend(int(x) for x in text)
    except OSError:
        pass
    return out


def tree_rss(pid: int) -> int:
    total, stack, seen = 0, [pid], set()
    while stack:
        p = stack.pop()
        if p in seen:
            continue
        seen.add(p)
        total += _rss_of(p)
        stack.extend(_children(p))
    return total


def current_rss() -> int:
    return _rss_of(os.getpid())


def peak_rss_self() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def peak_rss_children() -> int:
    import resource

    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024


# ---------------------------------------------------------------- timing ----
def measure(call, minimum=MIN_BLOCK_S, blocks=BLOCKS, warmup=WARMUP):
    """2 warm-up calls, auto inner count, 7 blocks of >= minimum seconds.

    Returns (per-call samples [s], inner)."""
    for _ in range(warmup):
        call()
    inner = 1
    while True:
        start = time.perf_counter()
        for _ in range(inner):
            call()
        elapsed = time.perf_counter() - start
        if elapsed >= minimum or inner >= MAX_INNER:
            break
        inner = min(MAX_INNER, inner * max(2, int(minimum / max(elapsed, 1e-9))))
    samples = []
    for _ in range(blocks):
        start = time.perf_counter()
        for _ in range(inner):
            call()
        samples.append((time.perf_counter() - start) / inner)
    return samples, inner


# ------------------------------------------------------------- workers ------
def run_worker(config: dict, timeout: float = WORKER_TIMEOUT_S, mem_cap: int = MEM_CAP):
    """Run experiments/crisp/worker.py in a fresh process with RSS watchdog."""
    env = {**os.environ, **THREAD_ENV}
    proc = subprocess.Popen(
        [str(PYTHON), str(REPO / "experiments" / "crisp" / "worker.py"), json.dumps(config)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(REPO),
        start_new_session=True,
    )
    start = time.perf_counter()
    peak = 0
    killed = ""
    while proc.poll() is None:
        rss = tree_rss(proc.pid)
        peak = max(peak, rss)
        if rss > mem_cap:
            killed = f"memory cap: process tree RSS {rss} > {mem_cap} B"
        elif time.perf_counter() - start > timeout:
            killed = f"timeout: {timeout:.0f} s"
        if killed:
            os.killpg(proc.pid, signal.SIGKILL)
            break
        time.sleep(0.05)
    out, err = proc.communicate()
    wall = time.perf_counter() - start
    if killed:
        return {**config, "status": "cap", "failure_reason": killed, "worker_wall_s": wall,
                "watchdog_peak_tree_rss": peak, "stderr_tail": err[-800:]}
    try:
        result = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {**config, "status": "error", "failure_reason": f"rc={proc.returncode}",
                "worker_wall_s": wall, "watchdog_peak_tree_rss": peak,
                "stderr_tail": err[-1500:]}
    result.update(worker_wall_s=wall, watchdog_peak_tree_rss=peak)
    return result


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def loadavg() -> list[float]:
    return list(os.getloadavg())


def manifest(extra: dict | None = None) -> dict:
    import numpy
    import torch

    def sh(cmd):
        try:
            return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO).stdout.strip()
        except OSError as exc:
            return f"unavailable: {exc}"

    cpu = next((r.split(":", 1)[1].strip() for r in Path("/proc/cpuinfo").read_text().splitlines()
                if r.startswith("model name")), "?")
    mem = next((r for r in Path("/proc/meminfo").read_text().splitlines() if r.startswith("MemTotal")), "?")
    try:
        import pythomata
        pyth = pythomata.__version__
    except ImportError:
        pyth = None
    return {
        "protocol": {
            "L": L, "batches": BATCHES, "threads": THREADS, "seeds": SEEDS,
            "repetitions": REPETITIONS, "warmup": WARMUP, "blocks": BLOCKS,
            "min_block_s": MIN_BLOCK_S, "k_grid": K_GRID, "deepdfa_temp": DEEPDFA_TEMP,
            "mem_cap_bytes": MEM_CAP, "spot_timeout_s": SPOT_TIMEOUT_S,
            "build_timeout_s": BUILD_TIMEOUT_S, "worker_timeout_s": WORKER_TIMEOUT_S,
            "thread_env": THREAD_ENV,
        },
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_file": torch.__file__,
        "numpy": numpy.__version__,
        "pythomata": pyth,
        "spot": sh([str(SPOT_BIN), "--version"]).splitlines()[:1],
        "deepdfa_commit": sh(["git", "-C", str(DEEPDFA_DIR), "rev-parse", "HEAD"]),
        "deepdfa_dirty": sh(["git", "-C", str(DEEPDFA_DIR), "status", "--porcelain"]),
        "git_head": sh(["git", "rev-parse", "HEAD"]),
        "git_status_porcelain_src_experiments": sh(["git", "status", "--porcelain", "src", "experiments"]),
        "cpu": cpu,
        "nproc": os.cpu_count(),
        "memtotal": mem,
        "platform": platform.platform(),
        "loadavg": loadavg(),
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra or {}),
    }
