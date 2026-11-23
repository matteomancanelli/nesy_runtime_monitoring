"""Mine every downloaded log (one isolated process per log).

    python experiments/winkler_pm/mine_all.py data/winkler_pm/raw results/winkler_pm/mined

Small logs run 4 at a time; logs over 100 MB on disk run alone. Every process has
a 6 GB address-space cap and a 3 h timeout. Failures are recorded in
<out>/mining_status.json, not hidden.
"""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = REPO / ".venv-declare4py" / "bin" / "python"
MINE = REPO / "experiments" / "winkler_pm" / "mine.py"
CAP = 6_000_000_000
TIMEOUT = 3 * 3600
BIG = 100_000_000


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (CAP, CAP))


def mine(name: str, path: Path, out: Path) -> dict:
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            [str(PY), "-I", str(MINE), str(path), str(out / name)],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
            preexec_fn=limit,
            cwd=REPO,
        )
        status = "ok" if p.returncode == 0 else "error"
        tail = [ln for ln in (p.stdout + p.stderr).splitlines() if "Warning" not in ln][
            -4:
        ]
    except subprocess.TimeoutExpired:
        status, tail = "timeout", []
    rec = {
        "log": name,
        "file": path.name,
        "bytes": path.stat().st_size,
        "status": status,
        "wall_s": time.perf_counter() - t0,
        "tail": tail,
    }
    print(json.dumps(rec), flush=True)
    return rec


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    logs = []
    for d in sorted(p for p in raw.iterdir() if p.is_dir()):
        files = sorted(d.glob("*.xes*"))
        if len(files) != 1:
            raise RuntimeError(f"{d}: expected one XES file, found {files}")
        logs.append((d.name, files[0]))
    small = [x for x in logs if x[1].stat().st_size < BIG]
    big = [x for x in logs if x[1].stat().st_size >= BIG]
    with ThreadPoolExecutor(4) as ex:
        status = list(ex.map(lambda x: mine(*x, out), small))
    status += [mine(*x, out) for x in big]
    (out / "mining_status.json").write_text(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
