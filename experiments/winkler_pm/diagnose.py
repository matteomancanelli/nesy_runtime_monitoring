"""Diagnostic reruns of one worker with other caps, recording peak memory.

    python experiments/winkler_pm/diagnose.py <models.json> <outdir> <kind> <timeout_s> <cap_bytes|0> <model_id>...

The headline runs (run.py) keep the pilot's caps. This script reruns the same
workers unchanged (experiments/declare_pilot/measure.py, spot_worker.py) under
GNU time with a different timeout and address-space cap (0 = none), so that
cap-sensitive outcomes can be reported. Peak RSS is GNU time's %M for the
worker process (for Lydia and Spot it includes the waited-for tool process).
Appends to <outdir>/results.jsonl.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run as driver  # noqa: E402


def main():
    models_path, outdir, kind, timeout, cap = sys.argv[1:6]
    timeout, cap = float(timeout), int(cap)
    os.makedirs(outdir, exist_ok=True)
    script = {"spot": driver.SPOT, "spotmt": driver.SPOT_MTDFA}.get(kind, driver.PILOT)
    with open(os.path.join(outdir, "results.jsonl"), "a") as fh:
        for mid in sys.argv[6:]:
            out = os.path.join(outdir, f"{mid}.{kind}.cap{cap}.json")
            rss = os.path.join(outdir, f"{mid}.{kind}.cap{cap}.rss")
            cmd = [
                "/usr/bin/time",
                "-o",
                rss,
                "-f",
                "%M",
                sys.executable,
                script,
                kind,
                models_path,
                mid,
                out,
            ]
            cmd += [str(cap)] if cap else []
            t0 = time.perf_counter()
            p = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=driver.REPO,
                start_new_session=True,
            )
            try:
                stdout, stderr = p.communicate(timeout=timeout)
                ok = p.returncode == 0 and os.path.exists(out)
                res = (
                    json.load(open(out))
                    if ok
                    else {
                        "ok": False,
                        "status": "error",
                        "rc": p.returncode,
                        "tail": (stderr or stdout)[-400:],
                    }
                )
            except subprocess.TimeoutExpired:
                os.killpg(
                    p.pid, signal.SIGKILL
                )  # time, the worker and any tool it spawned
                p.communicate()
                res = {"ok": False, "status": "timeout"}
            res["wall_s"] = time.perf_counter() - t0
            try:
                res["peak_rss_mb"] = int(open(rss).read().split()[-1]) / 1024
            except (OSError, ValueError, IndexError):
                res["peak_rss_mb"] = None
            res.pop("bits", None)
            res.update(id=mid, kind=kind, timeout_s=timeout, cap_bytes=cap)
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(
                mid,
                kind,
                {
                    k: v
                    for k, v in res.items()
                    if k.endswith("_s")
                    or k in ("ok", "status", "states", "peak_rss_mb")
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
