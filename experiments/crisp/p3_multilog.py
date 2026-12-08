"""Phase 3 (WS-A) queue driver: the per-constraint real-log study on many logs.

Resume (or start) with one command from the repo root:

    setsid nohup data/venv-deepdfa/bin/python experiments/crisp/p3_multilog.py \\
        >> results/crisp/p3_multilog/driver.log 2>&1 < /dev/null &

Envelope (dashboard prompt 2026-11-30): at most 4 workers; each worker process
tree is killed above 1.2 GB RSS; each constraint is killed after 600 s of wall
time (prep after 1,800 s). A killed constraint is recorded as status "cap" or
"timeout" with the stage it reached (never as "not admitted"), and the worker
restarts on the same log, skipping recorded constraints. One JSONL record per
constraint in results/crisp/p3_multilog/<model_id>/constraints.jsonl; nothing
is lost on power-off except the constraints in progress. A log whose admitted
construction disagrees with Spot gets BUG.json from the worker and is stopped.

Stop: kill the driver PID in results/crisp/p3_multilog/driver.pid; its workers
run in their own process groups and are killed by PID group on SIGTERM.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import PYTHON, REPO, THREAD_ENV, append_jsonl, tree_rss  # noqa: E402

ROOT = REPO / "results/crisp/p3_multilog"
MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
SUFFIX = "__i0.75__s0.8"
QUEUE = ["sepsis", "bpic2020_international_declarations", "bpic2019_purchase", "bpic2018_cap",
         "bpic2015_m1", "bpic2020_domestic_declarations", "bpic2020_prepaid_travel_costs",
         "bpic2020_travel_permit_data", "bpic2020_request_for_payment", "bpic2013_closed_problems",
         "bpic2013_incidents", "bpic2013_open_problems", "bpic2011_hospital", "road_traffic_fines",
         "bpic2015_m2", "bpic2015_m3", "bpic2015_m4", "bpic2015_m5"]
WORKERS = 4
RSS_CAP = int(1.2 * 1024**3)
TOTAL_CAP = int(5 * 1024**3)  # all workers together
CONSTRAINT_CAP_S = 600
PREP_CAP_S = 1800
MAX_CRASHES = 3  # worker crashes with no constraint in progress before the log is marked failed


_MODELS = None


def model_of(model_id: str) -> dict:
    global _MODELS
    if _MODELS is None:
        _MODELS = {m["id"]: m for m in json.load(open(MODELS))}
    return _MODELS[model_id]


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def read_rows(path: Path) -> list[dict]:
    """Tolerant reader: a power-off can leave one truncated last line."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def repair_tail(path: Path) -> None:
    """Move a truncated last line (power-off) to <file>.corrupt; keep every full record."""
    if not path.exists():
        return
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        try:
            json.loads(lines[-1])
            with open(path, "a") as fh:
                fh.write("\n")
        except json.JSONDecodeError:
            with open(path.with_suffix(".jsonl.corrupt"), "a") as fh:
                fh.write(lines[-1] + "\n")
            path.write_text("".join(lines[:-1]))
            log(f"repaired truncated last line of {path}")


class Slot:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self.out = ROOT / model_id
        self.out.mkdir(parents=True, exist_ok=True)
        self.crashes = 0
        self.proc = None
        self.peak = 0
        self.start()

    def start(self):
        (self.out / "current.json").unlink(missing_ok=True)
        self.stderr = open(self.out / "worker.log", "a")
        self.proc = subprocess.Popen(
            [str(PYTHON), str(HERE / "reallog_multi.py"), "run", "--model", self.model_id, "--out", str(self.out)],
            cwd=REPO, stdout=self.stderr, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, **THREAD_ENV})
        self.peak = 0
        log(f"start {self.model_id} pid {self.proc.pid}")

    def kill(self):
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait()

    def current(self):
        try:
            return json.loads((self.out / "current.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None

    def record_kill(self, cur, status, reason):
        model = model_of(self.model_id)
        idx = cur["index"]
        name, formula = model["constraints"][idx]
        row = {"index": idx, "name": name, "template": name.split("[")[0], "formula": formula,
               "model_id": self.model_id, "status": status, "failure_reason": reason,
               "stage": cur.get("stage"), "seconds": time.time() - cur["started"],
               "watchdog_peak_tree_rss": self.peak}
        # Admission wording (D-c): a check that did not finish is "not certified".
        if cur.get("stage") == "admission_O":
            row["O_admission"] = "not certified"
        if cur.get("stage") == "admission_B":
            row["B_admission"] = "not certified"
        append_jsonl(self.out / "constraints.jsonl", row)
        log(f"{self.model_id} constraint {idx} {name}: {status} at stage {cur.get('stage')} ({reason})")

    def poll(self) -> str | None:
        """-> None while running, else 'done' | 'bug' | 'failed'."""
        rc = self.proc.poll()
        cur = self.current()
        if rc is None:
            rss = tree_rss(self.proc.pid)
            self.peak = max(self.peak, rss)
            if cur is None:
                return None
            cap = PREP_CAP_S if cur["index"] == "prep" else CONSTRAINT_CAP_S
            why = None
            if rss > RSS_CAP:
                why = ("cap", f"memory cap: process tree RSS {rss} > {RSS_CAP} B")
            elif time.time() - cur["started"] > cap:
                why = ("timeout", f"wall cap {cap} s")
            if why is None:
                return None
            self.kill()
            if cur["index"] == "prep":
                (self.out / "FAILED.json").write_text(json.dumps({"stage": "prep", "reason": why[1]}))
                log(f"{self.model_id}: prep killed ({why[1]}); log marked failed")
                return "failed"
            self.record_kill(cur, *why)
            self.start()
            return None
        self.stderr.close()
        if rc == 0:
            log(f"{self.model_id}: done")
            return "done"
        if rc == 3:
            log(f"{self.model_id}: BUG (admitted construction disagrees with Spot); log stopped")
            return "bug"
        # Crash: attribute it to the constraint in progress, if any, and go on.
        tail = (self.out / "worker.log").read_text()[-600:]
        if cur is not None and cur["index"] != "prep":
            self.record_kill(cur, "error", f"worker exited rc={rc}: {tail[-300:]}")
            self.start()
            return None
        self.crashes += 1
        if self.crashes >= MAX_CRASHES:
            (self.out / "FAILED.json").write_text(json.dumps({"rc": rc, "tail": tail}))
            log(f"{self.model_id}: worker crashed {self.crashes} times outside a constraint; log marked failed")
            return "failed"
        self.start()
        return None


def finished(model_id: str) -> bool:
    out = ROOT / model_id
    if (out / "BUG.json").exists() or (out / "FAILED.json").exists():
        return True
    model = model_of(model_id)
    return len({r["index"] for r in read_rows(out / "constraints.jsonl")}) >= len(model["constraints"])


def write_status(queue, slots):
    st = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "logs": {}}
    for mid in queue:
        out = ROOT / mid
        model = model_of(mid)
        rows = read_rows(out / "constraints.jsonl")
        st["logs"][mid] = {"constraints": len(model["constraints"]), "recorded": len({r["index"] for r in rows}),
                           "not_ok": sum(1 for r in rows if r.get("status") != "ok"),
                           "bug": (out / "BUG.json").exists(), "failed": (out / "FAILED.json").exists(),
                           "running": mid in slots,
                           "tree_rss_MiB": round(tree_rss(slots[mid].proc.pid) / 2**20) if mid in slots else None,
                           "peak_tree_rss_MiB": round(slots[mid].peak / 2**20) if mid in slots else None}
    tmp = ROOT / "STATUS.json.tmp"
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(ROOT / "STATUS.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="*", default=None, help="log names (default: the Phase 3 queue)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    queue = [x + SUFFIX for x in (a.logs or QUEUE)]
    ROOT.mkdir(parents=True, exist_ok=True)
    pidf = ROOT / "driver.pid"
    if pidf.exists():
        try:
            os.kill(int(pidf.read_text()), 0)
            log(f"driver already running (pid {pidf.read_text()}); exiting")
            return 1
        except (ProcessLookupError, ValueError):
            pass
    pidf.write_text(str(os.getpid()))
    slots: dict[str, Slot] = {}

    def stop(*_):
        for s in slots.values():
            s.kill()
        log("driver stopped by signal; workers killed; resume with the same command")
        pidf.unlink(missing_ok=True)
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for mid in queue:
        repair_tail(ROOT / mid / "constraints.jsonl")
    log(f"driver start: {len(queue)} logs, {a.workers} workers, RSS cap {RSS_CAP} B, "
        f"constraint cap {CONSTRAINT_CAP_S} s")
    last_status = 0.0
    while True:
        for mid in list(slots):
            res = slots[mid].poll()
            if res is not None:
                del slots[mid]
        total = {mid: tree_rss(sl.proc.pid) for mid, sl in slots.items() if sl.proc.poll() is None}
        if sum(total.values()) > TOTAL_CAP:
            mid = max(total, key=total.get)
            sl, cur = slots[mid], slots[mid].current()
            sl.kill()
            if cur is not None and cur["index"] != "prep":
                sl.record_kill(cur, "cap", f"host total cap: all workers {sum(total.values())} B > {TOTAL_CAP} B "
                                           f"(this worker {total[mid]} B)")
            sl.start()
        pending = [m for m in queue if m not in slots and not finished(m)]
        while pending and len(slots) < a.workers:
            mid = pending.pop(0)
            slots[mid] = Slot(mid)
        if time.time() - last_status > 30:
            write_status(queue, slots)
            last_status = time.time()
        if not slots and not pending:
            write_status(queue, slots)
            log("ALL_DONE")
            break
        time.sleep(1)
    pidf.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
