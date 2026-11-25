"""Two-step replay for the frozen root runs whose replay worker was capped.

In raw/replay.jsonl three pilot models were capped by the 2.5 GB process-tree
watchdog while Spot ran: the worker's Python baseline (~0.46 GB) and the Spot
child (~2.1 GB alone, raw/spot_alone.jsonl) are counted together. Here Spot
runs alone under its own 2.5 GB address-space cap and writes HOA to a temporary
file; the replay worker (2.5 GB watchdog) then parses that HOA instead of
calling Spot. Every other step is the same task_replay. Original rows are kept;
output goes to raw/replay_two_step.jsonl.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import MEM_CAP, REPO, SPOT_BIN, append_jsonl, loadavg, read_jsonl, run_worker  # noqa: E402
from spot_dfa import to_spot  # noqa: E402

RAW = REPO / "results/crisp/p2_replay/raw"
OUT = RAW / "replay_two_step.jsonl"
done = {r["model_id"] for r in read_jsonl(OUT)} if OUT.exists() else set()
for r in read_jsonl(RAW / "replay.jsonl"):
    if r["status"] == "ok" or r["model_id"] in done:
        continue
    cfg = {k: r[k] for k in r["_cfg_keys"]}
    model = next(m for m in json.load(open(cfg["models"])) if m["id"] == cfg["model_id"])
    with tempfile.TemporaryDirectory() as d:
        f, hoa = Path(d) / "f.ltlf", Path(d) / "out.hoa"
        f.write_text(to_spot(model["formula"]) + "\n")
        t0 = time.perf_counter()
        p = subprocess.run(["sh", "-c", f"ulimit -v {MEM_CAP // 1024}; exec timeout -s KILL 900 "
                            f"/usr/bin/time -f 'TIME %M %e %x' {SPOT_BIN} -F {f} -H > {hoa}"],
                           capture_output=True, text=True)
        spot_s = time.perf_counter() - t0
        t = [l for l in p.stderr.splitlines() if l.startswith("TIME")]
        if p.returncode != 0 or "--BODY--" not in hoa.read_text(errors="replace"):
            res = {**cfg, "status": "cap", "failure_reason": f"Spot alone failed rc={p.returncode}: {p.stderr[-200:]}"}
        else:
            la = loadavg()
            res = run_worker({**cfg, "hoa_path": str(hoa)})
            res.update(loadavg_start=la, loadavg_end=loadavg())
            res.pop("hoa_path", None)
        res.update(two_step=True, spot_alone_s=spot_s,
                   spot_alone_maxrss_bytes=int(t[-1].split()[1]) * 1024 if t else None,
                   _cfg_keys=sorted(cfg))
    append_jsonl(OUT, res)
    print(cfg["model_id"], res["status"], res.get("dfa_states"), res.get("prefixes"),
          res.get("stopnow_mismatch"), res.get("final_mismatch"), (res.get("failure_reason") or "")[:120], flush=True)
