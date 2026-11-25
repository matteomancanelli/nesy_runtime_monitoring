"""Diagnostic for the replay models whose worker was capped while Spot ran.

The replay worker (Python baseline ~0.46 GB) and its Spot child share the
2.5 GB process-tree watchdog. This runs Spot alone, as in the E3 spot grid
(ulimit -v 2.5 GB, 900 s), and records whether it builds and its peak RSS.
It does not replay any bits. Output: results/crisp/p2_replay/raw/spot_alone.jsonl.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import MEM_CAP, REPO, SPOT_BIN, append_jsonl  # noqa: E402
from spot_dfa import to_spot  # noqa: E402

OUT = REPO / "results/crisp/p2_replay/raw/spot_alone.jsonl"
rows = [json.loads(l) for l in open(REPO / "results/crisp/p2_replay/raw/replay.jsonl")]
done = {json.loads(l)["model_id"] for l in open(OUT)} if OUT.exists() else set()
for r in rows:
    if r["status"] == "ok" or r["model_id"] in done:
        continue
    model = next(m for m in json.load(open(r["models"])) if m["id"] == r["model_id"])
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "f.ltlf"
        f.write_text(to_spot(model["formula"]) + "\n")
        cmd = (f"ulimit -v {MEM_CAP // 1024}; exec timeout -s KILL 900 /usr/bin/time -f 'TIME %M %e %x' "
               f"{SPOT_BIN} -F {f} -H > {d}/out.hoa")
        p = subprocess.run(["sh", "-c", cmd], capture_output=True, text=True)
        hoa = (Path(d) / "out.hoa").read_text(errors="replace")
    t = [l for l in p.stderr.splitlines() if l.startswith("TIME")]
    rss, wall = (int(t[-1].split()[1]) * 1024, float(t[-1].split()[2])) if t else (None, None)
    states = next((int(l.split()[1]) for l in hoa.splitlines() if l.startswith("States:")), None)
    res = {"setting": r["setting"], "model_id": r["model_id"], "rc": p.returncode,
           "status": "ok" if p.returncode == 0 and "--BODY--" in hoa else "cap",
           "spot_states": states, "spot_maxrss_bytes": rss, "spot_wall_s": wall,
           "stderr_tail": p.stderr[-300:]}
    append_jsonl(OUT, res)
    print(res["model_id"], res["status"], states, (rss or 0) / 2**20, wall, flush=True)
