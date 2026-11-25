"""Phase 2, queue item 2: independent replay of the frozen root stop-now bits.

python experiments/crisp/replay_root_bits.py [--out results/crisp/p2_replay]

For every frozen root-network run with per-prefix bits
- results/declare_pilot/run1 and run1_big (41 pilot models), and
- results/winkler_pm/run_<setting>/ for the satisfiable s0.8 settings
  (i0.75__s0.8, i0.9__s0.8, i0.75__s0.8__G),
build only the Spot 2.16.3 table of the model formula (one-hot over the
model's activity names plus 'other') in a fresh worker (2.5 GB RSS watchdog,
Spot 900 s) and compare the table's stop-now bit with the frozen bit at every
prefix of every test trace. No root network is rebuilt. Deterministic, no
timing claim. Rows go to <out>/raw/replay.jsonl (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import BUILD_TIMEOUT_S, REPO, append_jsonl, loadavg, manifest, read_jsonl, run_worker  # noqa: E402

SOURCES = [
    ("pilot", "results/declare_pilot/models.json", "results/declare_pilot/run1"),
    ("pilot", "results/declare_pilot/models.json", "results/declare_pilot/run1_big"),
    ("pm_i0.75__s0.8", "results/winkler_pm/models_i0.75__s0.8.json", "results/winkler_pm/run_i0.75__s0.8"),
    ("pm_i0.9__s0.8", "results/winkler_pm/models_i0.9__s0.8.json", "results/winkler_pm/run_i0.9__s0.8"),
    ("pm_i0.75__s0.8__G", "results/winkler_pm/models_i0.75__s0.8__G.json",
     "results/winkler_pm/run_i0.75__s0.8__G"),
]


def configs():
    for setting, models, run in SOURCES:
        ids = {m["id"] for m in json.load(open(REPO / models))}
        for f in sorted((REPO / run).glob("*.root.json")):
            mid = f.name[: -len(".root.json")]
            if mid not in ids:
                print(f"skip {f}: model id not in {models}", flush=True)
                continue
            yield {"task": "replay", "setting": setting, "model_id": mid, "models": str(REPO / models),
                   "root_json": str(f), "spot_timeout_s": BUILD_TIMEOUT_S, "rep": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/crisp/p2_replay"))
    a = ap.parse_args()
    out = Path(a.out)
    path = out / "raw" / "replay.jsonl"
    (out / "manifests").mkdir(parents=True, exist_ok=True)
    (out / "manifests" / f"replay_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(
        json.dumps(manifest({"grid": "replay", "phase": 2}), indent=1))
    done = {(r["setting"], r["model_id"], r["root_json"]) for r in read_jsonl(path)}
    cfgs = list(configs())
    print(f"[replay] {len(cfgs)} frozen root runs, {len(done)} done", flush=True)
    for i, cfg in enumerate(cfgs):
        if (cfg["setting"], cfg["model_id"], cfg["root_json"]) in done:
            continue
        la = loadavg()
        res = run_worker(cfg)
        res.update(_cfg_keys=sorted(cfg), loadavg_start=la, loadavg_end=loadavg())
        append_jsonl(path, res)
        print(f"[replay] {i + 1}/{len(cfgs)} {cfg['setting']} {cfg['model_id']} -> {res['status']} "
              f"states={res.get('dfa_states')} prefixes={res.get('prefixes')} "
              f"mismatch={res.get('stopnow_mismatch')} {res.get('failure_reason', '')[:100]} "
              f"({res.get('worker_wall_s', 0):.1f}s)", flush=True)


if __name__ == "__main__":
    main()
