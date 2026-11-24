"""Decode BPIC 2017 (slim XES) into activity codes over the frozen model's alphabet.

Code j < 9 = model activity a_j (the frozen `activity_map`), 9 = "other"
(any activity outside the model). Padding is -1. Output:
data/crisp/bpic2017_codes.npz (codes, lengths) and a stats JSON.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
MODEL_ID = "bpic2017_loan__i0.75__s0.8"
LOG = REPO / "data/winkler_pm/slim/bpic2017_loan.xes.gz"
OUT = REPO / "data/crisp/bpic2017_codes.npz"


def main(stats_path: str):
    model = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
    names = model["activity_names"]
    amap = {act: names.index(sym) for act, sym in model["activity_map"].items()}
    other = len(names)
    traces, cur = [], None
    for ev, el in iterparse(gzip.open(LOG), events=("start", "end")):
        tag = el.tag.split("}")[-1]
        if ev == "start" and tag == "trace":
            cur = []
        elif ev == "end" and tag == "event":
            for c in el:
                if c.get("key") == "concept:name":
                    cur.append(amap.get(c.get("value"), other))
            el.clear()
        elif ev == "end" and tag == "trace":
            traces.append(cur)
            el.clear()
    lens = np.array([len(t) for t in traces], dtype=np.int64)
    codes = np.full((len(traces), int(lens.max())), -1, dtype=np.int8)
    for i, t in enumerate(traces):
        codes[i, : len(t)] = t
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, codes=codes, lengths=lens)
    q = lambda p: int(np.quantile(lens, p, method="lower"))  # noqa: E731
    in_model = int(((codes >= 0) & (codes < other)).sum())
    stats = {
        "log": str(LOG.relative_to(REPO)),
        "log_sha256": hashlib.sha256(LOG.read_bytes()).hexdigest(),
        "model": MODEL_ID, "constraints": model["n_constraints"],
        "propositions": names, "activity_map": model["activity_map"],
        "cases": len(traces), "events": int(lens.sum()),
        "length": {"min": int(lens.min()), "p10": q(.1), "p25": q(.25), "median": q(.5),
                   "p75": q(.75), "p90": q(.9), "p99": q(.99), "max": int(lens.max()),
                   "mean": float(lens.mean())},
        "events_on_model_activities": in_model, "fraction_on_model": in_model / int(lens.sum()),
        "unique_projected_cases": len({tuple(t) for t in traces}),
        "projection": "one-hot over the 9 model propositions; every other activity -> 'other' (all false)",
    }
    Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
    Path(stats_path).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["length"]), stats["cases"], stats["unique_projected_cases"])


if __name__ == "__main__":
    main(sys.argv[1])
