"""Phase 3 (WS-A): the real-log per-constraint study (Phase 1 level 1) on any model.

Generalizes reallog_prep.py and reallog_constraints.py without touching them or
their frozen BPIC 2017 outputs. The per-constraint computation is the same as
reallog_constraints.main; the differences are:

- any model of results/winkler_pm/models_i0.75__s0.8.json (--model);
- atoms matched with a\\d+ (the frozen regex a\\d only sees a0..a9; the
  bpic2015 models use a10..a17);
- code lookup table sized to the model (frozen: 11 entries for 9 activities);
- codes in data/crisp/<log>_codes.npz, results in results/crisp/p3_multilog/<model_id>/;
- constraints processed grouped by atom set (a one-entry projection cache, to
  bound memory on long logs); records are keyed by index, so order does not
  change any record;
- admission labelled "admitted" / "not admitted" (MONA answered no) /
  "not certified" (the check raised; a check that never finishes is killed by
  the driver and recorded as timeout); the frozen script mapped exceptions to
  not admitted (none occurred on BPIC 2017);
- before each constraint the worker writes <out>/current.json (index, stage,
  start time) so the driver (p3_multilog.py) can enforce the per-constraint
  wall cap and the RSS cap and record the stage reached;
- if any admitted construction disagrees with Spot, the worker writes
  <out>/BUG.json and exits with code 3 (stop that log; it is a bug report).

python experiments/crisp/reallog_multi.py prep --model <id>
python experiments/crisp/reallog_multi.py run --model <id> [--out DIR] [--only 0-9] [--sample 200]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from xml.etree.ElementTree import iterparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, append_jsonl, read_jsonl  # noqa: E402

MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
DEFAULT_MODEL = "bpic2017_loan__i0.75__s0.8"
OUT_ROOT = REPO / "results/crisp/p3_multilog"
ATOM = re.compile(r"\ba\d+\b")


def log_name(model_id: str) -> str:
    return model_id.split("__")[0]


def codes_path(model_id: str) -> Path:
    return REPO / "data/crisp" / f"{log_name(model_id)}_codes.npz"


def load_model(model_id: str) -> dict:
    return next(m for m in json.load(open(MODELS)) if m["id"] == model_id)


def set_stage(out: Path, index, stage: str, t0: float) -> None:
    """t0 = wall-clock start of the current constraint (the driver's cap clock)."""
    tmp = out / "current.json.tmp"
    tmp.write_text(json.dumps({"index": index, "stage": stage, "started": t0, "stage_started": time.time(),
                               "pid": os.getpid()}))
    tmp.replace(out / "current.json")


# ------------------------------------------------------------------ prep ----
def prep(model_id: str, out: Path) -> None:
    """Same decoding as reallog_prep.py, for any model. Code j < len(names) is
    model proposition names[j]; len(names) is 'other'; padding -1."""
    import numpy as np

    model = load_model(model_id)
    log = REPO / "data/winkler_pm/slim" / f"{log_name(model_id)}.xes.gz"
    names = model["activity_names"]
    amap = {act: names.index(sym) for act, sym in model["activity_map"].items()}
    other = len(names)
    assert other < 127
    traces, cur = [], None
    for ev, el in iterparse(gzip.open(log), events=("start", "end")):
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
    p = codes_path(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, codes=codes, lengths=lens)
    tmp.replace(p)
    q = lambda x: int(np.quantile(lens, x, method="lower"))  # noqa: E731
    in_model = int(((codes >= 0) & (codes < other)).sum())
    stats = {
        "log": str(log.relative_to(REPO)), "log_sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
        "model": model_id, "constraints": model["n_constraints"], "propositions": names,
        "activity_map": model["activity_map"], "cases": len(traces), "events": int(lens.sum()),
        "length": {"min": int(lens.min()), "p10": q(.1), "p25": q(.25), "median": q(.5), "p75": q(.75),
                   "p90": q(.9), "p99": q(.99), "max": int(lens.max()), "mean": float(lens.mean())},
        "events_on_model_activities": in_model, "fraction_on_model": in_model / max(1, int(lens.sum())),
        "unique_projected_cases": len({tuple(t) for t in traces}),
        "projection": f"one-hot over the {other} model propositions; every other activity -> 'other' (all false)",
        "codes": str(p.relative_to(REPO)),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "log_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["length"]), stats["cases"], stats["unique_projected_cases"], flush=True)


# ------------------------------------------------------------- per constraint
def projected(codes, lens, atom_idx, n_codes):
    """Distinct projected cases over the constraint atoms -> (bits, lengths, weights).
    Identical to reallog_constraints.projected except the table size."""
    import numpy as np

    lut = np.full(n_codes + 1, len(atom_idx), dtype=np.int8)  # codes 0..n_codes-1, padding -1 -> last
    for j, a in enumerate(atom_idx):
        lut[a] = j
    c = lut[codes]
    rows = Counter()
    for i in range(len(lens)):
        rows[c[i, : lens[i]].tobytes()] += 1
    keys = list(rows)
    L = np.array([len(k) for k in keys])
    order = np.argsort(L, kind="stable")
    keys = [keys[i] for i in order]
    L = L[order]
    w = np.array([rows[k] for k in keys])
    n = len(atom_idx)
    bits = np.zeros((len(keys), int(L.max()), n), dtype=bool)
    for i, k in enumerate(keys):
        arr = np.frombuffer(k, dtype=np.int8)
        for j in range(n):
            bits[i, : len(arr), j] = arr == j
    return bits, L, w


def chunks(n, size):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


def admitted_disagrees(row) -> list[str]:
    """Constructions that are admitted but disagree with Spot (a bug, not a result)."""
    bad = []
    for mon in ("O", "B", "B+", "P"):
        r = row.get(mon, {})
        if not r.get("admitted") or "final_mismatch_cases" not in r:
            continue
        if (r["final_mismatch_cases"] or r.get("stopnow_mismatch", 0) or r.get("three_mismatch", 0)
                or r.get("three_unsound", 0)):
            bad.append(mon)
    return bad


def run(model_id: str, out: Path, sample: int = 200, only=None) -> int:
    from common import set_torch_threads, setup_worker_env

    setup_worker_env()
    import numpy as np

    set_torch_threads()
    from monitors import DFAMonitor, RRMonitor

    out.mkdir(parents=True, exist_ok=True)
    path = out / "constraints.jsonl"
    if not codes_path(model_id).exists():
        set_stage(out, "prep", "prep", time.time())
        prep(model_id, out)
    done = {r["index"] for r in read_jsonl(path)}
    model = load_model(model_id)
    n_codes = len(model["activity_names"]) + 1  # propositions + other
    z = np.load(codes_path(model_id))
    codes, lens = z["codes"], z["lengths"]
    from src.monitors.rulerunner.bounded import eventize_bounded_islands
    from src.monitors.rulerunner.equivalence import certify_rule_runner

    todo = []
    for idx, (name, formula) in enumerate(model["constraints"]):
        if idx in done or (only is not None and idx not in only):
            continue
        atoms = tuple(sorted(set(ATOM.findall(formula)), key=lambda a: int(a[1:])))
        todo.append((atoms, idx, name, formula))
    todo.sort(key=lambda x: ([int(a[1:]) for a in x[0]], x[1]))
    cache_key, cache_val = None, None
    for atoms, idx, name, formula in todo:
        t0 = time.perf_counter()
        tc = time.time()
        set_stage(out, idx, "project", tc)
        if atoms != cache_key:
            cache_key, cache_val = None, None  # free before building the next one
            cache_val = projected(codes, lens, [int(a[1:]) for a in atoms], n_codes)
            cache_key = atoms
        bits, L, w = cache_val
        rng = np.random.default_rng(idx)
        samp = np.sort(rng.choice(len(L), size=min(sample, len(L)), replace=False))
        row = {"index": idx, "name": name, "template": name.split("[")[0], "formula": formula,
               "atoms": atoms, "distinct_projected_cases": int(len(L)), "cases": int(w.sum()),
               "sample": int(len(samp))}
        set_stage(out, idx, "spot", tc)
        ref = DFAMonitor(formula, atoms, "onehot")
        row["dfa_states"] = ref.table.n_states
        exp_final = np.concatenate([ref.labels(bits[s, : L[s].max()], L[s]).final for s in chunks(len(L), 4096)])
        sb, sl = bits[samp][:, : L[samp].max()], L[samp]
        exp_s = ref.labels(sb, sl)
        valid = np.arange(sb.shape[1])[None, :] < sl[:, None]
        row["dfa_accept_cases"] = int(w[exp_final].sum())
        # Admission (MONA inside src/, D-c).
        adm = {"P": True}
        set_stage(out, idx, "admission_O", tc)
        t = time.perf_counter()
        try:
            r = certify_rule_runner(formula)
            adm["O"] = bool(r.language_equivalent and r.prefix_sound)
            row["O_online_equivalent"] = bool(r.online_equivalent)
            row["O_admission"] = "admitted" if adm["O"] else "not admitted"
        except Exception as exc:  # noqa: BLE001
            adm["O"] = False
            row["O_admission"] = "not certified"
            row["O_admission_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["O_admission_s"] = time.perf_counter() - t
        set_stage(out, idx, "admission_B", tc)
        t = time.perf_counter()
        try:
            ev = eventize_bounded_islands(formula)
            r = certify_rule_runner(ev.skeleton)
            adm["B"] = bool(r.language_equivalent and r.prefix_sound)
            row["B_skeleton"] = ev.skeleton
            row["B_horizon"] = ev.horizon
            row["B_admission"] = "admitted" if adm["B"] else "not admitted"
        except Exception as exc:  # noqa: BLE001
            adm["B"] = False
            row["B_admission"] = "not certified"
            row["B_admission_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["B_admission_s"] = time.perf_counter() - t
        adm["B+"] = adm["B"]
        for mon in ("O", "B", "B+", "P"):
            set_stage(out, idx, f"run_{mon}", tc)
            res = {"admitted": adm[mon]}
            if not adm[mon] and mon != "O":
                row[mon] = res
                continue
            try:
                m = RRMonitor(mon, formula, atoms, "onehot", certificate="auto")
            except Exception as exc:  # noqa: BLE001
                res["build_error"] = f"{type(exc).__name__}: {exc}"[:200]
                if mon == "B+":
                    res["admitted"] = False
                row[mon] = res
                continue
            got = np.concatenate([np.array(m.run(bits[s, : L[s].max()], L[s], "capacity")[0])
                                  for s in chunks(len(L), 512)])
            bad = got != exp_final
            res.update(final_mismatch_distinct=int(bad.sum()), final_mismatch_cases=int(w[bad].sum()))
            lab = m.labels(sb, sl)
            if mon == "B":
                res["three_unsound"] = int(((lab.three != 0) & (lab.three != exp_s.three) & valid).sum())
                res["three_late"] = int(((lab.three == 0) & (exp_s.three != 0) & valid).sum())
            else:
                res["three_mismatch"] = int(((lab.three != exp_s.three) & valid).sum())
            sn = m.prefix_finals(sb, sl)
            res["stopnow_mismatch"] = int(((sn != exp_s.stopnow) & valid).sum())
            res["sample_prefixes"] = int(valid.sum())
            if bad.any():
                i = int(np.flatnonzero(bad)[0])
                wb = bits[i, : L[i]]
                res["witness"] = [atoms[j] if wb[t, j] else None for t in range(L[i])
                                  for j in [int(wb[t].argmax())]]
                res["witness"] = [x if x is not None else "other" for x in res["witness"]]
            row[mon] = res
        row["seconds"] = time.perf_counter() - t0
        row["status"] = "ok"
        row["model_id"] = model_id
        append_jsonl(path, row)
        print(f"{idx} {name} distinct={len(L)} "
              + " ".join(f"{k}:{'A' if row[k]['admitted'] else '-'}{row[k].get('final_mismatch_cases', '')}"
                         for k in ("O", "B", "B+", "P"))
              + f" ({row['seconds']:.1f}s)", flush=True)
        bad_mons = admitted_disagrees(row)
        if bad_mons:
            (out / "BUG.json").write_text(json.dumps({"index": idx, "name": name, "formula": formula,
                                                      "constructions": bad_mons,
                                                      "row": {k: row.get(k) for k in bad_mons}}, indent=1))
            print(f"BUG: admitted {bad_mons} disagree with Spot on constraint {idx}; stopping this log",
                  flush=True)
            return 3
    (out / "current.json").unlink(missing_ok=True)
    return 0


def parse_only(s):
    if s is None:
        return None
    a, _, b = s.partition("-")
    return set(range(int(a), int(b or a) + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="index range, e.g. 0-9")
    ap.add_argument("--sample", type=int, default=200)
    a = ap.parse_args()
    out = Path(a.out) if a.out else OUT_ROOT / a.model
    if a.cmd == "prep":
        prep(a.model, out)
        return 0
    return run(a.model, out, a.sample, parse_only(a.only))


if __name__ == "__main__":
    sys.exit(main())
