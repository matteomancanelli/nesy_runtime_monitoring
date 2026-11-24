"""Real-log level 1: per-constraint admission and agreement with the Spot DFA.

python reallog_constraints.py <out_dir> [--sample 200]

For each of the 478 constraints of bpic2017_loan__i0.75__s0.8:
- Spot table of the constraint over one-hot letters of its own atoms plus
  "other" (every event outside the constraint's atoms; exact, because the
  constraint only reads its atoms).
- Admission (offline; MONA inside src/, D-c): O = certify_rule_runner(φ);
  B = certify_rule_runner(skeleton of eventize(φ)); B+ additionally builds
  its exact-online head; P is always admitted.
- Agreement with the Spot table, for O (admitted or not), B, B+ (if
  admitted) and P:
  * final verdict on EVERY distinct projected case (batch_run, capacity),
    weighted by case counts;
  * three-valued step labels (step-only pass) and the stop-now bit at every
    prefix (batch_run of each prefix as a complete trace) on a seeded sample
    of distinct projected cases.
Not a timing run. One process; writes <out>/constraints.jsonl (resumable).
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import REPO, append_jsonl, read_jsonl, set_torch_threads, setup_worker_env  # noqa: E402

setup_worker_env()
import numpy as np  # noqa: E402

set_torch_threads()
from monitors import DFAMonitor, RRMonitor  # noqa: E402

MODELS = REPO / "results/winkler_pm/models_i0.75__s0.8.json"
MODEL_ID = "bpic2017_loan__i0.75__s0.8"


def projected(codes, lens, atom_idx):
    """Distinct projected cases over the constraint atoms -> (bits, lengths, weights)."""
    lut = np.full(11, len(atom_idx), dtype=np.int8)  # codes 0..9 plus padding (-1 -> index 10)
    for j, a in enumerate(atom_idx):
        lut[a] = j
    c = lut[codes]  # padding -1 maps to lut[-1] = 'other', masked by length below
    rows = Counter()
    for i in range(len(lens)):
        rows[c[i, : lens[i]].tobytes()] += 1
    keys = list(rows)
    L = np.array([len(k) for k in keys])
    order = np.argsort(L, kind="stable")  # sort by length to limit padding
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


def main(out_dir, sample=200):
    out = Path(out_dir)
    path = out / "constraints.jsonl"
    done = {r["index"] for r in read_jsonl(path)}
    model = next(m for m in json.load(open(MODELS)) if m["id"] == MODEL_ID)
    z = np.load(REPO / "data/crisp/bpic2017_codes.npz")
    codes, lens = z["codes"], z["lengths"]
    cache = {}
    from src.monitors.rulerunner.bounded import eventize_bounded_islands
    from src.monitors.rulerunner.equivalence import certify_rule_runner

    for idx, (name, formula) in enumerate(model["constraints"]):
        if idx in done:
            continue
        t0 = time.perf_counter()
        atoms = tuple(sorted(set(re.findall(r"\ba\d\b", formula)), key=lambda a: int(a[1:])))
        key = atoms
        if key not in cache:
            cache[key] = projected(codes, lens, [int(a[1:]) for a in atoms])
        bits, L, w = cache[key]
        rng = np.random.default_rng(idx)
        samp = np.sort(rng.choice(len(L), size=min(sample, len(L)), replace=False))
        row = {"index": idx, "name": name, "template": name.split("[")[0], "formula": formula,
               "atoms": atoms, "distinct_projected_cases": int(len(L)), "cases": int(w.sum()),
               "sample": int(len(samp))}
        ref = DFAMonitor(formula, atoms, "onehot")
        row["dfa_states"] = ref.table.n_states
        exp_final = np.concatenate([ref.labels(bits[s, : L[s].max()], L[s]).final for s in chunks(len(L), 4096)])
        sb, sl = bits[samp][:, : L[samp].max()], L[samp]
        exp_s = ref.labels(sb, sl)
        valid = np.arange(sb.shape[1])[None, :] < sl[:, None]
        row["dfa_accept_cases"] = int(w[exp_final].sum())
        # Admission (MONA inside src/).
        adm = {"P": True}
        t = time.perf_counter()
        try:
            r = certify_rule_runner(formula)
            adm["O"] = bool(r.language_equivalent and r.prefix_sound)
            row["O_online_equivalent"] = bool(r.online_equivalent)
        except Exception as exc:  # noqa: BLE001
            adm["O"] = False
            row["O_admission_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["O_admission_s"] = time.perf_counter() - t
        t = time.perf_counter()
        try:
            ev = eventize_bounded_islands(formula)
            r = certify_rule_runner(ev.skeleton)
            adm["B"] = bool(r.language_equivalent and r.prefix_sound)
            row["B_skeleton"] = ev.skeleton
            row["B_horizon"] = ev.horizon
        except Exception as exc:  # noqa: BLE001
            adm["B"] = False
            row["B_admission_error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["B_admission_s"] = time.perf_counter() - t
        adm["B+"] = adm["B"]
        for mon in ("O", "B", "B+", "P"):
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
        append_jsonl(path, row)
        print(f"{idx} {name} distinct={len(L)} "
              + " ".join(f"{k}:{'A' if row[k]['admitted'] else '-'}{row[k].get('final_mismatch_cases', '')}"
                         for k in ("O", "B", "B+", "P"))
              + f" ({row['seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    s = int(args[args.index("--sample") + 1]) if "--sample" in args else 200
    main(args[0], s)
