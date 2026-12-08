"""Stage 0 driver: pools, correctness checks, search units, estimate, equivalence, summary.

Everything writes under results/repair/stage0_v1/ and is resumable:
- pools/       one npz+json per (family, target); existing files are skipped.
- tasks/       one json per (family, task index); generated on first use.
- units_w*.jsonl  one record per (family, task, method, noise) unit, appended
               and fsynced; a recorded unit is never recomputed.
- equiv.jsonl  one record per (family, task, candidate) Spot check.

Subcommands (run from the repo root, nesy-monitoring python, 1 thread):
  config      write config.json (refuses to overwrite a different one)
  pools       build all trace pools
  check       step-3 correctness checks -> checks.json
  search      --n N --worker k --workers W [--phase smoke|full]
  estimate    smoke units -> estimate.json (task count per family, >= 100)
  equiv       Spot equivalence of every successful candidate (1 process)
  summarize   summary.json + summary.txt with the decision

The full pipeline is experiments/repair/stage0_go.sh (single resume command).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import resource
import socket
import sys
import time
from pathlib import Path

import numpy as np

from experiments.repair import stage0_data as D
from experiments.repair.stage0_core import Evaluator, Store
from experiments.repair.stage0_search import BUDGET, METHODS, is_success

REPO = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("STAGE0_OUT", REPO / "results/repair/stage0_v1"))  # override only for code tests
POOLS = Path(os.environ.get("STAGE0_POOLS", OUT / "pools"))
TASKS = OUT / "tasks"
CLAIMS = OUT / "claims"
N_FULL = 300
N_SMOKE = 10
N_MIN = 100
CPU_HOURS_MAX = 12.0
KS = (10, 100, 1_000, 10_000, 100_000)
METHOD_NAMES = ("S0", "S1")
NOISES = (0, 10)
MEM_PAUSE_MB = 1536
RSS_CAP = 1 << 30


# ---------------------------------------------------------------------------
# Frozen definitions
# ---------------------------------------------------------------------------

CONFIG = {
    "name": "stage0_v1",
    "frozen": "2026-12-05, before the first timed task",
    "question": "Does matched symbolic search leave headroom for a learned ranker on hard repair tasks?",
    "families": {
        "D": "H7 plants (results/learn_spec_b/h7b_v1/plants.jsonl), seeds 0-9, sizes 8 and 16; train(800)/test(1000) splits replayed with H7 code, sha256 checked",
        "P": "Dwyer patterns x scopes (absence, existence, universality, precedence, response x global, before, after, between, after_until; 2898 instances over 6 activities); log from H7's workflow simulator (6 activities, 1100 traces); mined at 100% support on log[:300]; planted with H7 plant_constraints/Proposals/sample_split on log[300:]",
        "BPIC": "results/winkler_pm/models_i0.9__s0.8.json model bpic2017_loan__i0.9__s0.8 (478 constraints, 9 activities + 'o' for others); 1100 real traces sampled from data/crisp/bpic2017_codes.npz; planted as P",
    },
    "targets_per_family": 20,
    "target_index": "t = 0..19: seed = t // 2, size = 8 if t even else 16 (8 is the prefix of the 16 plant)",
    "tasks_per_family": {"planned": N_FULL, "min_after_shrink": N_MIN,
                         "shrink_rule": "if the smoke estimate exceeds 12 CPU-hours for all families, keep the prefix i < n with the largest n in [100, 300] that fits; never below 100"},
    "task_definition": {
        "index": "i = 0..n-1; target t = i % 20; kind = single if i % 3 == 0 else double; rng = random.Random(f'stage0-{family}-{i}')",
        "training_sample": "25 positive + 25 negative traces drawn from the target's train pool (clean labels = target verdicts), shuffled",
        "noise": "10%: labels of 5 of the 50 traces flipped (rng.sample); 0%: clean labels",
        "edit_atoms": "atoms of the target + the first family activity (in atom_code order) not used by the target",
        "corruption": "single: one uniform edit of the target; double: e1 uniform, e2 uniform among edits of e1(target) at a path disjoint from e1's path",
        "rejections": "identity; invisible (corrupted formula already a success under the clean or the noisy labels); for doubles, not interacting = some single edit of the corrupted formula is a success under the clean labels",
        "max_attempts": D.MAX_ATTEMPTS,
        "failed_generation": "task excluded from all denominators and reported per family",
        "held_out": "all Stage 0 tasks are held out: nothing is trained in Stage 0",
    },
    "grammar": {
        "closed_under_inverses": True,
        "edits_cost1": ["atom_sub p->q (q in edit atoms)", "negate u->!u", "unnegate !x->x",
                         "unary_swap within {X, WX, F, G}", "binary_swap all ordered pairs within {&, |, ->}, U<->R",
                         "insert_unary u->O(u), O in {X, WX, F, G}", "delete_unary O(x)->x"],
        "edits_cost2": ["insert_literal u->(u op l), op in {&, |}, l in {p, !p}",
                         "delete_literal (x op l)->x, l a literal"],
        "no_conjunct_level_edits": "dropped: not closable under inverses across libraries",
        "generator_order": "occurrences in pre-order; at each occurrence edit types in the listed order, arguments in sorted order",
    },
    "verifier": "Stage 0 numpy table (experiments/repair/stage0_core.py), LTLf finite-trace semantics, incremental ancestor-only check; identical object for S0 and S1",
    "evaluation": "verdicts of one new candidate on the 50 training traces; candidates identified by structural hash; a candidate already evaluated in the unit is skipped and not counted",
    "budget_evaluations": BUDGET,
    "max_edit_depth": 2,
    "success": "#training traces where candidate verdict == the unit's labels >= the same count for the planted formula under those labels (clean: 50/50; noisy: the planted formula's agreement with the noisy labels, 45/50)",
    "methods": {
        "S0": "cost-ordered BFS: all single edits of psi0 in (cost, generator order); then for each level-1 candidate in that order, its single edits in (cost, generator order)",
        "S1": "sensitivity localiser, best-first: frontier key (training errors, depth, creation order); children of B = sites ordered by (-fix, -depth, pre-order), edits within a site in (cost, generator order); fix(u) = misclassified traces corrected by replacing u with true or false; sensitivity checks timed but not counted as evaluations; no learned or fitted prior",
        "same_information": "both receive the corrupted formula, the edit atoms, the 50 training traces and the unit's labels, nothing else",
    },
    "unit": "(family, task, method, noise); one JSONL record each",
    "metrics": {
        "success_at_k": list(KS),
        "evaluations_to_success": "evals counter at the first success",
        "time_to_success": "wall seconds from method start to first success, including S1 sensitivity checks; failures = +inf",
        "exact_recovery": "found candidate structurally identical to the planted formula (same parse tree)",
        "language_equivalence": "Spot 2.16.3 ltlf2dfa on !((target) <-> (candidate)) over the family's one-hot letters (+ all-false letter for BPIC 'o'); 600 MB address-space cap, 60 s per check; failures reported as unknown; checked for every successful unit (deduplicated by candidate)",
        "test_agreement": "fraction of the 1000 test traces (clean labels) on which the found candidate agrees with the planted formula",
    },
    "decision": {
        "h": "per family f: h_f = 1 - success@100(S1) over double units of f, pooled over noise 0 and 10 (also reported per noise level)",
        "no_go_1": "h_f < 0.20 in every family",
        "no_go_2": "median over all double units (all families, both noise levels) of S0 time to success < 1 s (failures +inf); also reported per family",
        "otherwise": "headroom exists; Stage 1 becomes a candidate and needs separate approval",
        "confidence": "Wilson 95% interval for each h_f; bootstrap 95% interval (2000 resamples, seed 0) for the median S0 time",
        "reading": "result reported as headroom (or not) for a ranker, not as evidence that learning works; no headroom closes the route",
    },
    "smoke": "tasks i < 10 per family, identical definitions; its units are the first units of the full run and are not recomputed",
    "order": "units processed task by task: i ascending, families interleaved (D, P, BPIC), then S0 then S1, noise 0 then 10",
    "resources": {"processes": 2, "threads_per_process": 1, "address_space_cap_bytes": RSS_CAP,
                  "pause_if_MemAvailable_below_MB": MEM_PAUSE_MB,
                  "equivalence_pass": "1 python process + 1 Spot child (cap 600 MB)"},
    "code": ["experiments/repair/stage0_core.py", "stage0_grammar.py", "stage0_data.py",
             "stage0_search.py", "stage0_equiv.py", "stage0_run.py", "stage0_go.sh", "stage0_waiter.sh"],
}


def cmd_config(_a) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "config.json"
    text = json.dumps(CONFIG, indent=1)
    if p.exists():
        if p.read_text() != text:
            sys.exit("config.json exists and differs from the code: definitions are frozen; stop and report")
        print("config.json unchanged")
        return
    p.write_text(text)
    print("wrote", p)


def assert_frozen() -> None:
    p = OUT / "config.json"
    if not p.exists() or p.read_text() != json.dumps(CONFIG, indent=1):
        sys.exit("config.json missing or differs from the code; refusing to run")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def mem_available_mb() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 1 << 30


def wait_for_memory() -> None:
    paused = False
    while mem_available_mb() < MEM_PAUSE_MB:
        if not paused:
            log(f"PAUSE MemAvailable {mem_available_mb()} MB < {MEM_PAUSE_MB} MB")
            paused = True
        time.sleep(60)
    if paused:
        log(f"RESUME MemAvailable {mem_available_mb()} MB")


def rss_watchdog() -> None:
    """Exit (code 75) if this process's resident set exceeds 1 GB; checked every 2 s."""
    import threading

    page = os.sysconf("SC_PAGE_SIZE")

    def watch():
        while True:
            rss = int(Path("/proc/self/statm").read_text().split()[1]) * page
            if rss > RSS_CAP:
                log(f"RSS cap: {rss >> 20} MB > {RSS_CAP >> 20} MB, exiting")
                os._exit(75)
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()


def cap_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (RSS_CAP, RSS_CAP))


def append(path: Path, rec: dict) -> None:
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            torn = f.read(1) != b"\n"  # power cut mid-write: start a fresh line
    with open(path, "a") as f:
        f.write(("\n" if torn else "") + json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(paths) -> list[dict]:
    out = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # torn last line after a power cut
    return out


def unit_records() -> dict[tuple, dict]:
    recs = {}
    for r in read_jsonl(sorted(OUT.glob("units_w*.jsonl"))):
        recs.setdefault((r["family"], r["task"], r["method"], r["noise"]), r)
    return recs


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(text)
    os.replace(tmp, path)


def get_task(family: str, i: int) -> dict:
    TASKS.mkdir(parents=True, exist_ok=True)
    p = TASKS / f"{family}_{i:03d}.json"
    if p.exists():
        return json.loads(p.read_text())
    text = json.dumps(D.make_task(POOLS, family, i))
    atomic_write(p, text)
    return json.loads(text)  # same types as a reloaded task (string keys in "need")


def task_inputs(task: dict):
    """Rebuild (meta, arrays, codes, lengths, y0, y1) from a task record."""
    meta, arr = D.load_pool(POOLS, task["family"], task["t"])
    idx = task["train_idx"]
    codes = arr["train_events"][idx]
    lengths = (codes >= 0).sum(axis=1)
    codes = codes[:, : int(lengths.max())]
    y0 = arr["train_labels"][idx].astype(bool)
    y1 = y0.copy()
    y1[task["flips"]] = ~y1[task["flips"]]
    return meta, arr, codes, lengths, y0, y1


def test_agreement(s: Store, cand: int, target: int, arr, atom_code) -> float:
    ev = arr["test_events"]
    lengths = (ev >= 0).sum(axis=1)
    e = Evaluator(s, ev[:, : int(lengths.max())].astype(np.int16), lengths, atom_code,
                  cache_bytes=32 << 20)
    return float((e.verdict(cand) == e.verdict(target)).mean())


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------

def cmd_pools(_a) -> None:
    for fam in D.FAMILIES:
        t0 = time.perf_counter()
        D.build_pools(POOLS, fam)
        log(f"pools {fam} done in {time.perf_counter() - t0:.0f}s")


def cmd_check(a) -> None:
    """Step-3 checks. Planted-formula and success-definition checks on 20 tasks per family."""
    assert_frozen()
    res = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "families": {}}
    for fam in D.FAMILIES:
        rows = []
        for i in range(a.n):
            task = get_task(fam, i)
            if task.get("failed"):
                rows.append({"task": i, "failed": True})
                continue
            meta, arr, codes, lengths, y0, y1 = task_inputs(task)
            s = Store()
            ev = Evaluator(s, codes, lengths, meta["atom_code"])
            target = s.from_str(task["target"])
            psi = s.from_str(task["corrupted"])
            vt = ev.verdict(target)
            need = {int(k): v for k, v in task["need"].items()}
            row = {
                "task": i, "kind": task["kind"], "size": task["target_size"],
                "planted_clean_correct": int((vt == y0).sum()),
                "planted_noisy_correct": int((vt == y1).sum()),
                "planted_test_agreement_with_labels": float(
                    (Evaluator(s, arr["test_events"].astype(np.int16), (arr["test_events"] >= 0).sum(axis=1),
                               meta["atom_code"]).verdict(target) == arr["test_labels"].astype(bool)).mean()),
                "planted_is_success": [is_success(vt, y0, need[0]), is_success(vt, y1, need[10])],
                "corrupted_is_success": [is_success(ev.verdict(psi), y0, need[0]),
                                         is_success(ev.verdict(psi), y1, need[10])],
                "reparse_identical": s.to_str(s.from_str(s.to_str(target))) == s.to_str(target),
            }
            rows.append(row)
        ok = [r for r in rows if not r.get("failed")]
        res["families"][fam] = {
            "rows": rows,
            "all_planted_50_of_50_clean": all(r["planted_clean_correct"] == 50 for r in ok),
            "all_planted_45_of_50_noisy": all(r["planted_noisy_correct"] == 45 for r in ok),
            "all_planted_test_1.0": all(r["planted_test_agreement_with_labels"] == 1.0 for r in ok),
            "all_planted_success_both": all(all(r["planted_is_success"]) for r in ok),
            "no_corrupted_success": not any(any(r["corrupted_is_success"]) for r in ok),
            "failed_generation": len(rows) - len(ok),
        }
        log(f"check {fam}: " + json.dumps({k: v for k, v in res["families"][fam].items() if k != "rows"}))
    res["S0_S1_success_definition"] = (
        "both methods call stage0_search.is_success with the same (labels, need); "
        "test_stage0.py::test_methods_agree_on_success re-verifies found candidates with a fresh evaluator")
    flags = [v for f in res["families"].values() for k, v in f.items() if k.startswith(("all_", "no_"))]
    res["passed"] = all(flags)
    atomic_write(OUT / "checks.json", json.dumps(res, indent=1))
    if not res["passed"]:
        sys.exit(3)


def cmd_spotcheck(a) -> None:
    """Spot equivalence vs brute force over all traces of length 1..6 (6 one-hot letters)."""
    import itertools

    from experiments.repair.stage0_equiv import equivalent, letters_for
    from experiments.repair.stage0_grammar import edits

    acts = [f"t{i}" for i in range(6)]
    ac = {x: i for i, x in enumerate(acts)}
    words = [w for L in range(1, 7) for w in itertools.product(range(6), repeat=L)]
    codes = np.full((len(words), 6), -1, np.int16)
    for j, w in enumerate(words):
        codes[j, : len(w)] = w
    lengths = (codes >= 0).sum(axis=1)
    rng = random.Random("stage0-spotcheck")

    def rand_f(d):
        if d == 0 or rng.random() < 0.25:
            return rng.choice(acts)
        op = rng.choice(["!", "&", "|", "->", "X", "WX", "F", "G", "U", "R"])
        if op == "!":
            return f"!({rand_f(d - 1)})"
        if op in ("X", "WX", "F", "G"):
            return f"{op}({rand_f(d - 1)})"
        return f"({rand_f(d - 1)} {op} {rand_f(d - 1)})"

    rows = []
    while len(rows) < a.n:
        s = Store()
        ev = Evaluator(s, codes, lengths, ac, cache_bytes=16 << 20)
        f = s.from_str(rand_f(3))
        es = edits(s, f, acts[:3])
        e = es[rng.randrange(len(es))]
        g = s.replace(f, e.path, e.new)
        brute = "equal" if np.array_equal(ev.verdict(f), ev.verdict(g)) else "different"
        if sum(r["brute_le6"] == brute for r in rows) >= a.n // 2:
            continue  # keep the sample balanced between equal and different pairs
        spot, sec = equivalent(s.to_str(f), s.to_str(g), letters_for(acts, ac))
        rows.append({"a": s.to_str(f), "b": s.to_str(g), "brute_le6": brute, "spot": spot,
                     "seconds": sec, "agree": spot == brute})
        log(f"spotcheck {len(rows)}: brute={brute} spot={spot} {sec:.2f}s")
    res = {"pairs": len(rows), "agree": sum(r["agree"] for r in rows), "rows": rows,
           "note": "brute force covers all 55,986 traces of length 1-6; 'different' by brute force is definitive, 'equal' is up to length 6"}
    atomic_write(OUT / "spotcheck.json", json.dumps(res, indent=1))
    log(f"spotcheck agree {res['agree']}/{res['pairs']}")
    if res["agree"] != res["pairs"]:
        sys.exit(3)


def run_unit(task: dict, method: str, noise: int, budget: int) -> dict:
    meta, arr, codes, lengths, y0, y1 = task_inputs(task)
    y = y0 if noise == 0 else y1
    need = int(task["need"][str(noise)])
    s = Store()
    ev = Evaluator(s, codes, lengths, meta["atom_code"])
    psi0 = s.from_str(task["corrupted"])
    target = s.from_str(task["target"])
    c0, w0 = time.process_time(), time.perf_counter()
    r = METHODS[method](s, ev, psi0, task["edit_atoms"], y, need, budget=budget)
    cpu, wall = time.process_time() - c0, time.perf_counter() - w0
    rec = {
        "family": task["family"], "task": task["task"], "t": task["t"], "kind": task["kind"],
        "method": method, "noise": noise, "target_size": task["target_size"], "need": need,
        "budget": budget, "evals": r.evals, "success": r.success_at is not None,
        "success_at": r.success_at, "time_to_success": r.time_to_success,
        "wall": wall, "cpu": cpu, "sens_checks": r.sens_checks, "sens_time": r.sens_time,
        "expanded": r.expanded, "store_nodes": len(s.keys),
        "trace_len_max": int(lengths.max()),
    }
    if r.found is not None:
        base, path, new, descs = r.found
        cand = s.replace(base, path, new)
        rec.update({
            "found": s.to_str(cand), "found_edits": descs,
            "exact_recovery": cand == target,
            "train_correct_clean": int((ev.verdict(cand) == y0).sum()),
            "test_agreement": test_agreement(s, cand, target, arr, meta["atom_code"]),
        })
    rec["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return rec


def claim(name: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(CLAIMS / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def cmd_search(a) -> None:
    assert_frozen()
    cap_memory()
    out = OUT / f"units_w{a.worker}.jsonl"
    done = set(unit_records())
    log(f"worker {a.worker} start n={a.n} phase={a.phase} done_units={len(done)} host={socket.gethostname()}")
    for i in range(a.n):
        for fam in D.FAMILIES:
            keys = [(fam, i, m, z) for m in METHOD_NAMES for z in NOISES]
            if all(k in done for k in keys):
                continue
            if not claim(f"{fam}_{i:03d}"):
                continue
            wait_for_memory()
            g0 = time.perf_counter()
            task = get_task(fam, i)
            gen = task.get("gen_s", time.perf_counter() - g0)  # generation cost, also when the task file came from `check`
            if task.get("failed"):
                for k in keys:
                    if k not in done:
                        append(out, {"family": fam, "task": i, "method": k[2], "noise": k[3],
                                     "kind": task["kind"], "failed_generation": True,
                                     "phase": a.phase, "worker": a.worker})
                        done.add(k)
                log(f"{fam} {i} generation failed: {task['rejections']}")
                continue
            for k in keys:
                if k in done:
                    continue
                wait_for_memory()
                rec = run_unit(task, k[2], k[3], a.budget)
                rec.update({"phase": a.phase, "worker": a.worker, "task_gen_s": gen,
                            "task_attempts": task["attempts"],
                            "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
                append(out, rec)
                done.add(k)
                gen = 0.0
            log(f"{fam} {i} {task['kind']} done")
    log(f"worker {a.worker} finished")


def cmd_estimate(_a) -> None:
    assert_frozen()
    recs = [r for r in unit_records().values() if r["task"] < N_SMOKE]
    est = {"smoke_units": len(recs), "families": {}}
    total_per_task = 0.0
    for fam in D.FAMILIES:
        rs = [r for r in recs if r["family"] == fam and not r.get("failed_generation")]
        tasks = {r["task"] for r in rs}
        cpu = sum(r["cpu"] for r in rs) + sum(r.get("task_gen_s", 0.0) for r in rs)
        evals = sum(r["evals"] for r in rs)
        search_cpu = sum(r["cpu"] - r["sens_time"] for r in rs)
        per_task = cpu / max(1, len(tasks))
        total_per_task += per_task
        est["families"][fam] = {
            "tasks": len(tasks), "units": len(rs), "cpu_s": cpu, "cpu_s_per_task": per_task,
            "evals": evals, "ms_per_eval": 1000 * search_cpu / max(1, evals),
            "report_estimate_ms_per_eval": [0.1, 0.5],
            "success_rate": float(np.mean([r["success"] for r in rs])) if rs else None,
            "maxrss_mb": max((r["maxrss_mb"] for r in rs), default=None),
        }
    eq = [r for r in read_jsonl([OUT / "equiv.jsonl"]) if r["task"] < N_SMOKE]
    # Spot seconds per task index, summed over the three families (as total_per_task)
    equiv_s_per_task = sum(r["seconds"] for r in eq) / max(1, len({r["task"] for r in recs}))
    est["equiv_checks"] = len(eq)
    est["equiv_unknown"] = sum(1 for r in eq if str(r["verdict"]).startswith("unknown"))
    budget_s = CPU_HOURS_MAX * 3600
    full = N_FULL * (total_per_task + equiv_s_per_task)
    n = N_FULL if full <= budget_s else max(N_MIN, int(budget_s // (total_per_task + equiv_s_per_task)))
    est.update({
        "cpu_s_per_task_all_families": total_per_task,
        "equiv_s_per_task_measured": equiv_s_per_task,
        "projected_cpu_hours_at_300": full / 3600,
        "n_tasks_per_family": n,
        "shrunk": n < N_FULL,
        "projected_cpu_hours_at_n": n * (total_per_task + equiv_s_per_task) / 3600,
        "exceeds_12h_even_at_min": n == N_MIN and full * N_MIN / N_FULL > budget_s,
        "written": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    atomic_write(OUT / "estimate.json", json.dumps(est, indent=1))
    log("estimate " + json.dumps({k: v for k, v in est.items() if k != "families"}))
    print(n)


def cmd_equiv(_a) -> None:
    assert_frozen()
    from experiments.repair.stage0_equiv import equivalent, letters_for

    out = OUT / "equiv.jsonl"
    done = {(r["family"], r["task"], r["found"]) for r in read_jsonl([out])}
    recs = [r for r in unit_records().values() if r.get("success")]
    recs.sort(key=lambda r: (r["task"], r["family"], r["method"], r["noise"]))
    log(f"equiv start: {len(recs)} successful units, {len(done)} checks done")
    for r in recs:
        key = (r["family"], r["task"], r["found"])
        if key in done:
            continue
        wait_for_memory()
        task = get_task(r["family"], r["task"])
        rec = {"family": r["family"], "task": r["task"], "found": r["found"]}
        if r["exact_recovery"]:
            rec.update({"verdict": "equal", "how": "identical", "seconds": 0.0})
        else:
            meta, *_ = D.load_pool(POOLS, r["family"], task["t"])
            letters = letters_for(meta["activities"], meta["atom_code"])
            verdict, sec = equivalent(task["target"], r["found"], letters)
            rec.update({"verdict": verdict, "how": "spot", "seconds": sec})
        append(out, rec)
        done.add(key)
    log("equiv finished")


def wilson(k: int, n: int, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cmd_summarize(_a) -> None:
    assert_frozen()
    units = [r for r in unit_records().values() if not r.get("failed_generation")]
    assert all(r["budget"] == BUDGET for r in units), "a unit ran with a non-frozen budget"
    failed = [r for r in unit_records().values() if r.get("failed_generation")]
    eq = {(r["family"], r["task"], r["found"]): r["verdict"] for r in read_jsonl([OUT / "equiv.jsonl"])}
    est = json.loads((OUT / "estimate.json").read_text()) if (OUT / "estimate.json").exists() else {}
    n = est.get("n_tasks_per_family", N_FULL)
    units = [r for r in units if r["task"] < n]
    S = {"n_tasks_per_family": n, "units": len(units),
         "failed_generation_tasks": sorted({(r["family"], r["task"]) for r in failed if r["task"] < n}),
         "table": [], "decision": {}}

    def sel(fam=None, kind=None, method=None, noise=None):
        return [r for r in units if (fam is None or r["family"] == fam) and (kind is None or r["kind"] == kind)
                and (method is None or r["method"] == method) and (noise is None or r["noise"] == noise)]

    for fam in D.FAMILIES + (None,):
        for kind in ("single", "double"):
            for method in METHOD_NAMES:
                for noise in (0, 10, None):
                    rs = sel(fam, kind, method, noise)
                    if not rs:
                        continue
                    succ = [r for r in rs if r["success"]]
                    tts = sorted(r["time_to_success"] if r["success"] else math.inf for r in rs)
                    ev = [r["success_at"] for r in succ]
                    eqv = [eq.get((r["family"], r["task"], r.get("found"))) for r in succ]
                    S["table"].append({
                        "family": fam or "all", "kind": kind, "method": method,
                        "noise": "pooled" if noise is None else noise, "units": len(rs),
                        **{f"success@{k}": sum(1 for r in succ if r["success_at"] <= k) / len(rs) for k in KS},
                        "median_evals_to_success": float(np.median(ev)) if ev else None,
                        "median_time_to_success_s": tts[len(tts) // 2] if len(tts) % 2 else
                        (tts[len(tts) // 2 - 1] + tts[len(tts) // 2]) / 2,
                        "exact_recovery": sum(1 for r in succ if r["exact_recovery"]),
                        "equivalent": sum(1 for v in eqv if v == "equal"),
                        "not_equivalent": sum(1 for v in eqv if v == "different"),
                        "equivalence_unknown": sum(1 for v in eqv if v is None or str(v).startswith("unknown")),
                        "mean_test_agreement": float(np.mean([r["test_agreement"] for r in succ])) if succ else None,
                        "cpu_s": sum(r["cpu"] for r in rs),
                    })
    hs = {}
    for fam in D.FAMILIES:
        rs = sel(fam, "double", "S1")
        k = sum(1 for r in rs if r["success"] and r["success_at"] <= 100)
        lo, hi = wilson(len(rs) - k, len(rs))
        hs[fam] = {"units": len(rs), "h": (1 - k / len(rs)) if rs else None, "wilson95": [lo, hi],
                   "by_noise": {z: (1 - sum(1 for r in sel(fam, "double", "S1", z)
                                         if r["success"] and r["success_at"] <= 100)
                                    / max(1, len(sel(fam, "double", "S1", z)))) for z in NOISES}}
    s0 = sel(None, "double", "S0")
    t = np.array([r["time_to_success"] if r["success"] else np.inf for r in s0])
    med = float(np.median(t)) if len(t) else None
    rng = np.random.default_rng(0)
    boots = [float(np.median(rng.choice(t, len(t)))) for _ in range(2000)] if len(t) else []
    per_fam_med = {fam: float(np.median([r["time_to_success"] if r["success"] else np.inf
                                         for r in sel(fam, "double", "S0")]))
                   for fam in D.FAMILIES if sel(fam, "double", "S0")}
    nogo1 = all(v["h"] is not None and v["h"] < 0.20 for v in hs.values())
    nogo2 = med is not None and med < 1.0
    S["decision"] = {
        "h": hs, "S0_median_time_to_success_double_s": med,
        # order statistics, not interpolation: np.percentile interpolates inf - inf to NaN
        "S0_median_bootstrap95": [sorted(boots)[49], sorted(boots)[1949]] if boots else None,
        "S0_double_failure_fraction": [float(np.isinf(t).mean()), list(wilson(int(np.isinf(t).sum()), len(t)))] if len(t) else None,
        "S0_median_by_family": per_fam_med,
        "no_go_1_h_below_0.20_everywhere": nogo1, "no_go_2_S0_median_below_1s": nogo2,
        "verdict": "NO-GO" if (nogo1 or nogo2) else "HEADROOM (Stage 1 candidate, needs approval)",
    }
    atomic_write(OUT / "summary.json", json.dumps(S, indent=1, default=str))
    lines = [f"Stage 0 summary  n={n}/family  units={len(units)}  "
             f"failed-generation tasks={len(S['failed_generation_tasks'])}", ""]
    hdr = ["family", "kind", "method", "noise", "units"] + [f"s@{k}" for k in KS] + \
          ["med_ev", "med_t", "exact", "equiv", "noteq", "unk", "test"]
    lines.append(" ".join(f"{h:>7}" for h in hdr))
    for row in S["table"]:
        vals = [row["family"], row["kind"], row["method"], row["noise"], row["units"]] + \
               [f"{row[f'success@{k}']:.3f}" for k in KS] + \
               [row["median_evals_to_success"], f"{row['median_time_to_success_s']:.3g}",
                row["exact_recovery"], row["equivalent"], row["not_equivalent"],
                row["equivalence_unknown"],
                f"{row['mean_test_agreement']:.3f}" if row["mean_test_agreement"] is not None else "-"]
        lines.append(" ".join(f"{str(v):>7}" for v in vals))
    lines += ["", json.dumps(S["decision"], indent=1, default=str)]
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("config")
    sub.add_parser("pools")
    c = sub.add_parser("check")
    c.add_argument("--n", type=int, default=20)
    s = sub.add_parser("search")
    s.add_argument("--n", type=int, required=True)
    s.add_argument("--worker", type=int, default=0)
    s.add_argument("--phase", default="full")
    s.add_argument("--budget", type=int, default=BUDGET)
    sc = sub.add_parser("spotcheck")
    sc.add_argument("--n", type=int, default=20)
    sub.add_parser("estimate")
    sub.add_parser("equiv")
    sub.add_parser("summarize")
    a = ap.parse_args()
    rss_watchdog()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
