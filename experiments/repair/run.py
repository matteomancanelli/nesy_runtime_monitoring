"""WS-D repair desk check: reuse after an edit, and cost of symbolic edit search.

Resumable: each completed unit appends one JSON line; on restart, units whose
key is already present are skipped.

    python -m experiments.repair.run results/repair/desk_v1            # all parts
    python -m experiments.repair.run results/repair/desk_v1 --part reuse
    python -m experiments.repair.run results/repair/desk_v1 --part search

Parts
-----
check   Table evaluator vs ProgressionEngine (lazy progression oracle) on the
        targets and on sampled single edits.  Must report zero mismatches.
reuse   For every single edit of each target: offline-table columns that must
        be recomputed (memoised by structural key) against a full evaluation,
        and the fraction of progression roots / eager residual states of the
        edited formula that already exist for the original.  Plus per-candidate
        timings for table, lazy progression, eager progression DFA and Spot.
search  Planted single and double corruptions; exhaustive symbolic search of
        the single-edit (and, for double corruptions, two-edit) neighbourhood
        with the same table verifier.  Reports neighbourhood size, number of
        train-consistent candidates, exact recovery, held-out agreement, and
        evaluations to the first consistent candidate.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.repair.ltl_ast import (  # noqa: E402
    Table,
    ap,
    atoms,
    get,
    key,
    nodes,
    random_traces,
    single_edits,
    size,
    to_str,
)

A, B, C, D, E, Fz = (ap(x) for x in "abcdef")
TARGETS = {
    "response": ("G", ("->", A, ("F", B))),
    "chain_response": ("G", ("->", A, ("X", B))),
    "delayed": ("F", ("and", A, ("X", ("X", B)))),
    "precedence": ("or", ("U", ("not", B), A), ("G", ("not", B))),
    "nested": ("G", ("->", ("and", A, ("X", B)), ("F", ("U", C, D)))),
    "conj3": ("and", ("and", ("G", ("->", A, ("F", B))), ("G", ("->", C, ("X", D)))),
              ("F", E)),
    "conj6": ("and", ("and", ("and", ("G", ("->", A, ("F", B))),
                                  ("G", ("->", C, ("X", D)))),
                         ("and", ("or", ("U", ("not", Fz), E), ("G", ("not", Fz))),
                                 ("F", A))),
              ("and", ("G", ("not", ("and", B, ("X", ("F", B))))),
                      ("G", ("->", D, ("F", E))))),
}
EXTRA_ATOM = "z"  # an atom the target does not use (the "c" of the b | c example)
SEED = 20261125
TIMEOUT_S = 60


class Timeout(Exception):
    pass


def _alarm(_s, _f):
    raise Timeout()


signal.signal(signal.SIGALRM, _alarm)


def with_timeout(fn, *args, seconds=TIMEOUT_S):
    signal.alarm(seconds)
    try:
        return fn(*args)
    finally:
        signal.alarm(0)


def alphabet_of(f) -> list[str]:
    return sorted(atoms(f)) + [EXTRA_ATOM]


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    out = set()
    for line in path.read_text().splitlines():
        if line.strip():
            out.add(json.loads(line)["unit"])
    return out


def append(path: Path, rec: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def trace_dicts(obs, lengths):
    names = list(obs)
    out = []
    for t in range(len(lengths)):
        out.append([{a: bool(obs[a][t, i]) for a in names} for i in range(lengths[t])])
    return out


# ---------------------------------------------------------------------------
# Progression roots (copy of the root BFS in structured.py, without the
# aggregate-state enumeration) and eager residual states.
# ---------------------------------------------------------------------------

def root_closure(formula: str) -> set[str]:
    from src.monitors.progression.formula import atoms_of, from_node, simplify, split_conj
    from src.monitors.progression.progression import prog
    from src.monitors.rulerunner.parse_tree import parse

    phi = simplify(from_node(parse(formula)))
    roots = list(split_conj(phi))
    seen = {r.key for r in roots}
    head = 0
    while head < len(roots):
        r = roots[head]
        head += 1
        rel = sorted(atoms_of(r))
        for s in range(1 << len(rel)):
            o = {rel[j]: bool((s >> j) & 1) for j in range(len(rel))}
            for nr in split_conj(simplify(prog(r, o))):
                if nr.key not in seen:
                    seen.add(nr.key)
                    roots.append(nr)
    return seen


def eager_states(formula: str) -> set[str]:
    from src.monitors.progression.eager import build_progression_dfa

    dfa = build_progression_dfa(formula)
    return {s.key for s in dfa.states}


# ---------------------------------------------------------------------------
# Part: check
# ---------------------------------------------------------------------------

def part_check(out: Path) -> None:
    from src.monitors.base import Verdict
    from src.monitors.progression.engine import ProgressionEngine

    path = out / "check.jsonl"
    done = done_keys(path)
    rng = np.random.default_rng(SEED)
    for name, f in TARGETS.items():
        unit = f"check:{name}"
        if unit in done:
            continue
        alpha = alphabet_of(f)
        obs, lengths = random_traces(rng, alpha, 100, 1, 12)
        traces = trace_dicts(obs, lengths)
        edits = list(single_edits(f, alpha))
        pick = rng.choice(len(edits), size=min(20, len(edits)), replace=False)
        formulas = [f] + [edits[i][3] for i in pick]
        mism = 0
        n_eval = 0
        for g in formulas:
            tab = Table(obs, lengths)
            v = tab.verdict(g)
            eng = ProgressionEngine.compile(to_str(g))
            for t, tr in enumerate(traces):
                eng.reset()
                for o in tr:
                    eng.step(o)
                ref = eng.final_verdict() is Verdict.SATISFY
                mism += int(ref != bool(v[t]))
                n_eval += 1
        rec = {"unit": unit, "formula": to_str(f), "n_formulas": len(formulas),
               "n_trace_evals": n_eval, "mismatches": mism}
        append(path, rec)
        print(json.dumps(rec), flush=True)


# ---------------------------------------------------------------------------
# Part: reuse
# ---------------------------------------------------------------------------

def ancestors_count(f, path) -> int:
    return len(path)  # nodes strictly above the edited node


def part_reuse(out: Path) -> None:
    path = out / "reuse.jsonl"
    done = done_keys(path)
    rng = np.random.default_rng(SEED + 1)
    for name, f in TARGETS.items():
        alpha = alphabet_of(f)
        obs, lengths = random_traces(rng, alpha, 200, 3, 20)
        base_tab = Table(obs, lengths)
        base_tab.verdict(f)
        base_cache = dict(base_tab.cache)
        fs = to_str(f)
        try:
            t0 = time.perf_counter()
            roots0 = with_timeout(root_closure, fs)
            t_roots0 = time.perf_counter() - t0
        except Timeout:
            roots0, t_roots0 = None, None
        states0 = None
        t_states0 = None
        if name not in ("conj6",):
            try:
                t0 = time.perf_counter()
                states0 = with_timeout(eager_states, fs)
                t_states0 = time.perf_counter() - t0
            except (Timeout, ValueError):
                states0 = None
        unit0 = f"base:{name}"
        if unit0 not in done:
            rec = {"unit": unit0, "formula": fs, "size": size(f),
                   "n_roots": None if roots0 is None else len(roots0),
                   "t_roots_s": t_roots0,
                   "n_states": None if states0 is None else len(states0),
                   "t_states_s": t_states0, "n_traces": 200,
                   "mean_len": float(lengths.mean())}
            append(path, rec)
            print(json.dumps(rec), flush=True)
        for idx, (desc, cost, epath, g) in enumerate(single_edits(f, alpha)):
            unit = f"edit:{name}:{idx}"
            if unit in done:
                continue
            # Table, incremental: start from the original's memoised columns.
            tab = Table(obs, lengths)
            tab.cache = dict(base_cache)
            t0 = time.perf_counter()
            tab.verdict(g)
            t_inc = time.perf_counter() - t0
            cols_inc = tab.computed
            # Table, full re-evaluation.
            tab2 = Table(obs, lengths)
            t0 = time.perf_counter()
            tab2.verdict(g)
            t_full = time.perf_counter() - t0
            cols_full = tab2.computed
            gs = to_str(g)
            rec = {"unit": unit, "target": name, "edit": desc, "cost": cost,
                   "depth": len(epath), "edited_node": to_str(get(f, epath)) if epath else fs,
                   "candidate": gs, "size": size(g),
                   "table_cols_incremental": cols_inc, "table_cols_full": cols_full,
                   "t_table_inc_s": t_inc, "t_table_full_s": t_full}
            if roots0 is not None:
                try:
                    t0 = time.perf_counter()
                    r1 = with_timeout(root_closure, gs)
                    rec["t_roots_s"] = time.perf_counter() - t0
                    rec["n_roots"] = len(r1)
                    rec["roots_shared"] = len(r1 & roots0)
                except (Timeout, ValueError) as exc:
                    rec["roots_error"] = type(exc).__name__
            if states0 is not None:
                try:
                    t0 = time.perf_counter()
                    s1 = with_timeout(eager_states, gs)
                    rec["t_states_s"] = time.perf_counter() - t0
                    rec["n_states"] = len(s1)
                    rec["states_shared"] = len(s1 & states0)
                except (Timeout, ValueError) as exc:
                    rec["states_error"] = type(exc).__name__
            append(path, rec)
        print(f"reuse {name} done", flush=True)


def part_timing(out: Path) -> None:
    """Per-candidate wall time on 200 traces: table vs lazy progression vs
    eager progression DFA (build + run) vs Spot MTDFA (build only)."""
    from src.monitors.base import Verdict
    from src.monitors.progression.engine import ProgressionEngine

    path = out / "timing.jsonl"
    done = done_keys(path)
    rng = np.random.default_rng(SEED + 2)
    spot = None
    try:
        sys.path.insert(0, str(REPO / "experiments" / "crisp"))
        import spot_dfa  # type: ignore
        from common import SPOT_BIN  # type: ignore
        if Path(SPOT_BIN).exists():
            spot = spot_dfa
    except Exception:  # noqa: BLE001
        spot = None
    for name, f in TARGETS.items():
        alpha = alphabet_of(f)
        obs, lengths = random_traces(rng, alpha, 200, 3, 20)
        traces = trace_dicts(obs, lengths)
        edits = list(single_edits(f, alpha))
        pick = rng.choice(len(edits), size=min(8, len(edits)), replace=False)
        base = Table(obs, lengths)
        base.verdict(f)
        for i in pick:
            unit = f"time:{name}:{int(i)}"
            if unit in done:
                continue
            desc, cost, epath, g = edits[i]
            gs = to_str(g)
            rec = {"unit": unit, "target": name, "edit": desc, "candidate": gs}
            tab = Table(obs, lengths)
            tab.cache = dict(base.cache)
            t0 = time.perf_counter()
            tab.verdict(g)
            rec["t_table_inc_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            eng = ProgressionEngine.compile(gs)
            for tr in traces:
                eng.reset()
                for o in tr:
                    eng.step(o)
                eng.final_verdict() is Verdict.SATISFY
            rec["t_lazy_progression_s"] = time.perf_counter() - t0
            if name != "conj6":
                try:
                    from src.monitors.progression.eager import (
                        ProgressionRuleRunnerEagerMonitor,
                        build_progression_dfa,
                    )
                    build_progression_dfa.cache_clear()
                    t0 = time.perf_counter()
                    mon = with_timeout(ProgressionRuleRunnerEagerMonitor.compile, gs)
                    rec["t_eager_build_s"] = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    for tr in traces:
                        mon.reset()
                        for o in tr:
                            mon.step(o)
                        mon.final_verdict()
                    rec["t_eager_run_s"] = time.perf_counter() - t0
                except Exception as exc:  # noqa: BLE001
                    rec["eager_error"] = type(exc).__name__
            if spot is not None:
                try:
                    t0 = time.perf_counter()
                    spot.run_spot(gs)
                    rec["t_spot_build_s"] = time.perf_counter() - t0
                except Exception as exc:  # noqa: BLE001
                    rec["spot_error"] = f"{type(exc).__name__}: {exc}"[:200]
            append(path, rec)
        print(f"timing {name} done", flush=True)


# ---------------------------------------------------------------------------
# Part: search
# ---------------------------------------------------------------------------

def search_neighbourhood(tab: Table, cand_iter, y: np.ndarray, budget: int):
    """Evaluate candidates in order; return stats and consistent candidates."""
    n_eval = 0
    first = None
    consistent = []
    cols0 = tab.computed
    t0 = time.perf_counter()
    for desc, g in cand_iter:
        if n_eval >= budget:
            break
        n_eval += 1
        v = tab.verdict(g)
        if np.array_equal(v, y):
            if first is None:
                first = n_eval
            consistent.append((desc, g))
    return {"n_eval": n_eval, "first_consistent": first,
            "n_consistent": len(consistent),
            "cols_computed": tab.computed - cols0,
            "t_search_s": time.perf_counter() - t0}, consistent


def by_cost(edits):
    return sorted(edits, key=lambda e: e[1])  # stable: generator order within cost


def part_search(out: Path, double_budget: int) -> None:
    path = out / "search.jsonl"
    done = done_keys(path)
    rng = np.random.default_rng(SEED + 3)
    for name, f in TARGETS.items():
        if name == "conj6":
            continue
        alpha = alphabet_of(f)
        obs_tr, len_tr = random_traces(rng, alpha, 200, 3, 20)
        obs_te, len_te = random_traces(rng, alpha, 1000, 3, 20)
        tr, te = Table(obs_tr, len_tr), Table(obs_te, len_te)
        y_tr, y_te = tr.verdict(f).copy(), te.verdict(f).copy()
        target_key = key(f)
        edits = [e for e in single_edits(f, alpha) if e[0].split()[0] != "add_conj"]
        # Single corruptions: up to 25 per target that are visible on train.
        order = rng.permutation(len(edits))
        n_single = 0
        for i in order:
            if n_single >= 25:
                break
            desc, cost, epath, psi = edits[i]
            if np.array_equal(tr.verdict(psi), y_tr):
                continue  # invisible corruption on this sample
            n_single += 1
            unit = f"single:{name}:{int(i)}"
            if unit in done:
                continue
            cands = [(d, g) for d, _c, _p, g in by_cost(list(single_edits(psi, alpha)))]
            stats, cons = search_neighbourhood(tr, cands, y_tr, budget=10**9)
            exact = any(key(g) == target_key for _d, g in cons)
            test_ok = [bool(np.array_equal(te.verdict(g), y_te)) for _d, g in cons]
            rec = {"unit": unit, "target": name, "corruption": desc,
                   "corrupted": to_str(psi), "neighbourhood": len(cands), **stats,
                   "exact_in_consistent": exact,
                   "n_consistent_test_perfect": int(sum(test_ok)),
                   "first_consistent_is_test_perfect": bool(test_ok[0]) if test_ok else None,
                   "consistent_sample": [d for d, _g in cons[:8]]}
            append(path, rec)
        # Double corruptions: 4 per target, two edits at distinct nodes.
        n_double = 0
        attempts = 0
        while n_double < 4 and attempts < 200:
            attempts += 1
            i = int(rng.integers(len(edits)))
            d1, _c1, p1, psi1 = edits[i]
            e2 = [e for e in single_edits(psi1, alpha)
                  if e[0].split()[0] != "add_conj" and e[2] != p1]
            j = int(rng.integers(len(e2)))
            d2, _c2, _p2, psi = e2[j]
            if np.array_equal(tr.verdict(psi), y_tr) or np.array_equal(
                    tr.verdict(psi1), tr.verdict(psi)):
                continue
            n_double += 1
            unit = f"double:{name}:{i}:{j}"
            if unit in done:
                continue
            level1 = [(d, g) for d, _c, _p, g in by_cost(list(single_edits(psi, alpha)))]

            def two_level():
                for da, ga in level1:
                    yield da, ga
                for da, ga in level1:
                    for db, _c, _p, gb in by_cost(list(single_edits(ga, alpha))):
                        yield f"{da} ; {db}", gb

            stats, cons = search_neighbourhood(tr, two_level(), y_tr, budget=double_budget)
            exact = any(key(g) == target_key for _d, g in cons)
            test_ok = [bool(np.array_equal(te.verdict(g), y_te)) for _d, g in cons[:200]]
            rec = {"unit": unit, "target": name, "corruption": f"{d1} ; {d2}",
                   "corrupted": to_str(psi), "level1": len(level1),
                   "budget": double_budget, **stats, "exact_in_consistent": exact,
                   "n_consistent_test_perfect_first200": int(sum(test_ok)),
                   "first_consistent_is_test_perfect": bool(test_ok[0]) if test_ok else None,
                   "consistent_sample": [d for d, _g in cons[:8]]}
            append(path, rec)
            done.add(unit)
            print(json.dumps({k: rec[k] for k in ("unit", "n_eval", "n_consistent",
                                                   "first_consistent", "t_search_s")}),
                  flush=True)
        print(f"search {name} done", flush=True)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("out")
    ap_.add_argument("--part", default="all",
                     choices=["all", "check", "reuse", "timing", "search"])
    ap_.add_argument("--double-budget", type=int, default=200_000)
    args = ap_.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"
    if not cfg.exists():
        cfg.write_text(json.dumps({"seed": SEED, "targets": {k: to_str(v) for k, v in TARGETS.items()},
                                   "extra_atom": EXTRA_ATOM, "timeout_s": TIMEOUT_S,
                                   "double_budget": args.double_budget}, indent=1))
    if args.part in ("all", "check"):
        part_check(out)
    if args.part in ("all", "reuse"):
        part_reuse(out)
    if args.part in ("all", "timing"):
        part_timing(out)
    if args.part in ("all", "search"):
        part_search(out, args.double_budget)


if __name__ == "__main__":
    main()
