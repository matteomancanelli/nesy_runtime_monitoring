"""Stage 0 families, trace pools and repair tasks.

Families (20 targets each: t = 0..19, seed = t // 2, size = 8 if t even else 16;
the 8-constraint target is the prefix of the 16-constraint plant, as in H7):

D     H7 plants (`results/learn_spec_b/h7b_v1/plants.jsonl`). The train (800) and
      test (1000) splits are replayed with H7's own code and checked against the
      frozen sha256.
P     Dwyer specification patterns with scopes (5 patterns x 5 scopes) over the
      six activities of H7's workflow simulator. Candidates mined at 100%
      support on log[:300]; planting, proposals and balanced splits use H7's
      `plant_constraints`, `Proposals` and `sample_split` unchanged, through a
      formula-library adapter that evaluates candidates with the Stage 0 table.
BPIC  The frozen BPIC 2017 model (`results/winkler_pm/models_i0.9__s0.8.json`,
      478 mined constraints over 9 activities, LTLf translations checked
      against Declare4Py) planted on real traces from `data/crisp/bpic2017_codes.npz`
      (code 9 = activity outside the model, written `o`). Same planting and split
      code as P.

Tasks (per family, i = 0..299): target t = i % 20; kind = single if i % 3 == 0
else double; rng = random.Random(f"stage0-{family}-{i}"). See `make_task`.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np

from experiments.repair.stage0_core import Evaluator, Store
from experiments.repair.stage0_grammar import edits

REPO = Path(__file__).resolve().parents[2]
H7 = REPO / "results/learn_spec_b/h7b_v1"
BPIC_MODEL = REPO / "results/winkler_pm/models_i0.9__s0.8.json"
BPIC_CODES = REPO / "data/crisp/bpic2017_codes.npz"
FAMILIES = ("D", "P", "BPIC")
N_TARGETS = 20
N_TRAIN, N_POS = 50, 25
N_FLIPS = 5  # 10% of 50
MAX_ATTEMPTS = 400


def target_spec(t: int) -> tuple[int, int]:
    return t // 2, (8 if t % 2 == 0 else 16)


# ---------------------------------------------------------------------------
# Dwyer patterns (P family)
# ---------------------------------------------------------------------------

def W(a: str, b: str) -> str:
    return f"(({a} U {b}) | G({a}))"


def dwyer_instances(acts: list[str]) -> list[tuple[str, str]]:
    out = []
    one = {
        "absence": {
            "global": lambda P, Q, R: f"G(!{P})",
            "before": lambda P, Q, R: f"(F({R}) -> (!{P} U {R}))",
            "after": lambda P, Q, R: f"G({Q} -> G(!{P}))",
            "between": lambda P, Q, R: f"G(({Q} & !{R} & F({R})) -> (!{P} U {R}))",
            "after_until": lambda P, Q, R: f"G(({Q} & !{R}) -> {W('!' + P, R)})",
        },
        "existence": {
            "global": lambda P, Q, R: f"F({P})",
            "before": lambda P, Q, R: W(f"!{R}", f"({P} & !{R})"),
            "after": lambda P, Q, R: f"(G(!{Q}) | F({Q} & F({P})))",
            "between": lambda P, Q, R: f"G(({Q} & !{R}) -> {W('!' + R, f'({P} & !{R})')})",
            "after_until": lambda P, Q, R: f"G(({Q} & !{R}) -> (!{R} U ({P} & !{R})))",
        },
        "universality": {
            "global": lambda P, Q, R: f"G({P})",
            "before": lambda P, Q, R: f"(F({R}) -> ({P} U {R}))",
            "after": lambda P, Q, R: f"G({Q} -> G({P}))",
            "between": lambda P, Q, R: f"G(({Q} & !{R} & F({R})) -> ({P} U {R}))",
            "after_until": lambda P, Q, R: f"G(({Q} & !{R}) -> {W(P, R)})",
        },
    }
    two = {
        "precedence": {  # S precedes P
            "global": lambda P, S, Q, R: W(f"!{P}", S),
            "before": lambda P, S, Q, R: f"(F({R}) -> (!{P} U ({S} | {R})))",
            "after": lambda P, S, Q, R: f"(G(!{Q}) | F({Q} & {W('!' + P, S)}))",
            "between": lambda P, S, Q, R: f"G(({Q} & !{R} & F({R})) -> (!{P} U ({S} | {R})))",
            "after_until": lambda P, S, Q, R: f"G(({Q} & !{R}) -> {W('!' + P, f'({S} | {R})')})",
        },
        "response": {  # S responds to P
            "global": lambda P, S, Q, R: f"G({P} -> F({S}))",
            "before": lambda P, S, Q, R: f"(F({R}) -> (({P} -> (!{R} U ({S} & !{R}))) U {R}))",
            "after": lambda P, S, Q, R: f"G({Q} -> G({P} -> F({S})))",
            "between": lambda P, S, Q, R: f"G(({Q} & !{R} & F({R})) -> (({P} -> (!{R} U ({S} & !{R}))) U {R}))",
            "after_until": lambda P, S, Q, R: f"G(({Q} & !{R}) -> {W(f'({P} -> (!{R} U ({S} & !{R})))', R)})",
        },
    }
    scope_atoms = {"global": 0, "before": 1, "after": 1, "between": 2, "after_until": 2}

    def scopes(n_used, used):
        rest = [a for a in acts if a not in used]
        for sc, k in scope_atoms.items():
            if k == 0:
                yield sc, None, None
            elif sc == "before":
                for R in rest:
                    yield sc, None, R
            elif sc == "after":
                for Q in rest:
                    yield sc, Q, None
            else:
                for Q in rest:
                    for R in rest:
                        if Q != R:
                            yield sc, Q, R

    for pat, table in one.items():
        for P in acts:
            for sc, Q, R in scopes(1, [P]):
                out.append((f"{pat}_{sc}[{P},{Q},{R}]", table[sc](P, Q, R)))
    for pat, table in two.items():
        for P in acts:
            for S in acts:
                if S == P:
                    continue
                for sc, Q, R in scopes(2, [P, S]):
                    out.append((f"{pat}_{sc}[{P},{S},{Q},{R}]", table[sc](P, S, Q, R)))
    return out


# ---------------------------------------------------------------------------
# Formula library adapter for H7's planting and split code
# ---------------------------------------------------------------------------

class FormulaLibrary:
    """Duck-typed stand-in for experiments.learn_spec.modules.Library."""

    def __init__(self, activities: list[str], names: list[str], formulas: list[str],
                 atom_code: dict[str, int]):
        self.activities = activities
        self.names = names
        self.formulas = formulas
        self.atom_code = atom_code
        self.index = {(i,): i for i in range(len(formulas))}

    def crisp(self, events: np.ndarray, ids=None) -> np.ndarray:
        ids = list(range(len(self.formulas))) if ids is None else list(ids)
        s = Store()
        lengths = (events >= 0).sum(axis=1)
        ev = Evaluator(s, events.astype(np.int16), lengths, self.atom_code, cache_bytes=8 << 20)
        out = np.zeros((len(events), len(ids)), bool)
        for j, i in enumerate(ids):
            out[:, j] = ev.verdict(s.from_str(self.formulas[i]))
            ev.cache.clear()
            ev.bytes = 0
        return out

    def formula(self, ids) -> str:
        return " & ".join(f"({self.formulas[i]})" for i in ids)


# ---------------------------------------------------------------------------
# Pools
# ---------------------------------------------------------------------------

def _save_pool(out: Path, family: str, t: int, meta: dict, splits) -> None:
    arrays = {}
    for name, sp in zip(("train", "test"), splits):
        arrays[f"{name}_events"] = sp.events
        arrays[f"{name}_labels"] = sp.labels
    np.savez_compressed(out / f"{family}_{t:02d}.npz", **arrays)
    (out / f"{family}_{t:02d}.json").write_text(json.dumps(meta, indent=1))


def build_pools_D(out: Path) -> None:
    from experiments.learn_spec.data import build_plant, sample_split
    from experiments.learn_spec.modules import Library
    from experiments.learn_spec.run import SPLIT_SIZES

    plants = [json.loads(x) for x in (H7 / "plants.jsonl").read_text().splitlines()]
    acts = tuple(f"t{i}" for i in range(6))
    lib = None
    for seed in range(10):
        if all((out / f"D_{2 * seed + j:02d}.json").exists() for j in (0, 1)):
            continue
        lib = lib or Library(acts)
        proposals, planted, _scr, _att, _mined = build_plant(lib, seed, 16)
        for size in (4, 8, 16):  # replay order matters for the shared proposals
            target = tuple(sorted(planted[:size]))
            splits = tuple(sample_split(lib, proposals, target, c) for c in SPLIT_SIZES)
            if size == 4:
                continue
            ref = next(p for p in plants if p["seed"] == seed and p["n_constraints"] == size)
            ok = all(sp.description["sha256"] == ref["splits"][k]["sha256"]
                     for k, sp in zip(("train", "validation", "test"), splits))
            assert ok and lib.formula(target) == ref["formula"], (seed, size)
            t = 2 * seed + (0 if size == 8 else 1)
            meta = {"family": "D", "t": t, "seed": seed, "size": size,
                    "formula": lib.formula(target), "activities": list(acts),
                    "atom_code": {a: i for i, a in enumerate(acts)},
                    "constraints": [lib.modules[c].formula for c in target],
                    "sha256_verified": True}
            _save_pool(out, "D", t, meta, (splits[0], splits[2]))


def _plant_family(out: Path, family: str, seed: int, activities: list[str], log,
                  lib: FormulaLibrary, mined_ids: list[int], rng: random.Random) -> None:
    from experiments.learn_spec.data import Proposals, plant_constraints, sample_split
    from experiments.learn_spec.run import SPLIT_SIZES

    proposals = Proposals(activities, log, rng)
    screening = proposals.take(8_000)
    selected, counts = plant_constraints(lib, [(i,) for i in mined_ids], screening, 16, rng)
    if len(selected) < 16:
        raise RuntimeError(f"{family} seed {seed}: planted {len(selected)} < 16")
    for size in (8, 16):
        target = tuple(sorted(selected[:size]))
        splits = tuple(sample_split(lib, proposals, target, c) for c in SPLIT_SIZES)
        t = 2 * seed + (0 if size == 8 else 1)
        meta = {"family": family, "t": t, "seed": seed, "size": size,
                "formula": lib.formula(target), "activities": activities,
                "atom_code": lib.atom_code,
                "constraints": [lib.names[c] for c in target],
                "screening": counts.get(size)}
        _save_pool(out, family, t, meta, (splits[0], splits[2]))


def build_pools_P(out: Path) -> None:
    from experiments.declare_pilot.gen_models import simulate

    for seed in range(10):
        if all((out / f"P_{2 * seed + j:02d}.json").exists() for j in (0, 1)):
            continue
        for attempt in range(1, 31):
            rng = random.Random(f"stage0-P-plant-{seed}-{attempt}")
            acts, log = simulate(6, 1_100, rng)
            inst = dwyer_instances(acts)
            lib = FormulaLibrary(acts, [n for n, _ in inst], [f for _, f in inst],
                                 {a: i for i, a in enumerate(acts)})
            from experiments.learn_spec.modules import encode
            idx = {a: i for i, a in enumerate(acts)}
            sup = lib.crisp(encode([[idx[e] for e in tr] for tr in log[:300]]))
            mined = [i for i in range(len(inst)) if sup[:, i].all()]
            try:
                _plant_family(out, "P", seed, acts, log[300:], lib, mined, rng)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"P seed {seed}: no plant")


def build_pools_BPIC(out: Path) -> None:
    model = next(m for m in json.loads(BPIC_MODEL.read_text())
                 if m["id"] == "bpic2017_loan__i0.9__s0.8")
    names = model["activity_names"]  # a0..a8
    acts = names + ["o"]
    z = np.load(BPIC_CODES)
    codes, lengths = z["codes"], z["lengths"]
    cons = model["constraints"]
    lib = FormulaLibrary(acts, [c[0] for c in cons], [c[1] for c in cons],
                         {a: i for i, a in enumerate(names)})
    for seed in range(10):
        if all((out / f"BPIC_{2 * seed + j:02d}.json").exists() for j in (0, 1)):
            continue
        for attempt in range(1, 31):
            rng = random.Random(f"stage0-BPIC-plant-{seed}-{attempt}")
            pick = rng.sample(range(len(codes)), 1_100)
            log = [[acts[c] for c in codes[i, : lengths[i]]] for i in pick]
            mined = list(range(len(cons)))
            try:
                _plant_family(out, "BPIC", seed, acts, log[300:], lib, mined, rng)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"BPIC seed {seed}: no plant")


def build_pools(out: Path, family: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    {"D": build_pools_D, "P": build_pools_P, "BPIC": build_pools_BPIC}[family](out)


def load_pool(pools: Path, family: str, t: int):
    meta = json.loads((pools / f"{family}_{t:02d}.json").read_text())
    z = np.load(pools / f"{family}_{t:02d}.npz")
    return meta, {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------

def edit_atoms(meta: dict, store: Store, target: int) -> list[str]:
    """Atoms of the target plus the first family activity it does not use."""
    used = store.atoms(target)
    extra = [a for a in meta["atom_code"] if a not in used][:1]
    return sorted(used) + extra


def disjoint(p: tuple, q: tuple) -> bool:
    return p[: len(q)] != q and q[: len(p)] != p


def make_task(pools: Path, family: str, i: int) -> dict:
    t0 = time.perf_counter()
    t = i % N_TARGETS
    kind = "single" if i % 3 == 0 else "double"
    rng = random.Random(f"stage0-{family}-{i}")
    meta, arr = load_pool(pools, family, t)
    lab = arr["train_labels"]
    pos = [j for j in range(len(lab)) if lab[j]]
    neg = [j for j in range(len(lab)) if not lab[j]]
    train_idx = rng.sample(pos, N_POS) + rng.sample(neg, N_TRAIN - N_POS)
    rng.shuffle(train_idx)
    flips = sorted(rng.sample(range(N_TRAIN), N_FLIPS))
    ev_codes = arr["train_events"][train_idx]
    lengths = (ev_codes >= 0).sum(axis=1)
    L = int(lengths.max())
    ev_codes = ev_codes[:, :L]
    y0 = lab[train_idx].astype(bool)
    y1 = y0.copy()
    y1[flips] = ~y1[flips]

    s = Store()
    target = s.from_str(meta["formula"])
    ev = Evaluator(s, ev_codes, lengths, meta["atom_code"])
    vt = ev.verdict(target)
    assert np.array_equal(vt, y0), "target disagrees with its own clean pool labels"
    need = {0: int((vt == y0).sum()), 10: int((vt == y1).sum())}
    atoms = edit_atoms(meta, s, target)
    es = edits(s, target, atoms)

    def success(v, y, k):
        return int((v == y).sum()) >= need[k]

    attempts = 0
    reasons: dict[str, int] = {}
    while attempts < MAX_ATTEMPTS:
        attempts += 1
        e1 = es[rng.randrange(len(es))]
        phi1 = s.replace(target, e1.path, e1.new)
        chain = [e1]
        psi = phi1
        if kind == "double":
            es2 = [e for e in edits(s, phi1, atoms) if disjoint(e.path, e1.path)]
            if not es2:
                reasons["no_disjoint"] = reasons.get("no_disjoint", 0) + 1
                continue
            e2 = es2[rng.randrange(len(es2))]
            psi = s.replace(phi1, e2.path, e2.new)
            chain.append(e2)
        if psi == target:
            reasons["identity"] = reasons.get("identity", 0) + 1
            continue
        v = ev.verdict(psi)
        if success(v, y0, 0) or success(v, y1, 10):
            reasons["invisible"] = reasons.get("invisible", 0) + 1
            continue
        if kind == "double":
            single_ok = False
            for e in edits(s, psi, atoms):
                if success(ev.check(psi, e.path, e.new), y0, 0):
                    single_ok = True
                    break
            if single_ok:
                reasons["not_interacting"] = reasons.get("not_interacting", 0) + 1
                continue
        return {
            "family": family, "task": i, "t": t, "kind": kind,
            "target": meta["formula"], "corrupted": s.to_str(psi),
            "planted_edits": [f"{e.kind}[{e.arg}]@{'.'.join(map(str, e.path)) or 'root'}"
                              for e in chain],
            "edit_atoms": atoms, "train_idx": [int(x) for x in train_idx],
            "flips": flips, "target_size": s.sizes[target],
            "need": need, "attempts": attempts, "rejections": reasons,
            "gen_s": time.perf_counter() - t0,
        }
    return {"family": family, "task": i, "t": t, "kind": kind, "failed": True,
            "attempts": attempts, "rejections": reasons,
            "gen_s": time.perf_counter() - t0}


def task_hash(task: dict) -> str:
    return hashlib.sha256(json.dumps(task, sort_keys=True).encode()).hexdigest()[:16]
