"""RP1 task generator and frozen benchmark.

One task (seeded):
1. phi0: k distinct random Declare constraints over m activities a0..a{m-1}.
   Rejected (redrawn) if L(phi0) or its complement has no word in [Lmin, Lmax].
2. phi*: r revisions of phi0 from `core.revise` (relaxation, alternative,
   exception with a new atom, drop, window variant, insertion). Rejected if
   phi* is equivalent to phi0 (Spot), or if L(phi*) or its complement has no
   word in [Lmin, Lmax].
3. Samples (lengths uniform in [Lmin, Lmax], words uniform given the length):
   - positives: P from L(phi*); a fraction nu (rounded) replaced by words of
     L(not phi*) (true violations left in the log);
   - expert negatives: N_NEG from L(not phi*), half of them from
     L(phi0 & not phi*) when that set is nonempty;
   - control positives: N_NEG more clean words of L(phi*);
   - reference sample: REF_SIZE words uniform over all words (no language);
   - test set: TEST_SIZE/2 from L(phi*) and TEST_SIZE/2 from L(not phi*).
4. Arms: A1 = positives; A2 = positives + negatives; A3 = positives + control
   positives (same total as A2).

Objective constants: tau = nu (declared tolerance = noise rate),
lambda = |phi0| (formula size).
"""

from __future__ import annotations

import json
import random

from experiments.rp1_repair.core import (FiniteEval, model_formula, oracle_sketch_constraints,
                                         random_constraint, revise, size, to_str)
from experiments.rp1_repair.data import DFA, equivalent_ltlf, uniform_words

N_NEG = 5
REF_SIZE = 200
TEST_SIZE = 500
MAX_TRIES = 200


def _phi0(rng, acts, k):
    seen, cs = set(), []
    while len(cs) < k:
        c = random_constraint(rng, acts)
        key = c.describe()
        if key not in seen:
            seen.add(key)
            c.cid = len(cs)
            cs.append(c)
    return cs


def make_task(seed: int, k: int, m: int, r: int, P: int, Lmin: int, Lmax: int, nu: float):
    rng = random.Random(seed)
    acts = [f"a{i}" for i in range(m)]
    for attempt in range(MAX_TRIES):
        cs0 = _phi0(rng, acts, k)
        phi0 = model_formula(cs0)
        s0 = to_str(phi0)
        try:
            d0 = DFA(s0, acts)
            n0 = DFA(f"!({s0})", acts)
        except Exception:  # noqa: BLE001
            continue
        if not (d0.nonempty_in(Lmin, Lmax) and n0.nonempty_in(Lmin, Lmax)):
            continue
        cs1, log = revise(rng, cs0, acts, r)
        if not cs1:
            continue
        phis = model_formula(cs1)
        ss = to_str(phis)
        try:
            ds = DFA(ss, acts)
            ns = DFA(f"!({ss})", acts)
        except Exception:  # noqa: BLE001
            continue
        if not (ds.nonempty_in(Lmin, Lmax) and ns.nonempty_in(Lmin, Lmax)):
            continue
        if equivalent_ltlf(s0, ss, acts) != "different":
            continue
        break
    else:
        raise RuntimeError(f"no valid task after {MAX_TRIES} tries (seed {seed})")

    n_noise = int(round(nu * P))
    pos = ds.sample(rng, P - n_noise, Lmin, Lmax) + ns.sample(rng, n_noise, Lmin, Lmax)
    rng.shuffle(pos)
    try:
        dx = DFA(f"({s0}) & !({ss})", acts)
        hard = dx.nonempty_in(Lmin, Lmax)
    except Exception:  # noqa: BLE001
        hard = False
    k_hard = N_NEG // 2 if hard else 0
    neg = (dx.sample(rng, k_hard, Lmin, Lmax) if k_hard else []) + ns.sample(rng, N_NEG - k_hard, Lmin, Lmax)
    extra_pos = ds.sample(rng, N_NEG, Lmin, Lmax)
    ref = uniform_words(rng, REF_SIZE, m, Lmin, Lmax)
    test_pos = ds.sample(rng, TEST_SIZE // 2, Lmin, Lmax)
    test_neg = ns.sample(rng, TEST_SIZE - TEST_SIZE // 2, Lmin, Lmax)

    fe_pos = FiniteEval(pos, acts)
    fr = FiniteEval(ref, acts)
    rej0 = ~fr.verdict(phi0)
    W_star = float((fr.verdict(phis) & rej0).sum()) / REF_SIZE
    W_taut = float(rej0.sum()) / REF_SIZE
    return {
        "seed": seed, "attempts": attempt + 1,
        "params": {"k": k, "m": m, "r": r, "P": P, "Lmin": Lmin, "Lmax": Lmax, "nu": nu},
        "acts": acts,
        "phi0": s0, "phi_star": ss,
        "phi0_constraints": [c.describe() for c in cs0],
        "phi_star_constraints": [c.describe() for c in cs1],
        "phi0_cs": [c.to_dict() for c in cs0], "phi_star_cs": [c.to_dict() for c in cs1],
        "oracle_sketch": oracle_sketch_constraints(cs0, cs1),
        "revisions": log,
        "size_phi0": size(phi0), "size_phi_star": size(phis),
        "dfa_states_phi0": d0.n, "dfa_states_phi_star": ds.n,
        "tau": nu, "lambda": size(phi0),
        "W_star": W_star, "W_taut": W_taut,
        "phi0_rejects_positives": int((~fe_pos.verdict(phi0)).sum()),
        "phi_star_rejects_positives": int((~fe_pos.verdict(phis)).sum()),
        "hard_negatives": k_hard,
        "pos": pos, "neg": neg, "extra_pos": extra_pos, "ref": ref,
        "test_pos": test_pos, "test_neg": test_neg,
    }


def arms(task):
    return {
        "A1": (task["pos"], []),
        "A2": (task["pos"], task["neg"]),
        "A3": (task["pos"] + task["extra_pos"], []),
    }


def save(tasks, path):
    with open(path, "w") as fh:
        for t in tasks:
            fh.write(json.dumps(t) + "\n")
