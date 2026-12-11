"""RP2 checks (G0): the relaxed network is exact on one-hot selectors and crisp
traces, decoding the all-keep configuration gives phi0, and both methods return a
feasible repair that the RP1 scorer confirms. Uses development tasks only (seeds 9000+),
built on the fly with the RP1 generator."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from experiments.rp1_repair.common_rp1 import cells  # noqa: E402
from experiments.rp1_repair.core import FiniteEval, from_str, ted  # noqa: E402
from experiments.rp1_repair.search import Problem  # noqa: E402
from experiments.rp1_repair.tasks import arms, make_task  # noqa: E402
from experiments.rp2_neural_repair.methods import run  # noqa: E402
from experiments.rp2_neural_repair.relax import Relaxed  # noqa: E402


def _problem(cell, seed, arm="A2"):
    d = dict(cells())[cell]
    t = make_task(seed, d["k"], d["m"], d["r"], d["P"], d["Lmin"], d["Lmax"], d["nu"])
    pos, neg = arms(t)[arm]
    return t, Problem(from_str(t["phi0"]), t["acts"], pos, neg, t["ref"], t["tau"], t["lambda"])


@pytest.mark.parametrize("cell,seed", [("base", 9100), ("k=4", 9101), ("L=16-32", 9102)])
def test_relaxation_exact_on_one_hot(cell, seed):
    _t, pb = _problem(cell, seed)
    rx = Relaxed(pb)
    ev = FiniteEval(pb.pos + pb.neg + rx.ref0, pb.acts)
    rng = random.Random(seed)
    for _ in range(25):
        ch = {p: 0 for p in rx.paths}
        for p in rng.sample(rx.paths, min(len(rx.paths), rng.randint(0, 4))):
            ch[p] = rng.randrange(rx.n_alts[p])
        probs = {p: torch.nn.functional.one_hot(torch.tensor(ch[p]), rx.n_alts[p]).double()
                 for p in rx.paths}
        v = rx.forward(probs).detach().numpy()
        assert np.all((v == 0) | (v == 1))
        assert np.array_equal(v > 0.5, ev.verdict(rx.decode(ch)))


def test_keep_decodes_to_phi0():
    _t, pb = _problem("base", 9103)
    rx = Relaxed(pb)
    assert ted(pb.phi0, rx.decode({p: 0 for p in rx.paths})) == 0


@pytest.mark.parametrize("variant", ["NR", "NR-bb"])
def test_methods_return_verified_repair(variant):
    _t, pb = _problem("base", 9104, "A1")
    r = run(pb, 5, variant, seed=1)
    assert r["best_J"] is not None
    rx = Relaxed(pb)
    feasible, _err, W = rx.exact(r["formula"])
    assert feasible
    assert abs(ted(pb.phi0, r["formula"]) + pb.lam * W - r["best_J"]) < 1e-9
