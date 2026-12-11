"""RP2 methods on the relaxed monitor network (relax.py). Both are anytime.

NR     gradient search: Adam on the site-selector logits of the relaxed
       objective (edit cost + lambda*W + MU*training errors), backpropagated
       through the unrolled network, i.e. through every node's activations.
       After each step the argmax configuration and SAMPLES configurations drawn
       from the selectors are decoded and rescored exactly (RP1 objective); the
       best feasible J is kept. Restart with perturbed logits when the argmax
       has not changed for PATIENCE steps; while no feasible candidate has been
       found, every restart doubles the error weight (MU schedule).
Shared by both: whenever a new best feasible candidate appears, it is polished
       greedily by reverting edited sites to `keep`, one at a time, keeping any
       reversal that stays feasible and lowers J (exact rescoring).
NR-bb  ablation without the network's internal signals: the same selector
       distribution, candidates, exact rescoring, optimizer and restarts, but
       the logits are updated by a score-function (REINFORCE) gradient computed
       only from each sampled candidate's exact outcome (edit cost + lambda*W +
       MU*errors). No gradient flows through the network.

Shared hyperparameters are fixed before the pilot and declared in the protocol.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from experiments.rp1_repair.core import ted
from experiments.rp1_repair.search import Problem
from experiments.rp2_neural_repair.relax import Relaxed

MU = 1.0           # weight of one training error, in TED units
LR = 0.2
SAMPLES = 8        # sampled candidates per step, besides the argmax
PATIENCE = 25      # steps without a new argmax before a restart
KEEP_PRIOR = 2.0   # initial keep probability ~ e^2 / (e^2 + 1) per site after normalising by n_alts
RESTART_NOISE = 1.0


class Anytime:
    def __init__(self, rx: Relaxed, budget_s: float, t0: float):
        self.rx, self.budget, self.t0 = rx, budget_s, t0
        self.seen = {}
        self.best = None          # (J, ted, W, formula, time)
        self.first_feasible_s = None
        self.evals = self.feasible_count = 0

    def elapsed(self):
        return time.perf_counter() - self.t0

    def out_of_time(self):
        return self.elapsed() >= self.budget

    def check(self, choice, polish=True):
        """Exact outcome of one configuration (cached): (feasible, cost + lambda*W, errors, J)."""
        key = tuple(choice[p] for p in self.rx.paths)
        if key in self.seen:
            return self.seen[key]
        rx, pb = self.rx, self.rx.pb
        f = rx.decode(choice)
        feasible, errors, W = rx.exact(f)
        self.evals += 1
        base = rx.edit_cost(choice) + pb.lam * W
        errors = rx.balanced_errors(f) if errors else 0.0
        J = None
        improved = False
        if feasible:
            self.feasible_count += 1
            if self.first_feasible_s is None:
                self.first_feasible_s = self.elapsed()
            d = ted(pb.phi0, f)
            J = d + pb.lam * W
            if self.best is None or J < self.best[0] - 1e-12:
                self.best = (J, d, W, f, self.elapsed())
                self.best_choice = dict(choice)
                improved = True
        self.seen[key] = (feasible, base, errors, J)
        if improved and polish:
            self.polish()
        return self.seen[key]

    def polish(self):
        """Greedy reversal of edited sites on the current best (exact rescoring).

        A wider neighbourhood (any single-site swap) was tried in development and
        dropped: at k=8 it used up the budget (protocol, section 8)."""
        changed = True
        while changed and not self.out_of_time():
            changed = False
            cur = self.best_choice
            for p in [q for q in self.rx.paths if cur[q] != 0]:
                trial = dict(cur)
                trial[p] = 0
                before = self.best[0]
                self.check(trial, polish=False)
                if self.best[0] < before - 1e-12:
                    changed = True
                    break

    def result(self, steps, restarts):
        b = self.best
        return {"status": "budget", "steps": steps, "restarts": restarts, "evals": self.evals,
                "feasible_candidates": self.feasible_count, "first_feasible_s": self.first_feasible_s,
                "best_J": b[0] if b else None, "best_ted": b[1] if b else None,
                "best_W": b[2] if b else None, "best_s": b[4] if b else None,
                "formula": b[3] if b else None, "elapsed_s": self.elapsed()}


def _init_logits(rx, gen, noise=0.0):
    out = {}
    for p in rx.paths:
        n = rx.n_alts[p]
        z = torch.zeros(n, dtype=torch.float64)
        z[0] = np.log(max(n - 1, 1)) + KEEP_PRIOR
        if noise:
            z = z + noise * torch.randn(n, generator=gen, dtype=torch.float64)
        out[p] = z.requires_grad_(True)
    return out


def _probs(logits):
    return {p: torch.softmax(z, 0) for p, z in logits.items()}


def _sample(probs, gen, k):
    """k configurations sampled from the site selectors, plus the argmax first."""
    paths = list(probs)
    argmax = {p: int(torch.argmax(probs[p])) for p in paths}
    draws = {p: torch.multinomial(probs[p].detach(), k, replacement=True, generator=gen) for p in paths}
    samples = [{p: int(draws[p][i]) for p in paths} for i in range(k)]
    return argmax, samples


def run(pb: Problem, budget_s: float, variant: str = "NR", seed: int = 0):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(seed)
    rx = Relaxed(pb)
    at = Anytime(rx, budget_s, t0)
    at.check({p: 0 for p in rx.paths})        # phi0 itself
    logits = _init_logits(rx, gen)
    opt = torch.optim.Adam(list(logits.values()), lr=LR)
    mu = MU
    steps = restarts = stale = 0
    last_arg = None
    while not at.out_of_time():
        probs = _probs(logits)
        argmax, samples = _sample(probs, gen, SAMPLES)
        outcomes = [at.check(c) for c in [argmax] + samples]
        opt.zero_grad()
        if variant == "NR":
            loss = rx.surrogate(probs, mu)
            loss.backward()
        elif variant == "NR-bb":
            ls = torch.tensor([o[1] + mu * o[2] for o in outcomes[1:]], dtype=torch.float64)
            adv = ls - ls.mean()
            logp = torch.stack([sum(torch.log(probs[p][c[p]] + 1e-12) for p in rx.paths) for c in samples])
            (adv * logp).mean().backward()
        else:
            raise ValueError(variant)
        opt.step()
        steps += 1
        key = tuple(argmax[p] for p in rx.paths)
        stale = stale + 1 if key == last_arg else 0
        last_arg = key
        if stale >= PATIENCE:
            restarts += 1
            stale = 0
            if at.best is None:
                mu *= 2
            logits = _init_logits(rx, gen, noise=RESTART_NOISE)
            opt = torch.optim.Adam(list(logits.values()), lr=LR)
    r = at.result(steps, restarts)
    r["final_mu"] = mu
    return r
