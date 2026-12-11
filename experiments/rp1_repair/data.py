"""RP1 data layer: Spot 2.16.3 DFAs over single-event letters, uniform sampling,
language checks and equivalence.

A DFA is built with the released `ltlf2dfa` (via `experiments/crisp/spot_dfa.py`,
imported read-only) on the one-hot letters of the task's activities (no
"other" letter: every position carries exactly one activity), then minimised.
Spot's DFAs accept nonempty words only; every trace here is nonempty.

Uniform sampling of a word of length l from L(phi): count accepted words of
each length from each state (float64; ratios only), then walk from the initial
state choosing each letter with probability proportional to the number of
accepted completions. The length is drawn uniformly among the lengths in
[Lmin, Lmax] that have at least one accepted word.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPOT_BIN_DIR = REPO / "data" / "spot-2.16.3" / "bin"
DFA_TIMEOUT = 120
DFA_CAP = int(1.5 * 1024**3)


def _spot_dfa():
    p = str(REPO / "experiments" / "crisp")
    if p not in sys.path:
        sys.path.insert(0, p)
    import spot_dfa  # type: ignore

    return spot_dfa


def letters(acts: list[str]) -> list[dict[str, bool]]:
    return [{b: (b == a) for b in acts} for a in acts]


class DFA:
    def __init__(self, formula: str, acts: list[str]):
        sd = _spot_dfa()
        hoa = sd.run_spot(formula, timeout=DFA_TIMEOUT, cap=DFA_CAP)
        n, start, delta, acc = sd.parse_hoa(hoa, letters(acts))
        self.delta, self.acc = sd.split_minimize(n, start, delta, acc)
        self.n = self.delta.shape[0]
        self.m = len(acts)

    def counts(self, Lmax: int) -> np.ndarray:
        """c[l, q] = number of accepted words of length l read from q."""
        c = np.zeros((Lmax + 1, self.n))
        c[0] = self.acc.astype(float)
        for l in range(1, Lmax + 1):
            c[l] = c[l - 1][self.delta].sum(axis=1)
        return c

    def accepts(self, w: list[int]) -> bool:
        q = 0
        for a in w:
            q = self.delta[q, a]
        return bool(self.acc[q])

    def nonempty_in(self, Lmin: int, Lmax: int) -> bool:
        c = self.counts(Lmax)
        return bool((c[Lmin:Lmax + 1, 0] > 0).any())

    def nonempty(self) -> bool:
        """Some nonempty word accepted (reachability of an accepting state)."""
        seen = {0}
        stack = [0]
        while stack:
            q = stack.pop()
            for d in self.delta[q]:
                d = int(d)
                if d not in seen:
                    if self.acc[d]:
                        return True
                    seen.add(d)
                    stack.append(d)
        return False

    def sample(self, rng: random.Random, k: int, Lmin: int, Lmax: int) -> list[list[int]]:
        c = self.counts(Lmax)
        lengths = [l for l in range(Lmin, Lmax + 1) if c[l, 0] > 0]
        if not lengths:
            raise ValueError("empty language in the length range")
        out = []
        for _ in range(k):
            l = rng.choice(lengths)
            q, w = 0, []
            for i in range(l):
                rem = l - i - 1
                wts = c[rem][self.delta[q]]
                x = rng.random() * wts.sum()
                a = int(np.searchsorted(np.cumsum(wts), x, side="right"))
                a = min(a, self.m - 1)
                while wts[a] == 0:  # guard against float edge cases
                    a -= 1
                w.append(a)
                q = int(self.delta[q, a])
            assert self.acc[q]
            out.append(w)
        return out


def uniform_words(rng: random.Random, k: int, m: int, Lmin: int, Lmax: int) -> list[list[int]]:
    return [[rng.randrange(m) for _ in range(rng.randint(Lmin, Lmax))] for _ in range(k)]


def equivalent_ltlf(a: str, b: str, acts: list[str]) -> str:
    """'equal' | 'different' | 'unknown: ...' over one-hot nonempty words."""
    try:
        d = DFA(f"!(({a}) <-> ({b}))", acts)
    except Exception as exc:  # noqa: BLE001
        return f"unknown: {type(exc).__name__}"
    return "different" if d.nonempty() else "equal"


def equivalent_lasso(psi_spot: str, target_spot: str, acts: list[str], end: str = "end",
                     timeout: float = 120) -> str:
    """Equivalence of two LTL formulas restricted to the lasso encodings
    w.{end}^omega of nonempty single-event words (Spot ltl2tgba + autfilt)."""
    one = " | ".join(f"({a} & {' & '.join('!' + b for b in acts if b != a)})" if len(acts) > 1 else a
                     for a in acts)
    none = " & ".join("!" + a for a in acts)
    enc = f"(!{end}) & ((!{end}) U (G {end})) & G((!{end}) -> ({one})) & G({end} -> ({none}))"
    f = f"({enc}) & !(({psi_spot}) <-> ({target_spot}))"
    try:
        p1 = subprocess.run([str(SPOT_BIN_DIR / "ltl2tgba"), "-f", f], capture_output=True,
                            text=True, timeout=timeout)
        p2 = subprocess.run([str(SPOT_BIN_DIR / "autfilt"), "--is-empty", "-c"], input=p1.stdout,
                            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "unknown: timeout"
    if p1.returncode != 0:
        return f"unknown: rc={p1.returncode}"
    return "equal" if p2.stdout.strip() == "1" else "different"
