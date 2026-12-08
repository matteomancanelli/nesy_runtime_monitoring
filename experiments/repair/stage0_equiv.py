"""Language equivalence of two LTLf formulas over a single-event alphabet, with Spot.

Builds Spot 2.16.3 `ltlf2dfa` for `!((A) <-> (B))` (crisp session's binary and
HOA parser, imported read-only), evaluates edge labels on the deployed letters
and searches for a reachable accepting transition. Spot DFAs accept nonempty
words only; all traces here are nonempty. Letters: one-hot over the family's
activities, plus the all-false letter when the family has activities outside
the formula alphabet (BPIC `o`).

Resource envelope: address-space cap 600 MB and 60 s per call. A failure is
reported as `unknown`, never retried with more resources.
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CAP = 600 * 1024**2
TIMEOUT = 60


def _spot():
    p = str(REPO / "experiments" / "crisp")
    if p not in sys.path:
        sys.path.insert(0, p)
    import spot_dfa  # type: ignore

    return spot_dfa


def letters_for(activities: list[str], atom_code: dict[str, int]) -> list[dict[str, bool]]:
    atoms = sorted(atom_code)
    out = [{b: (b == a) for b in atoms} for a in atoms]
    if any(a not in atom_code for a in activities):
        out.append({b: False for b in atoms})
    return out


def equivalent(a: str, b: str, letters) -> tuple[str, float]:
    """-> ('equal' | 'different' | 'unknown: ...', seconds)."""
    import time

    sd = _spot()
    t0 = time.perf_counter()
    try:
        hoa = sd.run_spot(f"!(({a}) <-> ({b}))", timeout=TIMEOUT, cap=CAP)
        n, start, delta, acc = sd.parse_hoa(hoa, letters)
    except Exception as exc:  # noqa: BLE001
        return f"unknown: {type(exc).__name__}", time.perf_counter() - t0
    seen = {start}
    dq = deque([start])
    while dq:
        q = dq.popleft()
        if acc[q].any():
            return "different", time.perf_counter() - t0
        for d in delta[q]:
            d = int(d)
            if d >= 0 and d not in seen:
                seen.add(d)
                dq.append(d)
    return "equal", time.perf_counter() - t0
