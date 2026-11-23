"""Formula sets for WS-B. All are read from frozen repo files or the pinned upstream."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from experiments.fuzzy_exact.semantics import Streams

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "third_party" / "DiffLTLf"


@dataclass
class Item:
    set: str
    id: str
    formula: str
    streams: Streams | None = None  # categorical law available when set
    meta: dict = field(default_factory=dict)


def corpus() -> list[Item]:
    seen, out = set(), []
    with open(ROOT / "results/q1_followup/corpus.csv") as fh:
        for r in csv.DictReader(fh):
            if r["formula"] in seen:
                continue
            seen.add(r["formula"])
            out.append(
                Item(
                    "corpus",
                    f"{r['category']}:{r['formula_id']}",
                    r["formula"],
                    meta={"category": r["category"]},
                )
            )
    return out


Q3_SOURCES = [
    "results/q3_capabilities/dependency_audit.json",
    "results/q3_capabilities/learning.json",
    "results/q3_capabilities/retention.json",
    "results/q3_nesya/audit.json",
]


def q3() -> list[Item]:
    found: set[str] = set()
    for p in Q3_SOURCES:
        found |= set(re.findall(r'"formula": "([^"]*)"', (ROOT / p).read_text()))
    return [Item("q3", f"q3_{i:02d}", f) for i, f in enumerate(sorted(found))]


# ∂LTLf Table 1 (Section 2.2), A and B as placeholders.
DLTLF_TEMPLATES = {
    "response": "G({A} -> F({B}))",
    "not_succession": "G({A} -> !F({B}))",
    "chain_succession": "G({A} -> X({B}))",
    "not_chain_succession": "G({A} -> !X({B}))",
    "precedence": "(!({B}) U {A}) | G(!({B}))",
    "chain_precedence": "G(X({B}) -> {A})",
    "responded_existence": "F({A}) -> F({B})",
    "not_coexistence": "F({A}) -> !F({B})",
}


def dltlf_templates() -> list[Item]:
    """The 8 templates, instantiated as in a Declare log: A, B are two of 4
    activities of one stream (exactly one activity per step)."""
    streams = Streams((("act", ("a", "b", "c", "d")),))
    return [
        Item("dltlf_templates", name, t.format(A="a", B="b"), streams)
        for name, t in DLTLF_TEMPLATES.items()
    ]


def _upstream_formula(formula_set: str, k: int) -> str:
    """Read ``get_formula_str`` from the pinned upstream file, without importing
    the upstream ``src`` package (it collides with ours)."""
    namespace: dict = {}
    exec((UPSTREAM / "src/data/formulas.py").read_text(), namespace)
    return namespace["get_formula_str"](formula_set, k)


def _dltlf_streams(n_classes: int) -> Streams:
    return Streams(
        tuple((s, tuple(f"{s}{i}" for i in range(n_classes))) for s in "xyz")
    )


def dltlf_benchmark() -> list[Item]:
    """∂LTLf benchmark formulas: set1/set2 with K=1..4 (2K classes per stream),
    setU (K=4, 8 classes) and setFsmall (K=2, 4 classes)."""
    out = []
    for fs in ("set1", "set2"):
        for k in (1, 2, 3, 4):
            out.append(
                Item(
                    "dltlf_bench",
                    f"{fs}_K{k}",
                    _upstream_formula(fs, k),
                    _dltlf_streams(2 * k),
                    {"K": k},
                )
            )
    out.append(
        Item(
            "dltlf_bench",
            "setU_K4",
            _upstream_formula("setU", 4),
            _dltlf_streams(8),
            {"K": 4},
        )
    )
    out.append(
        Item(
            "dltlf_bench",
            "setFsmall_K2",
            _upstream_formula("setFsmall", 2),
            _dltlf_streams(4),
            {"K": 2},
        )
    )
    return out


def mined_models() -> list[dict]:
    return json.loads((ROOT / "results/declare_pilot/models.json").read_text())


def mined_streams(model: dict) -> Streams:
    return Streams((("act", tuple(model["activity_names"])),))


def mined_constraints() -> list[Item]:
    """Unique constraint formulas of the pilot's mined models, per activity set."""
    out, seen = [], set()
    for m in mined_models():
        for template, f in m["constraints"]:
            key = (m["activities"], f)
            if key in seen:
                continue
            seen.add(key)
            out.append(
                Item(
                    "mined_constraint",
                    f"m{m['activities']}:{template}:{f}",
                    f,
                    mined_streams(m),
                    {"template": template, "activities": m["activities"]},
                )
            )
    return out
