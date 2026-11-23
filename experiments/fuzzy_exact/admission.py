"""H5 (admission of ∂LTLf's benchmark) and H6 (disjoint root supports).

    python -m experiments.fuzzy_exact.admission --output results/fuzzy_exact

Writes h5_admission.csv, h5_categorical_demo.csv and h6_supports.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from experiments.fuzzy_exact import formulas as F
from experiments.fuzzy_exact.run import EPS, admission, categorical_inputs, write_csv
from experiments.fuzzy_exact.semantics import (
    categorical_oracle,
    node_atoms,
    parse,
    top_conjuncts,
    unrolling_read_once,
)


def h5_rows():
    rows = []
    for it in F.dltlf_benchmark() + F.dltlf_templates():
        _, reason = admission(it.formula)
        roots = top_conjuncts(it.formula)
        root_reasons = [admission(r)[1] for r in roots]
        atoms = node_atoms(parse(it.formula))
        per_stream = {}
        for a in atoms:
            per_stream.setdefault(it.streams.stream_of(a), []).append(a)
        shared = {s: v for s, v in per_stream.items() if len(v) > 1}
        # Read-once over categorical variables (stream, t) at length 10: the
        # condition under which even a product computation is exact on their law.
        ro = unrolling_read_once(
            parse(it.formula), 10, lambda a, t: (it.streams.stream_of(a), t)
        )
        rows.append(
            {
                "set": it.set,
                "id": it.id,
                "formula": it.formula,
                "admitted": reason == "admitted",
                "reason": reason,
                "n_roots": len(roots),
                "roots_admitted": sum(r == "admitted" for r in root_reasons),
                "root_reasons": " | ".join(
                    r.split(":")[-1].strip() for r in root_reasons
                ),
                "atoms": " ".join(atoms),
                "streams_with_several_atoms": "; ".join(
                    f"{s}:{','.join(v)}" for s, v in shared.items()
                ),
                "categorical_read_once_L10": ro.read_once,
                "categorical_first_clash_L10": ro.first_clash,
            }
        )
    return rows


def categorical_demo(gen, batch=512, length=10):
    """Admitted formulas whose atoms share a stream: our monitor treats the
    class marginals as independent atoms. Measure that against the exact
    categorical probability."""
    rows = []
    items = F.dltlf_templates() + F.dltlf_benchmark()
    seen = {it.formula for it in items}
    for it in F.dltlf_benchmark():  # admitted roots of the benchmark conjunctions
        for r in top_conjuncts(it.formula):
            if r not in seen:
                seen.add(r)
                items.append(F.Item("dltlf_bench_root", f"{it.id}:{r}", r, it.streams))
    for it in items:
        monitor, reason = admission(it.formula)
        if monitor is None:
            continue
        for regime in ["dirichlet"] + [f"noisy_{e}" for e in EPS]:
            probs = categorical_inputs(gen, batch, length, it.streams, regime)
            vals = it.streams.atom_values(probs)
            p = torch.stack([vals[a] for a in monitor.atoms], dim=-1)
            mon = monitor.acceptance_probability_tensor(p)
            exact = categorical_oracle((it.formula,), it.streams).prefix_acceptance(
                probs
            )[:, -1]
            d = (mon - exact).abs()
            rows.append(
                {
                    "set": it.set,
                    "id": it.id,
                    "formula": it.formula,
                    "regime": regime,
                    "length": length,
                    "categorical_read_once": unrolling_read_once(
                        parse(it.formula),
                        length,
                        lambda a, t: (it.streams.stream_of(a), t),
                    ).read_once,
                    "monitor_vs_categorical_max": float(d.max()),
                    "monitor_vs_categorical_mean": float(d.mean()),
                }
            )
    return rows


def components(supports: list[frozenset]):
    parent = list(range(len(supports)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, s in enumerate(supports):
        for v in s:
            if v in owner:
                parent[find(i)] = find(owner[v])
            else:
                owner[v] = i
    sizes = {}
    for i in range(len(supports)):
        sizes[find(i)] = sizes.get(find(i), 0) + 1
    return sorted(sizes.values(), reverse=True)


def h6_rows():
    rows = []
    sources = [(it.set, it.id, it.formula, None) for it in F.corpus()]
    sources += [(it.set, it.id, it.formula, it.streams) for it in F.dltlf_benchmark()]
    sources += [
        ("mined_model", m["id"], m["formula"], F.mined_streams(m))
        for m in F.mined_models()
    ]
    for s, fid, formula, streams in sources:
        roots = top_conjuncts(formula)
        atom_sup = [frozenset(node_atoms(parse(r))) for r in roots]
        row = {"set": s, "id": fid, "n_roots": len(roots)}
        for law, sups in (
            ("bernoulli", atom_sup),
            (
                "categorical",
                [frozenset(streams.stream_of(a) for a in sup) for sup in atom_sup]
                if streams
                else None,
            ),
        ):
            if sups is None:
                continue
            comps = components(sups)
            row[f"{law}_pairwise_disjoint"] = len(comps) == len(roots)
            row[f"{law}_n_components"] = len(comps)
            row[f"{law}_largest_component"] = comps[0]
            row[f"{law}_isolated_roots"] = sum(c == 1 for c in comps)
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    write_csv(out / "h5_admission.csv", h5_rows())
    write_csv(out / "h5_categorical_demo.csv", categorical_demo(gen))
    write_csv(out / "h6_supports.csv", h6_rows())


if __name__ == "__main__":
    main()
