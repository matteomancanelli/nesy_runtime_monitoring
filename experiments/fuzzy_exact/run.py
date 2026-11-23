"""WS-B harness: ∂LTLf product values against exact probabilities (H2, H3).

    python -m experiments.fuzzy_exact.run --output results/fuzzy_exact [--quick]

Raw outputs (never overwritten: the script refuses existing files):
- h2.csv          Bernoulli law. corpus, Q3, templates and ∂LTLf benchmark,
                  random traces; per (formula, regime, length): read-once flag,
                  gap statistics, admission by our compiler, monitor-vs-DFA check.
- h3.csv          per (set, item, law, regime, horizon): error quantiles and
                  decision flips at τ ∈ {0.5, 0.9, 0.95}, for the final verdict
                  and for every prefix.
- h3_models.csv   mined pilot conjunctions under the categorical law, with the
                  hierarchy split: fuzzy vs root-product vs joint exact.
- h3_pairs.npz    raw (fuzzy, exact) final-verdict pairs for histograms.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.fuzzy_exact import formulas as F
from experiments.fuzzy_exact.semantics import (
    CategoricalProduct,
    Streams,
    bernoulli_prefix_acceptance,
    categorical_oracle,
    fuzzy_prefix_verdicts,
    fuzzy_values,
    node_atoms,
    parse,
    top_conjuncts,
    unrolling_read_once,
)
from src.monitors.rulerunner.probabilistic_dependencies import (
    compile_probabilistic_monitor,
)

TAUS = (0.5, 0.9, 0.95)
H2_LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200)
EPS = (0.01, 0.05, 0.1, 0.2)

# --------------------------------------------------------------------------
# Inputs


def bernoulli_inputs(gen, batch, length, n_atoms, regime, crisp=None):
    if regime == "uniform":
        return torch.rand(batch, length, n_atoms, generator=gen)
    eps = float(regime.split("_")[1])
    z = (
        crisp
        if crisp is not None
        else torch.rand(batch, length, n_atoms, generator=gen) < 0.5
    )
    e = torch.rand(batch, length, n_atoms, generator=gen) * 2 * eps
    return torch.where(z, 1 - e, e)


def categorical_inputs(gen, batch, length, streams: Streams, regime, crisp=None):
    """Per stream (batch, length, C) class distributions.

    ``dirichlet``: Dirichlet(1). ``noisy_ε``: the true class (uniform, or the
    given crisp trace) gets 1-e with e ~ U(0, 2ε); the rest is spread over the
    other classes by Dirichlet(1).
    """
    out = {}
    for s, cs in streams.classes:
        c = len(cs)
        g = -torch.log(torch.rand(batch, length, c, generator=gen))  # Gamma(1) draws
        if regime == "dirichlet":
            out[s] = g / g.sum(-1, keepdim=True)
            continue
        eps = float(regime.split("_")[1])
        true = (
            crisp[s]
            if crisp is not None
            else torch.randint(c, (batch, length), generator=gen)
        )
        onehot = torch.nn.functional.one_hot(true, c).to(g.dtype)
        g = g * (1 - onehot)
        spread = g / g.sum(-1, keepdim=True).clamp_min(1e-300)
        e = torch.rand(batch, length, 1, generator=gen) * 2 * eps
        out[s] = (1 - e) * onehot + e * spread
    return out


# --------------------------------------------------------------------------
# Statistics


def stats(f: torch.Tensor, e: torch.Tensor, prefix=""):
    d = (f - e).flatten()
    a = d.abs()
    q = (
        torch.quantile(a, torch.tensor([0.5, 0.9, 0.99], dtype=a.dtype))
        if a.numel()
        else [float("nan")] * 3
    )
    row = {
        f"{prefix}n": a.numel(),
        f"{prefix}abs_p50": float(q[0]),
        f"{prefix}abs_p90": float(q[1]),
        f"{prefix}abs_p99": float(q[2]),
        f"{prefix}abs_max": float(a.max()),
        f"{prefix}abs_mean": float(a.mean()),
        f"{prefix}signed_mean": float(d.mean()),
        f"{prefix}frac_fuzzy_below": float((d < -1e-12).double().mean()),
    }
    for tau in TAUS:
        row[f"{prefix}flip_accept_{tau}"] = float(
            ((f >= tau) != (e >= tau)).double().mean()
        )
        row[f"{prefix}flip_alarm_{tau}"] = float(
            ((1 - f >= tau) != (1 - e >= tau)).double().mean()
        )
    return row


def trace_flip_rates(f: torch.Tensor, e: torch.Tensor):
    """Fraction of traces with at least one flipped prefix decision."""
    row = {}
    for tau in TAUS:
        row[f"traces_any_accept_flip_{tau}"] = float(
            ((f >= tau) != (e >= tau)).any(dim=1).double().mean()
        )
        row[f"traces_any_alarm_flip_{tau}"] = float(
            ((1 - f >= tau) != (1 - e >= tau)).any(dim=1).double().mean()
        )
    return row


# --------------------------------------------------------------------------
# H2


def admission(formula):
    try:
        return compile_probabilistic_monitor(formula), "admitted"
    except Exception as exc:  # the compiler raises UnsupportedProbabilisticFormula
        return None, f"{type(exc).__name__}: {exc}"


def run_h2(out: Path, gen, batch, quick):
    items = F.corpus() + F.q3() + F.dltlf_templates() + F.dltlf_benchmark()
    if quick:
        items = items[:6] + F.q3()[:12]
    lengths = H2_LENGTHS if not quick else (1, 2, 3, 5, 10)
    lmax = max(lengths)
    rows = []
    for it in items:
        root = parse(it.formula)
        atoms = node_atoms(root)
        monitor, reason = admission(it.formula)
        if not atoms:
            rows.append(
                {
                    "set": it.set,
                    "id": it.id,
                    "formula": it.formula,
                    "status": "skipped: no atoms",
                    "admission": reason,
                }
            )
            continue
        for regime in ("uniform", "noisy_0.05"):
            p = bernoulli_inputs(gen, batch, lmax, len(atoms), regime)
            try:
                t0 = time.perf_counter()
                exact = bernoulli_prefix_acceptance(it.formula, p, atoms)
                exact_s = time.perf_counter() - t0
            except Exception as exc:
                rows.append(
                    {
                        "set": it.set,
                        "id": it.id,
                        "formula": it.formula,
                        "regime": regime,
                        "status": f"exact failed: {type(exc).__name__}: {str(exc)[:80]}",
                        "admission": reason,
                    }
                )
                continue
            vals = {a: p[:, :, i] for i, a in enumerate(atoms)}
            for n in lengths:
                fz = fuzzy_values(root, {a: v[:, :n] for a, v in vals.items()}, n)[:, 0]
                ex = exact[:, n - 1]
                ro = unrolling_read_once(root, n, lambda a, t: (a, t))
                row = {
                    "set": it.set,
                    "id": it.id,
                    "formula": it.formula,
                    "status": "ok",
                    "admission": reason,
                    "regime": regime,
                    "length": n,
                    "read_once": ro.read_once,
                    "first_clash": ro.first_clash,
                    "exact_source": "mona_dfa_forward",
                    "exact_s": exact_s,
                }
                d = (fz - ex).abs()
                row.update(
                    max_abs_gap=float(d.max()),
                    mean_abs_gap=float(d.mean()),
                    signed_mean=float((fz - ex).mean()),
                )
                if monitor is not None:
                    idx = [atoms.index(a) for a in monitor.atoms]
                    mon = monitor.acceptance_probability_tensor(p[:, :n][..., idx])
                    row["monitor_vs_dfa_max"] = float((mon - ex).abs().max())
                    row["fuzzy_vs_monitor_max"] = float((fz - mon).abs().max())
                rows.append(row)
        print(f"h2 {it.set} {it.id}: done", flush=True)
    write_csv(out / "h2.csv", rows)


# --------------------------------------------------------------------------
# H3


def evaluate_item(it: F.Item, law: str, regime: str, gen, batch, length, crisp=None):
    """Return fuzzy and exact prefix verdicts, both (batch, length)."""
    root = parse(it.formula)
    atoms = node_atoms(root)
    if law == "bernoulli":
        if crisp is not None:  # one-hot crisp trace over the stream's atoms
            ((s, cs),) = it.streams.classes
            onehot = torch.nn.functional.one_hot(crisp[s], len(cs)).bool()
            z = onehot[..., [cs.index(a) for a in atoms]]
        else:
            z = None
        p = bernoulli_inputs(gen, batch, length, len(atoms), regime, z)
        vals = {a: p[:, :, i] for i, a in enumerate(atoms)}
        exact = bernoulli_prefix_acceptance(it.formula, p, atoms)
    else:
        probs = categorical_inputs(gen, batch, length, it.streams, regime, crisp)
        vals = {a: v for a, v in it.streams.atom_values(probs).items() if a in atoms}
        exact = categorical_oracle((it.formula,), it.streams).prefix_acceptance(probs)
    fuzzy = fuzzy_prefix_verdicts(root, vals, length)
    return fuzzy, exact


def h3_row(it, law, regime, length, fuzzy, exact):
    row = {
        "set": it.set,
        "id": it.id,
        "formula": it.formula,
        "law": law,
        "regime": regime,
        "length": length,
    }
    row.update(stats(fuzzy[:, -1], exact[:, -1], "final_"))
    row.update(stats(fuzzy, exact, "prefix_"))
    row.update(trace_flip_rates(fuzzy, exact))
    return row


def crisp_traces_by_length(models, max_traces):
    """Pilot test traces grouped by (activity set, length) as class indices."""
    groups = defaultdict(list)
    for m in models:
        acts = m["activity_names"]
        for tr in m["tests"]:
            groups[(m["activities"], len(tr))].append([acts.index(a) for a in tr])
    return {k: torch.tensor(v[:max_traces]) for k, v in groups.items()}


def run_h3(out: Path, gen, batch, quick):
    rows, pairs = [], defaultdict(list)
    laws = ("categorical", "bernoulli")
    regimes = {
        "categorical": ["dirichlet"] + [f"noisy_{e}" for e in EPS],
        "bernoulli": ["uniform"] + [f"noisy_{e}" for e in EPS],
    }
    horizons = (10, 50, 200) if not quick else (10,)
    # Templates and ∂LTLf benchmark: synthetic traces, as in their generator.
    for it in F.dltlf_templates() + F.dltlf_benchmark():
        for law in laws:
            for regime in regimes[law]:
                for L in horizons:
                    try:
                        fz, ex = evaluate_item(it, law, regime, gen, batch, L)
                    except Exception as exc:
                        rows.append(
                            {
                                "set": it.set,
                                "id": it.id,
                                "law": law,
                                "regime": regime,
                                "length": L,
                                "status": f"{type(exc).__name__}: {str(exc)[:80]}",
                            }
                        )
                        continue
                    rows.append({**h3_row(it, law, regime, L, fz, ex), "status": "ok"})
                    pairs[f"{it.set}|{it.id}|{law}|{regime}|{L}"] = torch.stack(
                        (fz[:, -1], ex[:, -1])
                    ).numpy()
        print(f"h3 {it.set} {it.id}: done", flush=True)
    # Mined constraints: pilot test traces (crisp) plus noise.
    models = F.mined_models()
    crisp = crisp_traces_by_length(models, batch)
    items = F.mined_constraints()
    if quick:
        items = items[::100]
    for k, it in enumerate(items):
        m = it.meta["activities"]
        for law in laws:
            for regime in [r for r in regimes[law] if r.startswith("noisy")]:
                fz_all = []
                for (acts, L), tr in crisp.items():
                    if acts != m:
                        continue
                    fz, ex = evaluate_item(
                        it, law, regime, gen, len(tr), L, {"act": tr}
                    )
                    fz_all.append((fz, ex))
                final_f = torch.cat([f[:, -1] for f, _ in fz_all])
                final_e = torch.cat([e[:, -1] for _, e in fz_all])
                pref_f = torch.cat([f.flatten() for f, _ in fz_all])
                pref_e = torch.cat([e.flatten() for _, e in fz_all])
                row = {
                    "set": it.set,
                    "id": it.id,
                    "formula": it.formula,
                    "law": law,
                    "regime": regime,
                    "length": "pilot",
                    "status": "ok",
                    "template": it.meta["template"],
                }
                row.update(stats(final_f, final_e, "final_"))
                row.update(stats(pref_f, pref_e, "prefix_"))
                rows.append(row)
        if k % 50 == 0:
            print(f"h3 mined constraint {k}/{len(items)}", flush=True)
    write_csv(out / "h3.csv", rows)
    np.savez_compressed(out / "h3_pairs.npz", **pairs)


def run_h3_models(out: Path, gen, batch, quick, cap):
    """Conjunction level, categorical law: fuzzy vs Π root marginals vs joint."""
    rows = []
    models = F.mined_models()
    if quick:
        models = models[:3]
    for m in models:
        streams = F.mined_streams(m)
        roots = top_conjuncts(m["formula"])
        root_nodes = [parse(r) for r in roots]
        groups = defaultdict(list)
        for tr in m["tests"]:
            groups[len(tr)].append([m["activity_names"].index(a) for a in tr])
        for regime in [f"noisy_{e}" for e in EPS]:
            t0 = time.perf_counter()
            try:
                oracle = CategoricalProduct(roots, streams, cap=cap)
                acc_f, acc_e, acc_r = [], [], []
                for L, trs in sorted(groups.items()):
                    tr = torch.tensor(trs)
                    probs = categorical_inputs(
                        gen, len(tr), L, streams, regime, {"act": tr}
                    )
                    vals = streams.atom_values(probs)
                    exact, per_root = oracle.prefix_acceptance(probs, per_root=True)
                    fuzzy = torch.ones_like(exact)
                    for node in root_nodes:
                        fuzzy = fuzzy * fuzzy_prefix_verdicts(
                            node, {a: vals[a] for a in node_atoms(node)}, L
                        )
                    acc_f.append(fuzzy.flatten())
                    acc_e.append(exact.flatten())
                    acc_r.append(per_root.prod(dim=-1).flatten())
                f, e, r = torch.cat(acc_f), torch.cat(acc_e), torch.cat(acc_r)
                row = {
                    "model": m["id"],
                    "n_constraints": m["n_constraints"],
                    "activities": m["activities"],
                    "regime": regime,
                    "status": "ok",
                    "seconds": time.perf_counter() - t0,
                }
                row.update(stats(f, e, "fuzzy_vs_joint_"))
                row.update(stats(r, e, "rootprod_vs_joint_"))
                row.update(stats(f, r, "fuzzy_vs_rootprod_"))
            except MemoryError as exc:
                row = {
                    "model": m["id"],
                    "n_constraints": m["n_constraints"],
                    "activities": m["activities"],
                    "regime": regime,
                    "status": f"cap: {exc}",
                }
            rows.append(row)
        print(f"h3 model {m['id']}: done", flush=True)
    write_csv(out / "h3_models.csv", rows)


# --------------------------------------------------------------------------


def write_csv(path: Path, rows):
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--parts", default="h2,h3,models")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--cap", type=int, default=50_000)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    parts = args.parts.split(",")
    t0 = time.time()
    for part in parts:
        gen = torch.Generator().manual_seed(
            args.seed + ["h2", "h3", "models"].index(part)
        )
        {
            "h2": run_h2,
            "h3": run_h3,
            "models": lambda o, g, b, q: run_h3_models(o, g, b, q, args.cap),
        }[part](out, gen, args.batch, args.quick)
    manifest = {
        "schema": "fuzzy_exact.v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "args": vars(args),
        "wall_s": time.time() - t0,
        "git_head": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "git_dirty": bool(
            subprocess.run(
                ["git", "status", "--porcelain", "experiments/fuzzy_exact"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        ),
        "upstream_commit": subprocess.run(
            ["git", "-C", str(F.UPSTREAM), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "dtype": "float64",
        "taus": TAUS,
        "eps": EPS,
    }
    (out / f"manifest_{'_'.join(parts)}.json").write_text(
        json.dumps(manifest, indent=1)
    )


if __name__ == "__main__":
    main()
