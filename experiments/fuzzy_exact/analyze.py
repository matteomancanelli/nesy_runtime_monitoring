"""Derived tables for the WS-B report (regenerable; raw CSVs stay frozen).

    python -m experiments.fuzzy_exact.analyze results/fuzzy_exact

Writes <dir>/summary.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TOL = 1e-12


def md(df, index=True, floatfmt=".4g") -> str:
    """Markdown table without the optional ``tabulate`` dependency."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    if index:
        df = df.reset_index()
    df.columns = [
        " / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns
    ]

    def cell(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else format(v, floatfmt)
        return str(v).replace("|", "\\|")

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += [
        "| " + " | ".join(cell(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join(lines)


def h2(d: Path) -> list[str]:
    df = pd.read_csv(d / "h2.csv")
    ok = df[df.status == "ok"].copy()
    ok["read_once"] = ok.read_once.astype(str) == "True"
    ok["exact_match"] = ok.max_abs_gap <= TOL
    ok["admitted"] = ok.admission == "admitted"
    out = ["## H2: read-once flag vs measured gap (Bernoulli law)", ""]
    ct = pd.crosstab(ok.read_once, ok.exact_match, margins=True)
    out += [
        "Cells are (formula, regime, length). Columns: max |fuzzy − exact| ≤ 1e-12.",
        "",
        md(ct),
        "",
    ]
    mism = ok[ok.read_once != ok.exact_match]
    out += [
        f"Cells where the flag and the gap disagree: {len(mism)} "
        f"(read-once but gap > tol: {int((ok.read_once & ~ok.exact_match).sum())}; "
        f"lengths of the others: {sorted(mism.length.astype(int).unique().tolist())}).",
        "",
    ]
    short = ok[ok.length <= 10]
    out += [
        "Restricted to lengths ≤ 10:",
        "",
        md(pd.crosstab(short.read_once, short.exact_match, margins=True)),
        "",
        "At longer lengths a non-read-once gap can fall below float resolution because "
        "both values approach 0 or 1 exponentially; the polynomials still differ (T3).",
        "",
    ]
    nonro = ok[~ok.read_once].groupby("formula").max_abs_gap.max()
    out += [
        f"Non-read-once formulas: {len(nonro)}; with a gap > tol at some length: {int((nonro > TOL).sum())}.",
        "",
    ]
    if len(mism):
        out += [
            md(
                mism[["set", "formula", "regime", "length", "max_abs_gap"]].head(20),
                index=False,
            ),
            "",
        ]
    adm = ok[ok.admitted]
    mon = adm.monitor_vs_dfa_max.max()
    out += [
        f"Admitted formulas: {adm.formula.nunique()}. Max |our monitor − DFA| = {mon:.2e}.",
        "",
    ]
    per = adm.groupby("formula").apply(
        lambda g: pd.Series(
            {
                "exact_all_lengths": bool(g.exact_match.all()),
                "first_inexact_length": g[~g.exact_match].length.min()
                if (~g.exact_match).any()
                else None,
                "max_gap": g.max_abs_gap.max(),
            }
        ),
        include_groups=False,
    )
    out += ["Admitted formulas, fuzzy = exact?", "", md(per.sort_values("max_gap")), ""]
    rej = ok[~ok.admitted]
    ro_rej = rej.groupby("formula").read_once.all()
    out += [
        f"Rejected formulas whose unrolling is read-once at every tested length (fuzzy exact, outside our fragment): "
        f"{', '.join(f'`{f}`' for f in ro_rej[ro_rej].index) or 'none'}.",
        "",
    ]
    gaps = (
        rej[rej.regime == "uniform"]
        .groupby(["set"])
        .max_abs_gap.describe()[["count", "50%", "max"]]
    )
    out += ["Rejected formulas, uniform inputs, max gap per cell:", "", md(gaps), ""]
    return out


def h3(d: Path) -> list[str]:
    df = pd.read_csv(d / "h3.csv")
    df = df[df.status == "ok"]
    out = ["## H3: error and decision flips", ""]
    cols = [
        "final_abs_p50",
        "final_abs_p99",
        "final_abs_max",
        "final_signed_mean",
        "final_flip_accept_0.5",
        "final_flip_accept_0.9",
        "final_flip_accept_0.95",
        "final_flip_alarm_0.9",
        "prefix_flip_accept_0.9",
        "traces_any_accept_flip_0.9",
    ]
    for law in ("categorical", "bernoulli"):
        for s in ("dltlf_templates", "dltlf_bench"):
            sub = df[(df.law == law) & (df.set == s)]
            for L in sorted(sub.length.unique(), key=lambda x: int(x)):
                t = sub[sub.length == L].pivot_table(
                    index="id", columns="regime", values="final_abs_max", sort=False
                )
                out += [
                    f"### {s}, {law} law, L={L}: max |fuzzy − exact| of the final verdict",
                    "",
                    md(t.round(3)),
                    "",
                ]
            t = sub[
                sub.regime.isin(["noisy_0.05", "noisy_0.1"])
                & (sub.length.astype(str) == "10")
            ]
            out += [
                f"### {s}, {law} law, L=10, ε ∈ {{0.05, 0.1}}",
                "",
                md(t[["id", "regime"] + cols].round(3), index=False),
                "",
            ]
    mc = df[df.set == "mined_constraint"]
    if len(mc):
        g = mc.groupby(["law", "regime", "template"])[
            [
                "final_abs_max",
                "final_abs_p99",
                "final_flip_accept_0.5",
                "final_flip_accept_0.9",
                "final_flip_accept_0.95",
                "prefix_flip_accept_0.9",
            ]
        ].mean()
        out += [
            "### Mined constraints (pilot traces + noise), mean over constraints",
            "",
            md(g.round(4)),
            "",
        ]
        g2 = mc.groupby(["law", "regime"])[
            [
                "final_abs_max",
                "final_flip_accept_0.5",
                "final_flip_accept_0.9",
                "final_flip_accept_0.95",
                "prefix_flip_accept_0.9",
            ]
        ].agg(["mean", "max"])
        out += ["### Mined constraints, all templates", "", md(g2.round(4)), ""]
    return out


def models(d: Path) -> list[str]:
    p = d / "h3_models.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    out = ["## H3: mined conjunctions, categorical law (fuzzy vs Π roots vs joint)", ""]
    out += [f"Status: {df.status.value_counts().to_dict()}", ""]
    ok = df[df.status == "ok"]
    cols = [
        "fuzzy_vs_joint_abs_p50",
        "fuzzy_vs_joint_abs_max",
        "rootprod_vs_joint_abs_max",
        "fuzzy_vs_rootprod_abs_max",
        "fuzzy_vs_joint_flip_accept_0.5",
        "fuzzy_vs_joint_flip_accept_0.9",
        "fuzzy_vs_joint_flip_accept_0.95",
        "rootprod_vs_joint_flip_accept_0.9",
    ]
    g = ok.groupby(["regime"])[cols].agg(["mean", "max"])
    out += ["Pooled over models and all prefixes:", "", md(g.round(4)), ""]
    t = ok[ok.regime == "noisy_0.05"][["model", "n_constraints"] + cols].round(3)
    out += ["Per model, ε = 0.05:", "", md(t, index=False), ""]
    return out


def h5h6(d: Path) -> list[str]:
    out = ["## H5: admission of ∂LTLf's benchmark", ""]
    a = pd.read_csv(d / "h5_admission.csv")
    out += [
        md(
            a[
                [
                    "id",
                    "admitted",
                    "n_roots",
                    "roots_admitted",
                    "streams_with_several_atoms",
                    "categorical_read_once_L10",
                ]
            ],
            index=False,
        ),
        "",
    ]
    demo = pd.read_csv(d / "h5_categorical_demo.csv")
    t = demo.pivot_table(
        index=["id", "categorical_read_once"],
        columns="regime",
        values="monitor_vs_categorical_max",
        sort=False,
    )
    out += [
        "Our monitor (Bernoulli law) vs exact categorical probability, max abs, L=10:",
        "",
        md(t, floatfmt=".2e"),
        "",
    ]
    out += ["## H6: roots with disjoint supports", ""]
    s = pd.read_csv(d / "h6_supports.csv")
    rows = []
    for name, g in s.groupby("set"):
        multi = g[g.n_roots > 1]
        r = {"set": name, "formulas": len(g), "multi_root": len(multi)}
        for law in ("bernoulli", "categorical"):
            k = f"{law}_pairwise_disjoint"
            if k in multi and multi[k].notna().any():
                r[f"{law}: all roots disjoint"] = int(multi[k].astype(bool).sum())
                r[f"{law}: isolated roots / roots"] = round(
                    multi[f"{law}_isolated_roots"].sum() / multi.n_roots.sum(), 3
                )
                r[f"{law}: mean largest component share"] = round(
                    (multi[f"{law}_largest_component"] / multi.n_roots).mean(), 3
                )
        rows.append(r)
    out += [md(pd.DataFrame(rows), index=False), ""]
    return out


def main():
    d = Path(sys.argv[1])
    lines = [
        "# WS-B derived summary",
        "",
        "Generated by experiments/fuzzy_exact/analyze.py from the raw CSVs in this folder.",
        "",
    ]
    for part in (h2, h3, models, h5h6):
        try:
            lines += part(d)
        except FileNotFoundError as exc:
            lines += [f"(missing: {exc.filename})", ""]
    (d / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
