"""Derived tables for WS-A (regenerable):

    python experiments/winkler_pm/analyze.py <models.json> <run_dir> [extra_run_dir ...]

Extra run dirs add columns run separately (the Spot 2.16.3 MTDFA column,
``spotmt``). Writes <run_dir>/summary.md. A DFA tool "solves" a formula/trace pair when it
builds the DFA within its cap (monitoring one trace is then negligible, as in
Winkler et al., where >90% of DfaMon time is construction). The root network
solves a pair when it builds and monitors that trace within its cap.
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.setrecursionlimit(
    100_000
)  # conjunctions of ~2000 constraints nest deeper than 1000

WINKLER = {
    "pairs": 3637,
    "lydia": 2621,
    "spot": 2621,
    "progmon": 3535,
    "combined": 3577,
}
KINDS = ("root", "mona", "lydia", "spot", "spotmt")


def dag_size(formula: str) -> int:
    from src.monitors.rulerunner.parse_tree import parse

    return sum(1 for _ in parse(formula).subformulae())


def main():
    models = {m["id"]: m for m in json.load(open(sys.argv[1]))}
    run = Path(sys.argv[2])
    extra = [Path(p) for p in sys.argv[3:]]
    rows = [
        json.loads(line) for d in [run, *extra] for line in open(d / "results.jsonl")
    ]
    res = {(r["id"], r["kind"]): r for r in rows}
    out = [
        "# WS-A derived summary",
        "",
        f"Models: {sys.argv[1]}; runs: {', '.join(map(str, [run, *extra]))}",
        "",
    ]

    # Dataset statistics vs Winkler et al. (appendix: avg 7 / max 24 propositions,
    # size avg 2000 / max 12000, traces avg 18 / max 1350).
    props = [m["activities"] for m in models.values()]
    chars = [len(m["formula"]) for m in models.values()]
    nodes = [dag_size(m["formula"]) for m in models.values()]
    lens = [len(t) for m in models.values() for t in m["tests"]]
    out += [
        "## Dataset vs Winkler et al.",
        "",
        "| Quantity | Ours (mean / max) | Winkler (mean / max) |",
        "|---|---|---|",
        f"| models / pairs | {len(models)} / {sum(len(m['tests']) for m in models.values())} | not stated / 3637 |",
        f"| propositions | {st.mean(props):.1f} / {max(props)} | 7 / 24 |",
        f"| constraints | {st.mean(m['n_constraints'] for m in models.values()):.0f} / {max(m['n_constraints'] for m in models.values())} | not stated |",
        f"| formula characters | {st.mean(chars):.0f} / {max(chars)} | size 2000 / 12000 (unit not stated) |",
        f"| formula DAG nodes | {st.mean(nodes):.0f} / {max(nodes)} | |",
        f"| trace length | {st.mean(lens):.1f} / {max(lens)} | 18 / 1350 |",
        "",
    ]

    # Per-model table.
    out += [
        "## Per model",
        "",
        "| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    def cell(r):
        if r is None:
            return "—"
        if r.get("ok"):
            s = r.get("states")
            return (
                f"{s} st, {r.get('compile_s', r.get('wall_s', 0)):.2f}s"
                if s is not None
                else f"ok {r['wall_s']:.1f}s"
            )
        return failure(r)

    def failure(r):
        tail = r.get("tail", "") or ""
        if r.get("status") == "timeout":
            return "timeout"
        if r.get("rc") == -9:
            return "killed (OOM)"
        if "acceptance sets" in tail:
            return "Spot >32 acc. sets"
        if "Formula is unsatisfiable" in tail:
            return "ltlf2dfa MONA 30 s timeout"
        if "MemoryError" in tail or "bad_alloc" in tail or "memory" in tail.lower():
            return "memory cap"
        return r.get("status", "fail")

    for mid, m in sorted(models.items(), key=lambda kv: len(kv[1]["formula"])):
        root = res.get((mid, "root"), {})
        agg = res.get((mid, "agg"), {})
        out.append(
            f"| {mid} | {m['activities']} | {m['n_constraints']} | {len(m['formula'])} | "
            f"{'ok %.1fs' % root['wall_s'] if root.get('ok') else root.get('status', '—')} | {root.get('roots', '')} | "
            f"{root.get('ref_prefix_mismatches', '')} | {cell(res.get((mid, 'mona')))} | {cell(res.get((mid, 'lydia')))} | "
            f"{cell(res.get((mid, 'spot')))} | {cell(res.get((mid, 'spotmt')))} | "
            f"{(str(agg.get('aggregate_states', '')) + ('' if agg.get('complete', True) else '+')) if agg.get('ok') else failure(agg) if agg else '—'} | "
            f"{root.get('frac_tests_accepted', float('nan')):.2f} |"
        )
    out.append("")

    # Pair counts.
    pairs = {k: 0 for k in KINDS}
    total = 0
    only_root = []
    for mid, m in models.items():
        n = len(m["tests"])
        total += n
        for k in KINDS:
            if res.get((mid, k), {}).get("ok"):
                pairs[k] += n
        if res.get((mid, "root"), {}).get("ok") and not any(
            res.get((mid, k), {}).get("ok") for k in ("lydia", "spot", "spotmt")
        ):
            only_root.append(mid)
    out += [
        "## Formula/trace pairs solved within caps",
        "",
        "| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |",
        "|---|---|---|---|---|---|---|",
        f"| ours | {pairs['root']} | {pairs['mona']} | {pairs['lydia']} | {pairs['spot']} | {pairs['spotmt'] if any(k == 'spotmt' for _, k in res) else '—'} | {total} |",
        f"| Winkler et al. | (ProgMon {WINKLER['progmon']}) | — | {WINKLER['lydia']} | — | {WINKLER['spot']} (MTDFA) | {WINKLER['pairs']} |",
        "",
        f"Models where the root network builds but neither Lydia nor Spot (either backend) does: {len(only_root)} {only_root}",
        "",
    ]
    mism = sum(
        res.get((mid, "root"), {}).get("ref_prefix_mismatches", 0) or 0
        for mid in models
    )
    out += [
        f"Root network vs per-constraint progression: {mism} mismatching prefix verdicts.",
        "",
    ]
    single = [
        mid
        for mid in models
        if all(
            res.get((mid, k), {}).get("states") == 1
            for k in ("lydia",)
            if res.get((mid, k), {}).get("ok")
        )
    ]
    empty = [
        mid
        for mid in single
        if res.get((mid, "lydia"), {}).get("ok")
        and res.get((mid, "root"), {}).get("frac_tests_accepted", 1) == 0
    ]
    out += [
        f"Lydia DFAs with one state and no accepted test prefix (empty language): {len(empty)} of {len(models)}.",
        "",
    ]
    (run / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
