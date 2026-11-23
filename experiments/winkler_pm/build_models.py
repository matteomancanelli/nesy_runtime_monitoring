"""Turn Declare4Py mining output into the declare_pilot models.json format.

    python experiments/winkler_pm/build_models.py <mined_dir> <models.json> [setting]

With ``setting`` (e.g. i0.9__s0.2) only <log>__<setting>.json files are used.

Translation (Winkler et al.: "a standard translation (Donadello et al. 2022)"):
- the binary templates Declare4Py translates itself (``LTLTemplate``) are
  copied verbatim from its formulas (copied below, with A/B placeholders), only
  rewriting Lydia syntax: X[!] -> X (strong next in ltlf2dfa), && -> &, || -> |;
- Choice, Exclusive Choice and the unary templates use the standard Declare
  LTLf semantics: Existence n = n nested F; Absence n = not Existence n;
  Exactly n = Existence n and not Existence n+1; Init = first event;
  End = F(a & !X(true)) (Declare4Py's ``last`` template).
Activities become atoms a0..aK (sorted). Events outside the model's alphabet make
every atom false. Each model keeps 100 random log traces as ``tests``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Verbatim from Declare4Py 2.2.0 LTLTemplate.tb_declare_templates (A, B single).
D4PY = {
    "Responded Existence": "F(con_A) -> F(con_B)",
    "Response": "G((con_A) -> F(con_B))",
    "Alternate Response": "G((con_A) -> X[!]((!(con_A)U( con_B))))",
    "Chain Response": "G((con_A) -> X[!](con_B))",
    "Precedence": "((!(con_B))U(con_A)) || G(!(con_B))",
    "Alternate Precedence": "((!(con_B))U(con_A)) && G((con_B) -> X[!]((!(con_B))U(con_A)) || G(!(con_B)))",
    "Chain Precedence": "G(X[!](con_B) -> (con_A))",
    "Not Responded Existence": "F(con_A) -> !(F(con_B))",
    "Not Response": "G((con_A) -> !(F(con_B)))",
    "Not Precedence": "G(F(con_B) ->!(con_A))",
    "Not Chain Response": "G((con_A) -> X[!](!(con_B)))",
    "Not Chain Precedence": "G( X[!](con_B) -> !(con_A))",
}
# Three Declare4Py translations disagree with Declare4Py's own checker (the
# semantics the miner uses): Alternate Precedence requires A to occur; Not Chain
# Response uses strong next, so a trace ending in A violates it; Chain Precedence
# lets B be the first event. We use the
# standard Declare formulas instead; the translation check below confirms they
# agree with the checker.
OVERRIDE = {
    "Alternate Precedence": "(((!({b}) U {a}) | G(!({b}))) & G({b} -> !(X(!(((!({b}) U {a}) | G(!({b}))))))))",
    "Not Chain Response": "G({a} -> !(X({b})))",
    # Declare4Py's G(X[!](B) -> A) allows B as the first event; its checker does not.
    "Chain Precedence": "(!({b}) & G(X({b}) -> {a}))",
}
STANDARD = {
    "Choice": "(F({a}) | F({b}))",
    "Exclusive Choice": "((F({a}) | F({b})) & !(F({a}) & F({b})))",
    "Init": "{a}",
    "End": "F({a} & !(X(true)))",
}


def existence(a: str, n: int) -> str:
    f = f"F({a})"
    for _ in range(n - 1):
        f = f"F({a} & X({f}))"
    return f


def translate(template: str, atoms: list[str], n: int | None) -> str:
    if template in OVERRIDE:
        return OVERRIDE[template].format(a=atoms[0], b=atoms[1])
    if template in D4PY:
        a, b = atoms
        f = D4PY[template].replace("con_A", a).replace("con_B", b)
        f = f.replace("X[!]", "X").replace("&&", "&").replace("||", "|")
        return f"({f})"
    if template in STANDARD:
        return STANDARD[template].format(a=atoms[0], b=atoms[-1])
    if template == "Existence":
        return existence(atoms[0], n)
    if template == "Absence":
        return f"!({existence(atoms[0], n)})"
    if template == "Exactly":
        return f"({existence(atoms[0], n)} & !({existence(atoms[0], n + 1)}))"
    raise KeyError(template)


def build(mined: dict, name: str) -> dict:
    acts = sorted({a for c in mined["constraints"] for a in c["activities"]})
    atom = {a: f"a{i}" for i, a in enumerate(acts)}
    constraints = []
    for c in mined["constraints"]:
        label = c["template"] + (str(c["n"]) if c.get("n") else "")
        label += "[" + ", ".join(c["activities"]) + "]"
        constraints.append(
            (
                label,
                translate(
                    c["template"], [atom[a] for a in c["activities"]], c.get("n")
                ),
            )
        )
    other = "__other__"
    tests = [[atom.get(ev, other) for ev in tr] for tr in mined["sample"]]
    return {
        "id": name,
        "activities": len(acts),
        "process": name,
        "n_constraints": len(constraints),
        "constraints": constraints,
        "formula": " & ".join(f for _, f in constraints),
        "n_log_traces": 0,
        "tests": tests,
        "activity_names": [atom[a] for a in acts],
        "activity_map": atom,
        "log_traces": mined["n_traces_log"],
        "log_activities": len(mined["activities_log"]),
    }


def check_translation(mined: dict, model: dict) -> dict:
    """Our LTLf translation vs Declare4Py's checker on every sampled trace.

    Returns per-template counts of (constraint, trace) agreements/disagreements.
    """
    from src.monitors.base import Verdict
    from src.monitors.progression.engine import ProgressionEngine

    acts = model["activity_names"]
    out: dict = {}
    for (label, formula), row, c in zip(
        model["constraints"], mined["d4py_verdicts"], mined["constraints"], strict=True
    ):
        eng = ProgressionEngine.compile(formula)
        rec = out.setdefault(
            c["template"], {"agree": 0, "disagree": 0, "unknown": 0, "examples": []}
        )
        for tr, ref in zip(model["tests"], row, strict=True):
            eng.reset()
            for ev in tr:
                eng.step({a: ev == a for a in acts})
            ours = eng.final_verdict() is Verdict.SATISFY
            if ref is None:
                rec["unknown"] += 1
            elif ours == ref:
                rec["agree"] += 1
            else:
                rec["disagree"] += 1
                if len(rec["examples"]) < 3:
                    rec["examples"].append(
                        {
                            "constraint": label,
                            "ours": ours,
                            "declare4py": ref,
                            "trace": tr[:30],
                        }
                    )
    return out


def main():
    mined_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    pattern = f"*__{sys.argv[3]}.json" if len(sys.argv) > 3 else "*.json"
    if out.exists():
        raise FileExistsError(out)
    models, skipped, checks = [], {}, {}
    for p in sorted(mined_dir.glob(pattern)):
        if p.name == "mining_status.json":
            continue
        mined = json.loads(p.read_text())
        # Declare4Py's constraint order follows Python set order (hash-seeded);
        # sort by the serialized constraint so formulas are reproducible.
        order = sorted(
            range(len(mined["constraints"])), key=lambda i: mined["serialized"][i]
        )
        for key in ("constraints", "serialized", "d4py_verdicts"):
            mined[key] = [mined[key][i] for i in order]
        if not mined["constraints"]:
            skipped[p.stem] = "no constraints mined"
            continue
        model = build(mined, p.stem)
        models.append(model)
        checks[p.stem] = check_translation(mined, model)
    out.write_text(json.dumps(models))
    out.with_suffix(".translation_check.json").write_text(json.dumps(checks, indent=1))
    total = {}
    for per in checks.values():
        for t, r in per.items():
            agg = total.setdefault(t, [0, 0])
            agg[0] += r["agree"]
            agg[1] += r["disagree"]
    print("translation check (agree, disagree) per template:", total)
    print(f"{len(models)} models; skipped: {skipped}")


if __name__ == "__main__":
    main()
