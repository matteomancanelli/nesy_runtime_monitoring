"""Generate Declare models mined (100% support) from simulated workflow logs.

Output: models.json with, per model, the constraint list, the conjunction,
log traces (single-event) and perturbed/random test traces.
"""
import json
import random
import sys

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
from src.formula.compiler import compile_ltlf  # noqa: E402

UNARY = {
    "existence": "F({a})",
    "absence2": "!(F({a} & X(F({a}))))",
    "init": "{a}",
}
BINARY = {
    "resp_existence": "(F({a}) -> F({b}))",
    "coexistence": "((F({a}) -> F({b})) & (F({b}) -> F({a})))",
    "response": "G({a} -> F({b}))",
    "precedence": "((!{b} U {a}) | G(!{b}))",
    "succession": "(G({a} -> F({b})) & ((!{b} U {a}) | G(!{b})))",
    "alt_response": "G({a} -> X(!{a} U {b}))",
    "chain_response": "G({a} -> X({b}))",
    "chain_precedence": "G(X({b}) -> {a})",
    "chain_succession": "(G({a} -> X({b})) & G(X({b}) -> {a}))",
    "not_coexistence": "!(F({a}) & F({b}))",
    "not_succession": "G({a} -> !(F({b})))",
    "not_chain_succession": "G({a} -> !(X({b})))",
    "choice": "(F({a}) | F({b}))",
    "excl_choice": "((F({a}) | F({b})) & !(F({a}) & F({b})))",
}
TEMPLATE_DFA = {}


def template_dfa(name, text):
    if name not in TEMPLATE_DFA:
        TEMPLATE_DFA[name] = compile_ltlf(text.format(a="a", b="b"))
    return TEMPLATE_DFA[name]


def holds(dfa, trace, act_a, act_b):
    q = dfa.initial
    for ev in trace:
        q = dfa.step(q, {"a": ev == act_a, "b": ev == act_b})
    return q in dfa.accepting


def simulate(m, n_traces, rng):
    acts = [f"t{i}" for i in range(m)]
    succ = {}
    for i, a in enumerate(acts):
        k = rng.choice([1, 1, 2, 2, 3])
        # mostly forward flow with occasional loops back
        pool = acts[i + 1:i + 4] or acts
        choices = rng.sample(pool, min(k, len(pool)))
        if rng.random() < 0.4 and i > 1:
            choices.append(rng.choice(acts[max(0, i - 3):i]))
        succ[a] = choices
    ends = {acts[-1]}
    log = []
    for _ in range(n_traces):
        tr, cur = [acts[0]], acts[0]
        while len(tr) < 30:
            if cur in ends and rng.random() < 0.9:
                break
            cur = rng.choice(succ[cur])
            tr.append(cur)
        log.append(tr)
    return acts, log


def mine(acts, log):
    present = {a for t in log for a in t}
    mined = []
    for name, text in UNARY.items():
        dfa = template_dfa(name, text)
        for a in acts:
            if a not in present and name != "absence2":
                continue
            if all(holds(dfa, t, a, None) for t in log):
                mined.append((name, text.format(a=a)))
    for name, text in BINARY.items():
        dfa = template_dfa(name, text)
        for a in acts:
            for b in acts:
                if a == b or a not in present or b not in present:
                    continue
                if all(holds(dfa, t, a, b) for t in log):
                    mined.append((name, text.format(a=a, b=b)))
    return mined


def perturb(trace, acts, rng):
    t = list(trace)
    op = rng.choice(["swap", "insert", "delete", "replace"])
    if op == "swap" and len(t) > 1:
        i = rng.randrange(len(t) - 1)
        t[i], t[i + 1] = t[i + 1], t[i]
    elif op == "insert":
        t.insert(rng.randrange(len(t) + 1), rng.choice(acts))
    elif op == "delete" and len(t) > 1:
        del t[rng.randrange(len(t))]
    else:
        t[rng.randrange(len(t))] = rng.choice(acts)
    return t


def main():
    rng = random.Random(20261121)
    models = []
    for m in (6, 10, 16):
        for proc in range(2):
            acts, log = simulate(m, 300, rng)
            mined = mine(acts, log)
            rng.shuffle(mined)
            tests = [list(t) for t in log[:60]]
            tests += [perturb(rng.choice(log), acts, rng) for _ in range(120)]
            tests += [
                [rng.choice(acts) for _ in range(rng.randint(1, 25))] for _ in range(60)
            ]
            sizes = [n for n in (4, 8, 16, 32, 64, 128) if n < len(mined)]
            sizes.append(len(mined))
            for n in sizes:
                cons = mined[:n]
                models.append(
                    {
                        "id": f"m{m}_p{proc}_n{n}",
                        "activities": m,
                        "process": proc,
                        "n_constraints": n,
                        "constraints": cons,
                        "formula": " & ".join(c for _, c in cons),
                        "n_log_traces": 60,
                        "tests": tests,
                        "activity_names": acts,
                    }
                )
            print(m, proc, "mined", len(mined), "avg trace len",
                  sum(map(len, log)) / len(log), file=sys.stderr)
    json.dump(models, open(sys.argv[1], "w"))
    print(len(models), "models", file=sys.stderr)


if __name__ == "__main__":
    main()
