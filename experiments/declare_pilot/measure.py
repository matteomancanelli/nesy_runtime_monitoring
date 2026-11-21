"""Single measurement worker: python measure.py <kind> <models.json> <model_id> <out.json>

kind in {mona, lydia, root, agg}. Each runs in its own process (driver applies
timeout and address-space caps).
"""
import json
import re
import subprocess
import sys
import time
from functools import reduce

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[2])
sys.path.insert(0, REPO)
sys.setrecursionlimit(200000)
import threading; threading.stack_size(512 * 1024 * 1024)


def load(models_path, model_id):
    for m in json.load(open(models_path)):
        if m["id"] == model_id:
            return m
    raise KeyError(model_id)


def obs_of(ev, acts):
    return {a: ev == a for a in acts}


def run_mona(model):
    from src.formula.compiler import compile_ltlf

    t0 = time.perf_counter()
    dfa = compile_ltlf(model["formula"])
    t1 = time.perf_counter()
    acts = model["activity_names"]
    bits = []
    for tr in model["tests"]:
        q, row = dfa.initial, []
        for ev in tr:
            q = dfa.step(q, obs_of(ev, acts))
            row.append(q in dfa.accepting)
        bits.append(row)
    return {"ok": True, "compile_s": t1 - t0, "states": len(dfa.states), "bits": bits}


def run_lydia(model):
    f = model["formula"].replace("X(", "X[!](")
    t0 = time.perf_counter()
    p = subprocess.run(["lydia", "-l", "ltlf", "-s", "-i", f], capture_output=True, text=True)
    t1 = time.perf_counter()
    m = re.search(r"Number of states (\d+)", p.stdout + p.stderr)
    if p.returncode != 0 or not m:
        return {"ok": False, "rc": p.returncode, "tail": (p.stdout + p.stderr)[-300:]}
    return {"ok": True, "compile_s": t1 - t0, "states": int(m.group(1))}


def build_root_local(constraints):
    """Root-local progression graph WITHOUT the aggregate (permanence) head."""
    from src.monitors.progression.formula import atoms_of, conj, from_node, simplify, split_conj
    from src.monitors.progression.progression import prog
    from src.monitors.progression.structured import FactorizedProgressionGraph, _postorder
    from src.monitors.rulerunner.parse_tree import parse

    roots, index = [], {}

    def intern(r):
        i = index.get(r.key)
        if i is None:
            i = len(roots)
            index[r.key] = i
            roots.append(r)
        return i

    simplified = [simplify(from_node(parse(c))) for c in constraints]
    initial = frozenset(intern(r) for phi in simplified for r in split_conj(phi))
    relevant, root_trans = [], []
    head, max_rel = 0, 0
    while head < len(roots):
        root = roots[head]
        head += 1
        rel = tuple(sorted(atoms_of(root)))
        max_rel = max(max_rel, len(rel))
        row = {}
        for s in range(1 << len(rel)):
            obs = {rel[j]: bool((s >> j) & 1) for j in range(len(rel))}
            succ = simplify(prog(root, obs))
            row[s] = frozenset(intern(r) for r in split_conj(succ))
        relevant.append(rel)
        root_trans.append(row)
    closure, seen = [], set()
    for r in roots:
        _postorder(r, seen, closure)
    formula = reduce(conj, simplified)
    atoms = tuple(sorted(set().union(*(atoms_of(p) for p in simplified))))
    graph = FactorizedProgressionGraph(
        formula=formula, atoms=atoms, roots=tuple(roots), initial=initial,
        relevant=tuple(relevant), root_trans=tuple(root_trans), closure=tuple(closure),
        states=(initial,), trans=({},), accepting=frozenset(),
        trap_states=frozenset(), accepting_sinks=frozenset(),
    )
    return graph, max_rel


def run_root(model):
    import numpy as np
    import torch
    from src.monitors.progression.engine import ProgressionEngine
    from src.monitors.base import Verdict
    from src.monitors.progression.structured import _StructuredNet

    torch.set_num_threads(1)
    cons = [c for _, c in model["constraints"]]
    t0 = time.perf_counter()
    graph, max_rel = build_root_local(cons)
    t1 = time.perf_counter()
    net = _StructuredNet(graph, torch.device("cpu"))
    t2 = time.perf_counter()
    tensors = [t for layer in list(net.eval_net.values()) + list(net.react_net.values()) for t in layer]
    dense = sum(t.numel() for t in tensors)
    nnz = sum(int((t != 0).sum()) for t in tensors)
    # Batched per-prefix stop-now acceptance from the network.
    tests, acts = model["tests"], model["activity_names"]
    B, L = len(tests), max(len(t) for t in tests)
    truth = np.full((L, B, net.n_truth), -1.0, dtype=np.float32)
    atomv = np.full((L, B, net.n_atoms), -1.0, dtype=np.float32)
    for b, tr in enumerate(tests):
        for i, ev in enumerate(tr):
            if ev in net.atom_cols:
                truth[i, b, net.atom_cols[ev]] = 1.0
            if ev in net.atom_index:
                atomv[i, b, net.atom_index[ev]] = 1.0
    truth, atomv = torch.from_numpy(truth), torch.from_numpy(atomv)
    state = net.initial_state.unsqueeze(0).repeat(B, 1)
    lastbits = []
    t3 = time.perf_counter()
    with torch.no_grad():
        for i in range(L):
            state, _, _, last = net.advance(state, truth[i], atomv[i])
            lastbits.append(last.tolist())
    t4 = time.perf_counter()
    net_bits = [[lastbits[i][b] for i in range(len(tr))] for b, tr in enumerate(tests)]
    # Independent reference: per-constraint lazy progression, conjunction of
    # stop-now verdicts (LTLf conjunction semantics).
    engines = [ProgressionEngine.compile(c) for c in cons]
    ref_bits = []
    for tr in tests:
        for e in engines:
            e.reset()
        row = []
        for ev in tr:
            o = obs_of(ev, acts)
            ok = True
            for e in engines:
                e.step(o)
                ok &= e.final_verdict() is Verdict.SATISFY
            row.append(ok)
        ref_bits.append(row)
    mism = sum(a != b for x, y in zip(net_bits, ref_bits) for a, b in zip(x, y))
    log_ok = all(r[-1] for r in net_bits[: model["n_log_traces"]])
    return {
        "ok": True, "graph_s": t1 - t0, "net_s": t2 - t1, "run_s": t4 - t3,
        "steps": L, "batch": B,
        "roots": len(graph.roots), "closure": len(graph.closure), "max_guard_atoms": max_rel,
        "dense_weights": dense, "nonzero_weights": nnz,
        "ref_prefix_mismatches": mism, "prefixes": sum(map(len, tests)),
        "log_traces_accepted": log_ok,
        "frac_tests_accepted": sum(r[-1] for r in net_bits) / len(net_bits),
        "bits": net_bits,
    }


def run_agg(model, cap=300_000, budget=150.0):
    """Reachable aggregate root sets under single-event observations."""
    cons = [c for _, c in model["constraints"]]
    graph, _ = build_root_local(cons)
    acts = model["activity_names"]
    local = []  # per root, per activity -> local symbol
    for r, rel in enumerate(graph.relevant):
        local.append([sum(1 << j for j, a in enumerate(rel) if a == act) for act in acts])
    t0 = time.perf_counter()
    seen = {graph.initial}
    frontier = [graph.initial]
    depth = 0
    complete = True
    while frontier:
        nxt = []
        for st in frontier:
            for k in range(len(acts)):
                succ = frozenset().union(*(graph.root_trans[r][local[r][k]] for r in st)) if st else frozenset()
                if succ not in seen:
                    seen.add(succ)
                    nxt.append(succ)
            if len(seen) > cap or time.perf_counter() - t0 > budget:
                complete = False
                break
        if not complete:
            break
        frontier = nxt
        depth += 1
    return {"ok": True, "aggregate_states": len(seen), "complete": complete,
            "bfs_depth": depth, "agg_s": time.perf_counter() - t0}


if __name__ == "__main__":
    kind, models_path, model_id, out = sys.argv[1:5]
    if len(sys.argv) > 5:
        import resource
        cap = int(sys.argv[5])
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    model = load(models_path, model_id)
    box = {}
    t = threading.Thread(target=lambda: box.update(res={"mona": run_mona, "lydia": run_lydia, "root": run_root, "agg": run_agg}[kind](model)))
    t.start(); t.join()
    json.dump(box["res"], open(out, "w"))
