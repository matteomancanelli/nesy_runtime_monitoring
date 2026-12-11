"""Wrappers for the released lasso-based tools: ATLAS (ICSE 2025, AlloyMax +
Open-WBO) and LTL-Sketcher (Lutz et al., z3).

Both tools work on infinite (lasso) traces. A finite trace w over activities
a0..a{m-1} is given as the lasso w.{end}^omega: one Boolean per activity plus
the `end` variable, an extra final state with only `end` true, and the loop
pointing at that state. phi0 and the target are translated with
`core.to_lasso_ltl`. Outputs are LTL formulas over the same variables and are
scored on the same lassos (`core.LassoEval`).

ATLAS: the repair is posed as in the released robot benchmark
(benchmark/robot/RAtrace): one `one sig` per non-literal node of t(phi0),
`maxsome[2] subDAG[root] & (edges of t(phi0))`, tree-shaped (`lone` parent),
operators G,F,!,U,&,|,->,X, solver OpenWBOWeighted (single JVM via the
released `--_run` entry point, budget enforced by the wrapper), node scope = non-literal
nodes of t(phi0) + variables + ATLAS_SLACK. Positives and negatives are hard
(ATLAS has no tolerance).

LTL-Sketcher: oracle localisation. The sketch is t(phi0) with a type-0
placeholder at every maximal subtree where phi0 and phi* differ
(`core.oracle_sketch`); the tool returns the smallest consistent completion.
Atom names must be single lower-case letters: a_i -> chr(97 + i), end -> 'z'.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from experiments.rp1_repair.core import (END, kids, oracle_sketch, parse_prefix, to_lasso_ltl,
                                         to_prefix)

REPO = Path(__file__).resolve().parents[2]
ATLAS_DIR = REPO / "third_party" / "ATLAS"
SKETCHER_DIR = REPO / "third_party" / "LTLSketcher"
RP1_PY = REPO / "data" / "venv-rp1" / "bin" / "python"
ATLAS_SLACK = 6
# Most of ATLAS's memory is its open-wbo child, not the heap.  Measured on the pilot
# (docs/reports/RP1-protocol.md, section 9), 1100m gives the lowest tree peaks; a larger
# heap only lets the JVM grow and pushes units over the common 2.5 GiB cap.  A heap OOM
# is reported as a memory limit (`cap`).
JAVA_XMX = "1100m"


def _descendants(pid):
    """All live descendants of pid, found through the parent links in /proc."""
    children = {}
    for q in os.listdir("/proc"):
        if not q.isdigit():
            continue
        try:
            with open(f"/proc/{q}/stat") as fh:
                ppid = int(fh.read().rsplit(")", 1)[1].split()[1])
        except (FileNotFoundError, ProcessLookupError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(q))
    out, stack = [], [pid]
    while stack:
        for c in children.get(stack.pop(), []):
            out.append(c)
            stack.append(c)
    return out


def run_group(cmd, timeout_s, cwd):
    """Run cmd; on timeout kill it together with its whole process tree.

    The tool stays in the worker's process group, so the driver's memory cap
    counts it, and the driver's end-of-unit cleanup reaps anything left over.
    On timeout the descendants are collected before anything is killed, so a
    helper the tool spawned (ATLAS starts its own open-wbo) cannot be orphaned.
    Returns (returncode, stdout, stderr), or None on timeout.
    """
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=cwd)
    try:
        out, err = p.communicate(timeout=timeout_s)
        return (p.returncode, out, err)
    except subprocess.TimeoutExpired:
        for q in [p.pid] + _descendants(p.pid):
            try:
                os.kill(q, signal.SIGKILL)
            except ProcessLookupError:
                pass
        p.communicate()
        return None

_SIG = {"not": "Neg", "and": "And", "or": "Or", "->": "Imply", "U": "Until",
        "X": "X", "F": "F", "G": "G"}


def lasso_lines(traces, m: int, loop_suffix=True) -> list[str]:
    out = []
    for t in traces:
        states = []
        for a in t:
            states.append(",".join("1" if i == a else "0" for i in range(m)) + ",0")
        states.append(",".join(["0"] * m) + ",1")
        out.append(";".join(states) + (f"::{len(t)}" if loop_suffix else ""))
    return out


def atlas_classpath() -> str:
    cp_file = ATLAS_DIR / "target" / "classpath.txt"
    if not cp_file.exists():
        subprocess.run(["mvn", "-q", "dependency:build-classpath", f"-Dmdep.outputFile={cp_file}"],
                       cwd=ATLAS_DIR, check=True, capture_output=True)
    return str(ATLAS_DIR / "target" / "LTL-Learning-1.0-SNAPSHOT.jar") + ":" + cp_file.read_text().strip()


def _nonliteral(f) -> int:
    return 0 if f[0] == "ap" else 1 + sum(_nonliteral(c) for c in kids(f))


def atlas_problem(phi0, phistar, acts, pos, neg) -> tuple[str, dict]:
    m = len(acts)
    xname = {a: f"x{i}" for i, a in enumerate(acts)}
    xname[END] = f"x{m}"
    t0 = to_lasso_ltl(phi0)
    ts = to_lasso_ltl(phistar)
    sigs, edges, counter = [], [], {}

    def walk(f):
        if f[0] == "ap":
            return xname[f[1]]
        typ = _SIG[f[0]]
        counter[typ] = counter.get(typ, -1) + 1
        name = f"{typ}{counter[typ]}"
        sigs.append(f"one sig {name} extends {typ} {{}}")
        for c in kids(f):
            edges.append(f"{name}->{walk(c)}")
        return name

    walk(t0)
    scope = _nonliteral(t0) + (m + 1) + ATLAS_SLACK
    text = "\n".join(lasso_lines(pos, m)) + "\n---\n"
    text += "\n".join(lasso_lines(neg, m)) + ("\n" if neg else "") + "---\n"
    text += "G,F,!,U,&,|,->,X\n---\n"
    text += f"[{scope}]\n---\n"
    text += to_prefix(ts, lambda a: xname[a]) + "\n---\n"
    text += "\n".join(sigs) + "\nfact {\n maxsome[2] subDAG[root] & (" + " + ".join(edges) + ")\n"
    text += " all n: DAGNode - Literal | lone n.~(l+r)\n no l & r\n}\n"
    info = {"atlas_scope": scope, "target_nonliteral": _nonliteral(ts),
            "phi0_nonliteral": _nonliteral(t0),
            "target_within_scope": _nonliteral(ts) + (m + 1) <= scope}
    return text, info


def run_atlas(phi0, phistar, acts, pos, neg, budget_s: float, workdir: str):
    m = len(acts)
    back = {f"x{i}": a for i, a in enumerate(acts)}
    back[f"x{m}"] = END
    text, info = atlas_problem(phi0, phistar, acts, pos, neg)
    path = os.path.join(workdir, "task.trace")
    with open(path, "w") as fh:
        fh.write(text)
    # ATLAS's CLI forks a second JVM (`--_run`) that inherits -Xms/-Xmx; we call
    # that released entry point directly (one JVM) and enforce the budget here.
    # java.io.tmpdir = workdir: ATLAS writes its WCNF files there, so they are removed with it.
    cmd = ["java", "-Xms64m", f"-Xmx{JAVA_XMX}", "-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC",
           f"-Djava.io.tmpdir={workdir}",
           f"-Djava.library.path={ATLAS_DIR / 'lib'}", "-cp", atlas_classpath(),
           "cmu.s3d.ltl.app.CLIKt", "--_run", path, "-s", "OpenWBOWeighted"]
    t0 = time.perf_counter()
    res = run_group(cmd, budget_s, workdir)
    if res is None:
        info.update(status="budget", formula=None, elapsed_s=time.perf_counter() - t0)
        return info
    rc, out, err = res
    elapsed = time.perf_counter() - t0
    rows = [l for l in out.splitlines() if l.startswith(path)]
    info.update(elapsed_s=elapsed, returncode=rc, raw_tail=(out + err)[-400:])
    if "OutOfMemoryError" in out + err:
        info.update(status="cap", formula=None, failure=f"cap: JVM heap exhausted (-Xmx{JAVA_XMX})")
        return info
    if not rows:
        info.update(status="error", formula=None)
        return info
    import csv
    row = next(csv.reader([rows[-1]]))
    formula_s, solve_s = row[-1], row[-2]
    info["atlas_solving_time"] = solve_s
    if solve_s.strip().startswith("ERR"):
        info.update(status="error", formula=None, atlas_error=solve_s[:300])
        return info
    if solve_s.strip().upper() in ("TO", "TIMEOUT"):
        info.update(status="budget", formula=None)
        return info
    if not formula_s.strip() or formula_s.strip() in ("null", "UNSAT", "-"):
        info.update(status="exhausted", formula=None)
        return info
    try:
        f = parse_prefix(formula_s, lambda x: back.get(x, x))
    except Exception as exc:  # noqa: BLE001
        info.update(status="error", formula=None, parse_error=f"{exc}: {formula_s}")
        return info
    info.update(status="found", formula=f, first_feasible_s=elapsed)
    return info


SKETCH_DRIVER = r"""
import sys
sys.path.insert(0, sys.argv[3])
import global_variables as gv
gv.print_output = False
from sample import Sample
from sketch import Sketch
from helping_functions import reduce_sample
from algorithm_tree_new import check_existence_tree
s = Sample(); s.readFromFile(sys.argv[1]); reduce_sample(s)
f = Sketch.convertTextToSketch(sys.argv[2]); f.assign_identifiers(0); f.reduce()
before = repr(f)
check_existence_tree(s, f)
after = repr(f)
print("RESULT", after if after != before else "NONE", flush=True)
"""


def sketch_name(acts):
    nm = {a: chr(97 + i) for i, a in enumerate(acts)}
    nm[END] = "z"
    return nm


def _tup(x):
    return tuple(_tup(y) for y in x) if isinstance(x, list) else x


def run_sketcher(phi0, phistar, acts, pos, neg, budget_s: float, workdir: str, sketch_ltlf=None):
    m = len(acts)
    nm = sketch_name(acts)
    back = {v: k for k, v in nm.items()}
    base = _tup(sketch_ltlf) if sketch_ltlf is not None else oracle_sketch(phi0, phistar)
    sk = to_lasso_ltl(base)
    sketch = to_prefix(sk, lambda a: nm[a])
    tgt = to_prefix(to_lasso_ltl(phistar), lambda a: nm[a])
    alphabet = ",".join([nm[a] for a in acts] + ["z"])
    text = "\n".join(lasso_lines(pos, m)) + "\n---\n"
    text += "\n".join(lasso_lines(neg, m)) + ("\n" if neg else "") + "---\n"
    text += tgt + "\n---\n" + alphabet        # no trailing newline: the tool keeps it in the last atom
    path = os.path.join(workdir, "task.trace")
    with open(path, "w") as fh:
        fh.write(text)
    drv = os.path.join(workdir, "sketch_driver.py")
    with open(drv, "w") as fh:
        fh.write(SKETCH_DRIVER)
    info = {"sketch": sketch, "holes": sketch.count("?")}
    t0 = time.perf_counter()
    res = run_group([str(RP1_PY), drv, path, sketch, str(SKETCHER_DIR)], budget_s, workdir)
    if res is None:
        info.update(status="budget", formula=None, elapsed_s=time.perf_counter() - t0)
        return info
    rc, out, err = res
    elapsed = time.perf_counter() - t0
    info["elapsed_s"] = elapsed
    lines = [l for l in out.splitlines() if l.startswith("RESULT ")]
    if rc != 0 or not lines:
        info.update(status="error", formula=None, returncode=rc, raw_tail=(out + err)[-400:])
        return info
    res = lines[-1][7:].strip()
    if res == "NONE" or "UNSAT" in out:
        info.update(status="exhausted", formula=None)
        return info
    f = parse_prefix(res.replace(" ", ""), lambda x: back.get(x, x))
    info.update(status="found", formula=f, first_feasible_s=elapsed)
    return info


if __name__ == "__main__":
    sys.exit(0)
