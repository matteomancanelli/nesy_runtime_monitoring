"""Mine a Declare model from one XES log with Declare4Py and sample 100 traces.

Runs inside the isolated venv (requirements-declare4py.txt):

    .venv-declare4py/bin/python -I experiments/winkler_pm/mine.py <log.xes[.gz]> <out_prefix> [--itemsets X] [support ...]

Writes <out_prefix>__i<itemsets>__s<support>.json per min_support (default: 0.2 0.8).
itemsets_support defaults to the documented 0.9; WS-A also calibrates it to
Winkler et al.'s proposition statistics (see activity_stats.py).

Parameters are Declare4Py's documented discovery example (tutorial
6.Declare_Model_Discovery): consider_vacuity=False, min_support=0.2,
itemsets_support=0.9, max_declare_cardinality=3. Winkler et al. do not state theirs.
The output holds the mined constraints (template, activities, cardinality), the
activity alphabet and 100 random traces (seed 20261121), as lists of concept:name.
"""

from __future__ import annotations

import json
import random
import sys
import time
import warnings

warnings.filterwarnings("ignore")

PARAMS = {
    "consider_vacuity": False,
    "min_support": 0.2,
    "itemsets_support": 0.9,
    "max_declare_cardinality": 3,
}
N_TRACES = 100
SEED = 20261121


def main():
    log_path, out_prefix = sys.argv[1:3]
    rest = sys.argv[3:]
    itemsets = PARAMS["itemsets_support"]
    if rest[:1] == ["--itemsets"]:
        itemsets, rest = float(rest[1]), rest[2:]
    supports = [float(x) for x in rest] or [0.2, 0.8]
    from Declare4Py.D4PyEventLog import D4PyEventLog
    from Declare4Py.ProcessMiningTasks.Discovery.DeclareMiner import DeclareMiner

    t0 = time.perf_counter()
    log = D4PyEventLog(case_name="case:concept:name")
    log.parse_xes_log(log_path)
    t_parse = time.perf_counter() - t0
    traces = [[str(ev["concept:name"]) for ev in trace] for trace in log.get_log()]
    rng = random.Random(SEED)
    idx = sorted(rng.sample(range(len(traces)), min(N_TRACES, len(traces))))
    from Declare4Py.ProcessModels.DeclareModel import DeclareModel
    from Declare4Py.Utils.Declare.Checkers import ConstraintChecker
    from Declare4Py.Utils.Declare.TraceStates import TraceState

    checker, pm_log = ConstraintChecker(), log.get_log()
    for support in supports:
        params = {**PARAMS, "min_support": support, "itemsets_support": itemsets}
        t0 = time.perf_counter()
        model = DeclareMiner(log=log, **params).run()
        t_mine = time.perf_counter() - t0
        constraints = [
            {
                "template": c["template"].templ_str,
                "activities": list(c["activities"]),
                "n": c.get("n"),
            }
            for c in model.constraints
        ]
        # Declare4Py's own verdict per (constraint, sampled trace), vacuity counted
        # as satisfaction (LTLf semantics). Used to validate our LTLf translation.
        verdicts = []
        for c in model.constraints:
            one = DeclareModel()
            one.constraints.append(c)
            one.set_constraints()
            row = []
            for i in idx:
                res = checker.check_trace_conformance(
                    pm_log[i], one, True, log.activity_key
                )
                row.append(None if not res else res[0].state == TraceState.SATISFIED)
            verdicts.append(row)
        out = {
            "log": log_path,
            "params": params,
            "n_traces_log": len(traces),
            "n_events_log": sum(map(len, traces)),
            "activities_log": sorted({a for t in traces for a in t}),
            "constraints": constraints,
            "serialized": list(model.serialized_constraints),
            "sample_index": idx,
            "sample": [traces[i] for i in idx],
            "d4py_verdicts": verdicts,
            "parse_s": t_parse,
            "mine_s": t_mine,
        }
        with open(f"{out_prefix}__i{itemsets}__s{support}.json", "w") as fh:
            json.dump(out, fh)
        print(
            f"{log_path} s={support}: {len(traces)} traces, {len(constraints)} constraints, "
            f"parse {t_parse:.1f}s mine {t_mine:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
