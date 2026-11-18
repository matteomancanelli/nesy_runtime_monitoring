"""Read-only validation of historical CPU evidence and new streaming measurements.

Writes a separate audit report; never resummarizes or overwrites source CSVs.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def compare(actual, stored, keys):
    left = {tuple(str(r[k]) for k in keys): r for r in actual}
    right = {tuple(r[k] for k in keys): r for r in stored}
    assert left.keys() == right.keys(), "Summary grid mismatch"
    for key, row in left.items():
        for field, value in row.items():
            old = right[key][field]
            if value is None:
                assert old == "", (key, field, old)
            elif isinstance(value, bool):
                assert str(value) == old, (key, field, old, value)
            elif isinstance(value, (float, int)):
                assert math.isclose(
                    float(old), float(value), rel_tol=1e-10, abs_tol=1e-12
                ), (key, field, old, value)
            else:
                assert str(value) == old, (key, field, old, value)
    return len(left)


def grouped(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    return groups


def check_repetitions(rows, keys, seeds=False):
    groups = grouped(rows, keys)
    for key, values in groups.items():
        assert len(values) == 5 and {r["repetition"] for r in values} == set(
            map(str, range(5))
        ), key
    if seeds:
        pairs = grouped(rows, [k for k in keys if k != "monitor_id"] + ["repetition"])
        for key, values in pairs.items():
            assert len({r["trace_seed"] for r in values}) == 1, key
    return len(groups)


def methods(source):
    tree = ast.parse(source)
    output = {}
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef)]:
        for node in cls.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body.pop(0)
                output[f"{cls.name}.{node.name}"] = ast.dump(
                    node, include_attributes=False
                )
    return output


def main():
    from experiments.rq2_cost_of_correctness import _summaries
    from experiments.rq3_structural_scaling import _summary, _validate
    from experiments.rq4_cross_architecture import _absolute_summary

    report = {
        "scope": "Existing CPU evidence plus rq2_streaming; no GPU run",
        "checks": {},
        "historical_environments": {},
    }
    for rq, summarizer, keys in [
        ("rq2", _summaries, ["formula_id", "monitor_id", "batch_size"]),
        (
            "rq3",
            _summary,
            ["panel", "formula_id", "monitor_id", "trace_length", "batch_size"],
        ),
        (
            "rq4",
            _absolute_summary,
            [
                "formula_id",
                "monitor_id",
                "workload_mode",
                "timing_boundary",
                "requested_device",
                "effective_device",
                "trace_length",
                "batch_size",
            ],
        ),
    ]:
        comp = read(f"results/{rq}/{rq}_compilation.csv")
        run = read(f"results/{rq}/{rq}_runtime.csv")
        if rq == "rq3":
            _validate(comp, run)
        name = "rq4_absolute_summary.csv" if rq == "rq4" else f"{rq}_summary.csv"
        count = compare(summarizer(comp, run), read(f"results/{rq}/{name}"), keys)
        comp_cpu = [r for r in comp if r.get("requested_device", "cpu") == "cpu"]
        run_cpu = [r for r in run if r.get("requested_device", "cpu") == "cpu"]
        assert all(r["status"] == "success" for r in comp_cpu + run_cpu)
        groups = check_repetitions(
            run_cpu, [k for k in keys if k in run_cpu[0]], seeds=True
        )
        comp_keys = ["formula_id", "monitor_id"] + (
            ["mode_id"] if rq == "rq4" else ["panel"] if rq == "rq3" else []
        )
        check_repetitions(comp_cpu, comp_keys)
        report["checks"][rq] = {
            "cpu_compilation_records": len(comp_cpu),
            "cpu_runtime_records": len(run_cpu),
            "runtime_groups": groups,
            "recomputed_summary_records": count,
        }
        report["historical_environments"][rq] = [
            json.loads(p) for p in sorted({r["provenance_json"] for r in comp_cpu})
        ]
    certificates = read("results/rq2/rq2_certificate_generation.csv")
    assert len(certificates) == 30 and all(
        r["status"] == "success"
        and r["language_equivalent"] == r["prefix_sound"] == "True"
        for r in certificates
    )
    check_repetitions(certificates, ["formula_id"])
    streaming = read("results/rq2_streaming/streaming.csv")
    assert len(streaming) == 70
    check_repetitions(streaming, ["formula_id", "profile", "mode"])
    for row in streaming:
        decisions = json.loads(row["decision_indices_json"])
        canonical = json.loads(row["canonical_indices_json"])
        assert len(decisions) == len(canonical) == 16
        assert all(d >= c for d, c in zip(decisions, canonical))
        if row["mode"] == "exact":
            assert decisions == canonical
        assert int(row["processed_cells"]) == sum(min(d + 1, 32) for d in decisions)
        samples = json.loads(row["timing_samples_s_per_16_traces_json"])
        from statistics import median

        assert math.isclose(float(row["duration_s_per_trace"]), median(samples) / 16)
    for values in grouped(streaming, ["formula_id", "profile", "repetition"]).values():
        assert len(values) == 2
        assert all(
            values[0][k] == values[1][k]
            for k in [
                "trace_seed",
                "canonical_indices_json",
                "readout_states",
                "readout_s_per_state",
            ]
        )
    report["checks"]["streaming"] = {
        "records": 70,
        "paired_workers": 35,
        "exact_indices_match_canonical": True,
    }
    from experiments.rq4_cross_architecture import _pareto
    from scripts.paper_cpu_tables import render as render_cpu

    tables, cold, fronts, relative = render_cpu()
    derived_keys = [
        "formula_id",
        "monitor_id",
        "workload_mode",
        "timing_boundary",
        "trace_length",
        "batch_size",
    ]
    compare(cold, read("results/paper_cpu/cold_start.csv"), derived_keys)
    compare(fronts, read("results/paper_cpu/pareto.csv"), derived_keys)
    compare(relative, read("results/paper_cpu/relative_latency.csv"), derived_keys)
    cpu_summaries = [
        r
        for r in read("results/rq4/rq4_absolute_summary.csv")
        if r["requested_device"] == "cpu"
    ]
    legacy_fronts = _pareto(cpu_summaries)
    check_fields = list(fronts[0])
    compare(
        [{k: r[k] for k in check_fields} for r in legacy_fronts],
        read("results/paper_cpu/pareto.csv"),
        derived_keys,
    )
    retired = read("to_delete/results/rq4/rq4_pareto.csv")
    retired_by_key = {
        tuple(r[k] for k in derived_keys): r
        for r in retired
        if r["requested_device"] == "cpu"
    }
    changed = sum(
        retired_by_key[tuple(r[k] for k in derived_keys)]["pareto_optimal"]
        != str(r["pareto_optimal"])
        for r in fronts
    )
    assert changed == 16
    report["checks"]["derived_cpu"] = {
        "timing_table_bodies": len(tables),
        "lifetime_estimates": len(cold),
        "paired_relative_latencies": len(relative),
        "corrected_pareto_memberships": len(fronts),
        "changed_retired_memberships": changed,
    }

    recorded = "f0734795bd89a14e40f0934a3c3ffc08ced1bc46"
    audit = []
    for path in sorted((ROOT / "src/monitors").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        old = subprocess.run(
            ["git", "show", f"{recorded}:{relative}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if old.returncode:
            audit.append({"file": relative, "status": "absent_in_recorded_commit"})
            continue
        previous, current = methods(old.stdout), methods(path.read_text())
        changed = sorted(
            k
            for k in previous.keys() | current.keys()
            if previous.get(k) != current.get(k)
        )
        audit.append(
            {
                "file": relative,
                "changed_methods": changed,
                "text_changed": old.stdout != path.read_text(),
            }
        )
    report["source_audit"] = {
        "comparison_commit": recorded,
        "files": audit,
        "limitation": (
            "Recorded commit and status hash do not recover historical uncommitted "
            "source. Method comparison is supporting evidence, not recovery of "
            "that snapshot."
        ),
    }
    paths = sorted(
        p
        for folder in ["rq1", "rq2", "rq3", "rq4", "rq2_streaming"]
        for p in (ROOT / "results" / folder).glob("*.csv")
    )
    report["source_artifacts_sha256"] = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths
    }
    archived = ROOT / "to_delete/results/rq4/rq4_pareto.csv"
    report["retired_pareto_sha256"] = hashlib.sha256(archived.read_bytes()).hexdigest()
    output = ROOT / "results/paper_cpu"
    output.mkdir(parents=True, exist_ok=True)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["checks"], indent=2))


if __name__ == "__main__":
    main()
