"""Run missing crisp Q1 experiments without altering historical artifacts.

Panels: declared workflow composition corpus; delayed-witness representation
scaling including two symbolic circuit baselines; virtual event-time delay.
Every measured cell is an isolated process with recorded time/RSS limits.
Use --summarize-existing to regenerate only derived tables/plots.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "results/q1_followup"
SEEDS = (1701, 2701, 3701, 4701, 5701)
DELAYS = (1, 2, 4, 6, 8, 10, 12)
SCHEMA = "q1_followup.v1"


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def rss_tree(pid):
    total = 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                total = int(line.split()[1]) * 1024
                break
        children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        total += sum(rss_tree(int(child)) for child in children)
    except (FileNotFoundError, ProcessLookupError):
        pass
    return total


class PhaseMemory:
    """5 ms sampled whole-process-tree RSS, including MONA descendants."""

    def __init__(self):
        self.phase = "setup"
        self.peaks = defaultdict(int)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.thread.start()

    def sample(self):
        while not self.stop.is_set():
            phase = self.phase
            self.peaks[phase] = max(self.peaks[phase], rss_tree(os.getpid()))
            self.stop.wait(0.005)

    def begin(self, phase):
        self.phase = phase
        self.peaks[phase] = max(self.peaks[phase], rss_tree(os.getpid()))

    def finish(self):
        self.peaks[self.phase] = max(self.peaks[self.phase], rss_tree(os.getpid()))
        self.stop.set()
        self.thread.join()


def measured(call):
    call()
    inner = 1
    while True:
        start = time.perf_counter()
        for _ in range(inner):
            call()
        elapsed = time.perf_counter() - start
        if elapsed >= 0.01 or inner >= 128:
            break
        inner *= 2
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        for _ in range(inner):
            call()
        samples.append((time.perf_counter() - start) / inner)
    return samples, inner


def compact_worker(config):
    import numpy as np
    import torch

    from src.benchmarks.e2 import _tensor_inventory
    from src.benchmarks.q1_followup import delay_formula, resident_object_bytes
    from src.monitors.base import Verdict
    from src.monitors.factored_delay import (
        FactoredDelayMonitor,
        SymbolicEventPipelineMonitor,
    )
    from src.monitors.progression.engine import ProgressionEngine
    from src.monitors.progression.flat import ProgressionRuleRunnerMonitor
    from src.monitors.rulerunner.bounded_cilp import BoundedEventRuleRunnerMonitor
    from src.monitors.symbolic_dfa import SymbolicDFAMonitor

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    k, identity = config["k"], config["monitor"]
    formula = delay_formula(k)
    constructors = {
        "symbolic_dfa": lambda: SymbolicDFAMonitor.compile(formula),
        "symbolic_circuit": lambda: FactoredDelayMonitor.compile(formula),
        "symbolic_pipeline": lambda: SymbolicEventPipelineMonitor.compile(formula),
        "bounded_default": lambda: BoundedEventRuleRunnerMonitor.compile(
            formula, certificate="cached"
        ),
        "bounded_exact": lambda: BoundedEventRuleRunnerMonitor.compile(
            formula, certificate="cached", exact_online=True
        ),
        "progression_lazy": lambda: ProgressionEngine.compile(formula),
        "progression_flat": lambda: ProgressionRuleRunnerMonitor.compile(formula),
    }
    memory = PhaseMemory()
    memory.begin("compile")
    before = rss_tree(os.getpid())
    start = time.perf_counter()
    monitor = constructors[identity]()
    compile_s = time.perf_counter() - start
    after = rss_tree(os.getpid())
    memory.begin("inventory")
    inventory = _tensor_inventory(monitor)
    python_bytes = resident_object_bytes(monitor)
    stats = {}
    if identity == "symbolic_dfa":
        stats = {
            "dfa_states": len(monitor._dfa.states),
            "guarded_edges": len(monitor._dfa.transitions),
        }
        assert stats["dfa_states"] == 2**k + 1
    elif identity.startswith("bounded"):
        stats = {
            "buffer_tensor_bytes": monitor._history.numel()
            * monitor._history.element_size(),
            "event_window_modules": sum(
                len(w.owners) for w in monitor.event_net.windows.values()
            ),
            "exact_head_states": monitor.extrapolation.n_states
            if monitor.extrapolation
            else 0,
            "certificate_source": monitor.certificate_source,
        }
    elif identity == "progression_flat":
        stats = {
            "residual_states": monitor._net.dfa.n_states,
            "root_registers": monitor._net.n_roots,
            "transition_clauses": monitor._net.W_ih.shape[0],
        }
    elif identity == "symbolic_circuit":
        stats = {
            "buffer_payload_bytes": len(monitor.history),
            "acceptance_bits": 1,
            "specialization": "hand-specialized F(a & X^k b) only",
        }
    length, count = max(32, k + 4), 4
    rng = np.random.default_rng(SEEDS[config["repetition"]])
    bits = rng.random((count, length, 2)) < 0.15
    traces = [
        [dict(zip(("a", "b"), map(bool, cell), strict=True)) for cell in t]
        for t in bits
    ]
    # Directed witnesses force distinct historical offsets and END truncation.
    controls = [
        [],
        [{}] * k,
        [{"a": True}] + [{}] * (k - 1) + [{"b": True}],
        [{"a": True}] + [{}] * k + [{"b": True}],
    ]

    def expected(trace):
        return (
            Verdict.SATISFY
            if any(
                trace[t].get("a", False) and trace[t + k].get("b", False)
                for t in range(len(trace) - k)
            )
            else Verdict.VIOLATE
        )

    memory.begin("validate")
    for trace in controls + traces:
        monitor.reset()
        earliest = next(
            (
                t
                for t in range(k, len(trace))
                if trace[t - k].get("a", False) and trace[t].get("b", False)
            ),
            len(trace),
        )
        reported = len(trace)
        for t, obs in enumerate(trace):
            label = monitor.step(obs)
            if label is not Verdict.UNDECIDED and reported == len(trace):
                reported = t
                assert label is Verdict.SATISFY
        assert monitor.final_verdict() is expected(trace)
        assert reported >= earliest
        if identity in {
            "symbolic_dfa",
            "symbolic_circuit",
            "bounded_exact",
            "progression_flat",
        }:
            assert reported == earliest

    def capacity():
        return [monitor.run(t, early_termination=False) for t in traces]

    memory.begin("runtime")
    samples, inner = measured(capacity)
    memory.finish()
    return {
        **config,
        "formula": formula,
        "status": "success",
        "failure_reason": "",
        "compile_s": compile_s,
        "compile_rss_before_bytes": before,
        "persistent_rss_delta_bytes": max(0, after - before),
        "peak_compile_tree_rss_bytes": memory.peaks["compile"],
        "peak_runtime_tree_rss_bytes": memory.peaks["runtime"],
        "python_object_bytes": python_bytes,
        "tensor_backing_bytes": inventory["persistent_tensor_allocated_bytes"],
        "numpy_backing_bytes": inventory["persistent_numpy_bytes"],
        "accounted_storage_bytes": python_bytes
        + inventory["persistent_tensor_allocated_bytes"]
        + inventory["persistent_numpy_bytes"],
        "trace_length": length,
        "traces_per_call": count,
        "capacity_s_per_trace": median(samples) / count,
        "samples_s_json": json.dumps(samples),
        "inner_iterations": inner,
        "artifact_stats_json": json.dumps(stats, sort_keys=True),
        "torch_threads": 1,
        "torch_interop_threads": 1,
    }


def corpus_worker(config):
    from src.benchmarks.q1_followup import certify_final_domain, workflow_corpus

    case = next(c for c in workflow_corpus() if c.identity == config["identity"])
    rows = []
    for domain in ("arbitrary_sets", "single_event"):
        start = time.perf_counter()
        result = certify_final_domain(case.formula, domain)
        rows.append(
            {
                "formula_id": case.identity,
                "category": case.category,
                "formula": case.formula,
                "clauses_json": json.dumps(case.clauses),
                **{k: v for k, v in result.items() if k != "witness"},
                "witness_json": json.dumps(result["witness"]),
                "check_s": time.perf_counter() - start,
            }
        )
    return rows


def repair_worker(config):
    """Conservative bounded admission, including replay of original failures.

    This is a semantic check, not a native-compilation timing measurement.
    Skeleton certification ranges over all abstract event valuations, which
    can be more restrictive than reachable valuations of a single-event log.
    """
    import torch

    from src.benchmarks.q1_followup import workflow_corpus
    from src.monitors.base import Verdict
    from src.monitors.rulerunner.bounded import eventize_bounded_islands
    from src.monitors.rulerunner.bounded_cilp import (
        BoundedEventRuleRunnerMonitor,
        UnsafeRuleRunnerSkeleton,
    )
    from src.monitors.rulerunner.equivalence import certify_rule_runner

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    case = next(c for c in workflow_corpus() if c.identity == config["identity"])
    eventized = eventize_bounded_islands(case.formula)
    certificate = certify_rule_runner(eventized.skeleton, max_product_states=30_000)
    admitted = certificate.language_equivalent and certificate.prefix_sound
    result = {
        "formula_id": case.identity,
        "category": case.category,
        "formula": case.formula,
        "skeleton": eventized.skeleton,
        "status": "admitted"
        if admitted
        else "rejected"
        if certificate.complete
        else "incomplete",
        "horizon": eventized.horizon,
        "skeleton_product_states": certificate.explored_product_states,
        "language_equivalent": certificate.language_equivalent,
        "prefix_sound": certificate.prefix_sound,
        "abstract_online_equivalent": certificate.online_equivalent,
        "original_witnesses_replayed": 0,
        "progression_excerpt_replay": "not_run",
        "failure_reason": "",
    }
    witnesses = [
        json.loads(r["witness_json"])
        for r in read_csv(OUTPUT / "corpus.csv")
        if r["formula_id"] == case.identity and r["status"] == "refuted"
    ]
    if admitted:
        monitor = BoundedEventRuleRunnerMonitor.compile(
            case.formula, certificate="auto"
        )
        for witness in witnesses:
            trace = [{a: True for a in cell} for cell in witness]
            from src.monitors.symbolic_dfa import SymbolicDFAMonitor

            expected = SymbolicDFAMonitor.compile(case.formula).run(trace)
            assert monitor.run(trace, early_termination=False) is expected
            result["original_witnesses_replayed"] += 1
    elif certificate.complete:
        # Confirm that the actual public compiler honors this admission gate.
        try:
            BoundedEventRuleRunnerMonitor.compile(case.formula, certificate="auto")
        except UnsafeRuleRunnerSkeleton:
            pass
        else:
            raise AssertionError("rejected skeleton unexpectedly admitted")
    if case.category == "published_excerpt":
        from src.monitors.progression.flat import ProgressionRuleRunnerMonitor

        progression = ProgressionRuleRunnerMonitor.compile(case.formula)
        assert progression.run([{"pay": True}, {"pre": True}]) is Verdict.SATISFY
        result["progression_excerpt_replay"] = "SATISFY"
    return result


def arrival_worker(config):
    import torch

    from src.monitors.rulerunner.bounded_cilp import BoundedEventRuleRunnerMonitor
    from src.monitors.symbolic_dfa import SymbolicDFAMonitor

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    formula = "G (a -> X a)"
    trace = [{"a": True}] * config["length"]
    monitors = {"canonical": SymbolicDFAMonitor.compile(formula)}
    rows = []
    for mode in ("default", "exact"):
        start = time.perf_counter()
        monitors[mode] = BoundedEventRuleRunnerMonitor.compile(
            formula, certificate="cached", exact_online=mode == "exact"
        )
        compile_s = time.perf_counter() - start

        def run(monitor):
            from src.monitors.base import Verdict

            monitor.reset()
            for t, obs in enumerate(trace):
                result = monitor.step(obs)
                if result is not Verdict.UNDECIDED:
                    return t, result.name
            return len(trace), monitor.final_verdict().name

        decision, final = run(monitors[mode])
        canonical, expected = run(monitors["canonical"])
        assert final == expected == "VIOLATE" and decision >= canonical
        if mode == "exact":
            assert decision == canonical
        samples, inner = measured(lambda: run(monitors[mode]))
        inventory = __import__(
            "src.benchmarks.e2", fromlist=["_tensor_inventory"]
        )._tensor_inventory(monitors[mode])
        rows.append(
            {
                **config,
                "formula": formula,
                "mode": mode,
                "status": "success",
                "decision_index": decision,
                "canonical_index": canonical,
                "final_verdict": final,
                "compile_s": compile_s,
                "streaming_s_per_trace": median(samples),
                "samples_s_json": json.dumps(samples),
                "inner_iterations": inner,
                "tensor_backing_bytes": inventory["persistent_tensor_allocated_bytes"],
                "head_states": monitors[mode].extrapolation.n_states
                if mode == "exact"
                else 0,
            }
        )
    return rows


def isolated(panel, config, timeout=60):
    """Supervise all descendants; retain failures, never substitute a baseline."""
    request = json.dumps({"panel": panel, "config": config})
    process = subprocess.Popen(
        [sys.executable, __file__, "--worker", request],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    start = time.monotonic()
    peak = 0
    failure = None
    while process.poll() is None:
        peak = max(peak, rss_tree(process.pid))
        if peak > 1_500_000_000:
            failure = "memory_limit"
        if time.monotonic() - start > timeout:
            failure = "timeout"
        if failure:
            import signal

            os.killpg(process.pid, signal.SIGKILL)
            break
        time.sleep(0.02)
    stdout, stderr = process.communicate()
    if failure or process.returncode:
        return {
            **config,
            "status": failure or "error",
            "failure_reason": stderr[-2000:],
            "supervisor_peak_tree_rss_bytes": peak,
        }
    result = json.loads(stdout)
    if isinstance(result, dict):
        result["supervisor_peak_tree_rss_bytes"] = peak
    return result


def run_corpus():
    from src.benchmarks.q1_followup import workflow_corpus

    rows = []
    cases = workflow_corpus()
    for i, case in enumerate(cases):
        print(f"Corpus {i + 1}/{len(cases)}: {case.identity}", flush=True)
        result = isolated("corpus", {"identity": case.identity}, timeout=45)
        if isinstance(result, dict):
            result = [
                {
                    "formula_id": case.identity,
                    "category": case.category,
                    "formula": case.formula,
                    "clauses_json": json.dumps(case.clauses),
                    "domain": d,
                    "status": result["status"],
                    "product_states": "",
                    "dfa_states": "",
                    "domain_reachable_dfa_states": "",
                    "nonempty_satisfiable": "",
                    "witness_length": "",
                    "witness_json": "null",
                    "check_s": "",
                    "failure_reason": result["failure_reason"],
                }
                for d in ("arbitrary_sets", "single_event")
            ]
        for row in result:
            row.setdefault("failure_reason", "")
            rows.append(row)
    write_csv(OUTPUT / "corpus.csv", rows)


def run_compact():
    rows = []
    for k in DELAYS:
        for monitor in (
            "symbolic_dfa",
            "symbolic_circuit",
            "symbolic_pipeline",
            "bounded_default",
            "progression_lazy",
            "progression_flat",
            "bounded_exact",
        ):
            # Keep this actual resource wall in the records rather than hiding it.
            for repetition in range(5):
                config = {"k": k, "monitor": monitor, "repetition": repetition}
                print(f"Compact k={k}, {monitor}, r={repetition}", flush=True)
                if (monitor == "bounded_exact" and k > 4) or (
                    monitor == "progression_flat" and k > 6
                ):
                    result = {
                        **config,
                        "status": "not_run_budget",
                        "failure_reason": (
                            "declared exact-head k<=4 / eager-flat k<=6 grid cap"
                        ),
                    }
                else:
                    result = isolated("compact", config, timeout=45)
                rows.append(result)
                # Save progress with the union schema, including failed cells.
                fields = list(dict.fromkeys(key for row in rows for key in row))
                write_csv(
                    OUTPUT / "compact.csv",
                    [{f: r.get(f, "") for f in fields} for r in rows],
                )


def run_arrivals():
    from src.benchmarks.q1_followup import arrival_delay, arrival_schedule

    rows = []
    schedules = (
        ("sensor_100ms", 0.1, 0, 0),
        ("workflow_60s", 60, 0, 0),
        ("workflow_end_grace", 60, 120, 0),
        ("bursty_60s_gap", 0.1, 0, 60),
    )
    for old in read_csv(ROOT / "results/rq2/rq2_decision_lag.csv"):
        for name, interval, grace, gap in schedules:
            length = int(old["trace_length"])
            canonical, reported = (
                int(old["semantic_decision_index"]),
                int(old["reported_decision_index"]),
            )
            clock = arrival_schedule(length, interval, grace, gap)
            rows.append(
                {
                    "formula_id": old["formula_id"],
                    "trace_id": old["trace_id"],
                    "trace_length": length,
                    "mode": old["online_label_mode"],
                    "schedule": name,
                    "interval_s": interval,
                    "end_grace_s": grace,
                    "burst_gap_s": gap,
                    "canonical_index": canonical,
                    "reported_index": reported,
                    "arrival_delay_s": arrival_delay(clock, canonical, reported),
                }
            )
    write_csv(OUTPUT / "arrival_delays.csv", rows)
    directed = []
    for length in (8, 32, 128):
        for repetition in range(5):
            print(f"Directed arrivals L={length}, r={repetition}", flush=True)
            result = isolated("arrival", {"length": length, "repetition": repetition})
            if isinstance(result, dict):
                raise RuntimeError(result)
            directed.extend(result)
    write_csv(OUTPUT / "arrival_streaming.csv", directed)


def run_repairs():
    from src.benchmarks.q1_followup import workflow_corpus

    rows = []
    cases = workflow_corpus()
    for i, case in enumerate(cases):
        print(f"Repair applicability {i + 1}/{len(cases)}: {case.identity}", flush=True)
        row = isolated("repair", {"identity": case.identity}, timeout=45)
        row.setdefault("formula_id", case.identity)
        row.setdefault("category", case.category)
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(
        OUTPUT / "corpus_repairs.csv", [{f: r.get(f, "") for f in fields} for r in rows]
    )


def bootstrap(values):
    import numpy as np

    x = np.asarray(values, dtype=float)
    rng = np.random.default_rng(731)
    lo, hi = np.quantile(
        np.median(rng.choice(x, (2000, len(x))), axis=1), [0.025, 0.975]
    )
    return float(np.median(x)), float(lo), float(hi)


def summarize():
    outputs = {}
    if (OUTPUT / "corpus.csv").exists():
        groups = defaultdict(list)
        for row in read_csv(OUTPUT / "corpus.csv"):
            groups[row["category"], row["domain"]].append(row)
        summary = []
        for (category, domain), rows in groups.items():
            counts = Counter(r["status"] for r in rows)
            summary.append(
                {
                    "category": category,
                    "domain": domain,
                    "cases": len(rows),
                    "certified": counts["certified"],
                    "refuted": counts["refuted"],
                    "unresolved": len(rows) - counts["certified"] - counts["refuted"],
                    "unsatisfiable": sum(
                        r["nonempty_satisfiable"] == "False" for r in rows
                    ),
                }
            )
        write_csv(OUTPUT / "corpus_summary.csv", summary)
        outputs["corpus"] = summary
    if (OUTPUT / "compact.csv").exists():
        groups = defaultdict(list)
        for row in read_csv(OUTPUT / "compact.csv"):
            groups[row["k"], row["monitor"]].append(row)
        summary = []
        metrics = (
            "compile_s",
            "accounted_storage_bytes",
            "tensor_backing_bytes",
            "python_object_bytes",
            "peak_compile_tree_rss_bytes",
            "peak_runtime_tree_rss_bytes",
            "capacity_s_per_trace",
        )
        for (k, monitor), rows in groups.items():
            success = [r for r in rows if r["status"] == "success"]
            record = {
                "k": k,
                "monitor": monitor,
                "successes": len(success),
                "statuses_json": json.dumps(dict(Counter(r["status"] for r in rows))),
            }
            for field in metrics:
                for suffix, value in zip(
                    ("median", "lo", "hi"),
                    bootstrap([r[field] for r in success]) if success else ("", "", ""),
                    strict=True,
                ):
                    record[field + "_" + suffix] = value
            summary.append(record)
        write_csv(OUTPUT / "compact_summary.csv", summary)
        outputs["compact"] = summary
    if (OUTPUT / "arrival_delays.csv").exists():
        import numpy as np

        groups = defaultdict(list)
        for row in read_csv(OUTPUT / "arrival_delays.csv"):
            groups[row["formula_id"], row["mode"], row["schedule"]].append(
                float(row["arrival_delay_s"])
            )
        summary = [
            {
                "formula_id": f,
                "mode": m,
                "schedule": s,
                "traces": len(x),
                "late_traces": sum(v > 0 for v in x),
                "median_s": median(x),
                "p95_s": float(np.quantile(x, 0.95)),
                "max_s": max(x),
            }
            for (f, m, s), x in groups.items()
        ]
        write_csv(OUTPUT / "arrival_summary.csv", summary)
        outputs["arrivals"] = summary
    (OUTPUT / "summary.json").write_text(json.dumps(outputs, indent=2) + "\n")
    plot(outputs)


def plot(outputs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for monitor in (
        "symbolic_dfa",
        "symbolic_circuit",
        "symbolic_pipeline",
        "bounded_default",
        "progression_lazy",
        "progression_flat",
        "bounded_exact",
    ):
        rows = [
            r
            for r in outputs.get("compact", [])
            if r["monitor"] == monitor and r["successes"]
        ]
        for ax, field, scale in zip(
            axes,
            ("accounted_storage_bytes", "compile_s", "capacity_s_per_trace"),
            (1, 1000, 1000),
            strict=True,
        ):
            ax.plot(
                [int(r["k"]) for r in rows],
                [r[field + "_median"] * scale for r in rows],
                marker="o",
                label=monitor.replace("_", " "),
            )
            ax.set_yscale("log")
            ax.set_xlabel("Delay k")
    for ax, title in zip(
        axes,
        (
            "Accounted persistent bytes",
            "Native compilation (ms)",
            "Capacity streaming (ms/trace)",
        ),
        strict=True,
    ):
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=6)
    fig.savefig(OUTPUT / "compact_scaling.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker")
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=("corpus", "compact", "arrivals", "repairs"),
        default=["corpus", "compact", "arrivals", "repairs"],
    )
    parser.add_argument("--summarize-existing", action="store_true")
    args = parser.parse_args()
    if args.worker:
        request = json.loads(args.worker)
        result = {
            "corpus": corpus_worker,
            "compact": compact_worker,
            "arrival": arrival_worker,
            "repair": repair_worker,
        }[request["panel"]](request["config"])
        print(json.dumps(result))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not args.summarize_existing:
        from src.benchmarks.paper_provenance import snapshot

        # Partial reruns retain the actual source for untouched measurement
        # panels, rather than attributing old timings to the latest dirty tree.
        old_manifest_path = OUTPUT / "manifest.json"
        old_manifest = (
            json.loads(old_manifest_path.read_text())
            if old_manifest_path.exists()
            else {}
        )
        panel_provenance = dict(old_manifest.get("panel_provenance", {}))
        if old_manifest:
            old_source = dict(old_manifest["provenance"])
            archive = OUTPUT / old_source["source_archive"]
            preserved = f"source_{old_source['source_archive_sha256'][:16]}.zip"
            shutil.copyfile(archive, OUTPUT / preserved)
            old_source["source_archive"] = preserved
            for panel in old_manifest.get("panels_run", []):
                if panel not in panel_provenance:
                    panel_provenance[panel] = dict(old_source)
                elif panel_provenance[panel]["source_archive"] == archive.name:
                    panel_provenance[panel] = dict(old_source)
        provenance = snapshot(OUTPUT)
        for panel in args.panels:
            {
                "corpus": run_corpus,
                "compact": run_compact,
                "arrivals": run_arrivals,
                "repairs": run_repairs,
            }[panel]()
            panel_provenance[panel] = dict(provenance)
        manifest = {
            "schema_version": SCHEMA,
            "provenance": provenance,
            "panel_provenance": panel_provenance,
            "panels_run": list(panel_provenance),
            "last_panels_run": args.panels,
            "seeds": SEEDS,
            "protocol": {
                "delays": DELAYS,
                "repetitions": 5,
                "blocks": 5,
                "minimum_timing_block_s": 0.01,
                "rss_sample_interval_s": 0.005,
                "worker_timeout_s": 45,
                "arrival_timeout_s": 60,
                "worker_tree_rss_limit_bytes": 1_500_000_000,
                "torch_threads": 1,
                "torch_interop_threads": 1,
                "eager_flat_max_k": 6,
                "exact_head_max_k": 4,
                "runtime_boundary": (
                    "public predecoded capacity streaming, reset/step/END, "
                    "early termination disabled"
                ),
                "arrival_boundary": (
                    "virtual event clock excludes computation; END coincides "
                    "with last observation unless grace specified"
                ),
            },
            "source_documents": [
                "https://www.diciccio.net/claudio/preprints/DiCiccio-Montali-PMH2022-DeclarativeProcessMining.pdf"
            ],
            "scope": (
                "63 generated stress formulas and one published model excerpt; "
                "not prevalence in observed workflow models"
            ),
        }
        manifest["raw_sha256"] = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in OUTPUT.glob("*.csv")
            if "summary" not in p.name
        }
        (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summarize()


if __name__ == "__main__":
    main()
