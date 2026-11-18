"""Official NeSyA: semantics, confidence, paired learning and fresh CPU workers."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.q1_followup import PhaseMemory, measured, rss_tree  # noqa: E402


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cost_worker(config, checkpoint=None):
    import resource

    import torch

    from src.benchmarks.q3_contracts import Contract
    from src.monitors.nesya import OfficialNeSyA
    from src.monitors.rulerunner.probabilistic_dependencies import (
        compile_probabilistic_monitor,
        state_storage_bytes,
    )
    from src.monitors.sparse_probability import SparseProbabilityDFA

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0, {config["cpu"]})
    case = Contract(config["family"], config["delay"], config["length"])
    constructors = {
        "official_nesya": OfficialNeSyA.compile,
        "event_stream": compile_probabilistic_monitor,
        "sparse_dfa": SparseProbabilityDFA.compile,
    }
    memory = PhaseMemory()
    partial = {**config, "status": "running", "completed_phase": None}

    def record(phase, **fields):
        partial.update(completed_phase=phase, **fields)
        if checkpoint:
            save(checkpoint, partial)

    def timed(call):
        # Large explicit-state workloads use one timed call per fresh worker,
        # after the output/gradient audit has warmed both execution paths.
        # This policy is workload-based and identical across all methods.
        if case.delay < 8:
            return measured(call)
        start = time.perf_counter()
        call()
        return [time.perf_counter() - start], 1

    try:
        memory.begin("compile")
        before = rss_tree(os.getpid())
        start = time.perf_counter()
        monitor = constructors[config["method"]](case.formula)
        compile_s = time.perf_counter() - start
        after = rss_tree(os.getpid())
        stats = (
            monitor.artifact_stats
            if hasattr(monitor, "artifact_stats")
            else {"n_atoms": len(monitor.atoms)}
        )
        record("compile", compile_duration_s=compile_s, artifact=stats)
        function = monitor.acceptance_probability_tensor
        p = 0.05 + 0.55 * torch.rand(
            (config["batch"], case.length, len(monitor.atoms)),
            generator=torch.Generator().manual_seed(6702),
            dtype=getattr(torch, config.get("dtype", "float64")),
        )
        memory.begin("audit")
        x = p[:1].clone().requires_grad_()
        reference = compile_probabilistic_monitor(
            case.formula
        ).acceptance_probability_tensor(x)
        actual = function(x)
        grad = torch.autograd.grad(actual.sum(), x)[0]
        ref_grad = torch.autograd.grad(reference.sum(), x)[0]
        tolerance = 1e-12 if p.dtype == torch.float64 else 2e-6
        torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(grad, ref_grad, atol=tolerance, rtol=tolerance)
        probability_error = (actual - reference).abs().max().item()
        gradient_error = (grad - ref_grad).abs().max().item()
        record(
            "audit",
            max_probability_error=probability_error,
            max_input_gradient_error=gradient_error,
            numerical_audit_batch=1,
        )
        del actual, reference, x, grad, ref_grad
        memory.begin("saved_storage")
        storages = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
            return tensor

        x = p.clone().requires_grad_()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            score = function(x)
        saved = sum(storages.values())
        del score, x
        record("saved_storage", autograd_saved_storage_bytes=saved)
        memory.begin("forward")
        with torch.no_grad():
            forward, forward_inner = timed(lambda: function(p))
        record("forward", forward_samples_s=forward, forward_inner=forward_inner)
        memory.begin("forward_backward")

        def backward():
            x = p.detach().requires_grad_()
            torch.autograd.grad(function(x).sum(), x)

        fb, fb_inner = timed(backward)
        record(
            "forward_backward",
            forward_backward_samples_s=fb,
            forward_backward_inner=fb_inner,
        )
        live = None
        if config["method"] == "event_stream":
            memory.begin("stream_storage")
            monitor.reset()
            with torch.no_grad():
                for t in range(case.length):
                    monitor.step(p[:, t])
                live = state_storage_bytes(monitor)
        memory.finish()
        q = stats.get("n_states")
        return {
            **config,
            "status": "ok",
            "pid": os.getpid(),
            "formula": case.formula,
            "device": "cpu",
            "dtype": config.get("dtype", "float64"),
            "compile_duration_s": compile_s,
            "artifact": stats,
            "forward_samples_s": forward,
            "forward_inner": forward_inner,
            "forward_backward_samples_s": fb,
            "forward_backward_inner": fb_inner,
            "max_probability_error": probability_error,
            "max_input_gradient_error": gradient_error,
            "numerical_audit_batch": 1,
            "autograd_saved_storage_bytes": saved,
            "live_stream_storage_bytes": live,
            "explicit_state_distribution_bytes": config["batch"] * q * p.element_size()
            if q
            else None,
            "native_transition_tensor_bytes": config["batch"]
            * case.length
            * q
            * q
            * p.element_size()
            if config["method"] == "official_nesya"
            else None,
            "compile_tree_rss_before_bytes": before,
            "compile_tree_rss_after_bytes": after,
            "sampled_phase_tree_rss_bytes": dict(memory.peaks),
            "worker_lifetime_peak_self_rss_bytes": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            * 1024,
        }
    finally:
        if not memory.stop.is_set():
            memory.finish()


def run_worker(config, output, wall_seconds=180, rss_bytes=2_000_000_000):
    stem = f"{config['name']}_{config['method']}_r{config['repetition']}"
    result = output / f"{stem}.json"
    log_path = output / f"{stem}.log"
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                json.dumps(config),
                "--worker-result",
                str(result),
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        start = time.monotonic()
        peak = 0
        reason = None
        while process.poll() is None:
            peak = max(peak, rss_tree(process.pid))
            if peak > rss_bytes:
                reason = "rss_budget_exceeded"
            elif time.monotonic() - start > wall_seconds:
                reason = "wall_time_budget_exceeded"
            if reason:
                os.killpg(process.pid, signal.SIGKILL)
                break
            time.sleep(0.005)
        process.wait()
    if reason or process.returncode or not result.exists():
        partial = json.loads(result.read_text()) if result.exists() else {}
        row = {
            **partial,
            **config,
            "status": reason or "worker_failed",
            "returncode": process.returncode,
            "log": log_path.name,
        }
    else:
        row = json.loads(result.read_text())
    row.update(
        supervisor_sampled_peak_tree_rss_bytes=peak,
        wall_time_limit_s=wall_seconds,
        rss_limit_bytes=rss_bytes,
        worker_wall_duration_s=time.monotonic() - start,
    )
    save(result, row)
    return row


def upstream_snapshot(output):
    repo = ROOT / "third_party/nesya"
    record = {
        "repository": "https://github.com/nmanginas/nesya",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip(),
        "working_tree": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True
        ).strip(),
        "packages": {
            p: importlib.metadata.version(p)
            for p in ("nnf", "more-itertools", "graphviz")
        },
    }
    assert not record["working_tree"], (
        "Do not benchmark an unrecorded upstream modification"
    )
    subprocess.run(
        [
            "git",
            "archive",
            "--format=zip",
            f"--output={output.resolve() / 'upstream_source.zip'}",
            "HEAD",
        ],
        cwd=repo,
        check=True,
    )
    record["source_archive_sha256"] = hashlib.sha256(
        (output / "upstream_source.zip").read_bytes()
    ).hexdigest()
    record["dsharp"] = json.loads(
        (ROOT / "third_party/bin/dsharp_build.json").read_text()
    )
    record["dsharp_binary_sha256"] = hashlib.sha256(
        (ROOT / "third_party/bin/dsharp").read_bytes()
    ).hexdigest()
    assert record["dsharp_binary_sha256"] == record["dsharp"]["binary_sha256"]
    with zipfile.ZipFile(output / "compiler.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        for name in ("dsharp", "dsharp_build.json"):
            bundle.write(ROOT / "third_party/bin" / name, name)
    save(output / "upstream_manifest.json", record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/q3_nesya")
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=("audit", "confidence", "learning", "cost"),
        default=["audit", "confidence", "learning", "cost"],
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--worker")
    parser.add_argument("--worker-result", type=Path)
    args = parser.parse_args()
    if args.worker:
        save(
            args.worker_result, cost_worker(json.loads(args.worker), args.worker_result)
        )
        return
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output must be empty; preserve previous evidence")
    if args.repetitions < 1:
        parser.error("repetitions must be positive")
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_nesya import (
        confidence_comparison,
        cost_grid,
        learning_comparison,
        semantic_audit,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    snapshot(args.output)
    upstream_snapshot(args.output)
    teacher_path = ROOT / "results/q3_contracts/teacher.json"
    teacher = json.loads(teacher_path.read_text())
    save(args.output / "teacher.json", teacher)
    artifacts = [
        "teacher.json",
        "source_manifest.json",
        "source.zip",
        "upstream_source.zip",
        "upstream_manifest.json",
        "compiler.zip",
    ]
    cpu = min(os.sched_getaffinity(0))
    methods = ("event_stream", "official_nesya", "sparse_dfa")
    for panel in args.panels:
        print(f"Running {panel}", flush=True)
        if panel == "audit":
            rows = semantic_audit()
        elif panel == "confidence":
            rows = confidence_comparison()
        elif panel == "learning":
            rows = learning_comparison(teacher)
        else:
            raw = args.output / "workers"
            raw.mkdir()
            rows = []
            for rep in range(args.repetitions):
                order = methods[rep % 3 :] + methods[: rep % 3]
                for case in cost_grid():
                    for method in order:
                        row = run_worker(
                            {
                                **case.record(),
                                "method": method,
                                "batch": 16,
                                "repetition": rep,
                                "cpu": cpu,
                            },
                            raw,
                        )
                        print(
                            f"  {case.name} {method} r{rep}: {row['status']}",
                            flush=True,
                        )
                        rows.append(row)
            artifacts.extend(
                p.relative_to(args.output).as_posix() for p in sorted(raw.iterdir())
            )
        name = f"{panel}.json"
        save(args.output / name, rows)
        artifacts.append(name)
    save(
        args.output / "manifest.json",
        {
            "schema": "q3_nesya.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "panels": args.panels,
            "device": "cpu",
            "dtype": "float64",
            "cuda_available": torch.cuda.is_available(),
            "fresh_worker_repetitions": args.repetitions,
            "cpu_affinity": [cpu],
            "teacher_source_sha256": hashlib.sha256(
                teacher_path.read_bytes()
            ).hexdigest(),
            "artifact_sha256": {
                name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                for name in artifacts
            },
            "limitations": [
                "upstream inference unchanged; dtype/scratch adapter documented",
                "synthetic independent-Bernoulli sensors, no new real-data application",
                "four learning contracts; all 16 extension cells audited",
                "three published patterns checked; original training grid not rerun",
                "published driving script's training-as-test loader is not used",
                "literal-constant parser failures are not expressivity limits",
                "RSS and saved autograd backing storage are distinct metrics",
                "native dense path is not a lower bound on all NeSyA implementations",
                "no CUDA experiment",
            ],
            "sampling_policy": "k<8: warm/adaptive five samples; k>=8: one timed call "
            "per metric after the audit, all methods; five fresh workers",
        },
    )


if __name__ == "__main__":
    main()
