"""Exact sparse-flow/compiled-circuit controls with isolated CPU cost workers.

Each method/delay/repetition gets a fresh, sequential, one-core process. The
parent enforces wall-time and sampled process-tree RSS limits. Source archives,
raw within-worker timings and omissions are retained. Existing pilots are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.q1_followup import PhaseMemory, measured, rss_tree  # noqa: E402


def save(path: Path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def cost_worker(config: dict) -> dict:
    import resource

    import torch

    from src.benchmarks.q3_baselines import build_backend
    from src.benchmarks.q3_probabilistic import delay_formula

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.sched_setaffinity(0, {config["cpu"]})
    memory = PhaseMemory()
    try:
        before = rss_tree(os.getpid())
        memory.begin("compile")
        start = time.perf_counter()
        function, stats = build_backend(
            config["method"], delay_formula(config["delay"]), config["length"]
        )
        compilation = time.perf_counter() - start
        after = rss_tree(os.getpid())
        generator = torch.Generator().manual_seed(3401)
        p = 0.05 + 0.55 * torch.rand(
            (config["batch"], config["length"], 2),
            dtype=torch.float64,
            generator=generator,
        )
        memory.begin("audit")
        x = p.clone().requires_grad_()
        k = config["delay"]
        expected = 1 - (1 - x[:, :-k, 0] * x[:, k:, 1]).prod(dim=1)
        actual = function(x)
        expected_gradient = torch.autograd.grad(expected.sum(), x)[0]
        gradient = torch.autograd.grad(actual.sum(), x)[0]
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(gradient, expected_gradient, atol=1e-12, rtol=1e-12)
        probability_error = (actual - expected).abs().max().item()
        gradient_error = (gradient - expected_gradient).abs().max().item()
        del actual, expected, gradient, expected_gradient, x
        memory.begin("forward")
        with torch.no_grad():
            forward, forward_inner = measured(lambda: function(p))
        memory.begin("forward_backward")

        def backward():
            input_p = p.detach().requires_grad_()
            torch.autograd.grad(function(input_p).sum(), input_p)

        forward_backward, backward_inner = measured(backward)
        memory.begin("saved_storage")
        storages = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
            return tensor

        x = p.clone().requires_grad_()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            score = function(x)
        saved_bytes = sum(storages.values())
        del score, x
        memory.finish()
        return {
            **config,
            "status": "ok",
            "pid": os.getpid(),
            "device": "cpu",
            "dtype": "float64",
            "seed": 3401,
            "torch_threads": 1,
            "torch_interop_threads": 1,
            "compile_duration_s": compilation,
            "artifact": stats,
            "max_probability_error": probability_error,
            "max_gradient_error": gradient_error,
            "forward_samples_s": forward,
            "forward_inner": forward_inner,
            "forward_backward_samples_s": forward_backward,
            "forward_backward_inner": backward_inner,
            "compile_tree_rss_before_bytes": before,
            "compile_tree_rss_after_bytes": after,
            "sampled_phase_tree_rss_bytes": dict(memory.peaks),
            "worker_lifetime_peak_self_rss_bytes": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss
            * 1024,
            "autograd_saved_storage_bytes": saved_bytes,
            "input_tensor_bytes": p.numel() * p.element_size(),
            "stream_forward_state_tensor_bytes_upper_bound": config["batch"]
            * (2 * k + 1)
            * p.element_size()
            if config["method"] == "bounded_event_stream"
            else None,
            "dfa_distribution_tensor_bytes": config["batch"]
            * stats["n_states"]
            * p.element_size()
            if "n_states" in stats
            else None,
        }
    finally:
        if not memory.stop.is_set():
            memory.finish()


def run_worker(config: dict, output: Path, wall_seconds=90, rss_bytes=1_500_000_000):
    stem = f"{config['method']}_k{config['delay']}_r{config['repetition']}"
    result_path = output / f"{stem}.json"
    log_path = output / f"{stem}.log"
    environment = dict(os.environ)
    environment.update(
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                json.dumps(config),
                "--worker-result",
                str(result_path),
            ],
            cwd=ROOT,
            env=environment,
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
    if reason or process.returncode or not result_path.exists():
        result = {
            **config,
            "status": reason or "worker_failed",
            "returncode": process.returncode,
            "log": log_path.name,
        }
    else:
        result = json.loads(result_path.read_text())
    result.update(
        supervisor_sampled_peak_tree_rss_bytes=peak,
        wall_time_limit_s=wall_seconds,
        rss_limit_bytes=rss_bytes,
        worker_wall_duration_s=time.monotonic() - start,
    )
    save(result_path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/q3_probabilistic_baselines"
    )
    parser.add_argument(
        "--panels",
        nargs="+",
        choices=("audit", "orders", "scaling", "learning"),
        default=["audit", "orders", "scaling", "learning"],
    )
    parser.add_argument("--delays", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--worker")
    parser.add_argument("--worker-result", type=Path)
    args = parser.parse_args()
    if args.worker:
        save(args.worker_result, cost_worker(json.loads(args.worker)))
        return
    if args.repetitions < 1 or any(k < 1 or k >= 24 for k in args.delays):
        parser.error("repetitions >= 1 and delays within [1, 23] required")
    import torch

    from src.benchmarks.paper_provenance import snapshot
    from src.benchmarks.q3_baselines import (
        METHODS,
        baseline_audit,
        baseline_learning,
        order_audit,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot(args.output)
    cpu = min(os.sched_getaffinity(0))
    artifacts = []
    runners = {
        "audit": baseline_audit,
        "orders": order_audit,
        "learning": baseline_learning,
    }
    for panel in args.panels:
        print(f"Running {panel}", flush=True)
        if panel == "scaling":
            raw = args.output / "workers"
            raw.mkdir(exist_ok=True)
            rows = []
            for repetition in range(args.repetitions):
                # Rotate deterministic order to reduce monotone machine drift.
                methods = (
                    METHODS[repetition % len(METHODS) :]
                    + METHODS[: repetition % len(METHODS)]
                )
                for delay in args.delays:
                    for method in methods:
                        config = dict(
                            method=method,
                            delay=delay,
                            batch=16,
                            length=24,
                            repetition=repetition,
                            cpu=cpu,
                        )
                        row = run_worker(config, raw)
                        rows.append(row)
                        print(
                            f"  k={delay} {method} r={repetition}: {row['status']}",
                            flush=True,
                        )
        else:
            rows = runners[panel]()
        filename = f"{panel}.json"
        save(args.output / filename, rows)
        artifacts.append(filename)
        print(f"Saved {filename}", flush=True)
    artifacts.extend(
        p.relative_to(args.output).as_posix()
        for p in sorted((args.output / "workers").glob("*.json"))
    )
    save(
        args.output / "manifest.json",
        {
            "schema": "q3_probabilistic_baselines.v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "panels": args.panels,
            "delays": args.delays,
            "fresh_worker_repetitions": args.repetitions,
            "cpu_affinity": [cpu],
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "rss_sample_interval_s": 0.005,
            "worker_wall_limit_s": 90,
            "worker_tree_rss_limit_bytes": 1_500_000_000,
            "artifact_sha256": {
                name: hashlib.sha256((args.output / name).read_bytes()).hexdigest()
                for name in artifacts
            },
            "limitations": [
                "independent atom-time Bernoulli model",
                "local DFA/ROBDD implementations; not NeSyA or original DeepDFA code",
                "event-order ROBDD uses declared specification-aware variable ordering",
                "ROBDD artifact compiled for a fixed trace length",
                "sampled RSS may miss brief peaks and includes allocator retention",
                "sequential phase peaks are absolute RSS, not allocation deltas",
                "saved autograd storage is not total or peak training memory",
                "ordering and learning runtimes are unisolated diagnostics",
                "synthetic perceptor task; no real-data case or CUDA experiment",
            ],
        },
    )


if __name__ == "__main__":
    main()
