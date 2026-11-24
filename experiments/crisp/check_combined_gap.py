"""Dashboard audit item 7: why the end-to-end combined cost of P at K=1000,
b=128 (median 0.114 ms/trace, raw/combined_syn.jsonl) exceeds the timing-grid
median (0.045 ms/trace, raw/synthetic.jsonl) on IJCNN-4.

Checks, each in a fresh process (1 thread, CPU):
  chunks   per-call time on 8 fresh chunks (7x128 + 104), a second pass over
           the same chunks, and chunk 0 repeated 8 times -> caching on repeated
           input? partial last batch slower?
  gc       the combined loop (build + 8 fresh chunks) with Python's cyclic GC
           on vs off, 5 seeds.
  worker   worker.task_combined itself, in-process, with every GC pass timed.
Usage: python experiments/crisp/check_combined_gap.py <out.jsonl>
"""
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]


def ijcnn4_cfg():
    from run import SYN
    fid, f, atoms, _ = SYN[1]
    return {"formula_id": fid, "formula": f, "atoms": list(atoms), "alphabet": "boolean",
            "L": 32, "source": "bernoulli"}


def child(kind, seed):
    from common import set_torch_threads, setup_worker_env
    setup_worker_env(); set_torch_threads()
    import worker
    from monitors import build
    cfg = {**ijcnn4_cfg(), "seed": seed}
    cols, t = [], {}

    def cb(ph, info):
        if ph == "start":
            t["s"] = time.perf_counter()
        else:
            cols.append((info["generation"], (time.perf_counter() - t["s"]) * 1e3))
    gc.callbacks.append(cb)
    if kind == "worker":
        out = worker.task_combined({**cfg, "task": "combined", "monitor": "P", "b": 128, "K": 1000,
                                    "rep": 0, "mode": "capacity"})
        return {"ms_per_trace": out["monitoring_s"], "construction_ms": out["construction_s"] * 1e3,
                "gen2_ms": [round(d, 1) for g, d in cols if g == 2],
                "gc_total_ms": round(sum(d for _, d in cols), 1), "gate_ok": out["gate"]["ok"]}
    if kind == "nogc":
        gc.disable()
    bits, lengths = worker.traces_for(cfg, 1000)
    chunks = [(bits[i:i + 128], lengths[i:i + 128]) for i in range(0, 1000, 128)]
    mon = build("P", cfg["formula"], cfg["atoms"], cfg["alphabet"], None)

    def timed(c):
        t0 = time.perf_counter(); mon.run(*c, "capacity"); return round((time.perf_counter() - t0) * 1e3, 2)
    t1 = time.perf_counter()
    first = [timed(c) for c in chunks]
    tot = time.perf_counter() - t1
    res = {"ms_per_trace": tot, "fresh_chunks_ms": first,
           "gen2_ms": [round(d, 1) for g, d in cols if g == 2]}
    if kind == "chunks":
        res["second_pass_ms"] = [timed(c) for c in chunks]
        res["chunk0_x8_ms"] = [timed(chunks[0]) for _ in range(8)]
        res["decode_ms"] = [round(1e3 * (lambda t0: (mon._traces(*c), time.perf_counter() - t0)[1])(time.perf_counter()), 2)
                            for c in chunks]
    return res


def main():
    if sys.argv[1] == "--child":
        print(json.dumps(child(sys.argv[2], int(sys.argv[3]))))
        return
    out = Path(sys.argv[1]); out.parent.mkdir(parents=True, exist_ok=True)
    from common import PYTHON, THREAD_ENV, loadavg, manifest
    import os
    env = {**os.environ, **THREAD_ENV}
    with out.open("w") as fh:
        fh.write(json.dumps({"manifest": manifest({"check": "combined_gap"})}) + "\n")
        for kind in ("chunks", "gc", "nogc", "worker"):
            for seed in (1103, 2207, 3301, 4409, 5501):
                la = loadavg()
                r = subprocess.run([str(PYTHON), __file__, "--child", kind, str(seed)], env=env,
                                   capture_output=True, text=True, check=True)
                row = {"kind": kind, "seed": seed, "loadavg_start": la, **json.loads(r.stdout.strip().splitlines()[-1])}
                fh.write(json.dumps(row) + "\n"); fh.flush()
                print(row["kind"], seed, round(row["ms_per_trace"], 4), row.get("gen2_ms"), flush=True)


if __name__ == "__main__":
    main()
