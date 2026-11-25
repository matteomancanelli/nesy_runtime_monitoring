"""Fresh-process measurement worker: python worker.py '<json config>'.

Tasks
- timing:    construction (timed once) + correctness gate + T(b) per batch
             size in a seeded shuffled order (2 warm-ups, 7 timed blocks).
- streaming: tab:streaming; B/B+ stepped one observation at a time on the
             archived 16-trace sets until a definite verdict.
- combined:  end-to-end construction + monitoring of K traces in ceil(K/b)
             batches, single shot, then a gate on final verdicts.
- admission: offline admission cost (O: certify_rule_runner(formula);
             B/B+: eventize + certify skeleton). Uses MONA inside src/ (D-c).

All module imports happen before the baseline RSS and before any timer, the
same for every monitor, so construction excludes library import time.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from common import setup_worker_env  # noqa: E402

setup_worker_env()

T_IMPORT0 = time.perf_counter()
import numpy as np  # noqa: E402
import torch  # noqa: E402

from common import (  # noqa: E402
    current_rss, measure, peak_rss_children, peak_rss_self, set_torch_threads,
)

set_torch_threads()
import src.benchmarks.e2  # noqa: E402,F401
import src.monitors.progression.eager  # noqa: E402,F401
import src.monitors.progression.flat  # noqa: E402,F401
import src.monitors.progression.structured  # noqa: E402,F401
import src.monitors.rulerunner.bounded_cilp  # noqa: E402,F401
import src.monitors.rulerunner.cilp  # noqa: E402,F401
import src.monitors.rulerunner.monitor  # noqa: E402,F401
from experiments.declare_pilot import measure as _pilot  # noqa: E402,F401
from monitors import Labels, _deepdfa_module, build  # noqa: E402

_deepdfa_module()
IMPORT_S = time.perf_counter() - T_IMPORT0

DATA = Path(__file__).resolve().parents[2] / "data" / "crisp"


# ------------------------------------------------------------- traces -------
def traces_for(cfg, count):
    """-> (bits (count, L, n) bool, lengths (count,))."""
    src = cfg.get("source", "bernoulli")
    n = len(cfg["atoms"])
    if src == "family":  # Phase 2 (E3)
        import families

        return families.timing_traces(cfg["family"], cfg["size"], cfg["atoms"], count, cfg["L"], cfg["seed"])
    if src in ("bernoulli", "all_true"):
        L = cfg["L"]
        rng = np.random.default_rng(cfg["seed"])
        bits = rng.integers(0, 2, size=(count, L, n), dtype=np.int8).astype(bool)
        if src == "all_true":
            bits[:] = True
        return bits, np.full(count, L, dtype=np.int64)
    if src == "bpic2017":
        z = np.load(DATA / "bpic2017_codes.npz")
        codes, lens = z["codes"], z["lengths"]
        perm = np.random.default_rng(cfg["seed"]).permutation(len(lens))[:count]
        return onehot(codes[perm], lens[perm], n)
    raise ValueError(src)


def onehot(codes, lens, n):
    Lmax = int(lens.max())
    c = codes[:, :Lmax]
    bits = np.zeros((c.shape[0], Lmax, n), dtype=bool)
    rows, cols = np.nonzero((c >= 0) & (c < n))
    bits[rows, cols, c[rows, cols]] = True
    return bits, lens.astype(np.int64)


def control_traces(cfg):
    """Directed gate traces for F(a & X^k b): distinct offsets and truncation."""
    k = cfg.get("k")
    if k is None:
        return None
    L = cfg["L"]
    rows = []
    for spec in ([], [(0, "a"), (k, "b")], [(0, "a"), (k + 1, "b")], [(L - k - 1, "a"), (L - 1, "b")],
                 [(L - k, "a")], [(i, "a") for i in range(L)]):
        bits = np.zeros((L, 2), dtype=bool)
        for t, a in spec:
            if 0 <= t < L:
                bits[t, 0 if a == "a" else 1] = True
        rows.append(bits)
    return np.stack(rows), np.full(len(rows), L, dtype=np.int64)


# --------------------------------------------------------------- gate -------
def gate(mon, ref, bits, lengths, claim):
    """Compare claimed labels with the Spot-table reference. -> dict."""
    got = mon.labels(bits, lengths)
    exp = ref.labels(bits, lengths)
    valid = np.arange(bits.shape[1])[None, :] < lengths[:, None]
    out = {"traces": int(bits.shape[0]), "prefixes": int(valid.sum())}
    bad_final = np.flatnonzero(got.final != exp.final)
    out["final_mismatch"] = int(bad_final.size)
    if got.stopnow is not None:
        out["stopnow_mismatch"] = int(((got.stopnow != exp.stopnow) & valid).sum())
    if got.three is not None and claim in ("equal", "sound"):
        if claim == "equal":
            out["three_mismatch"] = int(((got.three != exp.three) & valid).sum())
        else:
            out["three_unsound"] = int(((got.three != 0) & (got.three != exp.three) & valid).sum())
            out["three_late"] = int(((got.three == 0) & (exp.three != 0) & valid).sum())
    bad = out["final_mismatch"] + out.get("stopnow_mismatch", 0) + out.get("three_mismatch", 0) \
        + out.get("three_unsound", 0)
    out["ok"] = bad == 0
    if not out["ok"]:
        i = int(bad_final[0]) if bad_final.size else int(np.flatnonzero(
            ((got.stopnow != exp.stopnow) & valid).any(1) if got.stopnow is not None else
            ((got.three != exp.three) & valid).any(1))[0])
        out["witness"] = {"trace": bits[i, :lengths[i]].astype(int).tolist(),
                          "got_final": bool(got.final[i]), "exp_final": bool(exp.final[i])}
    return out


CLAIM = {"DFA": "equal", "P": "equal", "B+": "equal", "O": "equal", "B": "sound",
         "DeepDFA": None, "root": None}


def build_timed(cfg):
    import signal

    from common import BUILD_TIMEOUT_S

    def _alarm(signum, frame):
        raise TimeoutError(f"construction exceeded {BUILD_TIMEOUT_S} s")

    base = current_rss()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(BUILD_TIMEOUT_S)
    t0 = time.perf_counter()
    try:
        mon = build(cfg["monitor"], cfg["formula"], cfg["atoms"], cfg["alphabet"],
                    cfg.get("constraints"))
    finally:
        signal.alarm(0)
    c = time.perf_counter() - t0
    info = {
        "construction_s": c,
        "stages": getattr(mon, "stages", {}),
        "baseline_rss": base,
        "rss_after_build": current_rss(),
        "peak_rss_self_build": peak_rss_self(),
        "peak_rss_children_build": peak_rss_children(),
        "storage_bytes": mon.storage_bytes(),
        "stats": mon.stats(),
        "import_s": IMPORT_S,
    }
    return mon, info


def reference(cfg, mon):
    if cfg["monitor"] in ("DFA",):
        return mon
    if hasattr(mon, "table"):
        from monitors import DFAMonitor

        ref = DFAMonitor.__new__(DFAMonitor)
        ref.table, ref.alphabet, ref.atoms = mon.table, mon.alphabet, mon.atoms
        return ref
    return build("DFA", cfg["formula"], cfg["atoms"], cfg["alphabet"])


def family_gate(cfg, mon, bits, lengths):
    """Phase 2 (E3) gate. Reference: the direct evaluator of the family (no
    shared code with Spot or any monitor), on the timed traces plus biased,
    variable-length and directed gate traces. The DFA monitor is gated too, so
    the Spot table itself is checked at every size it builds. If
    cfg["spot_check"], non-DFA monitors are also compared with the Spot table."""
    import families

    claim = CLAIM[cfg["monitor"]]
    claim = "equal" if claim is None or cfg["monitor"] == "DFA" else claim
    ref = families.FamilyReference(cfg["family"], cfg["size"], cfg["atoms"])
    g = gate(mon, ref, bits, lengths, claim)
    extra = families.gate_traces(cfg["family"], cfg["size"], cfg["atoms"], cfg["L"], cfg["seed"])
    g["gate_traces"] = gate(mon, ref, *extra, claim)
    g["ok"] = g["ok"] and g["gate_traces"]["ok"]
    g["reference"] = "family evaluator"
    if cfg.get("spot_check") and cfg["monitor"] != "DFA":
        spot = reference(cfg, mon)
        g["vs_spot"] = gate(mon, spot, *extra, CLAIM[cfg["monitor"]])
        g["ok"] = g["ok"] and g["vs_spot"]["ok"]
    return g


# -------------------------------------------------------------- tasks -------
def task_timing(cfg):
    mon, info = build_timed(cfg)
    rows = []
    batches = list(cfg["batches"])
    feasible = {b: (mon.feasible(b) if hasattr(mon, "feasible") else True) for b in batches}
    if hasattr(mon, "check_exact"):
        info["deepdfa_exact_tensors"] = mon.check_exact()
        if not info["deepdfa_exact_tensors"]:
            return {**cfg, **info, "status": "gate_fail", "failure_reason": "DeepDFA tensors not 0/1"}
    nmax = max([b for b in batches if feasible[b]], default=0)
    if nmax == 0:
        return {**cfg, **info, "status": "cap",
                "failure_reason": "memory estimate exceeds cap at every batch size",
                "step_bytes": {b: mon.step_bytes(b) for b in batches}}
    bits, lengths = traces_for(cfg, nmax)
    t = time.perf_counter()
    if cfg.get("source") == "family":
        g = family_gate(cfg, mon, bits, lengths)
    else:
        ref = reference(cfg, mon)
        g = gate(mon, ref, bits, lengths, CLAIM[cfg["monitor"]])
        ctrl = control_traces(cfg)
        if ctrl is not None:
            g["controls"] = gate(mon, ref, *ctrl, CLAIM[cfg["monitor"]])
            g["ok"] = g["ok"] and g["controls"]["ok"]
    info["gate"] = g
    info["gate_s"] = time.perf_counter() - t
    if not g["ok"]:
        return {**cfg, **info, "status": "gate_fail"}
    order = np.random.default_rng(cfg["seed"]).permutation(len(batches))
    for i in order:
        b = batches[i]
        if not feasible[b]:
            rows.append({"batch": b, "status": "cap",
                         "failure_reason": f"DeepDFA step working set {mon.step_bytes(b)} B "
                                           f"+ 600 MB exceeds the 2.5 GB cap"})
            continue
        xb, lb = bits[:b, : int(lengths[:b].max())], lengths[:b]
        _, processed = mon.run(xb, lb, cfg["mode"])
        samples, inner = measure(lambda: mon.run(xb, lb, cfg["mode"]))
        t0 = time.perf_counter()
        letters = None
        if cfg["monitor"] in ("DFA", "DeepDFA"):
            from monitors import decode_letters
            dsamples, _ = measure(lambda: decode_letters(xb, cfg["alphabet"]), warmup=1, blocks=3)
            letters = float(np.median(dsamples))
        elif cfg["monitor"] in ("O", "B", "B+", "P"):
            dsamples, _ = measure(lambda: mon._traces(xb, lb), warmup=1, blocks=3)
            letters = float(np.median(dsamples))
        rows.append({"batch": b, "status": "ok", "samples_s": samples, "inner": inner,
                     "s_per_batch": float(np.median(samples)),
                     "s_per_trace": float(np.median(samples)) / b,
                     "processed_cells": processed, "offered_cells": int(lb.sum()),
                     "decode_s_per_batch": letters,
                     "peak_rss_self": peak_rss_self()})
    return {**cfg, **info, "status": "ok", "rows": rows, "peak_rss_self_end": peak_rss_self()}


def task_streaming(cfg):
    mon, info = build_timed(cfg)
    bits, lengths = traces_for(cfg, 16)
    ref = reference(cfg, mon)
    g = gate(mon, ref, bits, lengths, CLAIM[cfg["monitor"]])
    info["gate"] = g
    if not g["ok"]:
        return {**cfg, **info, "status": "gate_fail"}
    one = [(bits[i:i + 1], lengths[i:i + 1]) for i in range(16)]

    def call():
        tot = 0
        for xb, lb in one:
            tot += mon.run(xb, lb, "deployment")[1]
        return tot

    processed = call()
    per_trace = [mon.run(xb, lb, "deployment")[1] for xb, lb in one]
    samples, inner = measure(call)
    return {**cfg, **info, "status": "ok", "processed_cells": processed,
            "processed_per_trace": per_trace, "obs_per_trace": processed / 16,
            "samples_s_per_16": samples, "inner": inner,
            "s_per_trace": float(np.median(samples)) / 16}


def task_combined(cfg):
    K, b = cfg["K"], cfg["b"]
    bits, lengths = traces_for(cfg, K)
    chunks = [(bits[i:i + b], lengths[i:i + b]) for i in range(0, K, b)]
    if cfg.get("source") == "bpic2017":  # trim padding to each batch's own maximum
        chunks = [(x[:, :int(lb.max())], lb) for x, lb in chunks]
    base = current_rss()
    t0 = time.perf_counter()
    mon = build(cfg["monitor"], cfg["formula"], cfg["atoms"], cfg["alphabet"], cfg.get("constraints"))
    t1 = time.perf_counter()
    finals, prefix_bits = [], []
    for xb, lb in chunks:
        if cfg["monitor"] == "root":  # same computation as run(); keeps the per-step bits
            f, _, bits_out = mon._drive(xb, lb, True)
            finals.extend(f)
            prefix_bits.append(bits_out)
        else:
            finals.extend(mon.run(xb, lb, cfg.get("mode", "capacity"))[0])
    t2 = time.perf_counter()
    out = {**cfg, "status": "ok", "construction_s": t1 - t0, "monitoring_s": t2 - t1,
           "total_s": t2 - t0, "batches": len(chunks), "baseline_rss": base,
           "peak_rss_self": peak_rss_self(), "peak_rss_children": peak_rss_children(),
           "import_s": IMPORT_S}
    out.pop("constraints", None)
    # Gate after the timed region: final verdicts against the Spot table
    # (Phase 2 families: against the direct evaluator).
    if cfg.get("source") == "family":
        import families

        ref = families.FamilyReference(cfg["family"], cfg["size"], cfg["atoms"])
    else:
        ref = reference(cfg, mon)
    exp, pmism, nprefix = [], 0, 0
    for j, (xb, lb) in enumerate(chunks):
        lab = ref.labels(xb, lb)
        exp.extend(lab.final.tolist())
        if prefix_bits:
            valid = np.arange(xb.shape[1])[None, :] < lb[:, None]
            pmism += int(((prefix_bits[j].numpy() != lab.stopnow) & valid).sum())
            nprefix += int(valid.sum())
    mism = int(sum(a != b for a, b in zip(finals, exp)))
    out["gate"] = {"traces": K, "final_mismatch": mism, "ok": mism == 0 and pmism == 0,
                   "accepted": int(sum(exp))}
    if prefix_bits:
        out["gate"].update(prefixes=nprefix, stopnow_mismatch=pmism)
    if not out["gate"]["ok"]:
        out["status"] = "gate_fail"
    return out


def task_table(cfg):
    """Phase 2 (E3): Spot -> HOA parse -> split/minimise -> int32 table, without
    building any runner, so the table size and our parser's footprint are
    known even where the list-of-lists runner would exceed the RSS cap."""
    from monitors import letters_of
    from spot_dfa import build_table

    base = current_rss()
    t0 = time.perf_counter()
    tab = build_table(cfg["formula"], letters_of(cfg["atoms"], cfg["alphabet"]))
    dt = time.perf_counter() - t0
    out = {**cfg, "status": "ok", "construction_s": dt, "stages": tab.stages,
           "n_states": tab.n_states, "n_letters": tab.n_letters, "spot_states": tab.spot_states,
           "table_bytes": tab.table_bytes(), "baseline_rss": base, "rss_after_table": current_rss(),
           "peak_rss_self": peak_rss_self(), "import_s": IMPORT_S}
    # Check the table against the family evaluator on the gate traces.
    import families
    from monitors import DFAMonitor

    mon = DFAMonitor.__new__(DFAMonitor)
    mon.table, mon.alphabet, mon.atoms = tab, cfg["alphabet"], tuple(cfg["atoms"])
    ref = families.FamilyReference(cfg["family"], cfg["size"], cfg["atoms"])
    out["gate"] = gate(mon, ref, *families.gate_traces(cfg["family"], cfg["size"], cfg["atoms"],
                                                        cfg["L"], cfg["seed"]), "equal")
    if not out["gate"]["ok"]:
        out["status"] = "gate_fail"
    return out


def task_replay(cfg):
    """Phase 2, queue item 2: replay frozen root-network stop-now bits against
    the Spot table of the model formula (one-hot over the model's activity
    names plus 'other'). Deterministic, no timing claim; no root network is
    rebuilt. The bits are read from the frozen root.json of the pilot / PM run."""
    from spot_dfa import build_table, onehot_alphabet

    model = next(m for m in json.load(open(cfg["models"])) if m["id"] == cfg["model_id"])
    frozen = json.load(open(cfg["root_json"]))
    bits = frozen["bits"]
    if isinstance(bits, str):
        bits = json.loads(bits.replace("True", "true").replace("False", "false"))
    tests, acts = model["tests"], list(model["activity_names"])
    out = {**cfg, "tests": len(tests), "frozen_ok": str(frozen.get("ok")),
           "frozen_ref_prefix_mismatches": frozen.get("ref_prefix_mismatches")}
    alt = Path(cfg["root_json"].replace(".root.json", ".root.bits.json"))
    if alt.exists():
        out["bits_file_equal"] = json.load(open(alt)) == bits
    if cfg.get("hoa_path"):
        # Two-step replay: Spot already ran alone (own 2.5 GB address-space cap)
        # and wrote its HOA; the worker only parses and minimises it.
        import spot_dfa

        hoa_text = Path(cfg["hoa_path"]).read_text()
        spot_dfa.run_spot = lambda formula, *a, **k: hoa_text
    t0 = time.perf_counter()
    tab = build_table(model["formula"], onehot_alphabet(tuple(acts)))
    out.update(spot_build_s=time.perf_counter() - t0, dfa_states=tab.n_states, letters=tab.n_letters,
               spot_states=tab.spot_states, stages=tab.stages)
    other = len(acts)
    delta, acc = tab.delta, tab.accepting
    out["language_empty"] = not bool(acc.any())  # no accepting state reachable
    prefixes = mism = final_mism = traces_with_mism = 0
    len_mism = accepted_prefixes = 0
    first = None
    for i, (tr, row) in enumerate(zip(tests, bits)):
        if len(row) != len(tr):
            len_mism += 1
            continue
        q = 0
        bad = False
        for t, ev in enumerate(tr):
            q = int(delta[q, acts.index(ev) if ev in acts else other])
            prefixes += 1
            accepted_prefixes += int(acc[q])
            if bool(acc[q]) != bool(row[t]):
                mism += 1
                bad = True
                if first is None:
                    first = {"test": i, "prefix_len": t + 1, "frozen": bool(row[t]), "spot": bool(acc[q]),
                             "trace": tr[: t + 1][-12:]}
        if tr:
            final_mism += int(bool(acc[q]) != bool(row[-1]))
        traces_with_mism += int(bad)
    out.update(status="ok", prefixes=prefixes, stopnow_mismatch=mism, final_mismatch=final_mism,
               traces_with_mismatch=traces_with_mism, length_mismatch=len_mism,
               traces_in_frozen=len(bits), first_mismatch=first, accepted_prefixes=accepted_prefixes)
    return out


class MonaTimeout(Exception):
    pass


def _patch_mona(timeout_s):
    """Wrap ltlf2dfa 1.0.2's invoke_mona (used by the admission check in src/).

    The released function runs MONA with a hard-coded 30 s timeout and returns
    False on expiry, which output2dot then turns into
    "TypeError: argument of type 'bool' is not iterable". This wrapper keeps
    the released command and output handling, makes the timeout a parameter
    (default 30 s = released behaviour), raises MonaTimeout on expiry, and runs
    MONA in the worker's process group (no setsid) so the RSS watchdog and the
    worker kill also cover it. No file outside experiments/crisp is modified.
    """
    import subprocess

    import ltlf2dfa.ltlf2dfa as l2d

    def invoke_mona():
        cmd = ["mona", "-q", "-u", "-w", f"{l2d.PACKAGE_DIR}/automa.mona"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                encoding="utf-8")
        try:
            out, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise MonaTimeout(f"ltlf2dfa/MONA reference DFA not built within {timeout_s} s")
        return str(out).strip()

    l2d.invoke_mona = invoke_mona


def task_admission(cfg):
    from src.monitors.rulerunner.bounded import eventize_bounded_islands
    from src.monitors.rulerunner.equivalence import certify_rule_runner

    _patch_mona(cfg.get("mona_timeout_s", 30))
    t0 = time.perf_counter()
    try:
        if cfg["monitor"] == "O":
            r = certify_rule_runner(cfg["formula"])
            skel = None
        else:
            ev = eventize_bounded_islands(cfg["formula"])
            skel = ev.skeleton
            r = certify_rule_runner(skel)
        dt = time.perf_counter() - t0
        return {**cfg, "status": "ok", "admission_s": dt, "skeleton": skel,
                "language_equivalent": r.language_equivalent, "prefix_sound": r.prefix_sound,
                "online_equivalent": r.online_equivalent,
                "admitted": bool(r.language_equivalent and r.prefix_sound),
                "product_states": r.explored_product_states}
    except MonaTimeout as exc:
        return {**cfg, "status": "cap", "admission_s": time.perf_counter() - t0,
                "failure_reason": str(exc)}
    except Exception as exc:  # noqa: BLE001
        return {**cfg, "status": "not_admitted", "admission_s": time.perf_counter() - t0,
                "failure_reason": f"{type(exc).__name__}: {exc}"[:500]}


def main():
    cfg = json.loads(sys.argv[1])
    if "constraints_from" in cfg:  # real-log model: load constraints and formula
        path, mid = cfg["constraints_from"]
        model = next(m for m in json.load(open(path)) if m["id"] == mid)
        cfg["constraints"] = [c for _, c in model["constraints"]]
        cfg["formula"] = model["formula"]
    if cfg.get("source") == "family":  # Phase 2 (E3): formula and root constraints
        import families
        import spot_dfa

        f, atoms, alphabet, cons = families.spec(cfg["family"], cfg["size"])
        assert f == cfg["formula"] and list(atoms) == cfg["atoms"] and alphabet == cfg["alphabet"]
        cfg["constraints"] = cons
    if "spot_timeout_s" in cfg:  # Phase 2: Spot may use the full 900 s build cap
        import spot_dfa

        spot_dfa.run_spot.__defaults__ = (cfg["spot_timeout_s"], spot_dfa.MEM_CAP)
    task = {"timing": task_timing, "streaming": task_streaming, "combined": task_combined,
            "admission": task_admission, "table": task_table, "replay": task_replay}[cfg["task"]]
    try:
        out = task(cfg)
    except Exception as exc:  # noqa: BLE001
        import traceback

        import subprocess

        import spot_dfa

        status = "cap" if isinstance(exc, (TimeoutError, MemoryError, subprocess.TimeoutExpired)) else "error"
        if isinstance(exc, spot_dfa.SpotFailure) and cfg.get("source") == "family":
            status = "cap"  # Spot itself failed (address-space cap or error); see failure_reason
        out = {**cfg, "status": status, "failure_reason": f"{type(exc).__name__}: {exc}"[:800],
               "traceback": traceback.format_exc()[-2000:]}
    out.pop("constraints", None)
    if "formula" in out and len(out["formula"]) > 300:
        out["formula"] = out["formula"][:300] + "..."
    print(json.dumps(out, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
