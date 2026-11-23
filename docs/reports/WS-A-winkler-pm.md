# WS-A: rebuild of Winkler et al.'s PM benchmark (H1)

Session report, 2026-11-22. For the author to merge into ROADMAP §4/§6 and
EVIDENCE. Code is in [experiments/winkler_pm/](../../experiments/winkler_pm/)
(commands in its README). Raw results are in
[results/winkler_pm/](../../results/winkler_pm/), with one derived `summary.md`
per run directory. The paper is `papers/Winkler_ProgMon_2609.32912.pdf`.

## Verdict

| ID | Verdict | One line |
|---|---|---|
| H1 | **Not supported on the rebuilt benchmark** | On 120 rebuilt models (80 plain Declare conjunctions, 40 in the paper's literal G form), no model is one where the root network builds and no DFA tool does. Spot 2.16.3's MTDFA backend, the one Winkler et al. used, builds all 80 plain models in at most 22 s, and Lydia builds 79. The one Lydia failure (bpic2015_m5, s0.8) is the only model where the root network beats Lydia and Spot 2.12, and MTDFA builds it in 16 s. The root network is correct (0 mismatches at every prefix) and builds every plain model in at most 75 s (peak 1.1 GB, measured on the largest models), so it scales, but it does not separate. Read for D4: C3 remains a proposition, not a practical headline, on this benchmark. |

## Setup

- **No released data.** Winkler et al. mention supplementary material but give no
  link to formulas or traces. We did not contact the authors (author decision). The
  set is rebuilt from the paper's description (§Evaluation and appendix):
  - all IEEE Task Force event logs;
  - Declare4Py mining;
  - the LTLf conjunction monitored on 100 random traces per log;
  - a 180 s cap per formula/trace pair.
- **Logs.** All 20 real-life XES logs on tf-pm.org: BPIC 2011, 2012, 2013 (3),
  2015 (5), 2017, 2018, 2019, 2020 (5), Road Traffic Fines and Sepsis. 1138 MB,
  MD5-checked against 4TU.ResearchData (`download_manifest.json`).
  - **Excluded:** BPIC 2014 and 2016 (published only as CSV, and Declare4Py mines
    XES) and the synthetic Process Discovery Contest collections.
  - BPIC 2017, 2018 and 2019 do not fit in memory in pm4py. They are mined from a
    slim XES (case id, activity, timestamp; `slim_xes.py`). On Sepsis this gives
    the same constraints and verdicts.
- **Mining.** Declare4Py 2.2.0 in an isolated venv
  (`requirements-declare4py.txt`), with the documented discovery example:
  `consider_vacuity=False, max_declare_cardinality=3`, and `min_support` at 0.2
  and 0.8. Winkler et al. state no parameters.
  - **Calibration.** `itemsets_support` sets the proposition count, the only model
    statistic the paper reports. The documented 0.9 gives a mean of 4.2 and a
    maximum of 10 propositions per model. Lowering it to **0.75** gives **7.5 / 18**,
    against Winkler's **7 / 24**, so 0.75 is the primary setting and 0.9 is kept.
    Proposition counts per support are in `activity_frequencies.json`.
- **LTLf translation.** Declare4Py's `LTLTemplate` formulas where it has them,
  standard formulas for the remaining templates. Three Declare4Py formulas disagree
  with Declare4Py's own checker and are replaced: Alternate Precedence (agrees on
  0/100 traces), Not Chain Response (strong next at the last event) and Chain
  Precedence (allows the target as the first event). Every translated constraint is
  then checked against Declare4Py's `ConstraintChecker` on all 100 sampled traces:
  **2,327,400 verdicts, 0 disagreements** across the four settings
  (`models_*.translation_check.json`).
- **Tools and caps.** The pilot workers in
  [declare_pilot/measure.py](../../experiments/declare_pilot/measure.py) are
  reused unchanged:
  - **root network:** 600 s;
  - **ltlf2dfa/MONA and Lydia:** 180 s and a 2.5 GB address-space cap each.

  Two Spot routes are added, with the same caps:
  - **Spot 2.12:** `ltlfilt --from-ltlf | ltl2tgba -D -C | autfilt --to-finite`
    (`spot_worker.py`);
  - **Spot 2.16.3 `ltlf2dfa`:** the MTDFA backend Winkler et al. used
    (`spot_mtdfa_worker.py`, built from the release tarball; see
    [third_party/README.md](../../third_party/README.md)).

  A DFA tool solves a pair when it builds the DFA within its caps. Monitoring is
  then negligible: in Winkler et al., over 90% of DfaMon time is construction. The
  root network solves a pair when, within 600 s, it builds the network, monitors
  all 100 traces in one batch and passes the reference check below.
- **Correctness reference.** Inside the root worker, the network's stop-now verdict
  at every prefix is compared with a conjunction of independent per-constraint
  progression engines.
- **Host.** WSL2, 20 cores, 7 GB RAM, CPU only. Workers run one at a time,
  single-threaded. Winkler et al. used 10 cores and 32 GB.

## Dataset against Winkler et al.

| Quantity (mean / max) | i0.75, s0.2 | i0.75, s0.8 | i0.9, s0.2 | i0.9, s0.8 | Winkler et al. |
|---|---|---|---|---|---|
| models / pairs | 20 / 2000 | 20 / 2000 | 20 / 2000 | 20 / 2000 | ~36 / 3637 |
| propositions | 7.5 / 18 | 7.5 / 18 | 4.2 / 10 | 4.2 / 10 | 7 / 24 |
| constraints | 541 / 1978 | 343 / 1249 | 152 / 616 | 127 / 534 | not stated |
| formula DAG nodes | 1753 / 6389 | 1045 / 3764 | 499 / 1910 | 405 / 1559 | size 2000 / 12000 (unit not stated) |
| trace length | 27.7 / 1432 | 27.7 / 1432 | 27.7 / 1432 | 27.7 / 1432 | 18 / 1350 |

Our 20 logs give 2000 pairs per setting. Winkler's 3637 pairs imply about 36
conjunctions, so their mining produced more models per log, or used logs we
excluded. The paper does not say which.

## Results: plain Declare conjunction

Formula/trace pairs solved within the caps (out of 2000 per setting):

| Setting | Root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | Root builds, no DFA tool does |
|---|---|---|---|---|---|---|
| **i0.75, s0.2** (primary) | 1700 | 1000 | **2000** | 1000 | **2000** | 0 models |
| i0.75, s0.8 | **2000** | 1200 | 1900 | 1000 | **2000** | 0 (bpic2015_m5: root and MTDFA only) |
| i0.9, s0.2 | 2000 | 1800 | 2000 | 1800 | 2000 | 0 |
| i0.9, s0.8 | 2000 | 1800 | 2000 | 1800 | 2000 | 0 |
| Winkler et al. (of 3637) | ProgMon 3535 | — | 2621 | — | 2621 | — |

Per-model tables are in `results/winkler_pm/run_<setting>/summary.md`.

- **Correctness.** The root network's stop-now verdict agrees with the
  per-constraint progression reference at **every prefix**: 0 mismatches over
  40,931–55,414 prefixes per setting.
- **Spot 2.16.3 (MTDFA) never fails.** It builds all 80 plain models; the slowest
  takes 22 s (bpic2015_m5, s0.2) and every other one under 17 s. Its state counts are
  Lydia's minus the constants it does not count as states: one rejecting sink, plus
  an accepting one where present. We checked this on the 9 smallest s0.8 models.
- **Lydia almost never fails.** It builds 79 of 80 plain models. The largest take
  32 s (i0.75, s0.2) and 10 s (i0.75, s0.8). The one failure is bpic2015_m5 at
  s0.8 (1249 constraints, 18 propositions): BDD "out of memory" at the 2.5 GB cap,
  and again at 5 GB (see diagnostics).
- **At min support 0.2, most models are unsatisfiable.** Lydia returns a one-state
  DFA on 18 of 20 models at i0.75 and 14 of 20 at i0.9. Wherever the root network
  finishes on these models (15 and 14), no test prefix is accepted, so the
  languages are empty, not universal. Low-support constraints contradict each other, and an unsatisfiable
  conjunction collapses early in Lydia's compositional construction. The models at
  s0.8 are all satisfiable: 2–997 Lydia states.
- **MONA and Spot 2.12 fail on the large models**, but for reasons specific to each
  implementation, not because a DFA is infeasible:
  - **ltlf2dfa** stops MONA at a hard-coded 30 s (`communicate(timeout=30)`) and
    then raises a `TypeError`. Every MONA failure stops at 30.4 s.
  - **Spot 2.12's LTL→TGBA route** hits its compiled-in limit of 32 acceptance sets
    ("too many acceptance sets used").
- **The root network's misses are monitoring time, not construction.** Building
  the network (graph + tensors) takes at most 31 s in any plain setting. The three
  600 s timeouts (bpic2015_m2, m4, m5 at i0.75, s0.2) all build and finish with a
  longer cap (diagnostics).

**The one model that separates the root network from Lydia and Spot 2.12.** bpic2015_m5 at i0.75, s0.8: 1249 constraints, 18
propositions and 30,529 formula characters, 2.5 times Winkler's maximum size if size
is in characters.

| Tool | Outcome |
|---|---|
| Lydia | BDD out of memory at 2.5 GB, and again at 5 GB (4.4 GB peak) |
| ltlf2dfa/MONA | 30 s internal timeout |
| Spot 2.12 | 180 s timeout; with 600 s, the 32-acceptance-set limit after 415 s |
| Spot 2.16.3 (MTDFA) | **builds: 209 states in 16 s** |
| Root network | 1276 roots, 7.1 M nonzero weights; build 28 s, monitoring 148 s, wall 568 s (under the 600 s cap); 719 MB peak; 0 mismatches |

## Results: Winkler et al.'s stated form G(ψ1 ∧ … ∧ ψn)

The appendix states that every PM instance has the form G(⋀ψi). Read literally,
the whole conjunction sits under G. We ran this reading at i0.75 (`wrap_g.py`):
- the DFA tools get G(⋀ψi);
- the root network and the reference get the equivalent ⋀G(ψi).

| Setting | Root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | Root builds, no DFA tool does |
|---|---|---|---|---|---|---|
| i0.75, s0.2, G | 1400 | 1000 | **2000** | 1000 | **2000** | 0 |
| i0.75, s0.8, G | 1500 | 1300 | 1900 | 1000 | 1600 | 0 |

- **The literal reading is semantically degenerate.** G(Existence a) = G F a forces
  `a` at the last event; G(Init a) = G a. Lydia returns at most 3 states on every
  model. Wherever the root network finishes (15 models at s0.8, 14 at s0.2), **no
  test trace is accepted**, except on bpic2013_open_problems at s0.8, where
  G(a0) holds on 39% of traces.
  Spot's `ltlf2dfa` + `autfilt --is-empty` confirms that the language over nonempty
  traces is empty on 7 of the 9 smallest s0.8 models. Either the appendix notation
  is loose and Winkler et al. monitored the plain conjunction, or their instances
  degenerate in the same way; the paper does not let us tell. We treat the plain
  conjunction as the primary reading.
- **The G form is the only place MTDFA fails:** 180 s timeouts on bpic2015_m2–m5
  at s0.8. Lydia builds m2–m4. On m5 at s0.8, Lydia (memory cap), MTDFA (timeout)
  and the root network (600 s timeout) all fail.
- **The root network times out on 5–6 large models.** Here its construction is
  small (at most 10 s) and monitoring at most 54 s, but the worker's per-constraint
  progression reference on G(ψi) dominates the wall time. With a 3600 s cap,
  bpic2018_cap at s0.8 finishes: build 14 s, monitoring 134 s, wall 796 s,
  0.66 GB peak. So about 650 s is the reference check.
- 0 mismatching prefix verdicts where the root network finishes.

## Cap diagnostics

Reruns of single cells with the same workers (`diagnose.py`, `results/winkler_pm/diag/`),
with GNU time peak RSS:

| Cell | Cap | Outcome |
|---|---|---|
| Lydia, bpic2015_m5 (i0.75, s0.8) | 5 GB, 180 s | out of memory after 33 s, 4.4 GB peak |
| Spot 2.12, same model | 5 GB, 600 s | 32-acceptance-set limit after 415 s, 0.6 GB peak |
| Root, same model | none, 1200 s | ok: build 25 s, monitoring 147 s, wall 571 s, **0.72 GB peak** |
| Root, bpic2015_m2 (i0.75, s0.2) | none, 3600 s | ok: build 36 s, monitoring 291 s, wall 888 s, 0.89 GB |
| Root, bpic2015_m4 (i0.75, s0.2) | none, 3600 s | ok: build 40 s, monitoring 275 s, wall 941 s, 0.92 GB |
| Root, bpic2015_m5 (i0.75, s0.2) | none, 3600 s | ok: build 74 s, monitoring 782 s, wall 1563 s, 1.09 GB |
| agg, bpic2017_loan (i0.9, s0.2) | none, 200 s | ok alone: 300,001+ sets in 32 s, **5.15 GB peak** |
| Root, bpic2018_cap (i0.75, s0.8, G) | none, 3600 s | ok: build 14 s, monitoring 134 s, wall 796 s, 0.66 GB |

- **Root wall time.** It is build, plus single-threaded batched monitoring of all
  100 traces up to the longest one, plus the reference check (the remainder).
  Construction alone stays under 75 s on every model we have built.
- **The root worker has no memory cap.** Its peak (0.7–1.1 GB) is well under the
  2.5 GB given to the DFA tools, so the asymmetry does not decide any cell.
- **agg.** The aggregate-reachability worker (`agg`, the pilot's permanence probe)
  was killed by the OOM killer on the i0.9 runs while the miner ran concurrently.
  Alone it succeeds, at 5.15 GB. On the largest i0.75 models it needs more than this
  7 GB host has. It does not affect any solved-pair count.

## Caveats

- **Not the same instances.** No formulas or traces were released, so this is a
  rebuild from the paper's description, not a replication. The paper does not
  state:
  - Declare4Py's mining parameters (we used the documented example, calibrated
    `itemsets_support` to the paper's proposition statistics, and kept the
    documented value as a second setting);
  - the translation (they cite "a standard translation"; ours agrees with
    Declare4Py's checker on 2.33 M verdicts);
  - the formula-size unit;
  - how about 36 conjunctions arise from the logs (we get 20 per setting).

  Our formulas are larger than theirs: at the primary setting, the mean is 14,430
  characters and the maximum 54,168, against their size 2000 / 12000. Yet Lydia
  builds almost all of them, while it failed on 28% of their pairs. The gap is
  probably in the instances, which we cannot check.
- **Excluded logs.** BPIC 2014 and 2016 (CSV only) and the Process Discovery
  Contest sets (synthetic).
- **Slim logs.** BPIC 2017–2019 were mined from slim XES (case id, activity,
  timestamp). This is an equivalence checked on Sepsis, not on those logs.
- **Unsatisfiable models.** At min support 0.2 most conjunctions are
  unsatisfiable. DFA tools then return trivial automata. A monitor with
  anticipation (Winkler's ProgMon, or a DFA) reports permanent violation at the
  first event. The root network's stop-now verdict is "not accepted now" at every
  prefix: correct, but not anticipatory. Root-level permanent violation (the `agg`
  probe) is sound but incomplete.
- **Implementation limits, not paradigm limits.** The MONA failures come from
  ltlf2dfa's 30 s internal timeout, and the Spot 2.12 failures from Spot's
  compiled-in limit of 32 acceptance sets on its LTL→TGBA route. Both are
  properties of those released implementations. Spot 2.16.3's MTDFA route, the
  backend Winkler et al. used, has neither limit and builds every plain model.
- **Caps.** The pilot's caps were kept: root 600 s and no memory cap; DFA tools
  180 s and 2.5 GB. The host has 7 GB, Winkler's 32 GB. Lydia's failure on
  bpic2015_m5 persists at 5 GB; we could not test 32 GB. The root worker's 600 s
  includes monitoring and a correctness reference that a DFA cell does not pay.
- **Timings are CPU-only and single-threaded,** on a shared WSL2 host. During the
  i0.75, s0.2 run another session's jobs (about 1.3 GB) were running.
  Construction-time comparisons are indicative.
- **The G form is our literal reading** of the appendix, run as a sensitivity
  analysis.
- **Rerunning on their instances.** If Winkler et al.'s instances become available,
  `run.py` (plus `run.py ... spotmt`) and `analyze.py` take them unchanged once they
  are converted to the `models.json` format.

## Files

- Code: [experiments/winkler_pm/](../../experiments/winkler_pm/)
  - `fetch_logs.py`, `slim_xes.py`, `mine.py`, `mine_all.py`, `activity_stats.py`
  - `build_models.py`, `wrap_g.py`
  - `run.py`, `spot_worker.py`, `spot_mtdfa_worker.py`, `diagnose.py`, `analyze.py`
- Data: `data/winkler_pm/` (git-ignored; raw and slim XES), Spot 2.16.3 in
  `data/spot-2.16.3/`.
- Results: [results/winkler_pm/](../../results/winkler_pm/)
  - `download_manifest.json`, `activity_frequencies.json`, `mined/` (80 mined
    models), `mining*.log`
  - `models_<setting>.json` and `.translation_check.json`
  - `run_<setting>/` (results.jsonl, verdict bits, summary.md); `spotmt_<setting>/`
  - `diag/`, `diag.log`
- Settings: `i0.75__s0.2` (primary), `i0.75__s0.8`, `i0.9__s0.2`, `i0.9__s0.8`,
  `i0.75__s0.2__G`, `i0.75__s0.8__G`.
