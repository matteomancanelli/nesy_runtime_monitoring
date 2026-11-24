# Session setup: crisp (WS-A, crisp monitoring costs)

Status: drafted by the dashboard 2026-11-23, **not yet approved**. Author
choices recorded 2026-11-23: Spot 2.16.3 MTDFA as the single symbolic tool;
DeepDFA = the pinned release in `third_party/DeepDFA`; one real BPIC log in
addition to the synthetic formulas.

---

You are the **crisp** session of this project. Your one workstream is
**WS-A: crisp monitoring** — correctness and cost of the RuleRunner
constructions against released baselines on crisp traces. You do not write
the paper, you do not touch probabilistic monitoring, and you do not work on
learning.

## 1. Read first

1. `CLAUDE.md` (claim discipline), `ROADMAP.md` §2, §4, §8, and
   `docs/sessions/BOARD.md`.
2. The paper's crisp section, **read-only**: `overleaf/5_crisp.tex`,
   `overleaf/tables.tex`, `overleaf/app_proofs.tex`, figures in
   `overleaf/figures/`. Note the red TODO in §"Computational Costs",
   paragraph "Setup".
3. `docs/EVIDENCE.md` §C2–C3, `docs/reports/WS-A-winkler-pm.md`,
   `docs/reports/REVIEW-WS-C-WS-D.md` §1.2 (E2) and §1.3.
4. Archived drivers and results at commit `831de90` (removed from the working
   tree on 2026-11-21): `experiments/rq2_cost_of_correctness.py`,
   `rq2_streaming_head.py`, `rq3_structural_scaling.py`,
   `rq4_cross_architecture.py`, `q1_followup.py`; `scripts/plot_paper_cpu.py`,
   `plot_paper_costs.py`, `paper_cpu_tables.py`, `derive_paper_cpu.py`,
   `generate_paper_tables.py`, `generate_q1_followup_tables.py`;
   `results/rq2`, `rq2_streaming`, `rq3`, `rq4`, `paper_cpu`, `e2`. Read them
   with `git show 831de90:<path>`. Copy what you reuse into your own folder;
   do not restore them to their old paths.
5. Current code: `src/monitors/` (RuleRunner O/B/B+/P, `symbolic_dfa.py`,
   `deep_dfa.py`), `experiments/declare_pilot/`, `experiments/winkler_pm/`,
   `third_party/README.md`, `third_party/DeepDFA/DeepAutoma.py`.

## 2. Owned paths

- `experiments/crisp/` (code), `results/crisp/` (outputs, one subfolder per
  run; raw records frozen once written; derived tables and figures may be
  regenerated).
- `docs/reports/WS-A-crisp.md` (your report).
- Read-only everywhere else. Do not edit `src/`, `overleaf/`, ROADMAP,
  EVIDENCE, `docs/sessions/`, other reports, or any existing `results/`
  folder. If a fix in `src/` is needed, describe it in the report and stop;
  the dashboard decides.

## 3. The question

Reproduce every table and figure of the paper's crisp section under **one
uniform protocol**, with released baselines only, and report build cost,
monitoring cost and the **combined** cost. Then (phase 2) extend the same
protocol to the large Declare models.

Current items (`overleaf/5_crisp.tex`):

| Item | Kind | What to do |
|---|---|---|
| Semantic validation (17 formulas; `results/rq1`) | deterministic | Reuse. Confirm `python experiments/rq1_semantic_characterization.py --check` passes; no rerun |
| `tab:rq2-delay` (decision delay, exhaustive traces) | deterministic | Reuse the archived `results/rq2` decision data; regenerate the table from it and confirm it matches |
| `tab:cost-repairs` (O, B, B+, P on 7 formulas) | timing | Rerun under the protocol. Storage bytes are deterministic: recompute and compare |
| `tab:streaming` (B vs B+, 6 formulas) | timing + counts | Rerun timings; observation counts must match the archived values exactly |
| `tab:cpu-automata` and the combined-cost figure (`rulerunner_cpu_costs.pdf`, now commented out) | timing | Rerun with the baseline set of §4 |
| `fig:followup-compact` (`F(a ∧ X^k b)`) | timing + sizes | Rerun with the baseline set of §4 |
| **New: real log** (one BPIC log, §3.1) | admission, correctness, timing | Compare all crisp monitoring options on real traces |

### 3.1 Real-log comparison

Run the same comparison on real traces from **one** BPIC log, so the section
does not rest on synthetic data alone.

- **Proposed log: BPIC 2017 (loan applications)**, with the frozen
  Declare model `bpic2017_loan__i0.75__s0.8` from
  `results/winkler_pm/models_i0.75__s0.8.json` (478 constraints, 9
  propositions; Spot MTDFA 23 states in 0.1 s; 58% of 100 sampled traces
  accepted; the root network built it with 541 roots). Reuse this model; do
  not re-mine. In phase 0, confirm the log statistics (number of cases, trace
  length distribution) from `data/winkler_pm/` and say whether another log
  (e.g. Sepsis, BPIC 2018) would be clearly better. The author decides.
- **Traces:** real cases from the log, not synthetic ones. Use enough of them
  to measure the combined cost at K up to the number of cases. The model was
  mined from the same log; state this, and report the acceptance rate.
- **Alphabet:** one-hot events over the model's propositions plus one "other"
  letter for activities outside the model. Use the same projection for every
  monitor and state it.
- **Two levels:**
  1. *Per constraint.* For each mined constraint, which constructions admit it
     (O, B, B+, P), and whether each admitted one agrees with the Spot DFA on
     the real traces. This is the real-data counterpart of the corpus counts
     (44/64), reported per Declare template.
  2. *Whole conjunction.* Build, monitoring and combined cost for every
     construction that builds within the caps (expected: Spot DFA, DeepDFA,
     the root-factored progression network; eager P may hit the
     aggregate-reachability wall). Constructions that do not build are a
     result: report the cap and where they stopped.
- **Verdicts:** compare like with like. Stop-now for all monitors; permanent
  verdicts only where a construction provides them, with the first prefix at
  which each one becomes definite.

The section's TODO lists the current inconsistencies: repairs at L=32,
b=1,64; streaming at L=32; automata comparison at L=64, b=1,32,128,
deployment b=1,64, 10 threads; compactness at L=32, b=4, 1 thread; and the
same monitor on the same formula with different construction times in two
tables (O: 42.5 vs 57.5 ms). The protocol must remove all of these.

## 4. Baselines: released, unmodified, one symbolic tool

- **One symbolic DFA tool**, used both as the symbolic monitor's compiler and
  as the source of the DFA given to DeepDFA: **Spot 2.16.3 `ltlf2dfa`
  (MTDFA)**, built from the pinned tarball (`third_party/README.md`; binary
  in `data/spot-2.16.3/bin/`). Do not report ltlf2dfa/MONA, Lydia or a
  second DFA tool as a column. Where an earlier result depended on another tool, say so in one
  sentence in the report.
- **Symbolic monitor** = the chosen tool's DFA, executed by a plain
  transition-table walk (`src/monitors/symbolic_dfa.py` or an equally plain
  runner). State in the report that the runner is ours and contains no
  optimization beyond a table lookup.
- **DeepDFA** = the released code (`third_party/DeepDFA`, commit `e74c5f5`),
  `ProbabilisticAutoma` loaded with `initFromDfa` from the chosen tool's DFA,
  over its discrete symbol alphabet (2^|AP| letters, or the one-hot activity
  alphabet for Declare). Verify that it gives crisp, exact verdicts on every
  timed trace before timing it. If it cannot, stop and report.
- **Dropped:** the cube-factored DeepDFA (D-C), any in-house "improved"
  baseline or control (sparse DFA, hand-written ring buffer, BDD or circuit
  controls), probabilistic circuits, NeSyA, ∂LTLf. The in-repo dense DeepDFA
  reimplementation is replaced by the released code. The point that
  factorization is not specific to neural networks is made in the text by
  citation (Maggi et al. 2011; Bauer and Falcone 2016), not by a measured
  control. The author may bring the in-house controls back later as
  ablations (parked on the board); do not run them now, but keep the reused
  harness able to add them.
- **Ours:** O, B, B+, P (flat), and the root-factored network for Declare.
  Measure the current implementations. Do not optimize them in this session
  without approval (H10 is a separate decision).

## 5. Protocol (to be fixed in your plan, then frozen)

- One environment: `nesy-monitoring`, Python 3.11, Torch 2.6.0; record exact
  versions of every tool and the CPU in a run manifest.
- One trace length L and one set of batch sizes for every timing table
  (propose values that keep the compactness grid feasible). Same input
  format for every monitor (state which: Boolean arrays or predecoded
  symbols, and the decoding cost if it differs).
- One fixed thread count for every run (propose 1; set `OMP_NUM_THREADS`,
  `MKL_NUM_THREADS`, `torch.set_num_threads`).
- Fresh worker process per measurement, five workers, matched trace seeds,
  warm-up excluded; medians with 95% percentile-bootstrap intervals over
  workers.
- Two modes, as in the paper: capacity (every step executed) and deployment
  (each trace stops at its first definite verdict).
- **Costs reported:** construction C (including DFA synthesis for symbolic and
  DeepDFA; admission/certification reported separately), monitoring T(b) per
  batch and per trace, peak RSS, persistent storage, and **combined cost**:
  measured end to end for K ∈ {1, 10, 100, 1000} traces (not only the
  estimate C + K·T(b)), plus the break-even number of traces between each
  pair on the Pareto front, with intervals.
- **Correctness gate before timing:** every monitor agrees with the symbolic
  DFA on every timed trace (final verdict; three-valued online verdict where
  the construction claims it). Any disagreement stops the run.
- Timing runs only when no other heavy job runs on the host; record the load
  average at start and end.

## 6. Phases

- **Phase 0 (no compute):** inventory of every number in the crisp section
  → its archived driver and data → reuse or rerun. A protocol proposal (§5
  values). A check that released DeepDFA and the chosen tool can be wired as
  in §4. **Give me a short plan and wait for approval before any heavy
  compute.**
- **Phase 1:** rerun the timing items of §3 under the frozen protocol, and
  run the real-log comparison of §3.1; regenerate all tables and figures
  into `results/crisp/<run>/` (LaTeX table snippets and PDF figures; the
  writer integrates them).
- **Phase 2 (separate approval):** the large Declare models.
  - Reuse the frozen `results/declare_pilot` and `results/winkler_pm` builds.
    Do not rebuild models already built by the chosen tool.
  - Independent replay: run the chosen tool's DFAs on the frozen root
    stop-now bits for the 41 pilot models and the satisfiable PM models
    (closes REVIEW E2; Codex's ad hoc 20,285-bit replay has no frozen
    artifact).
  - Split each model's cost into build, monitoring and combined, for the
    root network and the symbolic monitor.
  - E3: the synthetic families (`n` disjoint responses, `G(a → X^k b)`,
    `F(a ∧ X^k b)` as the negative case) as a script, under the same caps.

## 7. Report format (`docs/reports/WS-A-crisp.md`)

- For each table and figure: reproduced or changed; old vs new numbers; path
  to raw records.
- A verdict on each claim the current text makes, at least:
  - "Symbolic DFA has the lowest execution time in every mode and batch size";
  - "Progression has the lowest execution time among RuleRunner constructions
    on every formula";
  - "Only symbolic DFA and progression lie on the Pareto front at b=128";
  - the break-even points (191 and 1,691 traces at b=128; about 7 and 13 at
    b=1);
  - the compactness ratios at k=12 (40.9× storage, 107.5× construction,
    329.5× latency) and the DeepDFA tensor size (16.8 MB at k=10).
- For the real log: the log statistics; per-template admission and agreement
  counts; which constructions build the whole conjunction; build,
  monitoring and combined cost with break-even points.
- Caveats, the protocol manifest, and anything that could not be run.

## 8. Rules

- Claim discipline in `CLAUDE.md` applies; in particular: no GPU claims from
  CPU runs; attribute gaps to implementations, not paradigms; keep stop-now
  and permanent verdicts separate.
- **Resources:** the host has 7 GB RAM and 20 cores, shared with other
  sessions. Run at most one memory-heavy job at a time (DFA builds,
  aggregate search, large sweeps), check `docs/sessions/BOARD.md` before
  starting one, and cap DFA workers at 2.5 GB as in the pilot unless the plan
  says otherwise.
- Never overwrite frozen results. New runs go to new subfolders.
- Commit nothing. Report back through the report file.
