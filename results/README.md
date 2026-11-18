# Active results layout

Only artifacts produced by the redesigned E0+ evaluation belong here. The July
CPU/GPU CSVs, figures, and corresponding scripts have moved to `to_delete/old/`; they are
historical diagnostics and are not submission evidence.

```
results/
├── rq1/       frozen exact semantic characterization (CSV + JSON manifest)
├── e2/        fresh-process instrumentation smoke (not paper measurements)
├── rq2/       Phase E3 cost-of-correctness raw records and summaries
├── rq3/       Phase E4 structural-scaling raw records and summaries
├── rq4/       validated historical Phase E5 CPU block and CUDA audit
├── rq2_streaming/  new matched CPU step/readout measurements and source bundle
├── q1_followup/ workflow products, matched factored baselines, arrival-clock costs
├── paper_cpu/ derived lifetime/ratio/Pareto results and validation audit
├── q3_probabilistic_pilot/ initial arithmetic probability and learning checkpoint
├── q3_probabilistic_baselines/ sparse/circuit controls and 45 CPU workers
├── q3_capabilities/ consolidated three-capability evidence and source archive
├── q3_contracts/ four-family learning extension, exact audits and negative results
├── q3_nesya/ official pinned baseline, audit/confidence/learning and 135 CPU workers
├── nesya_semantic_corpus/ exact final-language correspondence for 17 corpus formulas
└── nesya_dtype_sensitivity/ separate float32 CPU comparison with source provenance
```

`rq1/rq1_characterization.{csv,json}` is not a timing result. It is the
versioned exact-product semantic gate for original, bounded-default,
bounded-exact-online, and progression RuleRunner. Regenerate or validate it
with:

```bash
python experiments/rq1_semantic_characterization.py
python experiments/rq1_semantic_characterization.py --check
```

`e2/e2_instrumentation_smoke.{csv,json}` validates cold-compilation stages,
representation statistics, resource supervision, and peak-memory collection
for all twelve monitor configurations. Regenerate it with:

```bash
python experiments/e2_instrumentation_smoke.py
```

It is explicitly labeled as an infrastructure smoke artifact and must not be
used as final performance evidence.

`rq2/` contains the Phase E3 cost-of-correctness run: native compilation,
paired batch-1/batch-64 runtime, separately timed offline certificates,
exhaustive decision-lag rows, summaries, a manifest, and an overview figure.
Regenerate all raw measurements or only derived summaries with:

```bash
python experiments/rq2_cost_of_correctness.py
python experiments/rq2_cost_of_correctness.py --summarize-existing
```

The original manifest retains its candidate label. The paper now uses these
CPU measurements after read-only summary, pairing, and implementation audits;
see `paper_cpu/validation.json` and [CPU integration](../docs/paper/PAPER_FOLLOWUP.md). Missing hardware
metadata alone does not require rerunning the grid. The bounded exact-head
batch path returns final verdicts without evaluating the head per prefix.

`rq3/` contains the five Phase E4 structural panels, their compiled artifact
statistics, bootstrap summaries, manifest, and overview figure. Regenerate it
with `python experiments/rq3_structural_scaling.py`. Its tree-shape and state-growth CPU
results are integrated, with worker versions recovered from provenance. The
guard-complexity and scan panels remain with the companion automata paper.

`rq4/` contains raw native-compilation and runtime rows for capacity
end-to-end, capacity predecoded/native-interface, and deployment end-to-end
modes; absolute bootstrap summaries; explicitly symbolic-relative cold-start
comparisons; a historical manifest; and an overview figure. The old zero-RSS Pareto
summary is quarantined in `to_delete/results/rq4/`; use the corrected CPU-only
`paper_cpu/pareto.csv`. Regenerate the CPU grid with:

```bash
MPLCONFIGDIR=/tmp/matplotlib-rq4 \
  python experiments/rq4_cross_architecture.py --devices cpu
```

The recorded CPU block was validated and is used within its own measured
environment. The historical run had no effective CUDA success,
so requested accelerator cells are explicit `unsupported` rows; they are not
GPU measurements. GPU experiments are deferred.

The archived suite is documented in `to_delete/old/README.md`. Historical uncertainty/calibration results remain in `artur_future_work/results/`.
Current arithmetic RuleRunner capability evidence is in the parent Q3 directories;
the fork data are not used as current evidence.

`rq2_streaming/` records five fresh paired workers per six bounded-admitted
formulas and one directed profile, with separate streaming/readout timing,
canonical decision checks, software/thread settings, and the actual source ZIP.
`paper_cpu/` contains 144 paired relative latencies, 144 conditional native-cost
lifetime estimates, 168 corrected Pareto rows, the numerical CILP collision,
artifact hashes, method audit, and a snapshot of the current analysis code.
Regenerate derived CSVs with `python scripts/derive_paper_cpu.py`; validate
without timing reruns using `python scripts/validate_paper_cpu_results.py`.

`q1_followup/` contains 128 final-language products for 64 workflow specifications,
64 bounded-admission/replay checks,
245 compactness-grid rows (210 measurements, 35 deliberate grid caps),
35,200 derived event-arrival delays, and 30 directed default/exact streaming rows.
Each panel has recoverable source provenance; raw CSVs are hashed in its manifest.
See [Q1 follow-up](../docs/paper/Q1_FOLLOWUP.md) for the corpus source, symbolic controls, measurement
boundaries, and limitations. Validate without timing reruns with
`python scripts/generate_q1_followup_tables.py --check`.

For Q3 assumptions, evidence and reproduction commands, start with the
[capability documentation](../docs/q3/Q3_PROBABILISTIC_PLAN.md). Preserve original
JSON/CSV records and source archives when rerunning. `q3_capabilities_attempts/`
retains the source-only failed driver checkpoint; it contains no completed run.

`q3_contracts/` contains 16 configurations, 80 streaming fits and 20 paired
sparse-automaton fits, a fixed teacher calibration per family, exact
probability/gradient/Boolean audits and actual storage measurements, with
source/archive and raw-record SHA-256 manifests. Two failed learning fits and
poor atomic grounding are retained. The [contract report](../docs/q3/Q3_CONTRACT_EXTENSION.md)
states synthetic scope and measurement boundaries. Validate raw evidence
without training with `python scripts/summarize_q3_contracts.py --check`.

`q3_nesya/` contains the official implementation comparison, not local-proxy
or upstream archived results. The [comparison report](../docs/q3/Q3_NESYA_COMPARISON.md)
describes matched data and gradients, broader NeSyA logical support, and the
dense-versus-sparse CPU interpretation. Source/compiler archives and manifests
permit read-only validation with `python scripts/summarize_q3_nesya.py --check`.
The additional semantic corpus and float32 runs preserve separate source
snapshots. Use `python scripts/summarize_nesya_dtype.py --check` for the latter.
The source-only aborted audit attempt remains in `q3_nesya_attempts/`.
