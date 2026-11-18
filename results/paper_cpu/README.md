# CPU analysis derivatives

Raw source measurements remain in `results/rq1/` through `rq4/`; new streaming
measurements and their actual execution-source bundle are in `rq2_streaming/`.
This directory contains:

- `validation.json`: summary/pairing/device checks, artifact hashes, recovered
  worker environments, and monitor-method comparison with the recorded commit.
- `relative_latency.csv`: 144 matched CPU monitor/symbolic ratios with paired
  worker-bootstrap intervals.
- `cold_start.csv`: 144 conditional native-cost lifetime estimates, regime
  frequencies, paired compilation/runtime bootstrap, and whole-batch counts.
  The model uses recorded native compilation, not a separately timed service
  startup or optional offline admission certification.
- `pareto.csv`: 168 CPU rows using median latency, native compilation, and
  process RSS growth, correctly retaining measured zero RSS deltas. The
  superseded summary is in `to_delete/results/rq4/rq4_pareto.csv`.
- `total_cost_curves.csv`: 1,810 modeled lifetime points from paired worker
  construction/execution measurements, using `median(C) + K*median(T_batch)`.
  IJCNN-4 uses complete batches of 128 length-64 traces; the delayed-pair
  `k=12` follow-up uses complete calls of four length-32 traces. Native
  construction is charged once, with offline admission and service startup
  excluded. These are cost models, not new lifetime measurements.
- `cost_figures_manifest.json`: hashes of input measurements, analysis scripts,
  derived curves/macros, and the two main-text RuleRunner cost figures under
  `latex/generated/`. Rebuild with `python scripts/plot_paper_costs.py`;
  validate with `python scripts/plot_paper_costs.py --check`.
- `cilp_witness.json`: replayable flat/structured network collision on two
  traces requiring different final verdicts.
- `source.zip`, `source_manifest.json`: recoverable **current analysis source**,
  not a reconstruction of the historical dirty tree. The streaming directory's
  separate bundle contains the code used for that new measurement.

Regenerate the derived CSVs with `python scripts/derive_paper_cpu.py` and audit
with `python scripts/validate_paper_cpu_results.py`. The numerical witness is
checked using `python scripts/generate_cilp_witness.py --check`.
Refresh the analysis source archive with `python scripts/capture_paper_analysis.py`
after analysis-source changes; do not replace the original streaming source ZIP.
All intervals use five worker repetitions; they describe limited empirical
run-to-run uncertainty rather than universal performance guarantees.
