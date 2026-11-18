# Paper follow-up: CPU integration completed

This report describes crisp CPU integration as of 2026-10-03. Follow the
[documentation index](../README.md) for later capability work; completion here
does not claim that Q3 has been integrated into the LaTeX draft.

Status: 2026-10-03. Scope: direct follow-up of existing RQ1--RQ4 evidence and
the missing streaming-head measurement. GPU experiments remain deferred.
Repository descriptions were treated as hypotheses and checked against code,
raw records, and exact semantic artifacts.

Additional Q1 crisp experiments are now implemented and integrated: the
declared workflow-composition corpus, bounded-versus-factored representation
grid, and explicit event-arrival delay scenarios. Their evidence, limitations,
and reproduction commands are in [Q1_FOLLOWUP.md](Q1_FOLLOWUP.md).

The main text now foregrounds two RuleRunner cost figures: an IJCNN-4 plot
of all four flat RuleRunner configurations alongside DFA/DeepDFA, and the
bounded/progression delay-family scaling plot with symbolic factored controls.
Both show native construction, execution after construction, and estimated
construction-inclusive lifetime cost. The automata-only state-scaling figure
is moved to the appendix. Execution-only timing labels, abstract, introduction,
and cost discussion explicitly distinguish these rankings from lifetime cost.
Derived lifetime curves preserve paired construction/runtime workers and
exclude offline admission and service startup. They are models, not new timings.
Generate/check with `python scripts/plot_paper_costs.py [--check]`.

## Completed

1. **Semantics and proofs.** RQ1's full 17-formula characterization, shortest
   witnesses, and admission gates are integrated. Proof review clarifies END
   versus permanent prefix decisions, the safe fragment's common temporal
   origin, finite residual normalization, and actual root/aggregate recurrence.
   The theoretical finite construction requires finite Boolean representatives;
   the practical SymPy compiler's guard limits are stated rather than hidden.
2. **Bounded decisions and their cost.** Exhaustive RQ2 delays and storage remain
   integrated. Existing batch timings are explicitly final-verdict measurements:
   `batch_run()` bypasses the exact-online head. The new matched CPU follow-up
   measures `step()` until a decision and isolated readout on saved states:
   35 fresh workers, 70 paired rows, six formulas plus a directed `G(Xa)` profile.
   Every exact decision index matches the canonical monitor. Code documentation
   and regression tests protect the distinction.
3. **Existing timing evidence.** Recomputed all RQ2/RQ3/RQ4 summary fields from
   raw records in memory, checked five-worker pairing, success status, device
   boundaries, and representation identities. No blanket historical rerun was
   warranted by missing hardware metadata. All original CPU raw records remain
   unchanged. RQ3 versions were recovered from worker provenance.
4. **RQ3 integration.** Full tree-shape ablation, paired latency ratios, and
   automata state-growth CPU curves are in the draft. The latter contain no
   RuleRunner data. Guard-complexity and scan panels belong to the companion
   automata paper and are not promoted as RuleRunner evidence.
5. **RQ4 integration.** Capacity/deployment and end-to-end/predecoded boundaries
   are preserved. The CPU block comprises 24 matched workloads, 168 summaries,
   315 compilations, and 840 runtime records. Symbolic has the lowest steady-state
   median in all 24. Full CPU grids and 144 paired relative-latency intervals
   accompany the representative table.
6. **Lifetime and memory interpretation.** Added 144 native-cost crossover
   estimates with paired compilation/runtime bootstrap, regime frequencies, and
   whole-batch accounting. Bounded admission certification is separate;
   progression's graph/classification is already included in native compilation.
   These remain amortized models rather than observed lifetime experiments.
   Fixed zero-RSS handling in Pareto calculations; 16 CPU membership flags change.
   Superseded Pareto CSV is under `to_delete/results/rq4/`; corrected CPU-only
   results are under `results/paper_cpu/`.
7. **Network appendix.** Added the exact sign-weight/body/OR translation and
   numerical replay for both CILP encodings. Opposite-language traces collide
   in their carried activation state and then full label snapshot, strengthening
   the readout-only information-loss claim. The replay artifact records source
   hashes and all snapshots.
8. **Draft completion.** Filled abstract, introduction results/contributions,
   crisp/soft boundary, conclusion, missing citations, proof appendix, and
   reproducibility appendix. Replaced blocks remain commented as `Your old text`.
   Nineteen generated table bodies and a standalone CPU scaling figure accompany
   the draft; extensive grids stay in the appendix.

## Reproducibility and validation

Use the Python 3.11 `nesy-monitoring` environment in `environment.yml`.
Historical RQ4 ran under Python 3.10.13; that environment is reported, not
claimed compatible with the current package's >=3.11 requirement. Absolute
values are compared within an experiment, without pooling environments.
RQ4 and streaming record Torch 10/10 threads; old RQ2/RQ3 counts are unknown.
The old recorded commit does not recover uncommitted source. The method audit
is supporting evidence, not a claim that the historical dirty tree was recovered.
New streaming records include their actual source ZIP and hashes.

```bash
python experiments/rq1_semantic_characterization.py --check
python scripts/validate_paper_cpu_results.py
python scripts/generate_cilp_witness.py --check
python scripts/generate_paper_tables.py --check
python scripts/derive_paper_cpu.py
MPLCONFIGDIR=/tmp/nesy-matplotlib python scripts/plot_paper_cpu.py
python -m pytest -q -k 'not cuda'
```

The historical validators do not run timing grids or overwrite raw evidence.
Streaming remeasurement: `python experiments/rq2_streaming_head.py`.
For a new RQ4 CPU grid use `--devices cpu`; the driver's default also requests
CUDA. Grid drivers write their output directories, so use validation for the
retained historical evidence.

Validation completed: 890 CPU tests passed, 31 CUDA-related tests deselected,
6 existing expected failures. Semantic artifact comparison, table consistency,
raw-summary/derived-summary checks, numerical witness replay, Ruff, and LaTeX
build pass. No unresolved LaTeX references or citations. Build artifacts are
kept separate during review; only the final PDF is copied to `latex/main.pdf`.

## Deferred and later research scope

GPU execution is the sole deferred experiment in this CPU follow-up. Existing
unsupported CUDA rows remain failure accounting and support no GPU claim.
The author has since activated [Q3 capabilities](../q3/Q3_PROBABILISTIC_PLAN.md)
for the RuleRunner paper. The local sparse-DFA/ROBDD controls are completed
checkpoints. The later [official NeSyA comparison](../q3/Q3_NESYA_COMPARISON.md)
is now completed. BPIC/application-distribution validation, CUDA and the
companion Golog/DeepDFA paper remain separate gates. This completion does not
claim those have been conducted or that the draft is venue-length ready.
The previous CPU checklist is preserved under
`to_delete/docs/PAPER_FOLLOWUP_before_cpu_integration.md`.
