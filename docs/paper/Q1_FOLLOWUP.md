# Crisp experiments proposed in the Q1 discussion

Status: 2026-10-03. The three proposed panels have now been implemented, run,
and integrated into the draft. Existing raw RQ1--RQ4 evidence is unchanged.
GPU, learning, and probabilistic-observation experiments are outside this run.

## What the results support

1. **Concrete relevance of incorrect monitoring.** The declared corpus has 63
   generated workflow specifications plus one published university-admission
   model excerpt. Exact final-language products refute original RuleRunner on
   44/64 formulas with arbitrary proposition sets and 43/64 with single-event
   observations. All 128 checks resolve; every specification has a nonempty
   satisfying trace on both domains. The published excerpt already fails on
   `[pay, pre]`: payment followed by the sole pre-enrolment satisfies the five
   selected constraints, but original RuleRunner rejects it. Its at-most-one
   clause, `G(pre -> !X F pre)`, suffices for this failure. Counts describe these
   formulas, not a population prevalence estimate or an accuracy on random logs.
   A separate conservative bounded admission check accepts 36/64 specifications,
   rejects 28, and leaves none unresolved. Sixteen admitted specifications have
   original-monitor counterexamples; all saved witnesses replay correctly
   through bounded CILP. The published excerpt is rejected by bounded admission;
   progression CILP returns SATISFY on its two-event witness.
2. **Compactness, with a symbolic control.** On `F(a & X^k b)`, explicit DFA
   states grow as `2^k + 1`. At `k=12`, the DFA has 4,097 states and 4,819,014
   accounted persistent bytes; bounded default CILP has 117,695 bytes, about
   41 times less. Median native compilation is 8.966 s versus 0.0834 s, about
   107 times lower. Capacity streaming is 0.0393 ms versus 12.948 ms per trace,
   about 329 times slower for bounded CILP. The hand-specialized symbolic ring
   buffer uses 12 buffer bytes (938 total accounted bytes); the generic symbolic
   bounded-event pipeline uses 23,922 accounted bytes. Both are faster than
   bounded CILP. Factorization explains compactness; it is not a capability
   exclusive to neural computation. These comparisons concern implemented
   representations, not an information-theoretic symbolic storage lower bound.
3. **Waiting for data has an operational cost.** All 8,800 existing exhaustive
   decision records are converted to four explicit arrival clocks (35,200
   derived rows). END can coincide with the last observation, so an extra
   decision index need not mean an extra arrival interval. New default/exact
   streaming measurements on the satisfiable `G(a -> X a)` profile use lengths
   8, 32, 128, with five paired fresh workers each (30 rows). On an all-`a`
   trace, the exact head rejects at the first cell, while default readout waits
   for END. At one-minute spacing and length 128, the difference is 127 minutes.
   Median construction across the fifteen paired workers is 66.07 ms default
   and 85.55 ms exact. The head has six states and increases tensor backing
   from 1,449 to 2,217 bytes. The clocks are illustrative acquisition scenarios;
   they exclude computation, queueing, and real deployment measurements.

These findings strengthen the crisp-monitoring case, but do not establish
top-tier venue sufficiency or a unique NeSy capability. Application-distribution
validation and the broader capabilities narrative remain research work.

Validation: 899 CPU tests passed, 31 CUDA-related tests were deselected, and
6 existing expected failures remain. The nine follow-up tests also pass after
adding the literal-negation control. Raw hashes, panel source archives,
summary consistency, and generated tables validate. Historical semantic/CPU
validators and the numerical CILP witness check pass. The updated LaTeX PDF
builds without unresolved references or citations; it remains a long working
draft rather than a conference-length submission.

## Corpus declaration and source

Seven templates generate seven single formulas, 21 pairwise conjunctions on
the same activity pair, and seven each of serial, fork, mixed-serial,
mixed-reverse, and triangle compositions. Formulas and constituent clauses
are retained verbatim in `corpus.csv`. Single-event observations have at most
one relevant activity; an empty observation projects an unrelated activity.
Arbitrary-set observations extend these formula strings beyond ordinary
single-activity Declare logs and are reported as a separate domain.

The source is Di Ciccio and Montali, *Declarative Process Specifications:
Reasoning, Discovery, Monitoring*, Process Mining Handbook (2022), pp. 108--152,
[DOI](https://doi.org/10.1007/978-3-031-08848-3_4),
[author preprint](https://www.diciccio.net/claudio/preprints/DiCiccio-Montali-PMH2022-DeclarativeProcessMining.pdf).
The selected excerpt occurs in the university-admission example (preprint
pp. 5--6, Fig. 2 and Fig. 11). It comprises ChainResponse(payment, pre-enrolment),
Precedence(payment, pre-enrolment), Precedence(pre-enrolment, enrolment),
Precedence(certificate upload, enrolment), and AtMostOne(pre-enrolment).
Names `pay`, `pre`, `upload`, `enrol` encode those activities. This is a
five-constraint excerpt, not the complete example or an empirical dataset.

The recorded inputs retain the repository's derived implication and general
negation syntax. The published RuleRunner grammar assumes negation normal
form. A regression test also checks the same published witness with literal
negation only: `G(!pay | X pre)` and `G(!pre | WX G(!pre))` replace the response
and at-most-one clauses; the three precedence clauses already have literal
negation only. RuleRunner still rejects `[pay, pre]`, and the canonical monitor
accepts it. Thus this concrete counterexample survives the published grammar;
the corpus counts remain explicitly about the recorded input strings.

The new ChainPrecedence string includes initial `!b`, in addition to
`G(X(b) -> a)`, because an initial `b` has no immediately preceding `a`.
The historical seven-template benchmark lacked that condition; its strings
and measurements are retained unchanged. Comparisons use the explicitly
recorded formula strings rather than assuming the old template name was exact.

The semantic checker searches the original-engine/canonical-DFA product for a
shortest final-language disagreement and replays the witness. A complete
exhaustion certifies agreement over the declared domain; resource limits
produce unresolved rows. Nonempty satisfiability is checked independently.
This experiment makes no domain-restricted permanent-prefix equivalence claim.

`corpus_repairs.csv` checks the bounded skeleton on every abstract event
valuation, requiring final-language equivalence and prefix soundness, with a
30,000-product-state cap. Its acceptance is sufficient for the source pipeline;
rejection is conservative because arbitrary event valuations may be unreachable
in actual source traces. This panel is semantic admission/replay, not a native
compilation timing benchmark. It checks that the public compiler honors every
rejection and replays every saved original failure in admitted cases. The
progression result for the published excerpt is a concrete witness replay,
not a new whole-language certificate for its neural implementation.

## Measurement and provenance

The compactness grid has seven monitors, seven delays `(1,2,4,6,8,10,12)`, and
five fresh isolated workers per cell: 245 rows, comprising 210 successful
measurements and 35 deliberately unrun budget points. Eager flat progression
is capped at `k=6`; bounded exact heads are capped at `k=4`. These caps are
not observed OOM/timeout results. The supervisor enforces 45 seconds per cell
and 1.5 GB process-tree RSS, with failures retained separately.

Workers use Python 3.11.15, Torch 2.6.0+cu124 on CPU, and one intra-op/inter-op
thread. Timing grids run serially. Each worker has four paired length-32
predecoded traces with independent atom probability 0.15. Public capacity
streaming times reset, all cells, and END, with early termination disabled.
Native compilation includes required graph/head construction but excludes
offline certificate production; bounded variants use cached skeleton admission.
Direct offset witnesses and prefix checks run before timing. Five timed blocks
follow warm-up/calibration, with medians and bootstrap intervals over the five
workers. Five workers provide limited evidence about run-to-run uncertainty.

Persistent accounting deduplicates Python objects, captured guard closures,
and tensor backing allocations. It is a declared accounting convention, not
process RSS. Process-tree RSS is sampled every 5 ms during compilation and
runtime, including MONA children and the shared Python/Torch environment.
Lazy progression's runtime memory includes dynamic residual work; its initial
persistent accounting does not claim a bound on accumulated runtime memory.

`manifest.json` hashes the raw CSVs and maps each measurement panel to its
actual recoverable source archive and environment. Corpus correction was
rerun separately, preserving the original compactness/arrival source bundle.
Historical decision indices used for clock conversion retain their original
provenance limitations; the derived clocks do not turn them into new timings.
The exact-head cell grid records its exponential representation cost rather
than assuming compact default recurrence implies compact exact readout.

## Files and commands

Implementation: `src/monitors/factored_delay.py`,
`src/benchmarks/q1_followup.py`, and `experiments/q1_followup.py`.
Raw evidence and summaries: `results/q1_followup/`.
Draft: `latex/q1_followup_summary.tex`, `latex/q1_followup.tex`, and five
generated table/count files under `latex/generated/`.

The main-text delay-family figure is now `latex/generated/rulerunner_delay_costs.pdf`,
rendered by `scripts/plot_paper_costs.py`. It adds an explicitly modeled lifetime
panel at `k=12` to storage, construction, and execution-only scaling. The
original three-panel `results/q1_followup/compact_scaling.pdf` remains an artifact
overview. New models are in `results/paper_cpu/total_cost_curves.csv` and their
input/output hashes in `cost_figures_manifest.json`. Point estimates are
`median(C) + K*median(T_batch)`; bootstrap resampling preserves worker pairs.
For one complete four-trace call, the native-cost estimate is 8.966 s for DFA
versus 0.135 s for bounded default RuleRunner. These totals exclude offline
certificate production/service startup and are not observed cold-start timings.

Use the `nesy-monitoring` Python environment:

```bash
python -m pytest -q tests/test_q1_followup.py
python scripts/generate_q1_followup_tables.py --check
MPLCONFIGDIR=/tmp/nesy-cost-mpl python scripts/plot_paper_costs.py --check
# Regenerate derived summaries and plot only:
MPLCONFIGDIR=/tmp/nesy-q1-mpl python experiments/q1_followup.py --summarize-existing
# Re-run timings and semantic products (overwrites selected panel CSVs):
MPLCONFIGDIR=/tmp/nesy-q1-mpl python experiments/q1_followup.py
# Or re-run just the corpus, retaining timing panels and their source archives:
MPLCONFIGDIR=/tmp/nesy-q1-mpl python experiments/q1_followup.py --panels corpus
# Admission/replay after changing the corpus:
MPLCONFIGDIR=/tmp/nesy-q1-mpl python experiments/q1_followup.py --panels repairs
python scripts/generate_q1_followup_tables.py
```
