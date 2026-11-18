# Draft editing and archive preferences (2026-10-03)

Navigation: [project documentation](docs/README.md),
[current capability scope](docs/q3/Q3_PROBABILISTIC_PLAN.md),
[thesis narrative](docs/thesis/THESIS_RESEARCH_NARRATIVE.md). This is a chronological
audit: earlier scope decisions and test counts are dated history and are superseded
where the author has changed scope.

- When replacing a block of the user's draft sentences or a table, preserve the
  original alongside the replacement as LaTeX line comments labelled
  `Your old text`. Do not delete the original block. This does not apply to
  wording edits within a single sentence. Preserve the user's intervening edits.
- Retired material belongs in `to_delete/`, retained for inspection. The full
  pre-E0 suite is now at `to_delete/old/`; active smoke checks and unsuccessful
  benchmark records retain their infrastructure/audit role outside quarantine.

# Audit notes (2026-08-20)

This file records the findings from the first pass over the papers, draft,
Claude-generated notes, and implementation, followed by the implementation
audit.  It is a chronological audit: early bullets describe problems as first
found, while the later checklists record their resolution.  For a concise
current handoff across all three RuleRunner versions, use
[`docs/rulerunner/rulerunner_status.md`](docs/rulerunner/rulerunner_status.md) as the authoritative
status document.

For the corresponding DeepDFA audit conclusion, settled claims, artifact
status, experiment handoff, and near/far future-work boundary, use
[`docs/automata/deepdfa_status_and_future_work.md`](docs/automata/deepdfa_status_and_future_work.md)
as the authoritative document.

## What the project currently contributes

The strongest contribution is not merely another implementation comparison.
The project identifies a correctness limitation in the published RuleRunner
representation: one truth register per *syntactic subformula* can conflate
several live temporal obligations that originate at different trace positions.
The pair of traces for `F(a & X b)` makes this observable.  The proposed repair
carries residual formulae produced by LTLf progression, so distinct pending
obligations remain distinct, and realizes that state both as a flat CILP
network and as a structured network.  The implementation then compares these
monitors with a symbolic DFA and a fixed DeepDFA tensorization.

## Draft audit

- The RuleRunner discussion should distinguish the published algorithm from
  the implementation and from the proposed progression repair.  Its central
  state consists of active rule names plus three-valued formula evaluations;
  qualifiers encode which operands remain relevant.  The important defect is
  *instance conflation during reinstallation*, not temporal nesting in general.
- The counterexample and repair are substantial, but the scope of the claim
  must be exact.  Statements such as “all temporal-under-temporal formulae
  fail” are too broad.  The failure occurs where reactivation creates
  overlapping instances that share the same subformula-indexed registers.
- The progression definition, prose, implementation, and correctness argument
  were inconsistent at `X`.  The paper-preferred total definition is
  `prog(X phi,s) = phi & F true`; dually, weak next needs the empty-suffix case,
  `prog(W phi,s) = phi | G false`.  This removes the old side condition that
  progression is only interpreted over a non-empty suffix.
- A reachable residual automaton is not automatically a *minimal* DFA.
  Boolean normalization is not full LTLf equivalence or DFA minimization.  The
  current normalizer can produce many syntactic residual states with the same
  right language.  Claims of minimality must be removed or backed by an
  explicit minimization/equivalence procedure.
- Lazy progression's early verdict test is sound but incomplete when temporal
  subformulae are treated as independent Boolean variables.  Syntactic
  temporal dualities are now recognized, but implications such as
  `(a U b) -> F b` can still remain nonliteral.  The draft should say “sound
  early termination, potentially delayed,” not complete earliest detection.
- **Resolved by repair point 6 below.**  At audit time the structured
  progression implementation had local evaluation modules but a global
  residual-state transition.  Its recurrence is now root-local: independently
  fired progression/reactivation modules emit successor roots, which are
  unioned.  Whole aggregate states are used only by the fixed exact label head.
- “DeepDFA” in this repository is a fixed tensor realization of a DFA.  It
  does not implement the original DeepDFA training, temperature annealing, or
  automaton extraction procedure.  The draft and plot labels must keep this
  distinction explicit.
- Exact soft weighted model counting by summing cubes is valid under the stated
  independent-atom model.  The recursive/factored route is only exact when it
  does not double-count repeated variables; otherwise it is an approximation.
  Claims that exactness follows merely from a read-once expression should be
  narrowed, and BDD/d-DNNF/SDD terminology should not be used interchangeably.
- The factored DeepDFA path is not literally a flat transition tensor, and the
  symbolic monitor is not literally one constant-time dictionary lookup per
  event once guard evaluation and observation encoding are counted.
- The present measurements support “the symbolic monitor is fastest for crisp
  monitoring in the tested regime.”  They do not yet establish a DeepDFA over
  symbolic crossover.  Any scalability or GPU conclusion must be tied to the
  actual measured range and hardware.
- Several paper sections still contain TODOs or claims awaiting experimental
  evidence.  Those should be resolved before the narrative is treated as
  submission-ready.

## Implementation audit

- **Initial activation was not paper-faithful.**  `build_rules` activated every
  subformula.  The published construction activates recursively for Boolean,
  `F`, `G`, and `U`, but initially activates only the root for `X`/`W`; their
  operand is installed on the next cell.
- **Reinstallation was not paper-faithful.**  `_subtree_reinstall` blindly
  activated every descendant.  It must use the same recursive construction as
  the published initial-state algorithm, so a nested next operator does not
  expose its operand one cell too early.
- **Next modes and end semantics were conflated.**  The code used `B -> ?I` and
  `A` as its monitoring mode, while the tables use an unqualified initial mode
  and `M` after reactivation.  More importantly, end-of-trace resolution always
  returned false for `X` and true for `W`, even in monitoring mode, where the
  result must follow the child.  This breaks `X X a`, `WX X a`, and `X WX a`.
- **The published qualifier tables were simplified away.**  `U` was represented
  by a single `?` state rather than the `A/B/L/R` tables.  `G` omitted its `?K`
  state.  A faithful baseline must preserve those modes (with any extensions,
  such as implication and release, identified as extensions).
- **Boolean constants were treated as ordinary observations.**  Consequently
  the original RuleRunner returned the wrong verdict for `true`.  They need
  unconditional evaluation rules and must not be listed as observed atoms.
- The symbolic, flat CILP, and structured implementations agreed with one
  another because they were generated from the same flawed rule system and
  shared the same hand-written end resolver.  Internal equivalence therefore
  did not establish semantic correctness.
- The current CILP implementation is two hard-threshold networks for evaluation
  and reactivation, rather than a literal reconstruction of the paper's single
  recurrent UPDATE/persistence network.  The structured implementation also
  executes per-node modules sequentially rather than as one flattened network.
  They can be useful equivalent realizations, but the paper must describe them
  accurately or the implementation must be brought closer to the published
  architecture.
- Sparse observations should mean “missing atom = false” consistently.  The
  progression and RuleRunner paths do this; the symbolic path was observed to
  reject sparse mappings and should be normalized at its API boundary.
- **Resolved for input differentiability.** DeepDFA's crisp transition
  computation matched the DFA oracle in the audit. The public tensor-native
  acceptance API now preserves autograd to input probabilities and defaults to
  exact disjoint-cube WMC. The automaton still has no learned parameters, by
  design: specification adaptation remains deferred and must not be claimed.
- N-ary formula association differs from the paper's balanced construction:
  conjunction/disjunction are left-folded.  This preserves semantics but
  changes depth, network size, and therefore benchmark costs.
- Compilation-cost accounting and wording about shared compilation need care:
  the evaluated methods do not all share the same compilation pipeline or pay
  the same preprocessing cost.
- `ltlf2dfa` writes MONA input into its installed package directory.  Tests need
  an isolated writable package directory (and concurrency protection) rather
  than relying on a writable environment installation.
- GPU tests were skipped in the audited environment, so GPU-specific claims
  were not verified there.

## Evidence from the audit

- Baseline suite: 545 passed, 27 skipped, and 6 expected failures under the
  intended Conda environment, using a temporary writable directory for MONA.
- An independent direct LTLf evaluator was used on 35 formulae and every trace
  of lengths 1--4 over `{a,b}`.  The symbolic DFA, fixed DeepDFA paths, and
  progression monitor matched it.  All three original RuleRunner realizations
  matched each other but shared additional failures, including constants,
  nested next, and several reinstallation cases.
- A randomized progression check covered 500 generated formulae over 84 traces
  each (42,000 comparisons) without a semantic mismatch.
- A prototype of the total progression clauses using `F true` and `G false`
  matched the direct evaluator on the representative suite.

## Recommended repair order

1. Make the original RuleRunner baseline faithful: activation sets,
   reinstallation, next modes, end rules, constants, and published qualifiers.
2. Add an independent exhaustive semantic oracle suite, especially nested next,
   constants, short traces, and sparse observations.
3. Adopt the total progression definition (`F true` / `G false`) consistently
   in code, tests, and the draft.
4. Then repair theoretical wording: correctness scope, non-minimal residual
   automata, incomplete early detection, and structured/global update claims.
5. Finally align experiment labels and claims with the exact implemented
   architectures and rerun the full benchmark suite.  **Deferred by explicit
   project decision; no new benchmark or result claim follows from this audit.**

## Status after this repair pass

- [x] **1 — faithful original RuleRunner baseline.** Initial activation and
  temporal reinstallation now follow Algorithm 2; `X`/`W` use initial and `M`
  modes with mode-sensitive boundary resolution; `G` retains `?K`; `U` retains
  `A/B/L/R`; constants and empty traces are handled explicitly.  These changes
  feed the symbolic, flat CILP, and structured realizations from the same
  corrected rule system.  The published one-register instance-conflation
  limitation remains intentionally visible through the existing strict xfails.
- [x] **2 — independent exhaustive oracle.** `tests/test_semantic_oracle.py`
  directly implements finite-trace semantics and enumerates every sparse trace
  of lengths 0--3 over `{a,b}`.  It checks all three original RuleRunner
  realizations on their non-conflating domain and all complete architectures on
  a larger domain containing the known counterexamples.  DFA observations now
  consistently interpret omitted atoms as false, and MONA compilation uses a
  locked, isolated writable temporary directory.
- [x] **3 — total progression.** The implementation now uses
  `prog(X phi,s) = phi & F true` and `prog(W phi,s) = phi | G false`.
  End-of-trace verdicts evaluate the successor residual on the empty suffix.
  Unit tests establish the empty-continuation identity, and the proof and
  counterexample derivation in `latex/3_rulerunner.tex` have been aligned.
- [x] **4 — exact eager sink/trap labels.** After constructing the complete
  residual graph, the eager compiler now computes accepting sinks and traps by
  reverse reachability from empty-suffix accepting and rejecting states.  The
  eager, flat, and structured monitors therefore return exact permanent online
  verdicts even when normalization does not expose literal `true`/`false`.
  The lazy engine deliberately retains its sound-but-incomplete syntactic
  early test.  Regression cases use the nonliteral temporal tautology
  `(a U b) -> F b` and contradiction `(a U b) & G !b`.
- [x] **6 — comparable structured realizations.** The old and repaired
  RuleRunner now follow the same explicit organization: a bottom-up collection
  of syntactically-owned evaluation CILP modules followed by independently
  fired reactivation modules whose outputs are unioned into the next recurrent
  state.  In the repaired monitor, registers range over the progression-root
  closure and each reactivation module reads only its own source root and local
  observation guard.  Reachable whole root sets are used only by a fixed exact
  sink/trap label head, never to compute recurrence.  This replaces the prior
  structured implementation, whose recurrence reused the opaque whole-state
  flat transition network.  Direct per-cell tests also establish that the old
  flat and structured RuleRunner realizations remain behaviorally identical;
  their difference is only the grouping of the same rules into modules.
- [x] **Mixed batches containing empty traces.**  The repaired structured
  monitor now evaluates every zero-length member with the formula's empty-trace
  semantics instead of using the result of its padded batch cell.
- Verification checkpoint after these changes: **652 passed, 27 skipped, and 6
  expected failures**.  The six strict xfails are the deliberately retained
  original-RuleRunner instance-conflation cases.  The LaTeX draft also builds
  successfully; its pre-existing unresolved citation/reference warnings remain.

## Bounded-event RuleRunner follow-up

- The exploratory `bounded_horizon_RR.md` incorrectly identified `X(X a)` as a
  counterexample.  After the paper-faithful initial activation and Next-mode
  repairs, exact product checking certifies `X^k a` (`k=1..6`).  A genuine small
  shared-register counterexample is `(X a) & X(X a)`.
- `certify_rule_runner` now decides the exact semantic correctness class of the
  old monitor formula-by-formula by BFS over its product with the canonical DFA,
  returning shortest witnesses.  Language equivalence, sound early decisions,
  and exact online-label equivalence are reported separately.
- The bounded repair is formalized as maximal finite-horizon event islands, a
  fixed $H+1$ observation pipeline, finite-boundary flushing, and an old
  RuleRunner skeleton that must pass the exact certifier.  The semantic reference
  is now compiled into two neural organizations: a flat pooled/fixpoint CILP
  event evaluator plus flat skeleton, and addressable per-`(subformula, offset)`
  CILP modules plus structured skeleton.  Both share a recurrent CILP observation
  shift register and exact finite-suffix circuits.  See
  `docs/rulerunner/bounded_event_rulerunner.md` and
  `src/monitors/rulerunner/bounded_cilp.py`.
- The wrappers reject skeletons lacking exact language equivalence or prefix
  soundness.  A fixed CILP readout now classifies the full delayed-pipeline state
  by exact reverse reachability, so online labels match the original formula's
  DFA rather than being delayed by $H$.  This adapts Finkbeiner--Kuhtz's
  extrapolation principle to permanent LTL3 labels; their native truncated-path
  Boolean semantics is not silently equated with ours.
- `batch_run` now fuses all equal-length bounded-event windows into batched
  tensor evaluations and delegates the resulting trace batch to the existing
  flat/structured skeleton batch runner.  It no longer calls sequential `run()`.
- Verification after exact extrapolation and fused batching: **738 passed, 29
  skipped, and 6 expected failures**.  The added CUDA cases account for two of
  the skips on this machine.
- The consolidated current status, limitations, and next-session reading order
  are in [`docs/rulerunner/rulerunner_status.md`](docs/rulerunner/rulerunner_status.md).  Benchmark
  execution and empirical result claims remain deliberately deferred.

## Paper artifact integration (2026-10-03)

This checkpoint supersedes the earlier statement that empirical result claims
are deferred. Existing artifacts support the following bounded claims, now
integrated into `latex/6_experiments.tex` and `latex/experiment_details.tex`:

- RQ1: 17 formulas, 68 records. Original admission 9/17, bounded admission
  15/17, eager progression 17/17. Default bounded labels are exact online on
  12/15 admitted formulas; the exact head is exact on 15/15. All eight original
  failures have shortest final-language witnesses of length two. The corpus
  exposes boundaries and is not an estimate of application coverage.
- RQ2: 4,400 exhaustive traces, two bounded readouts, 8,800 records. Decision
  indices include explicit END at index L; lag is not wall time or necessarily
  additional observed cells. Default delay can exceed the event horizon and
  grow with trace length; the exact head has zero lag throughout the artifact.
- Representation evidence: full RQ1 DFA/root/aggregate/head counts; head graphs
  have 3--33 states. RQ2 reports persistent allocated tensor bytes, excluding
  Python graphs, temporary batches, host memory and compilation peaks. RQ3's
  existing state-growth panel compares automata representations only, with no
  RuleRunner data. Root count is not total network size, and composite graph
  states are not hidden readout units.
- RQ4: existing CPU deployment cell counts show tensor batch paths process all
  offered cells even with early termination enabled. Symbolic per-trace walks
  stop early. This is current implementation behavior, not an intrinsic neural
  limitation or a timing result.

`scripts/generate_paper_tables.py` renders seven table bodies from the source
CSVs and checks their invariants; `--check` detects stale generated files.
Raw result artifacts are unchanged. Draft follow-up restores the exact-online
head description and its admission premises, separates language/prefix/timing
guarantees, and removes a claimed monotone cost hierarchy. The capability
matrix now reflects nondifferentiable RuleRunner sign activations and the
offline DFA cost of semantic certification. Formula-addressed registers alone
do not constitute explanations.

Verification: RQ1 regeneration in check mode matches the frozen semantic
records; 35 existing targeted semantic/delay/early-termination tests passed;
the generator passes Ruff and its consistency check. The paper builds in
`/tmp/nesy-paper-build`; abstract/conclusion/other draft TODOs remain outside
this integration scope.

Next discussion: remaining performance results and their direct follow-up.
Do not promote old July timings, smoke runs, or unsupported CUDA requests to
paper evidence. Timing artifacts still need a reproducible source snapshot,
host/thread settings where missing, and resolution of RQ4's Python 3.10 run
versus the project's declared Python >=3.11. No timings were incorporated or
new performance experiment launched in this checkpoint. New experiments and
the capabilities narrative remain a later, separately scoped discussion.

## Review preservation and quarantine follow-up (2026-10-03)

- Restored ten replaced draft blocks/tables as labelled `Your old text` line
  comments next to their replacements, including already-commented material.
  The user's subsequent draft edits were preserved.
- Moved the full 80-file pre-E0 archive intact from `old/` to `to_delete/old/`
  and updated maintained links and the existing archive-isolation check.
  `to_delete/README.md` distinguishes retired material from retained smoke
  artifacts, failure accounting, and separately scoped research.
- The current scoped checklist is [`docs/paper/PAPER_FOLLOWUP.md`](docs/paper/PAPER_FOLLOWUP.md).
  Timing integration remains pending, including recoverable source provenance,
  host/thread settings, a consistent intended environment, and matched reruns.
- Additional interpretation check: bounded `batch_run()` returns final verdicts
  via the skeleton without executing the exact-online head per prefix. Its
  timing is not a measurement of streaming head overhead. Head semantics,
  decision-delay checks, and compiled-storage counts remain separate evidence.
- Corrected the RQ4 status-note denominator: 168 CPU monitor summaries represent
  24 paired workloads, all with symbolic as the lowest candidate steady-state
  latency. Break-even and Pareto estimates need validation before paper use.

## Timing-provenance clarification (2026-10-03)

The user confirms that all these experiments ran on the same local machine
and requests proportionate reproducibility, without an exhaustive hardware
inventory. This supersedes the earlier blanket rerun requirement. Incomplete
metadata does not establish different hardware or unfair comparisons. RQ4
already records the CPU model, software versions and Torch threads. Check the
measured implementation, relevant environment, workloads and timing boundaries;
rerun only affected comparisons if a concrete material issue remains unresolved.
The Python 3.10/declared >=3.11 discrepancy needs a transparent setup explanation,
not automatic rejection of the existing measurements. Do not pool absolute
timings across different software environments. `docs/paper/PAPER_FOLLOWUP.md` now
reflects this distinction. The batch-versus-streaming head interpretation issue
remains separate from hardware metadata.

## CPU follow-up completion (2026-10-03)

User authorized all direct CPU follow-ups and draft integration; GPU deferred.
`docs/paper/PAPER_FOLLOWUP.md` supersedes the pending checklists above. Existing CPU
raw records were retained after read-only verification; new `rq2_streaming`
records distinguish final-only batching, streaming termination, and head readout.
Source snapshots/hashes cover new measurements and current analysis. The
obsolete zero-RSS Pareto derivative moved into `to_delete/results/rq4/`;
corrected results, paired ratios and lifetime bootstrap are in `results/paper_cpu/`.
Draft blocks remain as `Your old text` comments. Proof review makes finite
normalization and END premises explicit; a numerical network appendix verifies
a full recurrence collision. CPU test suite: 890 passed, 31 deselected,
6 existing xfails. Nineteen generated tables plus CPU plot and complete
appendix are built without unresolved citations/references. GPU experiments
were not run. Capabilities/learning/application-corpus studies remain outside
this direct follow-up, not fabricated completed work.


# Documentation and scoped Q3 completion (2026-10-04)

The author requested all-document navigation cleanup, thesis allocation and
completion of confidence/alarms, perceptor gradients and compact streaming.
The central index is `docs/README.md`; main notes now live under `paper/`,
`experiments/`, `rulerunner/`, `automata/`, `q3/`, `thesis/` and `archive/`.
Companion and historical fork have local indexes. Relative links are checked
by `scripts/check_documentation_links.py`. Old agent guidance, evaluation and
Q3 plans remain archived; obsolete active restrictions were removed.

Q3's main report is `docs/q3/Q3_CAPABILITIES.md`, with semantics in
`Q3_CAPABILITY_SEMANTICS.md`. The extension adds exact repeated-atom chain
messages and disjoint-atom contract composition, while preserving the narrow
read-once API. It rejects unsupported dependency patterns. Empty/constant
arithmetic outputs now preserve well-defined zero input gradients.

New raw evidence in `results/q3_capabilities/` covers five-seed confidence,
first-crossing alarms and terminal decision costs, observation-model mismatch,
122-parameter nonlinear sensor learning from sequence labels, and actual
storage through 16,384 cells. Seven formulas match sparse DFA/ROBDD outputs
and gradients to 1.11e-16/2.22e-16. Relevant checks: 287 monitor/control/DeepDFA
tests plus four capability-generation tests pass. This is not a rerun of the
full historical suite. Old raw evidence/source archives are untouched.

The short `latex/q3_capabilities.tex` section and protocol/proof appendix are
integrated. Tables and figures derive from checked frozen records. Introduction,
abstract and conclusion distinguish arithmetic capability evidence from the
crisp repair theorem. Original author blocks are preserved as labelled comments.
No SOTA circuit or original NeSyA experiment, CUDA experiment, real-data
perception or exclusive RuleRunner advantage is claimed. Ordinary full-trace
autograd storage grows despite bounded no_grad forward state.

The thesis bridge in `docs/thesis/THESIS_RESEARCH_NARRATIVE.md` connects symbolic
behavior specifications with synthesis, neural execution and associated LTLf
contracts. It does not assert a generic Golog-to-LTLf theorem. Golog/DeepDFA
generation/control and representation optimizations remain companion work;
specification repair and explanations remain deferred.

# Focused capability extension and paper positioning (2026-10-04)

The author deferred the conference rewrite and requested the focused learning
extension now, an explanation of independent scientific review, and advice on
the contribution argument. `docs/q3/Q3_CONTRACT_EXTENSION.md` records the
completed synthetic sensor-contract grid: delayed, repeated, persistence and
disjoint composed requirements at three delays/two lengths, five seeds per
cell. Fixed within-family observation laws prevent per-cell prevalence tuning.
There are 80 stream fits and 20 matched sparse-automaton fits. All 16 cell means
improve on a training-prevalence constant; 78 of 80 individual stream fits do.
Poor/inverted atomic grounding on persistence is explicitly retained and does
not support an atom-recovery theorem. Probabilities and gradients match exact
controls to 5.56e-16/6.67e-16; paired parameters match within 3.94e-14.
Actual no_grad state is bounded over measured stream lengths 8--2048.

Raw data and source provenance live in `results/q3_contracts/`; earlier runs
are untouched. Standalone figures/tables are ready for later paper selection;
the LaTeX/PDF are not rewritten in this follow-up. Verification: 24 new tests,
171 combined capability/probability tests, 165 existing DeepDFA/scan tests,
Ruff and artifact/link/whitespace checks. The combined counts are 336; this
does not claim a full historical-suite rerun.

`docs/paper/CONTRIBUTION_POSITIONING.md` proposes an architecture-specific
correctness/repair tradeoff argument with scoped probabilistic capability,
distinguishing established ingredients and linking primary prior art. It also
explains ordinary independent colleague/coauthor feedback; no external
contact or independent review has been performed. Thesis allocation and
deferred specification adaptation remain unchanged.

# Official NeSyA integration (2026-10-05)

The author requested the official implementation as a Git submodule and a
completed matched experiment/draft integration. The IJCAI-linked repository
`nmanginas/nesya` is added at `aa5830e12b81b9a618e52739de6de629afebd10e`,
with clean, unmodified source and retained GPL-3.0 license. Minimal nnf,
graphviz and more-itertools dependencies are in `.venv-nesya`, inheriting
the existing Torch/ltlf2dfa environment. DSHARP's pinned no-GMP build is local;
no system install or unrelated staging/commit is performed.

The adapter calls native compilation, guard circuits and forward unchanged.
Documented dtype/scratch/empty/ragged/atom-free adaptations are outside the
timed nonempty native path apart from aligning allocations to the input dtype.
Thirty-five formula/length probability/gradient audits pass (5.56e-16/3.06e-16
max discrepancies); two literal-constant parser failures are retained as
snapshot omissions. All three upstream driving formulas pass; the arithmetic
event extension admits only the first. An additional exhaustive correspondence
check proves final-language equivalence on all 17 frozen crisp-corpus formulas.
It does not assert a native online-label API.

Five-seed confidence/risk matches the prior event experiment, including Brier
0.1290296883 and 10,945 threshold-0.9 alarms. Forty four-family learning fits
are twenty matched pairs; parameters agree within 2.08e-14. The same atomic
grounding failures remain visible. Native NeSyA's full driving/CAVIAR training
grid is not reproduced; its archived results are not reused as new evidence.
The matched harness uses genuine held-out traces rather than the snapshot's
driving train-as-test loader. This does not establish that the published results
were generated by that snapshot bug.

All 135 float64 CPU cost workers and 45 separate float32 sensitivity workers
complete. The native dense transition tensor/backward path is costly at delay
eight; sparse automaton controls are much faster. The admitted event recurrence
is compact, but this is not a method-wide NeSyA lower bound or an advantage
over every circuit. Gradients through whole traces retain growing graphs;
bounded live state concerns gradient-free streaming only. Exact inference and
learning are shared capabilities, not exclusive RuleRunner features.

New main comparison, learning/cost tables, figures and protocol appendix are
integrated; earlier contradictory pending statements now link the follow-up.
The article PDF builds with resolved references/citations. The wider conference
rewrite remains deferred. `docs/q3/Q3_NESYA_COMPARISON.md` provides results,
scope and reproduction; raw manifests/source/compiler archives are separate
from later analysis/integration provenance. Earlier evidence is untouched.

Verification: 354 related tests pass, including 18 new native-NeSyA checks;
Ruff, frozen artifact/table checks and local documentation links pass. This is
not a rerun of the full historical suite. GPU, real-data perception, adaptation
and the Golog/DeepDFA companion remain separate work.
