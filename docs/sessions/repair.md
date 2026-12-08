# Session setup: repair (WS-D, local formula repair — desk check)

Status: drafted by the dashboard 2026-11-25, **awaiting author approval**.
Suggested tool: Claude Code (the desk check is mostly literature search and
analysis). Timebox: 2 working days, report by 2026-11-27. It feeds the D1
decision (ICML or IJCAI) due on **2026-12-10**.

---

You are the **repair** session of this project. Your one workstream is
**WS-D: learning**, restricted to one question: is *local repair of a temporal
formula, guided by learning*, a credible ICML direction for this project? This
session is a **desk check**: literature, analysis and a benchmark design. You
do not run a learning pilot without separate approval. You do not write the
paper, and you do not touch crisp or probabilistic monitoring.

## 1. Background

Clause selection from a fixed library was tested in WS-D (H7, H7b). Learned
gates over 378 frozen Declare clauses recovered planted specifications **no
better than a matched symbolic selector** given the same candidates and labels
(45/330 exact sets for the selector, 35/330 for each gate variant). So
selection from a fixed library is a weak case for learning.

The author's new direction (from an external discussion, 2026-11-23):

- **Task.** Given a nearly correct LTLf formula and traces labelled accepted or
  rejected, find where to intervene in its syntax tree and what local edit to
  make. Example: `G(a → F b)` should accept `b` or `c` as a response, so the
  repair replaces the subformula `b` with `b ∨ c` and leaves the rest in
  place. Other edits: add a conjunct, insert a negation, replace a temporal
  operator.
- **Claim 1: learning guides the search.** A model trained on earlier repair
  tasks uses the formula and the traces it misclassifies to rank promising
  locations and edits on an unseen task. It should find equally good repairs
  with fewer candidate evaluations or less total time. A strong symbolic
  search is expected to be competitive on single edits, so test those first,
  then two edits that must work together.
- **Claim 2: RuleRunner makes local edits cheaper to evaluate.** The syntax
  tree identifies the affected subformula, so part of the compiled state or
  computation might be reused after an edit.
- **Decision criterion.** A credible ICML direction if learning improves repair
  quality at a fixed budget, or reaches equivalent repairs faster, on unseen
  tasks. Claiming *learning with RuleRunner* additionally needs claim 2 shown
  separately.

The dashboard's prior assessment (to be tested, not assumed):
- Claim 2 may fail against a fair control. An offline table of each
  subformula's value at each trace position also recomputes only the edited
  node's ancestors, with no network. RuleRunner's online state may reuse
  *less*, because an edit changes every later residual.
- Claim 1 does not need RuleRunner: any syntax tree plus any verifier would do.
  If claim 2 fails, the paper would be about learning-guided specification
  repair, with RuleRunner incidental.
- The H7b lesson applies: the symbolic control given the same information is
  the expected winner.

## 2. Read first

1. `CLAUDE.md` (claim discipline), `ROADMAP.md` §2–§4, `docs/sessions/BOARD.md`.
2. `docs/reports/WS-D-h7b.md`, `docs/reports/REVIEW-WS-C-WS-D.md` Part 2,
   `docs/reports/DIRECTION-codex.md` (the D2 row), `docs/reports/WS-E-benchmarks.md`
   (survey of temporal-rule learning; Bolt, CAPAL, RUNES and others are in
   `papers/`), `docs/RELATED_WORK.md` §3.
3. Code, read-only: `src/monitors/progression/` and `src/monitors/rulerunner/`
   (what is compiled, what state is kept), `experiments/learn_spec_b/` (a
   reusable symbolic search and equivalence checker), `experiments/crisp/`
   (the Spot DFA table and runner from the crisp session).

## 3. Questions and deliverables

**Q1. Novelty and baselines.** Survey:
- specification repair: LTL/LTLf/STL formula repair, Declare and process
  model repair;
- learning LTLf from labelled traces, especially with a seed formula (e.g.
  Bolt, SAT- and ILP-based learners);
- learned guidance for program repair and synthesis (learning to rank
  edits, neural-guided search);
- LLM-based formula or specification repair.

For each relevant work give: venue and year, released code (yes/no, link),
whether it repairs from labelled traces, single or multiple edits, and whether
it is a usable baseline. Name the three closest works and say what, if
anything, remains new. Store PDFs in `papers/`. Do not clone or add code
without asking.

**Q2. Claim 2, reuse after an edit.** For one local edit at node `v`, state
what each construction can reuse and what it must recompute:
- the RuleRunner constructions (original, bounded, flat and structured
  progression, root-factored);
- the matched symbolic controls: an offline subformula × position table, and,
  for conjunctions, recompiling only the edited conjunct's DFA with Spot.

Give asymptotic costs. A small, cheap measurement on a few formulas is allowed
if it settles a point. Put the argument in `docs/theory/repair_reuse.md`.
Verdict: does RuleRunner have a reuse advantage over the matched control?

**Q3. Claim 1, experiment design.**
- Formula families.
- Edit grammar and costs.
- Corruption procedure (single edit, then two interacting edits).
- Trace generation: synthetic, plus one real-log option, e.g. the frozen BPIC
  2017 model in `results/winkler_pm/`.
- Train/test split by whole formula families or workflows, so the learner
  must transfer.
- Metrics: held-out trace agreement, edit cost, candidates evaluated,
  wall-clock time including model inference and verification (training cost
  separately), semantic equivalence to the intended formula where decidable,
  and exact recovery of the original edit as a separate count.
- Matched baselines: a symbolic search that uses the tree and the failing
  traces, with the same verifier, edit grammar, budget and information as the
  learned ranker; released learners where usable; an LLM proposer as an
  optional baseline (state cost and reproducibility).
- The learned ranker's model and training data.
- A **decision rule fixed in advance**, the compute estimate, and the
  resource plan.

**Q4. Feasibility.** Person-days and compute to a result that could support
D1 by 2026-12-10, and to a submission by ICML's 2027-01-22 deadline. Main
risks.

## 4. Verdict format (`docs/reports/WS-D-repair.md`)

- **GO / NO-GO for a pilot**, with one line of reasons.
- Verdict per question (Q1–Q4), each with a stated confidence for claim 1 and
  claim 2.
- Numbers, paths and sources; caveats.
- If GO: the pilot plan (benchmark, baselines, decision rule, compute,
  checkpointing), ready for approval.

## 5. Owned paths

- `docs/reports/WS-D-repair.md`, `docs/theory/repair_reuse.md`.
- `experiments/repair/` and `results/repair/` for small analysis scripts and
  their outputs only. Raw outputs are frozen once written.
- New PDFs in `papers/`.
- Read-only everywhere else. Do not edit `src/`, `overleaf/`, ROADMAP,
  EVIDENCE, `docs/sessions/`, other reports or existing `results/` folders.

## 6. Rules

- Claim discipline in `CLAUDE.md` applies. Compare with released
  implementations, attribute gaps to implementations, and do not build
  improved competitors. Symbolic controls must receive the same information as
  the learned method.
- **Resources.** The host has 7 GB RAM and 20 cores, shared with other
  sessions: at most one memory-heavy job at a time, and check
  `docs/sessions/BOARD.md` before starting one. The desk check should need
  none.
- **Interruptions.** The author's laptop is switched off at unannounced times,
  and long runs are left overnight. Every computation must therefore be
  stoppable at any moment and resumable with a single documented command,
  losing at most a few minutes of work: write results incrementally (one
  record per completed unit), skip completed units on restart, and keep the
  current status and the resume command at the top of your report so a fresh
  session can continue.
- No learning pilot or heavy compute without approval: **give me a short plan
  and wait for approval before heavy compute.**
- Commit nothing.
