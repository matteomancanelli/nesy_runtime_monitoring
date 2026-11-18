# Review of the uncommitted Codex changes (2026-10-07)

Scope: everything uncommitted on `master` relative to `7fc9a1e`. That is 190 changed
paths: 28 modified, 94 deleted, 2 added and 66 untracked, with about 13k new lines of
code and LaTeX. **Nothing in the repository was modified by this review.** The only new
file is this one. The paper was built in a scratch directory.

## 0. Bottom line

- **Code: no functional bugs found.** The full suite passes (1101 passed, 1 skipped, 6
  xfailed). The isolated NeSyA suite passes (18 passed). All project `--check` and
  validation scripts pass, and generated tables match the frozen records. I checked the
  new probabilistic modules by hand (formulas, boundary cases, index arithmetic) and they
  are correct.
- **Numbers in the draft are faithful to the records.** Every number I spot-checked
  reproduces from the generated tables or by hand.
- **The main problems are conceptual and editorial, not computational.**
  1. The paper has lost a single identity.
  2. The new probabilistic (Q3) and NeSyA material adds little novelty, and its link to
     RuleRunner is nominal.
  3. Some headline effects rest on degenerate formulas or on implementation artifacts.
  4. The prose reads like an audit log rather than a paper.

Severity tags: **[Major]** threatens acceptance or the validity of a claim. **[Medium]** is
an inconsistency or a misleading claim to fix. **[Minor]** is polish or hygiene.

---

## 1. Contribution, significance and positioning

### 1.1 [Major] The paper no longer has one story
The draft now contains five storylines:
1. RuleRunner counterexample, safe fragment and repairs (with theorems)
2. Crisp CPU comparison (RQ1–RQ4)
3. "Q1 follow-up": workflow corpus, compactness family, arrival clocks
4. A probabilistic arithmetic extension ("Q3")
5. An official-NeSyA comparison

Symptoms:
- The title is still *"A Comparison of Symbolic and Neuro-Symbolic Strategies for LTLf
  Runtime Monitoring"* ([main.tex:4](latex/main.tex#L4)). The intro still promises "a
  systematic comparison of three paradigms" ([1_introduction.tex:30](latex/1_introduction.tex#L30)).
  But the core results are about repairing RuleRunner.
- The abstract is about 290 words and ends with three unrelated add-on sentences
  (probabilistic extension, learning evidence, NeSyA).
- The PDF is 66 pages.
- This reverses the earlier scope decision. Your memory notes and the pre-Codex docs say
  the paper is crisp only, with probabilistic monitoring deferred to
  `artur_future_work/`. During the moves, Codex removed the sentence "The current paper
  remains crisp and does not claim probabilistic monitoring…" from
  `docs/experiments/EXPERIMENTAL_EVALUATION_PLAN.md`.

**Suggestion:** decide explicitly whether Q3 and NeSyA belong in this paper. The strongest
contribution is (1) together with its certification methodology. Items 4 and 5 read as a
separate, much weaker paper, or at most a short appendix.

### 1.2 [Major] The probabilistic extension is thin, and its link to RuleRunner is nominal
- **What it computes:**
  - For read-once bounded events β, the result is the textbook identity
    P(Fβ) = 1 − ∏(1 − e_t), or ∏ e_t for G.
  - For exactly one atom occurring twice at offsets 0 and k, it is a two-state Markov
    chain on k residue chains.
  - Composition is restricted to clauses with disjoint atom scopes, combined by
    independence.
- **No RuleRunner component is used.** In `compile_probability_spec`, the bounded-event
  skeleton is computed and stored in `eventized_skeleton` but never read
  ([probabilistic.py:70-72](src/monitors/rulerunner/probabilistic.py#L70-L72)). There is
  no CILP network and no skeleton monitor.
- **The overclaiming wording.** Calling it a "RuleRunner-derived interface"
  ([7_conclusion.tex:50](latex/7_conclusion.tex#L50)) or a "bounded-event extension"
  overstates the connection. It is a standalone closed-form evaluator for a top-level F/G
  of one bounded event.
- **The paper concedes its own weakness.** It says NeSyA already provides exact inference
  and perceptor training with broader coverage, and that circuits share the compactness
  ([q3_capabilities.tex:10-12](latex/q3_capabilities.tex#L10-L12),
  [q3_nesya_comparison.tex:114-120](latex/q3_nesya_comparison.tex#L114-L120)). A reviewer
  will conclude: "it does, on a tiny fragment, what NeSyA already does in general."
- **The admitted fragment is very narrow.** Not admitted:
  - nested temporal operators inside β
  - G(a → F b)
  - three occurrences of an atom
  - two repeated atoms
  - shifted repeats such as G(Xa ∧ XXa)
  - any shared atom across clauses

### 1.3 [Major] The contract grid exercises the dependency mechanism in fewer cells than it suggests
The naive independent-witness formula is exact, with error ≈ 1e-16, in **7 of the 16
cells**:
- all four `delayed` cells, because its atoms are distinct;
- `recurrence`, `persistence` and `composed` at k=4, L=8. There are only L−k = 4 pairs on
  k = 4 residue chains, so each chain has one edge and no witnesses overlap.

See `results/q3_contracts/audit_*.json`. The docs acknowledge this
([Q3_CONTRACT_EXTENSION.md:134-135](docs/q3/Q3_CONTRACT_EXTENSION.md)). The paper does
not: it says the cases "include all 16 cells of the four-family sensor-contract grid"
([q3_nesya_comparison.tex:18-19](latex/q3_nesya_comparison.tex#L18-L19)). State it, or
replace k=4/L=8 with a length at which the chains overlap.

### 1.4 [Major] "Learning" shows gradient equivalence, not a finding
- The streaming extension, sparse DFA, ROBDD and NeSyA produce identical parameter
  trajectories (to within 1e-12 / 4e-14). The code asserts this
  ([q3_capabilities.py:317](src/benchmarks/q3_capabilities.py#L317),
  [q3_contracts.py:343](src/benchmarks/q3_contracts.py#L343)).
- That is the expected outcome for any exact method on the same objective. It shows the
  gradients are usable. It is not a comparative or novel result.
- The one substantive observation is atom-grounding failure on persistence (balanced
  accuracy 0.515). It is negative and shared by all backends.

The text is honest about this. But it means "upstream perception gradients" should not be
listed as a contribution ([1_introduction.tex:54-60](latex/1_introduction.tex#L54-L60)).

### 1.5 [Major] Unbounded decision delay is shown only on degenerate formulas
- **The two headline delay examples are specification bugs:**
  - G(Xa) is unsatisfiable on every non-empty finite trace.
  - G(a → Xa) uses strong X. It is equivalent to G¬a on finite traces: any `a` is a
    permanent violation.

  Both are behind the "40×" streaming result
  ([6_experiments.tex](latex/6_experiments.tex), streaming paragraph) and the "127 minutes"
  arrival-clock result
  ([q1_followup_summary.tex:55-58](latex/q1_followup_summary.tex#L55-L58)).
- **On the satisfiable, non-degenerate formulas the maximum default delay is 1 = H.**
  Those formulas are (Xa)∧X(Xa) and a U (b∧Xc)
  (`latex/generated/rq2_delay_rows.tex`). F(a∧Xb) has delay 0.
- **The general claim needs support.** The paper states "decision delay is not bounded by
  H; it can grow with trace length"
  ([4_rulerunner.tex:281](latex/4_rulerunner.tex#L281),
  [6_experiments.tex:126](latex/6_experiments.tex#L126)). That is true in general, but
  every witness is an END-trap artifact of strong Next.

**Suggestion:** characterize when delay exceeds H. It plausibly requires the event
language to force falsity only through END semantics. Then either find a natural
satisfiable example or reframe the exact head as a guarantee rather than a practical
speed-up.

### 1.6 [Major] The cold-start advantage is fragile and over-emphasized
- **The abstract foregrounds it:** "Estimated native total costs can favor RuleRunner…"
  ([main.tex:34](latex/main.tex#L34)).
- **The window is tiny.** On IJCNN-4 at B=128, original RuleRunner wins only before about
  191 traces, i.e. one batch or roughly 0.1 s of work. At B=1 it wins before about 7
  traces ([6_experiments.tex:465](latex/6_experiments.tex#L465)).
- **The DFA cost being beaten is a toolchain cost.** The 114 ms DFA construction is the
  `ltlf2dfa` + MONA subprocess pipeline. An in-process or cached LTLf→DFA toolchain could
  remove the effect.
- **The same caveat applies to the compactness result.** At k=12, the 9 s explicit-DFA
  compile is MONA, and the hand-specialized symbolic circuit dominates every other
  method.

The paper hedges correctly, but the abstract gives this result more weight than it can
bear.

### 1.7 [Major] The NeSyA cost row at k=8 needs a mechanism, or it looks unfair
- **The number:** NeSyA's forward+backward takes 51,219 ms against 204 ms forward
  (`latex/generated/q3_nesya_cost_rows.tex`).
- **The cause:** upstream `DeepFA.forward` fills a dense `B×L×Q×Q` tensor through
  **in-place slice assignment, once per edge**
  ([third_party/nesya/deepfa/automaton.py:198-206](third_party/nesya/deepfa/automaton.py)).
  In backward, each of the ~2Q `CopySlices` nodes copies the whole gradient tensor (about
  200 MB at Q=257). So backward cost grows with edges × B·L·Q².
- **What it reflects:** a property of upstream tensor assembly, not of NeSyA's method.
- **What the paper says:** only "dense batch path"
  ([q3_nesya_comparison.tex:74](latex/q3_nesya_comparison.tex#L74)).
- **Suggestion:** explain the mechanism. Consider adding a one-line-patched variant (stack
  the edge weights instead of slice-assigning) as a sensitivity row. Otherwise NeSyA
  authors or reviewers can dismiss the comparison.
- **Coverage asymmetry:** NeSyA learning was run only on the four k=2, L=8 contracts,
  against 16 cells for the stream.

### 1.8 What remains strong (keep it central)
- The shared-register counterexample.
- The proved safe fragment.
- The bounded-event theorem with its prefix-soundness argument.
- The progression theorem, including Codex's sound finiteness argument for the residual
  closure.
- Exact certification that separates final, prefix and online equivalence.
- The honest CPU result: symbolic DFA has the lowest steady-state latency on all 24
  workloads.

Codex also *improved* some claims. It replaced the over-strong "no priority order over the
register can be correct" with a scoped information-loss statement, and fixed the RQ4
Pareto zero-RSS bug.

---

## 2. Consistency and correctness of the draft's claims

1. **[Medium] The intro contradicts the paper's own scope.** It says crisp monitoring
   separates the questions "before considering perception or learning"
   ([1_introduction.tex:22](latex/1_introduction.tex#L22)). The paper then does
   perception and learning (Q3).
2. **[Medium] The DeepDFA section contradicts Q3.** It says "we do not evaluate
   perception, probability calibration, or learned transitions"
   ([3_deepdfa.tex:102-103](latex/3_deepdfa.tex#L102-L103)). Q3 reports ECE/calibration
   and perceptor learning.
3. **[Medium] The capability-matrix text says the exactness columns are "almost uniformly
   filled"** ([5_theory_cmp.tex:132](latex/5_theory_cmp.tex#L132)). In fact four of seven
   rows lack exact online labels, and four lack full LTLf coverage.
4. **[Medium] The two statements of the progression theorem differ.**
   - The main text includes the normalization hypothesis ("with a finite Boolean
     representative normalization", [4_rulerunner.tex:459](latex/4_rulerunner.tex#L459)).
   - The appendix restatement omits it ([proofs.tex](latex/proofs.tex), progression
     theorem).
5. **[Medium] Proposition "Exact admitted marginals" has no proof environment.** See
   [q3_capabilities.tex:24](latex/q3_capabilities.tex#L24). The appendix
   ([q3_capability_details.tex](latex/q3_capability_details.tex)) gives an informal
   derivation only.
6. **[Medium] "Support" is misused for "variable scope".** Examples: "disjoint event
   supports" ([probabilistic.py:5](src/monitors/rulerunner/probabilistic.py#L5),
   [q3_contracts.py:397](src/benchmarks/q3_contracts.py#L397), CLAUDE.md), and
   "sibling nonconstant supports are disjoint" / "Independence between event supports"
   ([q3_capability_details.tex:7-41](latex/q3_capability_details.tex#L7-L41)). In
   probability, *support* means the set of outcomes with positive mass, so a probabilist
   will misread this. Use "disjoint variable sets" or "disjoint scopes".
7. **[Medium] Confusing research-question naming.**
   - Two subsections are both titled "RQ2: …"
     ([6_experiments.tex:95](latex/6_experiments.tex#L95) and
     [:230](latex/6_experiments.tex#L230)).
   - Unnumbered subsections sit between RQs.
   - "Q1 follow-up" and "Q3" collide with RQ1/RQ3; CLAUDE.md even needs a note that "RQ3
     there means structural scaling, distinct from Q3".
   - Use one scheme.
8. **[Medium] Reference to another, unpublished paper.** The draft says "remain evidence
   for the separate automata paper"
   ([6_experiments.tex:368](latex/6_experiments.tex#L368)). This is an internal planning
   remark.
9. **[Medium] Methodological weaknesses that reviewers will notice** (stated, but
   unfixed):
   - RQ4 ran on Python 3.10 while the others ran on 3.11.
   - RQ2 and RQ3 thread counts were not recorded.
   - Historical runs were made at commit `f073479` plus uncommitted source that was not
     archived ([experiment_details.tex:74](latex/experiment_details.tex#L74)).
   - CIs come from only five workers.

   If the timing claims stay, consider rerunning RQ2/RQ3 under recorded settings.
10. **[Minor] The paper depends on repo-relative figure paths.** It includes figures via
    `../results/...` ([q3_nesya_comparison.tex:107](latex/q3_nesya_comparison.tex#L107),
    [q3_capability_details.tex:114](latex/q3_capability_details.tex#L114), etc.). Building
    `latex/` on its own, e.g. on Overleaf or in a submission bundle, fails. Other figures
    are already copied into `latex/generated/`; do the same for these.
11. **[Minor] Placeholders remain:** `\author{Author name}` and `\date{Date}`.
12. **[Minor] Repository wording appears in the paper.**
    - `\path{results/...}`, CSV names, commit hashes, and the `to_delete/` quarantine
      ([experiment_details.tex:268](latex/experiment_details.tex#L268)).
    - "the new dependency audit", "earlier control", "old summary".
    - Code provenance in the conclusion
      ([7_conclusion.tex:55](latex/7_conclusion.tex#L55): "uncommitted source… recoverable
      snapshots").

    This belongs in an artifact appendix or README, not in the main text or conclusion. A
    commit hash and repository paths may also matter for double-blind review.

---

## 3. Writing quality

- **[Major] Hedging overwhelms the contributions.** The active LaTeX contains about 106
  occurrences of "does not / not a / not an / rather than / not establish…". Many
  paragraphs end with a disclaimer such as "not evidence of…", "not a universal…", or "no
  … claim follows". Individually they are correct. Together they hide what the paper
  *does* show. Keep the limitations in one Limitations paragraph or section and let the
  results speak.
- **[Major] The abstract** is too long and repetitive: "Neural representations are
  additionally compared… Neural representations nevertheless expose…". It reads as a
  list of evidence checkpoints, with three trailing sentences bolted on for Q3 and NeSyA.
- **[Medium] Dense jargon in the contributions list.** For example: "artifact-backed
  semantic and CPU evaluation distinguishing native setup, offline certification,
  persistent representation storage, final-only batching, and streaming decisions"
  ([1_introduction.tex:46-48](latex/1_introduction.tex#L46-L48)).
- **[Minor] Typos and grammar:**
  - "one of the most popular tool" ([1_introduction.tex:7](latex/1_introduction.tex#L7))
  - "is a logic formalism" ([1_introduction.tex:5](latex/1_introduction.tex#L5))
  - "disjuction" ([4_rulerunner.tex:11](latex/4_rulerunner.tex#L11))
  - "the result constitute" ([4_rulerunner.tex:23](latex/4_rulerunner.tex#L23))
- **[Minor] Comment clutter.** Many "Your old text" comment blocks are now in the source.
  This follows the CLAUDE.md rule, but it makes the source hard to read. Prune them once
  you accept the replacements.

---

## 4. Code

No functional bug was found. Verified by reading and checking by hand:
- the streaming window and END boundaries for strong/weak X;
- the residue-chain tail index `((n-1-r) mod k)+1`;
- the AND/OR/IMPLIES bound formulas;
- sparse cube weights;
- the BDD Until/Release recurrences;
- the circular buffer in `FactoredDelayMonitor`;
- the out-of-place `index_copy` in the NeSyA adapter;
- the experiment label functions against LTLf semantics;
- the Markov stress recurrence;
- alarm timing alignment;
- expected-Brier and Bayes-threshold formulas.

Nits:
1. **[Minor] Dead computation.** `eventized_skeleton` is computed but unused (see 1.2).
2. **[Minor] Inconsistent empty-stream return.** `final_probability()` returns a 0-d
   float32 `torch.tensor(...)` when nothing has been streamed, even when the stream is
   batched or float64
   ([probabilistic.py:171](src/monitors/rulerunner/probabilistic.py#L171),
   [probabilistic_dependencies.py:155](src/monitors/rulerunner/probabilistic_dependencies.py#L155)).
3. **[Minor] Fragile `lengths` validation.**
   - In `SparseProbabilityDFA` and `OfficialNeSyA`, validation assumes `lengths` is a
     tensor. A list raises `AttributeError` instead of `ValueError`.
   - The base monitor converts with `torch.as_tensor`.
4. **[Minor] Stale state after finalization.** `SymbolicEventPipelineMonitor.final_verdict()`
   mutates the pipeline (`finish()`), so calling `step()` afterwards runs on a flushed
   pipeline ([factored_delay.py:196-204](src/monitors/factored_delay.py#L196-L204)).
5. **[Minor] Process-global side effects.** The NeSyA adapter changes the global default
   dtype and `os.environ["PATH"]`. This is documented, but unsafe outside serial workers.
6. **[Medium] Active code depends on the quarantine folder.**
   [validate_paper_cpu_results.py:208,272](scripts/validate_paper_cpu_results.py#L208), a
   test ([test_rq2_cost_of_correctness.py:24](tests/test_rq2_cost_of_correctness.py#L24)),
   the paper appendix and `results/paper_cpu/README.md` all depend on files inside
   `to_delete/`. Deleting the folder its name invites you to delete breaks validation and
   tests. Rename it (e.g. `archive/`) or move the retired Pareto CSV elsewhere.
7. **[Minor] Duplicated code.** `SensorPerceptor`, `metrics` and the training loops are
   duplicated across `q3_capabilities.py` and `q3_contracts.py`.

---

## 5. Repository hygiene and documentation

- **[OK] Nothing was lost in the reorganization.**
  - All 94 deleted paths exist elsewhere.
  - `old/` was moved byte-identically to `to_delete/old/`.
  - Nine docs moved into `docs/<topic>/` were edited during the move, mostly scope and
    status updates.
  - `results/rq4/rq4_pareto.csv` was moved to `to_delete/results/rq4/` and its
    replacement is in `results/paper_cpu/pareto.csv`.
- **[Medium] Codex rewrote the scope of a co-author's fork.**
  `artur_future_work/README.md` now calls the fork "Historical independent fork" and
  points to the parent's probabilistic docs. That is a team decision Artur should agree
  with, since the parent paper now occupies the fork's probabilistic topic.
- **[Medium] The project context Claude reads changed.** CLAUDE.md was rewritten by Codex.
  It now encodes the expanded scope (Q3 and NeSyA "in the draft") and conflicts with the
  earlier crisp-only plan in your memory notes. Decide which is current.
- **[Minor] `latex/main.bbl` is stale.** It is dated Oct 3 and lacks six new keys
  (`garcez1999cilp`, `emerson90`, `bacchus&kabanza98`, `choi2020circuits`, `NesyA`,
  `declare_handbook_2022`). The committed `main.pdf` does resolve them. Binary build
  outputs (`main.pdf`, `main.synctex.gz`) are tracked.
- **[Minor] BibTeX warning:** "empty journal in arafat2005runtime".
- **[Minor] The new submodule is GPL-3.0** (`third_party/nesya`). That is fine as an
  unmodified submodule, but check compatibility if you publish an artifact that bundles
  it (`source.zip` archives include the pinned NeSyA source).
- **[Minor] Large untracked set.** There are 66 untracked paths (results about 10 MB,
  including several `source.zip` snapshots). Plan the commit split:
  - code + tests
  - results
  - LaTeX
  - docs reorganization

---

## 6. What was run

| Check | Result |
|---|---|
| `python -m pytest -q` (full suite, nesy-monitoring env) | 1101 passed, 1 skipped (NeSyA), 6 xfailed |
| `.venv-nesya/bin/python -m pytest tests/test_nesya.py` | 18 passed |
| `check_documentation_links.py` | 280 links / 50 files OK |
| `summarize_q3_capabilities.py --check`, `rq1_semantic_characterization.py --check`, `validate_paper_cpu_results.py` | pass |
| `generate_paper_tables.py --check`, `generate_q1_followup_tables.py --check`, `summarize_q3_contracts.py --check`, `summarize_q3_nesya.py --check`, `summarize_nesya_dtype.py --check` | pass (generated tables match frozen records) |
| LaTeX build (copy in scratch dir, pdflatex + bibtex) | builds; citations resolve |

Hand-verified numbers:
- 61× / 3.2× / 9.6 / 1.2 latency ratios
- one-batch totals of 131.2 / 112.5 / 78.6 ms
- crossovers of about 191 / 1.7k / 7 / 13 traces
- 40.94× storage, 107.5× compile, about 330× runtime
- 3/8 vs 7/16
- 0.7852 = 1 − 55/256
- 122 parameters
- Bayes threshold 1/5
- 16,810,000-byte dense tensor at k=10

## 7. Not covered
- I reread no experiment raw data beyond the summaries and audits cited above, and reran
  no timing or training grid.
- The appendices `q1_followup.tex`, `q3_capability_details.tex`, `q3_nesya_details.tex`,
  `cilp_encoding.tex` and `experiment_details.tex` were skimmed by targeted search, not
  read line by line.
- The CILP witness appendix and `scripts/generate_cilp_witness.py` were not
  independently replayed.
- The experiment drivers (`experiments/q1_followup.py`, `q3_nesya.py`,
  `q3_probabilistic_*.py`), plotting scripts and the docs in `docs/` were spot-checked,
  not fully reviewed.
- `docs/q3/Q3_PROBABILISTIC_*` and `Q3_BASELINE_RESULTS.md` are earlier-stage reports
  that I did not reconcile with the final draft.
