# Adversarial review of WS-C (theory) and WS-D (learnable specification)

22 November 2026. Scope:
- [WS-C report](WS-C-theory.md) against [root_factorization.md](../theory/root_factorization.md),
  [src/monitors/progression](../../src/monitors/progression/) and
  [experiments/declare_pilot/measure.py](../../experiments/declare_pilot/measure.py).
- [WS-D report](WS-D-learnable-spec.md) against
  [results/learn_spec/h7_v1](../../results/learn_spec/h7_v1/) and
  [experiments/learn_spec](../../experiments/learn_spec/).
- The uncommitted edits to [ROADMAP.md](../../ROADMAP.md) and
  [docs/EVIDENCE.md](../EVIDENCE.md).

Checks at review time:
- `pytest -q`: 1,107 passed, 3 skipped, 6 xfailed. WS-C reported 1,086
  passed and 31 skipped. Untracked tests have been added since, and this
  environment may have more external tools available.
- `rq1_semantic_characterization.py --check`: current.
- `check_documentation_links.py`: fails, but only on links in WS-A and H7b
  files that are outside this review.

No code or results in the repository were modified. All recomputations were
read-only scripts run outside the repository in the `nesy-monitoring`
environment. The method for each one is described where it is used, so it can
be repeated.

## Verdicts

| Item | Verdict |
|---|---|
| T1 progression identity, residual invariant, exact crisp stop-now | **Confirmed.** Every step matches the code. |
| T1 "root-union theorem" | **Correct but definitional.** The 41-model key-set check is a determinism check, not evidence. |
| T1 linear size | **Confirmed under its stated assumptions.** The bound also hides a `2^{k_r}` guard factor. |
| T1 quadratic pilot storage | **Confirmed, and an implementation artifact.** A circuit holding only the connections it uses needs about 15.9k parameters on the 484-constraint model, against 1.13 M nonzero and 5.80 M dense entries. |
| T2 permanent satisfaction exact, violation sound and incomplete | **Confirmed.** The alphabet dependence is larger than the text suggests: labels are not local to a root, and the structured head is not exact on one-hot inputs. |
| WS-C numbers | **All reproduce.** One understatement: five models hit the aggregate cap, not two. |
| WS-D numbers | **All reproduce exactly.** Some unfavourable numbers are missing (see 2.1). |
| WS-D statistics | **Correctly computed.** Percentile bootstrap over 10 clusters is somewhat anti-conservative. Conclusions survive except label-only exact recovery under a sign test. |
| "Exact set recovery" against the miners | **Unfair as an endpoint.** On clean data, a redundancy-pruned miner matches the gates. The gain under noise survives on language equivalence and accuracy. |
| WS-D headline "H7 is positive for four-constraint plants" | **Overstated.** Suggested status: *partially supported [P]* (see 2.5). |
| ROADMAP/EVIDENCE diff | **Mostly accurate.** It needs four qualifications (see Part 3). |

---

## Part 1. WS-C theory

### 1.1 Steps checked against the code and confirmed

- **Progression identity.** Each clause of `prog` satisfies `w ⊨ prog(f,s) iff s·w ⊨ f`, including `w = ε`
  ([progression.py](../../src/monitors/progression/progression.py)). I checked
  every rewrite that a smart constructor in
  [formula.py](../../src/monitors/progression/formula.py) applies, on `ε` and on
  nonempty words:
  - `neg` NNF dualities: X/WX, F/G, U/R and De Morgan;
  - `_are_complements`;
  - `until(x,false)=false` and `until(true,y)=F y`;
  - `release(x,true)=true` and `release(false,y)=G y`;
  - `F F x = F x`, `G G x = G x`, `X false = false` and `WX true = true`.
  All are valid under the total semantics. The trust base also includes SymPy's
  `simplify_logic`, which is assumed to return a Boolean-equivalent expression.
  The note should say this.
- **`last` and `holds_empty`.** These match `[s ⊨ r]` and `[ε ⊨ r]`, and
  `_last_rules` in [structured.py](../../src/monitors/progression/structured.py)
  is the same recipe.
- **CILP arithmetic.** I checked it against `_layer_matrices` in
  [cilp.py](../../src/monitors/rulerunner/cilp.py):
  - a matching body gives `W/2`, and one mismatch gives `−3W/2`;
  - an output with `j` of `m` rules firing gives `W(2j−1)`;
  - an empty body gives `W/2`, so it always fires;
  - a head with no rules gets bias `−1`.
- **The readout uses the right root set.** `advance` computes `last` from the
  pre-step state `Q(u)` and the current letter, then reactivates. That is
  exactly `stop_now(u·s) = ⋀{last(r,s) : r ∈ Q(u)}`.
- **`F aᵢ` size example.** The closed forms are dense `14n² + 2n` and nonzero
  `6n² + 5n`. They give 232/912/3,616 and 116/424/1,616 at n = 4/8/16, as
  reported.
- **Pilot numbers.** All recomputed from
  [results/declare_pilot](../../results/declare_pilot/):
  - 92,177 prefixes with 0 mismatches against progression, and 32,825 with 0
    mismatches against MONA;
  - Lydia built 41/41 models, with at most 16,362 states and at most 6.27 s;
  - the largest root build had 495 roots, 928 closure nodes, 5,804,317 dense
    entries and 1,127,732 nonzero entries, in at most 15.3 s;
  - one model had 70,902 aggregate root sets;
  - the `196` prefix-bit count is consistent with lengths 1–4 over two
    activities: 98 bits per formula.
- **Template bound.** I rebuilt all 17 templates with argument pairs `(t1,t2)`,
  `(t2,t1)`, `(t1,t10)` and `(t10,t1)`. The last two exercise names where one
  is a prefix of the other. The maximum was 6 roots and 2 guard atoms, as
  reported.
- **T2.** The satisfaction, violation and counterexample arguments are correct.
  The three regression tests in
  [test_root_factorization.py](../../tests/test_root_factorization.py) encode
  them.

### 1.2 Errors, gaps and hidden assumptions

**E1. The root-union "theorem" holds by definition.** `Dₛ(Q)` is *defined* as
`⋃{Eₛ(r) : r ∈ Q}`, so it distributes over union by construction, and
`Q(u) = ⋃ᵢ Qᵢ(u)` is immediate. The substantive results are:
- the residual invariant `w ∈ LΣ(Q(u)) iff u·w ⊨ ⋀φᵢ`, which gives exact
  stop-now verdicts;
- the size accounting.

Call the union identity a lemma or observation. The EVIDENCE sentence
"Rebuilding all 41 models gave exact key-set equality with the per-constraint
root unions" checks that the builder is deterministic, not that the theory
holds. Keep it as a consistency check and do not cite it as evidence for C3.

**E2. The large models have no independent check of exactness.** The
92,177-prefix check compares the network against `ProgressionEngine`. Both
share `prog` and `simplify`, so a bug in either would not show. The independent
MONA check covers only the 17 models MONA built:
- all 13 six-activity models, up to 138 constraints;
- the four 4-constraint models with 10 and 16 activities.

No model with 10 or 16 activities and more than 4 constraints is checked
against an independent tool. Lydia builds all 41 models, so exporting its DFAs
(for example as DOT) and replaying the frozen `bits` would close this gap
cheaply.

**E3. T2's dependence on the alphabet goes beyond "the alphabet must agree".**
- *(a) Labels are not local to a root.* Under one-hot events, the projection of
  the alphabet onto a root's atoms contains the all-false letter exactly when
  some activity lies outside those atoms. So a root's label depends on the
  global activity set. Example: `G(a | b)` is valid over one-hot `{a,b}` and not
  valid over one-hot `{a,b,c}`. Per-template labels therefore cannot be cached
  across models. They must be compiled for the alphabet the monitor is deployed
  on. The note mentions the all-false letter but not this consequence.
- *(b) The structured monitor's "exact" head is exact only for `Σ = 2^A`.* It
  classifies aggregate sets over unrestricted valuations. On one-hot inputs it
  is sound, because one-hot letters are a subset of `2^A`, but it can fire late
  or never. Verified: `ProgressionRuleRunnerStructuredMonitor.compile("G(!(a & b))")`
  returns `UNDECIDED` after the one-hot event `a`, although the property is
  valid on that alphabet. The new test
  `test_one_hot_validity_uses_only_permitted_transitions` asserts this
  (`0 not in graph.accepting_sinks`). The WS-C report and the EVIDENCE diff
  still call this head "exact" without the qualifier.
- *(c) The aggregate counts are lower bounds for that head.* `run_agg` explores
  one-hot letters only. The structured builder would explore every valuation,
  with `2^{|atoms|}` letters per state (65,536 at 16 activities), so it would
  see at least as many sets.
- *(d) Behaviour at the empty prefix.* `LΣ` includes `ε`. Before any event,
  `F true` is therefore not permanently satisfied, although it is valid in
  standard nonempty-trace LTLf. After at least one event the two notions
  coincide. State this once in the note.

**E4. The linear bound hides a guard factor that is exponential in `k_r`.**
`Sᵣ` enumerates all `2^{kᵣ}` local valuations (`build_root_local`, and
`MAX_GUARD_ATOMS` in the structured builder). The bound is linear only when
guard width is bounded, as it is for Declare (`kᵣ ≤ 2`). On one-hot alphabets
only `kᵣ + 1` projected letters can occur. For the 484-constraint model this
needs 1,597 reactivation rules instead of 2,116.

**E5. The naming-scheme argument is fragile.** "An order-preserving renaming
preserves the structural-key order" depends on how activity names compare
character by character with operator names in the keys. It holds for `tN`
names, and I checked the `t1`/`t10` prefix case. A cleaner justification:
each template has finitely many key order types, so per-template closures are
uniformly bounded under any naming. Otherwise, rest the claim on the empirical
check alone.

**E6. Five models hit the cap, not two.** The WS-C report and the EVIDENCE diff
say the two largest 16-activity models exceeded 300,000 aggregate sets. In fact
five models stopped at the cap:

| Model | Activities | Constraints |
|---|---:|---:|
| `m16_p0_n128` | 16 | 128 |
| `m16_p0_n372` | 16 | 372 |
| `m16_p1_n64` | 16 | 64 |
| `m16_p1_n128` | 16 | 128 |
| `m16_p1_n484` | 16 | 484 |

Separately, `m16_p0_n64` completed with 246,686 sets.

**E7. Position the incompleteness as the known local-automata limitation.**
Root-level permanent violation misses *conflicts*. Maggi et al. (2011) use a
global automaton for exactly this reason, so the paper should present T2 as
recovering that known boundary, not as a new phenomenon. `X true`/`WX false` is
minimal but artificial. A Declare example, verified in code:
- Constraints: `response(a,b) ∧ not_succession(c,b)`, that is
  `G(a → F b) ∧ G(c → G ¬b)`. Prefix: `⟨c, a⟩`.
- Active roots include `F b` and `G ¬b`. Each is satisfiable and together they
  are unsatisfiable.
- The structured aggregate head returns `VIOLATE`.
- The per-constraint lazy engines return `UNDECIDED`, and so would root-level
  labels.

**Comparison with Lydia (not an error; it affects framing).** On these mined
models the DFA wall applies only to ltlf2dfa/MONA. Lydia's minimal DFA for the
484-constraint model has **248 states**, about 3,968 transition entries over 16
letters. That is smaller than even the sparse 15.9k-parameter circuit below. It
is also more than 1,000 times smaller than the more than 300,000 one-hot
aggregate root sets for the same model, which illustrates that raw root-set
counts are not minimal language classes.

### 1.3 Is the quadratic tensor growth an artifact? Yes. Here is how to fix it.

**Source.** `_layer_matrices` allocates every module at the full shared width:
- each evaluation module is `H × |C|`, with `|C| = 928`;
- each reactivation module is `H × (|R| + |A|)`, with width 511.

It also gives every output with no rules a `−1` bias. With 1,360 evaluation
rules and 2,116 reactivation rules, the frozen dense count decomposes exactly:

```text
2·1360·928 + 2·2116·511 + (928·928 + 495·511) + 3476 hidden biases = 5,804,317
```

About 1.11 M of the 1.13 M nonzero entries (≈98%) are `−1` biases on outputs
that no rule in the module targets.

**Measured size of the circuit.** The counts below were rebuilt with
`build_root_local`. They count, per rule, its body literals, hidden bias and
output weight. Evaluation rules are included, plus one readout literal per
root.

| Model | n | Roots | Closure | Reactivation rules | Circuit params | Frozen nonzero | Frozen dense |
|---|---:|---:|---:|---:|---:|---:|---:|
| m6_p0_n4 | 4 | 6 | 16 | 11 | 108 | 394 | 1,009 |
| m10_p0_n219 | 219 | 222 | 406 | 830 | 6,438 | 221,776 | 1,071,391 |
| m16_p0_n372 | 372 | 379 | 710 | 1,595 | 12,038 | 664,177 | 3,371,975 |
| m16_p1_n484 | 484 | 495 | 928 | 2,116 | 15,935 | 1,127,732 | 5,804,317 |

That is about 29–33 parameters per constraint, so linear in practice, as T1
predicts. The circuit is about 70 times smaller than the nonzero count and
about 360 times smaller than the dense count at n = 484.

**Fixes, in order of effort.**
1. *Store each module over its own inputs and outputs.* Gather the module's
   inputs (`R[r]` plus the atoms of `r`, or the two children for an evaluation
   node). Apply a small dense block. Scatter into the successor indices with
   `scatter_reduce(..., "amax")`. Drop the bias on outputs with no rules: the
   state starts at `−1` and is merged by `max`, so those outputs already have no
   effect.
2. *Fuse all reactivation modules into one block-sparse layer.* Use one CSR
   `W_ih` with `kᵣ + 1` nonzeros per rule, a hidden bias per rule, and a
   head-index vector with segment-max. This also removes the Python loop over
   modules, which is the H10 throughput problem.
3. *Replace the closure sweep with boundary bits per (root, letter).* By the
   progression identity at `w = ε`, `last(r,s) = holds_empty(N(prog(r,s)))`, so
   it can be tabulated alongside the emissions. Add a rule
   `R[r] ∧ guard(s) → FAIL` for each `(r,s)` with a false bit, and read out
   `stop_now = ¬FAIL`. This removes the 928 sequential evaluation modules. The
   step then has depth two, which is the same as for reactivation.
4. *Optional.* Share one hidden unit across all successors of the same
   `(r,s)`: 8,273 instead of 10,484 reactivation parameters at n = 484.
   Enumerate only the `kᵣ + 1` letters that one-hot inputs can produce.

**Caveats.** These are parameter counts. Time per step after the rewrite has
not been measured. Dense padding may still be preferable for some accelerator
kernels, and no GPU claim follows from any of this.

---

## Part 2. WS-D learnable specification

### 2.1 Recomputed numbers

I recomputed everything from `results.jsonl`, `plants.jsonl` and
`verification.json`. **Every number in the WS-D report reproduces exactly.**
That includes:
- the four corruption tables;
- the gains and intervals over the tuned miner;
- the n = 4 grid, the 35/110 · 0/110 · 0/110 recovery counts, and the clean
  5/2/1;
- clean-event accuracy of 97.99, 91.44 and 83.46 under combined corruption;
- language equivalence of 18/30 and 15/30 on clean data, and 16/180 under
  combined corruption;
- 710/1,080 and 816/1,080 fits at the iteration cap, and 114/360 converged;
- 457 extracted conjunctions and 7,312 crisp evaluations;
- the 772.96 s wall time;
- realized label and top-symbol error rates matching their nominal rates.

The report omits some numbers that weaken the headline:
- **Hard gates are not worse than soft gates on the H7 endpoint.** On the 330
  noisy conditions, hard gates recovered 36 exact sets and soft gates 35. For
  language equivalence the counts are 55 and 53.
- **Most recoveries come from fits that did not converge.** 21 of the 43
  soft-gate exact recoveries and 34 of the 44 hard-gate exact recoveries came
  from selected fits that hit the 150-iteration cap. Only 74/360 selected
  hard-gate fits converged.
- **Recoveries are concentrated in a few workflows.** Workflows 5, 7 and 9
  never produce an exact recovery, and workflow 3 produces one.
- **The extraction audit is small and not independent.** "7,312 crisp
  evaluations" means the first 16 test traces for each extracted conjunction.
  The comparison is against features computed from the same root-local graph.
  The independent check is the per-module MONA audit on 258 traces.
- **Scale.** At n = 8 and 16, soft gates were language-equivalent in 10 of 220
  noisy conditions, with 0 exact recoveries.
- **The oracle miner is far ahead under symbol noise.** The oracle miner (true
  symbols, possibly flipped labels) is language-equivalent in 54/90
  symbol-only conditions, against 19 for soft gates and 21 for hard gates.

### 2.2 Statistics

- **Pairing and clustering are correct.** The comparison is paired within each
  condition. The bootstrap resamples the 10 workflows and keeps all sizes and
  noise levels of a workflow together. My rerun with the same seed reproduces
  every interval.
- **Ten clusters make the percentile bootstrap somewhat anti-conservative.** It
  ignores the t correction, and its variance is smaller by the factor `(n−1)/n`.
  Comparison:

| Regime | Contrast | Bootstrap | t interval (9 df) | Workflows +/− | Sign test p |
|---|---|---|---|---|---|
| Clean | exact, soft − miner | [13.3, 43.3] | [7.9, 45.5] | 6/0 | 0.031 |
| Clean | language eq., soft − miner | [−30.0, 10.0] | [−32.6, 12.6] | 2/4 | 0.69 |
| Label only | exact, soft − miner | [5.0, 25.0] | [3.1, 26.9] | 5/0 | **0.062** |
| Label only | language eq., soft − miner | [16.7, 41.7] | [14.3, 45.7] | 7/0 | 0.016 |
| Symbols only | exact, soft − miner | [5.6, 18.9] | [4.3, 20.1] | 6/0 | 0.031 |
| Symbols only | language eq., soft − miner | [13.3, 30.0] | [10.2, 32.0] | 8/0 | 0.008 |
| Labels and symbols | exact, soft − miner | [3.9, 13.3] | [2.6, 14.0] | 7/0 | 0.016 |
| Labels and symbols | language eq., soft − miner | [4.4, 13.3] | [3.5, 14.3] | 8/0 | 0.008 |

- **Use t intervals or an exact permutation or sign test**, and report results
  by size. Pooling n = 4, 8 and 16 within a regime hides that every exact
  recovery under noise occurs at n = 4.
- **The interval is not really a contrast.** The miner's exact recovery is
  identically zero, so the "gain over tuned miner" interval is just an interval
  on the gates' recovery rate.
- **Multiplicity and pre-specification.** There are 24 contrasts with no
  multiplicity adjustment. The endpoint and the decision rule were written by
  the same session that ran the sweep, and I cannot verify that they were fixed
  beforehand.

### 2.3 Is "exact set recovery" fair to the miners? No.

- **Exact recovery is out of reach for the miners by construction.**
  Positive-support miners return *every* candidate that meets the support
  threshold. The screen makes each planted set irredundant, so any entailed or
  sample-supported extra rule breaks exact equality. Example: in workflow 0,
  n = 4, clean data, the miner returns the planted set plus candidate 24. That
  output is language-equivalent to the plant and scores "not recovered".
- **Post-hoc redundancy pruning closes the gap on clean data.** I took each
  tuned-miner output and dropped a candidate whenever the remaining set still
  entailed it, checked with `compare_languages` at a 20,000-state cap (no run
  hit the cap). Results on clean data:

| | n = 4 | n = 8 | n = 16 | Total |
|---|---:|---:|---:|---:|
| Pruned miner, ascending candidate order | 4 | 1 | 1 | 6/30 |
| Pruned miner, descending candidate order | 5 | 2 | 2 | 9/30 |
| Gates | 5 | 2 | 1 | 8/30 |

  On the same clean data:
  - the miners are language-equivalent in 18/30 conditions against 15/30 for
    the gates;
  - the miners are more accurate, by −0.12 points for soft minus miner, with
    interval [−0.23, −0.02].

  **The clean "+26.67" row is an artifact of the metric.**
- **Under noise, pruning cannot help.** The tuned miner is never
  language-equivalent under label or symbol noise. The fair comparison under
  noise is language equivalence plus accuracy, and there the gates do gain:

| Regime | Gates language-equivalent | Tuned miner | Gates accuracy | Miner accuracy |
|---|---:|---:|---:|---:|
| Label only | 18/60 | 0 | 99.50 | 85.16 |
| Symbols only | 19/90 | 0 | 93.71 | 83.00 |
| Labels and symbols | 16/180 | 0 | 90.97 | 75.24 |

- **The comparator is weak in ways that favour the gates.**
  - It is an in-house, positive-only miner with no redundancy removal.
    CLAUDE.md asks for released implementations, such as MINERful or Declare4Py
    (`requirements-declare4py.txt` is already present).
  - The strict miner is a strawman under label noise, since one flipped
    negative removes every rule that the trace violates.
  - The gate learner fits a symmetric label-contamination rate, which is
    exactly the noise model of the generator.
  - Half of the negatives violate exactly one planted rule. That is very
    informative to a discriminative learner and invisible to a positive-only
    miner.
- **The literature has discriminative Declare learners.** Examples:
  - DecMiner (Lamma et al., BPM 2007) learns from labelled positive and
    negative traces;
  - NegDis (Chesani et al., 2022) does the same;
  - deviance-mining classifiers use Declare-constraint features.
  None of them is in [RELATED_WORK](../RELATED_WORK.md). Citations should be
  checked before use.

  The natural *ablation*, a control and not an improved competitor, is a sparse
  conjunction learner over the same frozen Boolean features, such as greedy
  set cover or L1-regularized logistic regression. Without it, the gain cannot
  be attributed to the gated parameterization.

### 2.4 What the experiment does and does not show

- **The learning step is feature selection.** L-BFGS-B fits 378 gates and a
  contamination rate on *frozen* per-constraint acceptance features. These are
  crisp DFA verdicts, or exact per-constraint marginals under independent
  categorical events. Neither the CILP network nor the recurrence, delays or
  templates is trained. The same features come from per-constraint local
  automata (Maggi-style), so H7 tests nothing specific to the neural
  construction. C5 should be worded as "a sparse noisy-AND selection over a
  library of compiled constraint monitors".
- **Soft symbols do not help recovery.** The channel is the most favourable
  possible: calibrated, two candidates, and the true symbol always in support.
  Even so, soft inputs give no exact-recovery gain (36 hard against 35 soft
  under noise, and −3.33 points under symbol noise alone). The gain is in
  accuracy under combined corruption only: +1.85 on argmax accuracy and +3.40
  on clean-event accuracy. The "soft/noisy symbols" clause of H7 is therefore
  not supported as an advantage of soft inputs.
- **Recovery at scale and optimizer budget.**
  - Exact recovery is 0/220 under noise at n = 8 and 16, and language
    equivalence is 10/220.
  - Most fits stop at the iteration cap.
  - In 3/10 n = 4 plants a one-rule replacement preserves every clean label,
    which caps exact recovery even for a perfect learner.
- **The relaxation, extraction and belief statements are correct.** Verified:
  - the product head on crisp inputs equals the conjunction;
  - the counterexample of 0.25 against 0 holds;
  - per-constraint marginals are exact only under independent events.

### 2.5 Suggested H7 verdict

H7 is **partially supported [P]**:
- At n = 4 under label noise, discriminative gate selection over a fixed
  Declare library returns language-equivalent specifications where an
  in-house positive-support miner never does. Soft gates do so in 43/110 noisy
  n = 4 conditions, against 0 for the miner.
- Under label noise, gate selection gives higher held-out accuracy at every
  size.
- It does not recover plants of 8 or 16 rules.
- Soft symbol inputs do not improve recovery.
- On clean data, a redundancy-pruned miner matches it.

This is not yet the "gate for the ICML track". Before D1 relies on it, it
needs:
- a released miner;
- a discriminative symbolic control;
- results reported by size;
- an optimizer budget large enough for the fits to converge.

A parallel H7b run was still in progress during this review and is not
reviewed here ([WS-D-h7b.md](WS-D-h7b.md), `results/learn_spec_b/`, with no
summary yet). Its protocol adds a matched discriminative symbolic selector and a
larger optimizer budget, which addresses two of these points. A released miner
with redundancy removal is still missing there.

### 2.6 The proposed H9 experiment

- **Correct.** The 2ⁿ minimal-DFA argument is correct: every subset of
  pending obligations is reachable, and any two are distinguishable. The
  library count `2n(2n−1)` is correct.
- **Unbalanced priors.** The gate learner's library contains only ordered
  response pairs, while DeepDFA starts with no prior. The outcome is largely
  fixed by that prior.
- **A miner solves the proposed setting.** With clean symbols and labels, a
  support-1.0 miner with pruning solves H9 exactly, which is the ROADMAP's own
  H7 caveat. Include a miner, use the full 17-template library, and add noise.
  Otherwise, state the setting as "known template family".

---

## Part 3. The uncommitted ROADMAP and EVIDENCE edits

The edits correctly replace "linear in the number of constraints" with the
bounded-compilation statement, separate the local circuit from the padded
tensors, and keep stop-now and permanent verdicts apart. Remaining issues:

1. **ROADMAP C3 row.** It mentions MONA failures on the mined models but not
   Lydia, against CLAUDE.md. It should also say that the synthetic Lydia
   out-of-memory results come from inline runs with a 1.5 GB cap, so they are
   [P]. Add: "Lydia builds all 41 mined models in ≤6.3 s (≤16,362 states; 248
   for the 484-constraint model)".
2. **EVIDENCE: "exact permanent verdict head".** Qualify it as "exact for
   unrestricted Boolean valuations; sound but possibly late on one-hot inputs"
   (E3b).
3. **EVIDENCE: "exceeded 300,000 sets on each of the two largest".** Change to
   five models (E6), and say that the counts are one-hot lower bounds for the
   structured head (E3c).
4. **EVIDENCE: "Compiled vocabulary" paragraph.** Relabel it as a consistency
   check (E1). Add the coverage of the independent MONA check (E2).

T1/T2 as "Proved [E]" is acceptable once E1, E3 and E4 are reflected. C5, H7
and D1 were left untouched in the diff. That is correct for a parallel session,
and wording is suggested below. Separately,
`scripts/check_documentation_links.py` currently fails on
`experiments/winkler_pm/README.md:5`, which links to a missing
`docs/reports/WS-A-winkler-pm.md`. That belongs to WS-A, not to this diff.

## Part 4. Suggested wording

**ROADMAP §2, C3:**
> **Root factorization.** For separately compiled conjuncts, the root-local
> residual is exact: the crisp "stop now" verdict equals the conjunction's
> verdict at every prefix. The local circuit is additive in per-constraint
> compiled size, hence linear for templates of bounded size and guard width
> (Declare). The pilot's padded tensors grow quadratically; this is a storage
> artifact (about 16k circuit parameters against 1.13 M stored nonzeros at 484
> constraints). On 41 mined models ltlf2dfa/MONA built 17; Lydia built all 41
> in ≤6.3 s with ≤16,362 states. | Theory [E]; pilot [P]

**ROADMAP §5, T2 (append):**
> Individual-root labels depend on the deployment alphabet, including
> activities outside the root. The structured aggregate head is exact for
> unrestricted valuations and only sound on one-hot inputs. Root-level
> incompleteness is the conflict limitation of local automata (Maggi et al.
> 2011); example: response(a,b) ∧ not_succession(c,b) after ⟨c,a⟩.

**ROADMAP §2, C5 status:**
> [P]. Sparse gate selection over frozen per-constraint monitor features
> (H7 pilot): language-equivalent recovery at n = 4 under label noise
> (43/110 noisy conditions; in-house positive-support miner 0), higher accuracy
> under label noise at all sizes. No recovery at n = 8, 16; soft symbols do
> not improve recovery; a redundancy-pruned miner matches it on clean data.
> Released and discriminative baselines pending.

**ROADMAP §4, H7 "Decides" column or §6 D1 note:**
> H7 pilot partially supported; not sufficient for D1. Required: released
> miner (MINERful/Declare4Py) with redundancy removal, a discriminative
> symbolic control on the same features, per-size reporting, converged fits.

**EVIDENCE, new section "C5: learnable specification [P]":**
> Pilot `results/learn_spec/h7_v1`: 10 workflows × n ∈ {4, 8, 16} × 3 label ×
> 4 symbol noise levels, six activities, 378 candidate languages. Exact set
> recovery is not used as the primary endpoint because positive-support miners
> cannot attain it by design (redundancy-pruned miner on clean data: 6–9/30 vs
> gates 8/30). Language-equivalent recovery, soft gates vs tuned miner: label
> only 18/60 vs 0; symbols only 19/90 vs 0 (oracle-symbol miner 54/90);
> combined 16/180 vs 0; 43 of the 53 noisy cases at n = 4. Clean-label test
> accuracy under combined corruption: 90.97 vs 75.24. Hard-gate inputs match
> soft on recovery (36 vs 35 exact). 10 workflow clusters; report t intervals.

**EVIDENCE, C3 aggregate paragraph:**
> The one-hot search reached 70,902 aggregate root sets on a 219-constraint
> 10-activity model and hit its 300,000-set cap on five 16-activity models
> (64–484 constraints). Lydia's minimal DFA for the largest has 248 states, so
> these counts measure the root-set representation, not language classes. The
> standard structured head enumerates unrestricted valuations; it is exact
> there, sound on one-hot inputs, and would need at least these many sets.
