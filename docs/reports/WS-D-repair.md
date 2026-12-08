# WS-D · Local formula repair, desk check

Session: repair (WS-D), 2026-11-25. Feeds D1 (2026-12-10).
[Setup](../sessions/repair.md) · [Reuse argument](../theory/repair_reuse.md) · [Code](../../experiments/repair/) · [Records](../../results/repair/desk_v1/)

**Stage 0 status (2026-12-05 10:00): complete.** The pre-registered rule
gives **HEADROOM** in all three families (h = 0.89–0.93). Read the caveats:
the headroom is counted in evaluations, not wall time, and it is measured
against training consistency, which mostly accepts formulas that are not the
planted one ([§Stage 0 verdict](#stage-0-verdict)). Stage 1 needs separate
approval; nothing was started.
Live state: `results/repair/stage0_v1/STATUS`. Resume:
`setsid nohup bash experiments/repair/stage0_go.sh >> results/repair/stage0_v1/go.log 2>&1 < /dev/null &`
([§Stage 0](#stage-0-symbolic-headroom-test-in-the-hard-regime)).

**Status.** Desk check complete. The measurement (`results/repair/desk_v1/`)
finished: about 50 min wall time, single process, under 1 GB. Raw JSONL
records are frozen; `summary.txt` is derived. No learning was run. Nothing is
committed.

**Resume or reproduce.** The run is resumable and skips completed units.

```bash
conda activate nesy-monitoring   # from the repo root
python -m experiments.repair.run results/repair/desk_v1            # check, reuse, timing, search
python -m experiments.repair.summarize results/repair/desk_v1 > results/repair/desk_v1/summary.txt
```

## Verdict

**NO-GO for a learning pilot.** Learning has no headroom where we can
measure it, and RuleRunner has no reuse advantage over the matched control.
Exhaustive symbolic search with no localisation solves:
- planted single edits after a median of 14 candidate evaluations (3 ms);
- planted double edits after a median of 366 evaluations (0.5 s).

Exact minimal-edit repair from labelled traces already exists and is released
(ATLAS, ICSE 2025).

| Question | Verdict | Confidence |
|---|---|---|
| Q1 novelty | Seeded LTL repair from labelled traces is published, with code (ATLAS; LTL-Sketcher). Learned ranking of edits is the DeepCoder, Euphony and Prophet recipe. What remains new is the combination applied to LTLf specifications, which is a thin ICML contribution unless it brings a large gain. | medium-high |
| Q2 claim 2 (RuleRunner reuse) | **Fails** against the matched control. Root factorization reuses work at conjunct granularity, exactly like per-conjunct Spot DFAs. Inside a conjunct it reuses less than the offline subformula × position table, in 4 of 5 single formulas. No construction reuses per-trace run state once the edited node is active. A candidate costs about 0.1 ms with the table against 15–190 ms for a progression rebuild in this implementation. | **high (≈0.9) that claim 2 fails** |
| Q3 claim 1 (learning guides search) | A benchmark and decision rule are specified below, fixed in advance. The desk measurement already shows no headroom in the easy regime (formulas of 5–14 nodes, 200 clean traces). The only place left to look is the hard regime (16-constraint Declare plants, few traces, noise, larger grammar), where a matched symbolic localiser is still expected to win (H7b pattern). | **low (≈0.15) that claim 1 succeeds at ICML strength** |
| Q4 feasibility | A symbolic headroom test in the hard regime takes 1–2 person-days and under 2 CPU-hours, and could report by about 2026-12-02. A full learned-ranker result cannot be ready before about 2026-12-15, after the D1 date. An ICML submission (2027-01-22) needs about 20–25 person-days, competing with the IJCAI deadline (2027-01-11). | medium |

**Recommendation for D1.** This direction does not keep ICML open on its own.
If the team wants one more check before 12-10, approve only the 1–2 day
symbolic Stage-0 headroom test (§Q3, hard regime, no learning). Proceed to
learning only if it shows h ≥ 0.20. Otherwise treat repair as future work and
choose IJCAI.

Caveats on everything above:
- The measurement uses 7 small hand-chosen targets, a 15-edit grammar,
  random single-event traces and noise-free labels. The claims are about this
  regime and are stated as such.
- Timings are this repository's Python implementations (numpy table,
  sympy-based progression, Spot 2.16.3 subprocess). They support orders of
  magnitude, not constant factors.
- Q1 coverage is a two-hour web search. Several venues and code links are
  marked [Unverified] or [Memory] below.

## Q1. Novelty and baselines

Search: web and arXiv, 2026-11-25, standard and extended modes. Terms covered
LTL/LTLf/STL repair, specification repair from examples, sketching,
constrained LTL learning, Declare repair and discriminative Declare mining,
neural and GNN LTL learning, learned guidance for synthesis and repair, and
LLM-based specification repair. Coverage is not exhaustive. **[Paper]** means
read in the PDF stored in `papers/`. **[Search]** means taken from abstracts or
search snippets. **[Memory]** means taken from my own knowledge and not
re-checked in this session; verify before citing.

### Table

Columns: **Traces** means it repairs or learns from labelled traces. **Edits**
says whether it makes single or multiple edits. **Baseline** says whether it is
usable as a baseline for our task.

| Work | Venue, year | Code | Traces | Edits | Baseline | Note |
|---|---|---|---|---|---|---|
| **Specification repair** | | | | | | |
| ATLAS, Zhang, Kapoor, Dardik, Cui, Meira-Góes, Garlan, Kang, *Constrained LTL Specification Learning from Examples* [Paper] | ICSE 2025 | yes, [Zenodo 14578202](https://doi.org/10.5281/zenodo.14578202) | yes, positive and negative | multiple. A MaxSAT objective keeps as many old subformulas as possible, then minimises size | **yes, the strongest** | §VII-B "specification repair from demonstrations". 20/20 robot-arm repair problems solved, mean 37.25 s at a 180 s timeout, against Flie 1/20 and LTL-Sketcher 0/20 (Table I). Exact consistency only: the paper says AlloyMax cannot weight clauses, so noisy data is out of scope. **Infinite-trace LTL over lasso traces (§IV)**: using it on LTLf needs the standard encoding (finite trace `w` as the lasso `w·{end}^ω`, formula translated LTLf→LTL). That is a wrapper, not a modified competitor. [PDF](../../papers/ATLAS_constrained_LTL_ICSE2025.pdf) |
| LTL-Sketcher, Lutz, Neider, Roy, *Specification sketching for LTL* [Paper] | ATVA 2023 (LNCS 14216) | yes, [github](https://github.com/rajarshi008/LTL-sketcher) | yes | fills holes the user places (any formula, unary or binary operator) | yes, as an **oracle-localisation** baseline: holes at the true edit site | Localisation is given by the user. That is exactly the part a learned ranker would supply. [PDF](../../papers/LTL_sketching_2206.06722.pdf) |
| AuRUS, Brizzio et al., *Automated Repair of Unrealisable LTL Specifications Guided by Model Counting* [Paper] | GECCO 2023 | [Unverified] | no; the objective is realisability plus syntactic and semantic similarity | multiple (search-based) | no | Its mutation operators and similarity measures are a reference for the edit grammar. [PDF](../../papers/LTL_unrealisable_repair_GECCO2023.pdf) |
| ACoRe, Carvalho et al., *Automated Goal-Conflict Resolution* [Paper] | FASE 2023 | case studies on a project site | no; goal conflicts | multiple (GA, NSGA-III) | no | Syntactic LTL mutations scored by model counting. Reproduces 3/8 ground-truth repairs. [PDF](../../papers/ACoRe_FASE2023.pdf) |
| Ghosh, Sadigh, Nuzzo, *Diagnosis and repair for synthesis from STL* [Search] | HSCC 2016 | [Unverified] | no; infeasible MPC | minimal sets | no | STL; localises the repair through infeasibility. |
| ARepair (test-driven Alloy repair), BeAFix, ICEBAR, ATR [Memory, Search] | ICSE 2018, ICSE 2021, ASE 2022, ISSTA 2022 | yes | tests or assertions, an analogue of labelled traces | single and multiple | no (Alloy) | Mature repair-from-tests methodology for declarative specifications, including overfitting to thin tests. |
| **Declare and process models** | | | | | | |
| Maggi et al., Declare map discovery with repair: strengthen, weaken, refute or add constraints from a log [Search] | Springer LNCS, 2013 [Unverified venue] | ProM plug-in | positive log only | constraint level | no | Repairs a model by changing whole constraints, not syntax inside a constraint. |
| NegDis, Chesani et al., *Process Discovery on Deviant Traces and Other Stranger Things* [Search] | IEEE TKDE 2023 | [Unverified] | yes, positive and negative | selection from a constraint library | for **H7-style selection** only | The discriminative Declare miner the REVIEW asked for. Selection from a library, not local edits. |
| Fahland & van der Aalst, model repair; Kalenkova et al., non-local constraints [Memory, Search] | Inf. Syst. 2015; arXiv 2106.15398 | ProM | positive log | structural | no | Petri nets. |
| **Learning LTL/LTLf from labelled traces** | | | | | | |
| Neider & Gavran, SAT (Flie) [Memory] | FMCAD 2018 | yes | yes | from scratch, minimal | as a no-seed reference | Baseline inside ATLAS's evaluation. |
| Gaglione et al., MaxSAT on noisy data [Paper] | arXiv 2104.15083; journal ISSE 2022 [Search] | yes, [samples2LTL](https://github.com/cryhot/samples2LTL) | yes, with noise tolerance κ | from scratch | no-seed **noisy** reference | No seed formula. [PDF](../../papers/LTL_noisy_MaxSAT_2104.15083.pdf) |
| Valizadeh, Fijalkow, Berger, *LTL learning on GPUs* [Paper] | CAV 2024 | per paper; link [Unverified] | yes | enumerative, from scratch | scale reference | ≥46× faster than prior learners on average (their claim). [PDF](../../papers/LTL_learning_GPUs_CAV2024.pdf) |
| Bolt, Bathie et al. | TACAS 2026 | yes, [Zenodo 18377080](https://zenodo.org/records/18377080) | yes | from scratch | **benchmark source** (15,595 tasks, ten families) and a no-seed reference | Already in `papers/`. |
| Scarlet (Raha et al.); Camacho & McIlraith; Roy et al. positive-only [Memory, survey] | TACAS 2022; ICAPS 2019; AAAI 2023 | yes, mostly | yes | from scratch | references | Survey: [Neider & Roy 2025](../../papers/LTL_mining_survey_2501.16274.pdf). |
| GLTLf, Luo et al. (GNN); Wan et al. (faithful GNN); NeuralLTLf [Search, survey] | AAAI 2022; [Unverified]; arXiv 2111.04147 | [Unverified] | yes, noisy | from scratch | no-seed neural reference | Their GNN runs over the trace as a chain, with per-position subformula features: the same object as our offline table. |
| Işık, Aydin Gol, Cinbis, Transformers/Mamba generate LTL from traces [Paper] | arXiv 2405.20917 | [Unverified] | yes | from scratch, amortised | possible neural reference | Amortised neural learning with no seed. [PDF](../../papers/LTL_transformers_mamba_2405.20917.pdf) |
| Fahim et al., LTL from demonstrations with uncertainty | ACC 2026 | no | yes, with uncertainty sets | from scratch | no | Already in `papers/`. |
| **Learned guidance for search, synthesis and repair** | | | | | | |
| DeepCoder, Balog et al. [Memory] | ICLR 2017 | no official release | I/O examples | n/a | **methodological template** | A network predicts which DSL primitives occur, then orders enumerative search. This is claim 1's design. |
| Euphony, Lee et al. [Memory] | PLDI 2018 | yes | examples and specification | n/a | template | A learned probabilistic grammar guides A* enumeration and transfers across problems. |
| Prophet, Long & Rinard [Memory] | POPL 2016 | yes | test suite | single patch | template | Learns to rank candidate patches that a test-suite verifier then checks: **learning to rank edits**. |
| Vasic et al., joint localisation and repair [Memory] | ICLR 2019 | [Unverified] | none (static) | single | template | Pointer networks output the *where* and the *what*, which is claim 1's output head. |
| Cosler, Schmitt, Hahn, Finkbeiner, *Iterative Circuit Repair Against Formal Specifications* [Paper] | ICLR 2023 | yes, [github](https://github.com/reactive-systems/circuit-repair) | LTL specification with a model checker in the loop | iterative | no (it repairs implementations) | The closest ML-venue precedent for neural repair inside a temporal-logic verifier loop. [PDF](../../papers/Iterative_circuit_repair_ICLR2023.pdf) |
| **LLM-based specification repair** | | | | | | |
| AutoSafeLTL, Li, Tian, Zhong [Paper] | arXiv 2503.15840; venue [Unverified] | [Unverified] | counterexamples from a language-inclusion check | iterative | optional LLM-baseline design | An LLM critic reads the counterexample and a second LLM edits the LTL. [PDF](../../papers/AutoSafeLTL_2503.15840.pdf) |
| Alhanahnah et al., LLM repair of Alloy specifications [Paper]; Hasan et al. [Search] | EMSE 2025 (arXiv 2404.11050); DSN 2025 | yes (AlloySpecRepair) | tests or assertions | iterative | design reference | Multi-round LLM prompting is competitive with ARepair on its benchmark, while symbolic tools give higher-fidelity fixes (DSN 2025). [PDF](../../papers/LLM_Alloy_repair_2404.11050.pdf) |
| Integrating explanations in LTL learning from demonstrations [Search] | arXiv 2404.02872 | [Unverified] | yes | LLM proposals refined by a fitness search | design reference | An LLM proposes; a trace-fitness search repairs. |
| nl2spec (Cosler et al.), GraFT (ICML 2025) [Memory; GraFT in `papers/`] | CAV 2023; ICML 2025 | yes | no (natural language) | n/a | no | Translation from natural language, not repair from traces. |

### The three closest works, and what remains new

1. **ATLAS (ICSE 2025).** It takes a seed formula and labelled traces and
   returns an exact minimal-edit repair, and its code is released. It is the
   direct baseline. It is exact and complete within a size bound, and it is
   slow (tens of seconds at small sizes). It does not handle label noise, and it uses infinite-trace semantics.
2. **LTL-Sketcher.** It completes a seed formula with holes from labelled
   traces, with SAT. It solves the "what to edit" half when localisation is
   given, so it also serves as the oracle-localisation baseline.
3. **Learned guidance for enumerative synthesis and repair: DeepCoder,
   Euphony, Prophet, and for temporal logic, Cosler et al. ICLR 2023.** This
   is exactly claim 1's methodology, applied to programs and circuits.

**What remains new.** The combination: a learned, *transferable* ranker of
edit locations and operators for LTLf repair from labelled traces, compared
against an information-matched symbolic search and an exact repairer. No work
found does learned ranking for *specification* repair from traces. Two
caveats:
- The novelty is an application of a known recipe (DeepCoder or Prophet
  applied to LTLf repair). An ICML reviewer will ask for a large,
  transferable speed or quality gain where exact and enumerative repair stop
  working.
- Repair under label noise is not covered by any released *seeded* tool
  (ATLAS cannot weight clauses). A symbolic enumerative search that minimises
  training errors covers it trivially, so noise is a benchmark condition, not
  a contribution.

Nothing found uses RuleRunner or CILP for repair. That is novel but, by Q2,
not an advantage.

## Q2. Claim 2, reuse after an edit

The argument, with asymptotic costs for every construction, is in
[repair_reuse.md](../theory/repair_reuse.md). In short:
- the original RuleRunner and the bounded-event construction reuse at most
  what the table reuses, and need re-certification after an edit;
- lazy and eager progression and the flat CILP network reuse no per-trace
  state once the edited node is active (Proposition 1). For every target
  here, that is from step 0;
- structured or root-factored progression reuses the roots of untouched
  conjuncts. That is the same granularity as per-conjunct Spot DFAs.

**Measurement.** All single edits of 7 targets: 2,196 edited formulas, 200
random traces of length 3–20. The table evaluator agrees with the lazy
progression oracle on all 14,700 checked trace verdicts.
[check.jsonl](../../results/repair/desk_v1/check.jsonl) · [reuse.jsonl](../../results/repair/desk_v1/reuse.jsonl) · [timing.jsonl](../../results/repair/desk_v1/timing.jsonl) · [summary](../../results/repair/desk_v1/summary.txt)

Reuse fractions (means over all edits of each target):

| Target | Size | Edits | Table columns reused (median, `1 − inc/full`) | Progression roots reused | Eager residual states reused |
|---|---:|---:|---:|---:|---:|
| `G(a → F b)` | 5 | 89 | 4/7 = 0.57 | 0.36 | 0.16 |
| `G(a → X b)` | 5 | 89 | 4/7 = 0.57 | 0.67 | 0.42 |
| `F(a ∧ XX b)` | 6 | 103 | 4/8 = 0.50 | 0.25 | 0.29 |
| precedence `(¬b U a) ∨ G¬b` | 8 | 120 | 5/8 = 0.63 | 0.48 | 0.58 |
| `G((a ∧ X b) → F(c U d))` | 10 | 267 | 8/12 = 0.67 | 0.49 | 0.13 |
| 3-conjunct Declare | 14 | 425 | 11/15 = 0.73 | 0.83 | 0.37 |
| 6-conjunct Declare | 37 | 1103 | 25/30 = 0.83 | 0.90 | not built |

What the fractions show:
- **Inside a single formula**, roots are reused less than table columns in
  4 of 5 targets. The exception is `G(a → X b)`: its `X b` root survives
  edits to the trigger.
- **In conjunctions**, root reuse (0.83 to 0.90; median 1 new root per edit)
  is slightly *higher* than the table's column fraction. The table's
  recomputed "ancestors" there are the `∧` spine, one bitwise AND per
  column. This is the T1 effect, and per-conjunct DFAs and per-conjunct
  verdict caching achieve it too.
- The flat network cannot exploit shared states: every hidden unit pins every
  root register, so its weights are rebuilt.

Per-candidate wall time on 200 traces (median over 8 sampled edits per
target, in ms; selected rows, all rows in `summary.txt`):

| Target | Table (incremental) | Lazy progression | Eager DFA build | Eager run | Spot `ltlf2dfa` build |
|---|---:|---:|---:|---:|---:|
| `G(a → F b)` | 0.09 | 138 | 14.9 | 0.67 | 10.7 |
| `F(a ∧ XX b)` | 0.09 | 325 | 22.0 | 0.67 | 11.9 |
| nested | 0.12 | 306 | 41.7 | 1.04 | 11.1 |
| 3-conjunct | 0.08 | 714 | 186 | 0.73 | 13.0 |
| 6-conjunct | 0.11 | 65,483 | — | — | 17.8 |

**Verdict.** No. RuleRunner has no reuse advantage over the matched control.
- Its best case (root factorization on conjunctions) ties the per-conjunct
  DFA control in granularity.
- Inside a formula it mostly reuses less than the offline table.
- Its per-candidate cost here is two to three orders of magnitude above the
  table's.

The localisation half of claim 2 ("the syntax tree identifies the affected
subformula") belongs to any syntax DAG. The table computes exact per-node
sensitivity in one backward pass without a relaxation. **Confidence that
claim 2 fails: high.** A paper on learned repair would use RuleRunner at most
as an interchangeable verifier, so "learning with RuleRunner" cannot be
claimed.

## Q3. Claim 1, experiment design

The pilot plan below is ready for approval, but this report recommends
running **only Stage 0** (no learning).

### Measured headroom in the easy regime

Before the design: what does the matched symbolic search already achieve?
Planted corruptions of 6 targets (5–14 nodes), 200 training and 1,000 test
traces, clean labels. **S0** enumerates the single-edit neighbourhood by edit
cost with no localisation. For doubles it then enumerates the neighbourhood
of each level-1 candidate, under a 200k-evaluation cap.
[search.jsonl](../../results/repair/desk_v1/search.jsonl)

Single corruptions:

| Target | Tasks | Neighbourhood | Evaluations to first consistent repair (median, max) | Consistent candidates (median) | Planted edit among them | First consistent is test-perfect | Search time (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| all six | 150 | 128 | 14, 303 | 3 | 137/150 | 141/150 | 3.0 ms |
| `G((a ∧ X b) → F(c U d))` | 25 | 306 | 22, 70 | 6 | 23 | 24 | 10.1 ms |
| 3-conjunct | 25 | 471 | 30, 303 | 2 | 22 | 23 | 6.3 ms |

Double corruptions (23 tasks):
- **Solved.** 22 of 23 within budget. The unsolved one needs an "insert X"
  edit that the grammar lacks.
- **Single-edit fixes.** In 8 of the 22, a single edit already fits the
  training sample.
- **Interacting.** The other 14 need two edits. They are solved after a
  median of 1,315 evaluations (max 7,361), about 0.1–0.6 s.
- **Quality.** The planted pair is among the consistent repairs in 22 of 22,
  and the first consistent repair is test-perfect in 22 of 22. Median search
  time, including the capped enumeration, is 0.5 s.

Across all single tasks, 98.9% of train-consistent candidates are also
test-perfect. The extra consistent candidates are mostly equivalent or
near-equivalent repairs. Exact recovery of the planted edit is therefore an
ill-posed primary metric; it is kept as a secondary count, as the setup asked.

**Reading.** In this regime a learned ranker can save at most about 14
evaluations (~1 ms) per single task and about 1,300 evaluations (~0.3 s) per
interacting double. Model inference alone would cost about as much as that
saving. There is no headroom for claim 1 here, even before giving the
symbolic search a localiser.

Headroom can only exist where enumeration becomes expensive:
- large specifications: H7's 16-rule plants have 60–150 nodes, so about 10³
  single edits and about 10⁶ doubles;
- grammars that insert whole subformulas, which grow with the alphabet
  raised to the insertion size;
- few traces or noisy labels, where many candidates fit and repair quality
  rather than speed separates the methods.

Those are the conditions the Stage-0 test below must check. In all of them,
an exact sensitivity localiser on the table prunes the site factor
symbolically, which is the H7b pattern.

### Design

The design is staged. **Stage 0 (headroom) costs no learning.** It decides
whether a learned ranker can win at all, against the matched symbolic search,
on the task distribution. Stages 1–2 are trained only if stage 0 shows
headroom.

### Formula families

| Family | Source | Size | Role |
|---|---|---|---|
| D: Declare conjunctions | The 10 planted H7 workflows (4/8/16 constraints over 6 activities, `results/learn_spec_b/h7b_v1/plants.jsonl`), with 17 templates written as LTLf | 15–150 nodes | in-domain, process mining |
| P: Dwyer specification patterns with scopes (global, before, after, between, after-until) × (absence, existence, universality, precedence, response) | Hand-written in LTLf, one instantiation per atom tuple | 6–25 nodes, depth 3–6 | nested; localisation is non-trivial |
| R: random LTLf | Bolt's released task families (Zenodo 18377080) as target formulas | 5–30 nodes | generic |
| BPIC 2017 (real-log option) | `results/winkler_pm/mined/bpic2017_loan__i0.9__s0.8.json`: mined constraints plus 31,509 real traces (the file holds a sample with Declare4Py verdicts) | conjunction of mined constraints | realism check, test only |

Real-log task: corrupt one constraint of the mined model. Positives are real
traces accepted by the uncorrupted model. Negatives are real traces it
rejects, plus perturbed real traces (one insertion, deletion or swap of an
event) that it rejects. All labels come from the uncorrupted model, checked
with Declare4Py and with our table evaluator.

### Edit grammar and costs

As implemented in [ltl_ast.py](../../experiments/repair/ltl_ast.py):

| Edit | Cost |
|---|---|
| substitute an atom (`p → q`) | 1 |
| negate a node, or remove a negation | 1 |
| swap a unary temporal operator (`X`, `WX`, `F`, `G`) | 1 |
| swap a binary operator (`∧ ↔ ∨`, `U ↔ R`, `→ ↔ ∧`) | 1 |
| delete an operator, keeping one child | 1 |
| weaken a node `ψ → ψ ∨ p` | 2 |
| strengthen a node `ψ → ψ ∧ p` or `ψ ∧ ¬p` | 2 |
| add a Declare-template conjunct at the root | 3 |
| **insert a unary temporal operator** above a node (`ψ → Xψ`, `Fψ`, …), *to be added* | 1 |

The desk-run grammar lacks the last row, so "delete X" had no inverse. That
caused the one unsolved double task (`delayed:40:66`). The pilot grammar must
be closed under inverses.

The alphabet includes one atom that the target does not use (the `c` in
`b ∨ c`).

### Corruption procedure

- **Single.** Sample a site and an edit uniformly from the grammar applied to
  the *target*, then invert it: the corrupted formula is the target with that
  edit applied, and the repair is the inverse edit, which is in the grammar
  for every edit type except "add a conjunct" (its inverse is "delete a
  conjunct", included as "delete, keep one child"). Reject a corruption if it
  is invisible on the training sample or language-equivalent to the target
  (Spot or progression-product check).
- **Double, interacting.** Two edits at distinct nodes. Keep a pair only if
  **no single edit** of the corrupted formula is consistent with the training
  sample. This is checked by the exhaustive level-1 search, which is cheap:
  the table below shows a single-edit neighbourhood is searched in
  milliseconds. Without this filter, 8 of 22 solved planted
  pairs in the desk run were repaired on the training sample by a *single*
  different edit, and the task partly collapses to single-edit repair.

### Traces

- **Synthetic.** Random single-event traces of length 3–20 over the alphabet,
  optionally plus **targeted** traces: for each grammar site, traces that distinguish the
  target from its single-edit neighbours, generated from the product with the
  neighbour's DFA. In the desk run, random traces alone already made
  98.9% of the train-consistent single-edit candidates test-perfect, so
  targeted traces are needed only in the small-sample regime. The targeted
  share is a controlled variable (0%, 25%, 50%).
- Training sample 50/200/800 traces; test sample 2,000 fresh traces, plus a
  language-equivalence check against the target with Spot or Lydia, as the
  primary semantic metric.
- Label noise 0/5/10%, symmetric, training only.

### Train/test split

Leave one family out:
- Train the ranker on P and R tasks and test on D and on BPIC 2017.
- Train on D and R and test on P.

Within D, split by workflow (train 1–6, validation 7–8, test 9–10, as in H7),
so that test conjunctions use unseen template combinations. Report every
held-out family separately.

### Metrics

Primary:
- success@B: training-consistent (or minimum-error under noise) repair found
  within B ∈ {10, 30, 100, 300, 1000} candidate evaluations;
- wall-clock time to the first such repair, including feature extraction,
  model inference and verification. Training cost is reported separately and
  amortised per task.

Secondary:
- held-out trace agreement;
- edit cost of the returned repair;
- language equivalence to the target, where decidable (Spot or Lydia; report
  caps);
- exact recovery of the planted edit, as a separate count;
- number of consistent candidates within cost ≤ c (an identifiability
  measure).

### Baselines, all with the same verifier, grammar, budget and inputs

1. **S0 cost-ordered BFS.** Enumerate edits by cost, then by generator order.
   It is the reference for evaluations needed.
2. **S1 matched symbolic ranker.** The H7b analogue and the expected winner.
   It uses the same per-node features the learned ranker sees, computed
   exactly from the offline table:
   - for each node `u`, the number of misclassified traces whose verdict flips
     if `u`'s column is complemented at some position (the exact sensitivity
     pass, `O(n·N)`);
   - the agreement of `u`'s column with the labels on positives and on
     negatives.

   Rank sites by sensitivity on failing traces, then edits by cost, and break
   ties by a fixed operator prior estimated *from the training tasks*
   (frequency of each edit type among true repairs). The prior gives the
   symbolic ranker the same training data the learner gets.
3. **ATLAS (released).** Seed = corrupted formula, objective = keep
   subformulas, then minimise size. Same time budget. Noise-free conditions
   only, since it requires exact consistency. **Check its trace semantics
   (finite traces) before use.**
4. **LTL-Sketcher (released)** with holes at the true site: an oracle
   localisation upper bound for the "what" half.
5. **Bolt (released)**, learning from scratch: shows what the seed is worth.
6. **Optional LLM proposer.** Formula plus up to 20 misclassified traces in
   the prompt; k = 10 proposals per round, up to 3 rounds, every proposal
   checked by the same verifier and counted against the budget. A frontier
   model at temperature 0, with the model ID, prompts and raw outputs
   frozen. Cost about 2–6k tokens per round. It is not reproducible across
   model versions, so report it as a separate row and never as the decision
   baseline.

### Learned ranker

- **Model.** A small GNN (3–4 message-passing layers, hidden size 64) over the
  formula DAG. Node inputs:
  - operator one-hot and depth;
  - the S1 features (sensitivity counts, positive/negative column agreement),
    which are computed symbolically;
  - a pooled trace summary: event frequencies in misclassified positives and
    negatives.

  Heads:
  - a site score per node (softmax over nodes);
  - an edit-type distribution per node;
  - an argument distribution over atoms or templates.

  The candidate score is the product. Candidates are evaluated in score order
  until the budget is spent. About 50k parameters; CPU inference
  under 5 ms per task.
- **Training data.** Synthetic repair tasks from the training families only.
  Supervision: the true edit plus every consistent edit of the same cost
  (multi-label, so equivalent repairs are not penalised). For double tasks,
  train on level-1 site and edit pairs, and search level 2 with the same
  ranker applied to the partially repaired formula. About 20–50k tasks per
  family; labels are generated by S0 at known cost.
- **Information matching.** The learner sees nothing S1 lacks: same table
  features, same traces, same training-set edit prior. The learner's only
  additional capacity is a learned, context-dependent combination of those
  features.

### Decision rule (fixed in advance, before any training)

- **Stage 0, headroom (symbolic only).** The desk run already fails this
  test in the easy regime: formulas of 5–14 nodes, 200 clean traces. Stage 0
  is therefore run only in the hard regime: H7 plants with 8 and 16
  constraints (60–150 nodes), 50 training traces, 0% and 10% label noise,
  and the grammar closed under inverses.
  - On held-out double-interacting tasks, compute
    `h = 1 − success@100(S1)`.
  - If h < 0.20 in every held-out family, **stop: NO-GO.** S1 already solves
    80% within 100 evaluations, so at most 20 points are left to gain.
  - Also stop if S0's median time to success is below 1 s per task. At that
    point there is no time to save.
- **Stage 1, learning.**
  - **GO for ICML** only if all three hold:
    1. the learned ranker beats S1 on success@100 by **≥ 10 points**, with a
       paired 95% interval (bootstrap over formulas, clustered by family)
       excluding 0, in **at least two** of the three held-out families
       (D, P, BPIC);
    2. its median wall-clock time to success, including inference, is
       ≤ S1's;
    3. language-equivalence recovery is not lower than S1's by more than
       2 points.
  - Exact recovery of the planted edit is reported but is not part of the
    decision.
  - Otherwise NO-GO, and the result is a negative paragraph (as for H7b).
- **Claim 2** is decided by Q2 alone: no.

### Compute and resources

- **Stage 0.** About 3 families × 300 tasks × ≤ 10^5 evaluations at
  ~0.1–0.5 ms each (numpy table). That is at most ~1–4 CPU-hours, single
  process, under 1 GB.
- **Stage 1.**
  - Data generation: ~50k tasks × ~10^3 evaluations, ~2–4 CPU-hours.
  - Training: a GNN on CPU, ~1–2 h per model, 3 split configurations ×
    3 seeds.
  - Total under a day on this host, one memory-light job at a time.
- **ATLAS.** At most 180 s × tasks. Budget 300 tasks × 180 s = 15 h, so run
  ATLAS on a 100-task subsample (5 h), at night.
- **Checkpointing.** One JSONL record per task and method, keyed by
  `(family, task_id, method, seed)`, with skip-on-restart as in
  `experiments/repair/run.py`. Training saves a checkpoint every epoch and
  resumes from the last one. The resume command and status go at the top of
  the report.

## Q4. Feasibility

| Step | Person-days | Compute | Earliest result |
|---|---:|---|---|
| Stage 0, symbolic headroom test in the hard regime: H7 plants as LTLf, grammar closed under inverses, sensitivity localiser S1, Spot equivalence check, 50 traces, 0%/10% noise | 1.5–2 | < 2 CPU-h, < 1 GB | ~2026-12-02 if approved 11-27 |
| Stage 1 data: task generator for families D/P/R, BPIC 2017 real-log tasks, targeted traces | 2–3 | 2–4 CPU-h | ~12-08 |
| Learned ranker (GNN) and training, 3 splits × 3 seeds | 2–3 | ~1 CPU-day | ~12-12 |
| Released baselines: ATLAS wrapper (LTLf→LTL lasso encoding, Alloy/Java), LTL-Sketcher, Bolt | 2–3 | ATLAS ~5 h overnight on 100 tasks | ~12-15 |
| Optional LLM proposer | 1 | API cost ~$20–50 | — |
| Analysis, independent verification, report | 2 | — | ~12-17 |
| Writing an ICML paper on learned LTLf repair | 8–10 | — | 2027-01-14 abstract / 01-22 paper |

- **By the D1 date (2026-12-10):** only Stage 0 and at most a preliminary
  ranker on one family. Enough to say "no headroom, close the direction".
  Not enough to say "learning wins".
- **By ICML (2027-01-22):** about 20–25 person-days in total, plus the
  holidays. It overlaps the IJCAI paper (abstract 01-04, paper 01-11) and
  the same authors' time. Both cannot be done well.

Main risks, most likely first:
1. **No headroom.** The matched symbolic search with a sensitivity localiser
   solves the hard regime too. Prior: likely, given the desk numbers and H7b.
2. **Weak novelty for ICML.** "DeepCoder or Prophet for LTLf repair" without
   a large gain, with ATLAS and LTL-Sketcher as prior art.
3. **Disconnected from the project.** With claim 2 failed, the paper has
   nothing to do with RuleRunner or the IJCAI story. It would be a second,
   separate paper.
4. **Metric ambiguity.** Many consistent, mostly equivalent repairs. Decide
   on language equivalence, not exact edit recovery.
5. **Baseline integration.** ATLAS uses infinite-trace (lasso) LTL through
   Alloy/Java, so its finite-trace encoding must be validated. Its 180 s
   per-task timeouts limit how many tasks it can run.

## Paths

| What | Path |
|---|---|
| Reuse argument (Q2) | [docs/theory/repair_reuse.md](../theory/repair_reuse.md) |
| AST, edit grammar, offline table evaluator | [experiments/repair/ltl_ast.py](../../experiments/repair/ltl_ast.py) |
| Runner (check, reuse, timing, search; resumable) | [experiments/repair/run.py](../../experiments/repair/run.py) |
| Summariser | [experiments/repair/summarize.py](../../experiments/repair/summarize.py) |
| Raw records (frozen) and derived summary | [results/repair/desk_v1/](../../results/repair/desk_v1/) |
| New PDFs (11) | `papers/ATLAS_constrained_LTL_ICSE2025.pdf`, `papers/LTL_sketching_2206.06722.pdf`, `papers/LTL_unrealisable_repair_GECCO2023.pdf`, `papers/ACoRe_FASE2023.pdf`, `papers/Iterative_circuit_repair_ICLR2023.pdf`, `papers/LTL_noisy_MaxSAT_2104.15083.pdf`, `papers/LTL_learning_GPUs_CAV2024.pdf`, `papers/LLM_Alloy_repair_2404.11050.pdf`, `papers/LTL_mining_survey_2501.16274.pdf`, `papers/LTL_transformers_mamba_2405.20917.pdf`, `papers/AutoSafeLTL_2503.15840.pdf` |

The 6-conjunct target is used only in the reuse and timing parts. The search
part skips it. One double-corruption unit was drawn twice by the sampler and
appears twice in `search.jsonl`. The summariser keeps the first copy, and
`run.py` now marks units done within a run.


## Stage 0: symbolic headroom test in the hard regime

Session: repair (WS-D), 2026-12-05, dispatched by
[repair-stage0.md](../sessions/repair-stage0.md). No learning, no ranker, no
ATLAS. Records: [results/repair/stage0_v1/](../../results/repair/stage0_v1/).

### Run and resume

From the repo root. The pipeline is one idempotent script. Every step skips
finished work: pools per seed, tasks per file, one JSONL record per
(family, task, method, noise) unit, Spot checks per record. An interruption
loses only the units in flight (seconds to a few minutes). A second copy
exits immediately (flock). The live state is one line in
`results/repair/stage0_v1/STATUS`.

```bash
# resume (or start) the whole pipeline; safe to repeat
setsid nohup bash experiments/repair/stage0_go.sh >> results/repair/stage0_v1/go.log 2>&1 < /dev/null &
cat results/repair/stage0_v1/STATUS
# the waiter used for the first launch (starts stage0_go.sh after the crisp jobs)
setsid nohup bash experiments/repair/stage0_waiter.sh >> results/repair/stage0_v1/waiter.log 2>&1 < /dev/null &
# unit tests (seconds)
python -m pytest -q experiments/repair/test_stage0.py
```

Steps of `stage0_go.sh`, each a subcommand of
`python -m experiments.repair.stage0_run`: `config` (refuses to run if the
code differs from the frozen `config.json`), `pools`, `check`, `spotcheck`,
`search --n 10 --phase smoke` (2 workers), `equiv`, `estimate`,
`search --n N` (2 workers), `equiv`, `summarize`. The pipeline stops and
writes `STOPPED` in STATUS if a check fails or a worker exits abnormally.

Resources: two single-thread search processes (`OMP/OPENBLAS/MKL_NUM_THREADS=1`),
each with an address-space limit of 1 GB and an RSS watchdog at 1 GB. Each
worker pauses before a unit while MemAvailable < 1.5 GB. The equivalence pass
is one process plus one Spot child (600 MB cap, 60 s). No heavy Spot builds:
each check is a single `ltlf2dfa` on `!((target) <-> (candidate))`.

### Frozen definitions

Frozen in [config.json](../../results/repair/stage0_v1/config.json)
(sha256 `365330065cec…1267`) on 2026-12-05 04:20, before the first search on
a real task. The code checks the file at every start.

- **Families, 20 targets each.** Target t = 0..19 has seed t // 2 and size 8
  (t even) or 16 (t odd). The 8-constraint target is the prefix of the
  16-constraint plant, as in H7.
  - **D.** The H7 plants themselves. Train (800) and test (1000) splits are
    replayed with H7's code and match the frozen sha256.
  - **P.** Dwyer patterns with scopes: absence, existence, universality,
    precedence and response, each × global, before, after, between and
    after-until. That gives 2,898 instances over the 6 activities of H7's
    workflow simulator. Candidates are mined at 100% support on 300 traces.
    Planting, proposals and balanced splits use H7's `plant_constraints`,
    `Proposals` and `sample_split` unchanged.
  - **BPIC.** The frozen BPIC 2017 Declare model (478 constraints, 9
    activities, other activities read as `o`). All 478 constraints are
    candidates. Planting, proposals and splits use the same H7 code as P, on
    800 of 1,100 sampled real traces.
- **Tasks.** Index i, with target t = i mod 20.
  - Kind: single if i mod 3 = 0, otherwise double.
  - Training sample: 25 positive and 25 negative traces.
  - Noise 10%: 5 of the 50 labels flipped.
  - Edit atoms: the target's atoms plus one unused family activity.
  - Corruption: one uniform edit (single), or two edits at disjoint paths
    (double).
  - Rejected draws: the identity; a corruption that is already a success
    under clean or noisy labels; and, for doubles, a corruption that some
    single edit repairs under clean labels (not interacting).
  - A task with no valid draw in 400 attempts is excluded and reported.
  - All tasks are held out, since nothing is trained.
- **Grammar, closed under inverses.**
  - Cost 1: atom substitution, negate/unnegate, unary swap within
    {X, WX, F, G}, binary swap within {&, |, ->} and U↔R, insert/delete of a
    unary temporal operator.
  - Cost 2: insert/delete of a literal conjunct or disjunct.
  - No conjunct-level library edits.
- **Shared by S0 and S1.**
  - The verifier: the numpy table, finite-trace LTLf, ancestor-only
    incremental check.
  - The information: corrupted formula, edit atoms, 50 traces, the unit's
    labels.
  - Depth: at most 2 edits.
  - Budget: 10^5 evaluations, each on a distinct candidate (duplicates are
    skipped and not counted).
- **Success.** A candidate's agreement with the unit's labels is at least the
  planted formula's agreement: 50/50 when clean, 45/50 with noise.
- **S0.** Cost-ordered BFS.
- **S1.** Sensitivity localiser, best-first.
  - Sites are ranked by how many misclassified traces a constant true/false
    at the site would correct. This is an exact upper bound per site, by
    monotonicity.
  - Its sensitivity checks are timed but not counted as evaluations.
  - S1 has no learned or fitted prior.
- **Metrics.**
  - success@k for k ∈ {10, 100, 10^3, 10^4, 10^5};
  - evaluations and wall time to success;
  - exact recovery (same parse tree as the planted formula);
  - Spot language equivalence to the planted formula;
  - agreement with the planted formula on the 1,000 test traces.
- **Decision (unchanged from §Q3).**
  - h_f = 1 − success@100(S1) on the double units of family f, pooled over
    both noise levels.
  - NO-GO if h_f < 0.20 in every family.
  - NO-GO if the median S0 time to success over all double units is below
    1 s (failures count as +∞).
  - Otherwise headroom exists, and Stage 1 needs separate approval.
  - Confidence: Wilson 95% intervals for h_f and a bootstrap interval for the
    median.
- **Task count.** 300 per family, as 100 singles and 200 doubles. If the
  smoke estimate (10 tasks per family, measured CPU including task generation
  and Spot) projects more than 12 CPU-hours, the run keeps the prefix
  i < n for the largest n ≥ 100 that fits. The smoke units are the first
  units of the full run.

### Log

- 2026-12-05 04:20: config frozen; D pools replayed (sha256 match).
- 2026-12-05 04:21–04:37: P pools (908 s) and BPIC pools (140 s) built;
  every split planted at 16 constraints on the first attempt per seed.
- 2026-12-05 04:20: Spot vs brute force (all 55,986 traces of length 1–6, 6
  letters) on 20 random formula/edit pairs, balanced 10 equal and 10
  different: 20/20 agree, about 0.01 s each
  ([spotcheck.json](../../results/repair/stage0_v1/spotcheck.json)).
- 2026-12-05 08:53: planted-formula checks on tasks 0–19 of every family
  ([checks.json](../../results/repair/stage0_v1/checks.json)): the planted
  formula is 50/50 on clean labels, 45/50 on noisy labels, 1.000 on the 1,000
  test traces, and a success under both label sets. No corrupted formula is a
  success. No generation failures. S0 and S1 call the same `is_success` with
  the same (labels, need), and `test_stage0.py` re-verifies every success
  they find with a fresh evaluator.
- Code tests on 3 D tasks, at a reduced budget in a scratch directory and not
  part of the records: about 0.026 ms per evaluation (the §Q4 estimate is
  0.1–0.5 ms) and RSS under 100 MB. Spot checks on 107-node targets take about
  0.02 s. A worker killed mid-unit resumes with no duplicates or lost records.
- 2026-12-05 08:53:39: waiter started (pid 199516). Crisp ALL_DONE was at
  05:27, with no crisp process running.
- 2026-12-05 08:56:25: waiter restarted (pid 200397) before it had launched
  anything. On this host `sleep 60` took 55–58 s, so 11 counted polls would
  cover less than 10 minutes. It now requires the first and last empty polls
  to be at least 600 s apart by the wall clock.
- 2026-12-05 08:57: the author confirmed the crisp jobs were finished and told
  the session to proceed. The waiter was stopped (no crisp process running,
  1.7 GB free). `stage0_go.sh` was launched directly; it reran `config`,
  `pools`, `check` and `spotcheck` (all passed). **The smoke run began at
  08:58:06.**
- 2026-12-05 08:59:21: smoke run finished, 120 units, 70 Spot checks with
  0 unknown ([estimate.json](../../results/repair/stage0_v1/estimate.json)).

  | Family | CPU s per task (4 units) | ms per evaluation | max RSS |
  |---|---|---|---|
  | D | 3.6 | 0.027 | 142 MB |
  | P | 5.9 | 0.039 | 142 MB |
  | BPIC | 4.7 | 0.036 | 142 MB |

  Evaluations cost 0.03–0.04 ms, 3–15× below the §Q4 estimate of
  0.1–0.5 ms. Spot adds 0.38 s per task index. The projection for 300 tasks
  per family is 1.2 CPU-hours, under the 12-hour limit, so **no shrink**:
  300 tasks per family. The full run started at 08:59:21.
- 2026-12-05 10:00:11: full run done (3,600 units, 0 generation failures,
  1.85 CPU-hours, 61 min wall with 2 workers; no memory pauses, max RSS
  164 MB). The equivalence pass made 2,005 Spot checks: 356 equal,
  1,649 different, 0 unknown, at most 3.5 s each.
- 2026-12-05 10:05: the summariser's bootstrap interval came out NaN
  (`np.percentile` interpolates inf − inf). It was fixed to use order
  statistics, the S0 failure fraction was added, and `summary.json/txt` was
  regenerated. Raw records are unchanged.

### Stage 0 verdict

**HEADROOM by the pre-registered rule, in every family.** Neither NO-GO
condition holds. Stage 1 becomes a candidate and needs separate approval.
This is headroom *for a ranker*, not evidence that learning works.

| | D | P | BPIC |
|---|---|---|---|
| h = 1 − success@100(S1), doubles, both noise levels (400 units) | **0.93** [0.90, 0.95] | **0.91** [0.87, 0.93] | **0.89** [0.86, 0.92] |
| h, noise 0% / 10% | 0.93 / 0.94 | 0.90 / 0.92 | 0.88 / 0.91 |
| S1 success@10^5, doubles | 0.89 | 0.79 | 0.80 |
| S0 success@10^5, doubles | 0.29 | 0.18 | 0.30 |
| S1 median time to success, doubles (solved units only) | 0.50 s | 0.48 s | 0.40 s |

Brackets are Wilson 95% intervals. The S0 median time to success over the
1,200 double units is **+∞**: S0 fails on 74% of them within 10^5
evaluations (Wilson 95% [72%, 77%]; the bootstrap interval of the median is
[+∞, +∞]). Full table: [summary.txt](../../results/repair/stage0_v1/summary.txt).

| All families, doubles (1,200 units each) | success@100 | success@10^4 | success@10^5 | language-equivalent success | exact recovery |
|---|---|---|---|---|---|
| S0, cost-ordered BFS | 0.020 | 0.099 | 0.258 | 0.007 | 0 |
| S1, sensitivity localiser | 0.090 | 0.417 | 0.827 | 0.117 | 5 |

Singles are easy for both methods (S0 success@10^4 = 1.00; S1
success@100 = 0.55), as in the desk run.

**Confidence.** High that the rule's outcome is HEADROOM: every h is about
0.7 above the 0.20 threshold, and S0's median is unbounded rather than near
1 s. **Low to medium that this headroom is worth a Stage 1.** Reasons, most
important first:

1. **The headroom is in evaluations, not in time.** S1 already solves 83% of
   double tasks, with a median of 9,600 evaluations: under 0.5 s per solved
   task and 1.8 s mean per unit. The rule's 1 s criterion was fixed on S0,
   whose median is +∞. Applied to S1 it would read 0.76 s over all double
   units, below 1 s. A ranker has to reach a success within about 100
   evaluations *plus its own inference time* to beat a sub-second symbolic
   search. The definitions are unchanged; this is a caveat on how to read the
   rule, not a re-run of it.
2. **Success is not recovery.** Fifty traces do not identify a 60–150 node
   formula. Of S1's 992 successful double units, 851 are *not*
   language-equivalent to the planted formula (Spot, 0 unknown), and only 5
   are exact recoveries. Measured as language-equivalent success, S1 reaches
   0.117 and S0 0.007 at 10^5 evaluations. Within 100 evaluations it is
   0.004. Found candidates agree with the planted formula on 96% of 1,000
   test traces on average. A ranker trained against this success definition
   would learn to find formulas consistent with the training traces, not the
   intended repair. A Stage 1 would need either more traces or
   equivalence-based scoring. Both change the task, and the headroom would
   have to be measured again.
3. **S1 is a lower bound on symbolic search.** It has no operator prior
   (pre-registered, so that S0 and S1 get the same information), and no
   SAT/MaxSAT or ATLAS-style solver was run. A frequency prior or a
   constraint-based search could close part of the gap without learning.
   Prior art (ATLAS, LTL-Sketcher) was not compared, by the dispatch.
4. **Hard by construction.** Doubles are filtered to be *interacting*: no
   single edit fixes them on clean labels. The edits are uniform random draws
   from the grammar, not observed specification errors. Headroom is nearly
   identical across D, P and BPIC and across noise levels. It reflects the
   edit grammar and formula size more than the domain. 16-constraint targets
   are harder for S1 than 8-constraint ones (success@10^5 0.74 vs 0.92).
5. **Noise.** With 10% noise, success means 45/50 agreement. That makes some
   tasks easier for S0 (double success@10^5 0.37 vs 0.15 clean) and
   misguides S1's error-ordered best-first on singles (success@10^5 0.95 vs
   1.00 for S0).

**What this changes.** The desk check found no headroom in the easy regime.
In the hard regime there is headroom in evaluation counts at k = 100. The
earlier NO-GO for a *learning pilot* does not survive literally: the
pre-registered gate is passed. Caveats 1 and 2 still make the ICML case weak.
The realistic gain is a ranker that cuts a sub-second search, on an objective
that rarely recovers the intended formula. The decision for D1 is the
author's.

**Envelope.** All work stayed inside it:
- 2 single-thread search processes; RSS ≤ 164 MB; no memory pauses;
- Spot checks ≤ 3.5 s, no heavy builds;
- nothing committed; no files outside `experiments/repair/`,
  `results/repair/stage0_v1/` and this report were written.
