# WS-B: ∂LTLf product semantics vs exact probabilities (H2, H3, H5, H6, T3)

Session report, 2026-11-21. For the author to merge into ROADMAP §4/§6 and
EVIDENCE. Raw data are in [results/fuzzy_exact/](../../results/fuzzy_exact/), with
derived tables in `summary.md` there. Code is in
[experiments/fuzzy_exact/](../../experiments/fuzzy_exact/) and the proof in
[docs/theory/fuzzy_exactness.md](../theory/fuzzy_exactness.md).

## Verdicts

| ID | Verdict | One line |
|---|---|---|
| H2 | **Refined; refuted as stated** | Fuzzy equals exact exactly when ∂LTLf's unrolling is read-once. It holds on 2 of our 3 constructions, fails on the repeated-atom construction, and holds on some formulas we reject (`a U b`). |
| H3 | **Supported, moderate** | Errors reach 0.2–0.6 on non-read-once templates and conjunctions. 0.5–3% of final verdicts flip at τ=0.9/0.95; 5–20% of traces flip at some prefix. |
| H5 | **Supported** | We admit 0 of 10 benchmark formulas. Their categorical law also breaks our fragment on single-stream Declare. |
| H6 | **Supported (coverage is near zero)** | Categorical law: 0 multi-root formulas with disjoint root supports in any set. Bernoulli law: 0/58 corpus formulas and 1/41 mined models; ∂LTLf's benchmark is 6/7 by construction. |
| T3 | **Proof sketch written** | v = P on all inputs ⟺ the folded unrolling is read-once; otherwise they differ almost everywhere. |

## Setup

- **Fuzzy semantics.**
  - ∂LTLf product semantics, reimplemented from the paper (§4.1–4.2):
    [semantics.py](../../experiments/fuzzy_exact/semantics.py).
  - Cross-checked against the released evaluator in `third_party/DiffLTLf`
    (submodule, commit `a71820d`, `vectorized_eval_product.py`). The two agree to
    **1.2e-15** on 168 formulas at lengths 1, 2, 3, 7 and 20
    (`upstream_crosscheck.json`).
  - The upstream evaluator returns nothing on `a R b`, `true` and `false`: it has
    no Release and no constant case. Those three formulas are checked only against
    the paper's equations.
- **Exact probabilities, two input laws.**
  - **Bernoulli** (independent atom/time cells; our certified law). Ground truth is
    the MONA DFA forward belief, reusing `SparseProbabilityDFA`.
  - Where our compiler admits a formula, our monitor matches the DFA to
    **1.4e-15** on all 32 admitted formulas.
  - **Categorical** (one class per stream and step). This is how ∂LTLf's generator
    samples (`dataset_generator.py`: one uniform class per stream), and how a
    single-event log behaves. Ground truth is an exact forward pass over the product
    of the per-root MONA DFAs, over the joint letters.
  - Both oracles are checked against brute-force enumeration in
    [tests/test_fuzzy_exact.py](../../tests/test_fuzzy_exact.py), which passes 10/10.
- **Formula sets.**
  - Q1 corpus: 64 formulas.
  - Q3 formulas: 36.
  - ∂LTLf's 8 templates (Table 1), instantiated on one 4-activity stream.
  - ∂LTLf's benchmark: set1/set2 with K=1..4, setU and setFsmall, read from the
    pinned `formulas.py`, with 2K classes and 3 streams.
  - The pilot's mined models: 41 conjunctions and 1,058 unique constraints, run on
    the pilot's test traces.
- **Inputs.**
  - `uniform`/`dirichlet`: uninformative.
  - `noisy_ε`: the crisp value or class gets 1−e, with e ~ U(0, 2ε) and
    ε ∈ {0.01, 0.05, 0.1, 0.2}.
  - 256 traces per cell, float64, CPU, one thread. Full run: 59 min.

## H2: equality on our fragment?

**Result: the boundary is read-once-ness of ∂LTLf's unrolling, not our admission.**

- **Flag vs gap.** The read-once flag predicts the measured gap
  (max |fuzzy − exact| over 256 Bernoulli traces) as follows:
  - lengths 1–10: **2,320/2,320 cells** agree (614 read-once, all with gap ≤ 1e-12;
    1,706 not read-once, all with gap > 1e-12);
  - lengths 20–200: 364 non-read-once cells have gaps below 1e-12. Both values
    saturate towards 0 or 1, so the difference falls below float resolution;
  - every one of the 94 non-read-once formulas shows a gap > 1e-12 at some length.
- **Our three constructions.**
  - Read-once events (construction 1) and disjoint compositions (construction 3)
    are exact at every length, up to 1.2e-15 on 18 admitted formulas:
    `F(a & X b)`, `G(a -> WX b)`, `F a -> F b`, `!(F a & F b)` and the like.
  - The repeated-atom construction (construction 2) is **not** exact. Our monitor
    is exact there, but fuzzy diverges as soon as two instances share a cell:
    from n = 2k+1, or already from n = k+1 when a negated tail stays non-constant.
  - All 14 such admitted formulas diverge, with max gaps of 0.10–0.25:
    `F(a & X a)` 0.20, `G(a -> WX a)` 0.24, `F(a & !(X a))` 0.25 (already at n=2).
- **Outside the fragment.**
  - The fuzzy value is exact on rejected formulas whose unrolling is read-once:
    `a U b`, `a R b`, `!b & G(X b -> a)`, and ∂LTLf's setU formula under the
    Bernoulli law.
  - Elsewhere, median per-cell max gaps (uniform inputs) are 0.066 on the corpus
    and 0.14 on the templates, with a maximum of 0.42.
  - The tautology `G(a | !a)` has fuzzy value → 0 against exact 1 (gap 1.000 at
    L=100).
- **Theorem (T3, [fuzzy_exactness.md](../theory/fuzzy_exactness.md)).**
  - The product value equals the exact probability on all of [0,1]^X iff the
    constant-folded unrolling is read-once.
  - Otherwise the two polynomials differ (the degree in a repeated variable is ≥2,
    against multilinear), hence on a dense, full-measure set of inputs.
  - The argument needs one lemma: on the open cube every non-constant node lies
    strictly inside (0,1), so degrees add.
- **Consequence for C4/T5.** "None / root-level / gate-level" is not a chain.
  The fuzzy-exact class (read-once unrollings) and our certified fragment are
  **incomparable**. Both sit inside the joint (DFA/NeSyA) level.

## H3: does the error matter?

**Synthetic traces, L=10** (∂LTLf's complexity benchmark uses lengths 2–10). Mean
flip rates of the final verdict over items:

| Set, law | Regime | flip@0.5 | flip@0.9 | flip@0.95 | traces with ≥1 flipped prefix @0.9 |
|---|---|---|---|---|---|
| 8 templates, categorical | noisy 0.05 | 0.05% | 1.9% | 1.9% | 9.4% |
| 8 templates, categorical | noisy 0.1 | 0.3% | 1.6% | 1.5% | 15.1% |
| 8 templates, categorical | dirichlet | 3.8% | 0.3% | 0.4% | 22.3% |
| ∂LTLf benchmark, categorical | noisy 0.05 | 0.08% | 1.2% | 0.9% | 9.9% |
| ∂LTLf benchmark, categorical | dirichlet | 2.8% | 0.4% | 0.2% | 3.1% |
| ∂LTLf benchmark, Bernoulli | noisy 0.05 | 0% | 0.6% | 0.7% | 8.5% |

- **Where the error is.** It concentrates on the non-read-once templates.
  - At L=10 with categorical ε=0.1, max |error| is:
    - Response 0.27, Not Succession 0.51, Precedence 0.17;
    - Chain Succession, Not Chain Succession and Chain Precedence ≤ 0.10;
    - Responded Existence and Not Co-existence ≤ 0.03.
  - Their benchmark's set1 K=1/K=2 and setFsmall reach 0.3–0.4. set2 (Precedence
    first) stays ≤ 0.08.
  - Fuzzy is mostly **below** exact on Response-type formulas: signed mean −0.007 to
    −0.12.
- **Long traces.**
  - On setFsmall, used in their length experiment, errors persist at L=200: max
    0.28 (ε=0.05) and 0.38 (ε=0.2).
  - On set1/set2 with K≥2 the errors vanish by L=50, because both values go to 0:
    random traces almost surely violate the conjunction.
  - On the single Response template the gap grows with L: 0.29 at L=200,
    ε=0.05; 0.52 at ε=0.1.
- **Mined Declare constraints** (1,058 constraints on pilot traces with noise):
  - Under the categorical law at ε=0.05, the mean of the per-constraint max error
    is 0.068 (max 0.51).
  - The pooled final-verdict flip rate is 0.8% at τ=0.9 and 1.6% at τ=0.95.
  - **41% of constraints** have at least one flipped verdict at τ=0.9; 73% at
    ε=0.1.
  - Worst templates:
    - categorical: Not Succession (mean max error 0.22), Response (0.20),
      Succession (0.20), Precedence (0.10);
    - Bernoulli: Not Succession 0.39, Response 0.27.
  - Read-once templates (Chain Response, Choice, Responded Existence and others)
    are exact under the Bernoulli law.
- **Mined conjunctions** (categorical law; 18 of 41 models, the rest exceed the
  50k joint-support cap; see caveats):

  | ε | median \|err\| | mean / max of per-model max \|err\| | flip@0.9 mean / max | **Π exact roots vs joint**, mean max \|err\| |
  |---|---|---|---|---|
  | 0.01 | 0.0007 | 0.06 / 0.30 | 0.8% / 5.7% | 0.06 |
  | 0.05 | 0.003 | 0.21 / 0.63 | 2.7% / 9.5% | 0.18 |
  | 0.1 | 0.006 | 0.26 / 0.65 | 1.8% / 6.0% | 0.24 |

  The last column is the key point. Exact per-root probabilities combined as if
  the roots were independent err almost as much as fuzzy does (0.18 vs 0.21).
  On Declare conjunctions the dominant error is **dependence across roots**, not
  fuzziness inside a gate. A root-level exact monitor would not fix it; only
  joint exactness does.

**Verdict.**
- Typical errors are small: medians of 0.001–0.01.
- Worst cases are large: 0.3–0.65.
- About 1–3% of final verdicts flip at τ=0.9/0.95, and 10–20% of traces flip at some
  prefix.
- Exactness is a real selling point, but **only the joint level delivers it on
  Declare**. That level is NeSyA's, not specifically ours (see H6).

## H5: does our extension admit ∂LTLf's benchmark?

**No: 0 of 10 benchmark formulas.** Three independent reasons:

1. **Syntax.** Response, Not Succession and Precedence nest temporal operators:
   "event must use only Boolean operators and X/WX", or not an F/G clause. This
   rejects set1 K=1/K=2, set2 K=1, setU and setFsmall outright.
2. **Shared atoms across conjuncts.** For example, `y5` in set1 K=4, which blocks
   disjoint composition even where roots are admitted. Their benchmark has 5
   admitted roots in total.
3. **The categorical law.** The classes of a stream are exclusive.
   - The 5 admitted benchmark roots read A and B from different streams. They stay
     exact even under the categorical law (≤6.9e-15), because their unrolling is
     read-once over stream-time variables.
   - Every multi-root conjunction shares streams across roots.
   - Single-stream instantiations of our admitted templates are wrong under that
     law: Chain Succession, Not Chain Succession, Chain Precedence, Responded
     Existence and Not Co-existence err by up to 0.13 at L=10 (0.004–0.13 across input regimes; `h5_categorical_demo.csv`).

**Code-reading note, not measured.** Their in-repo "NeSyA" baseline
(`automata_nesyA.py`, `dfa_model.py`):
- compiles guards with independent atom weights taken from the softmax;
- has no exclusivity constraint;
- renormalises the state vector at every step (`state_softmax=True`).

So it is not the exact probability under their own data law either. This should be
attributed to that implementation, not to NeSyA. Official NeSyA is untested here.

## H6: how often do roots have disjoint supports?

| Set | Multi-root formulas | Bernoulli: all roots disjoint | Bernoulli: largest overlap component (share of roots) | Categorical: all roots disjoint |
|---|---|---|---|---|
| Q1 corpus | 58 | 0 | 1.00 | n/a |
| Mined pilot models | 41 | 1 (m16_p1_n4) | 0.93 | 0 |
| ∂LTLf benchmark | 7 | 6 (by construction: distinct class atoms) | 0.42 | 0 |

In a single-event log every root reads the same categorical variable at every
step. So the root-independent middle level of the hierarchy is **empty for Declare
under the natural law**, and nearly empty under the Bernoulli law. This matches the
ROADMAP's expectation ("rarely in Declare").

## Suggested consequences (author decides)

- **D3 (paragraph vs hierarchy section).** A hierarchy section is now supported,
  with T3 as a proved theorem. It must be restated, though:
  - joint ⊇ {certified fragment, read-once fragment}, with the last two
    incomparable;
  - on Declare only the joint level applies.
- **D5 (∂LTLf learning benchmark).** Do not run it with our extension: it is not
  admitted. A fair exact comparator there is a joint categorical DFA belief, which
  NeSyA could provide with an exclusivity encoding.
- **C4 wording.** "∂LTLf's product semantics is exact only on read-once formulas"
  is now precise: read-once *unrolling*, length-dependent, syntactic. Add "under
  the Bernoulli law; under a categorical law, read-once over stream-time variables
  is sufficient".
- **Claim discipline.** Our own Bernoulli-law monitor is also wrong on
  single-stream Declare data (H5 point 3). Any soft-input Declare claim must name
  the law.

## Caveats

- Inputs are synthetic perturbations of crisp traces, not calibrated classifier
  outputs. Flip rates depend on how much exact mass sits near each threshold.
- The pilot traces come from simulated logs, not real logs (that is WS-A).
- **Mined conjunctions.** 23 of the 41 models exceeded the 50k joint-support cap of
  the categorical oracle: every model with ≥32 constraints except m6_p0_n32, plus m16_p1_n16.
  They are reported as `cap` in `h3_models.csv`. Conjunction-level results under
  the Bernoulli law were not run.
- Only product semantics was tested; Gödel and Łukasiewicz were not.
- In H2, "exact match" means a gap ≤ 1e-12. At L ≥ 20 the absolute gap
  underflows for saturating formulas. The theorem, not the measurement, carries the
  "iff".
- Prefix flip rates pool all prefixes of all traces. ∂LTLf itself only outputs
  whole-trace values; prefix verdicts are our use of their semantics (each prefix
  is a fresh backward pass).
- The categorical converse of T3 is not proved (the simplex can cancel degrees).
  It was observed empirically on all tested formulas.

## Reproduce

```bash
python -m experiments.fuzzy_exact.upstream_check --output <new>
python -m experiments.fuzzy_exact.run --output <new>          # ~1 h, CPU
python -m experiments.fuzzy_exact.admission --output <new>
python -m experiments.fuzzy_exact.analyze <new>
python -m pytest -q tests/test_fuzzy_exact.py
```

Seeds: run.py uses 20261121 + part index; admission.py uses 20261124. See
`manifest_h2_h3_models.json`.
