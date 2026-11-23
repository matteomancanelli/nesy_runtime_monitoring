# WS-D · Learning a planted Declare specification

**H7 is positive for four-constraint plants.** Gated modules recovered more exact planted specifications than either positive-support miner under label-only, symbol-only, and combined corruption. Across the 330 noisy conditions, soft gates recovered 35 exact sets and the tuned miner recovered zero. All 35 recoveries were at four constraints. Soft gates improved held-out accuracy over hard gates under combined corruption. The exact-recovery difference between the two gate learners was uncertain.

## Results

The complete sweep covered 360 conditions in 773 seconds on one CPU thread. Exact recovery counts are paired within the same workflows and conditions. The last column gives the soft-gate gain over the tuned miner in percentage points with a paired 95% workflow bootstrap interval.

| Corruption | Conditions | Soft gates | Hard gates | Tuned miner | Gain over tuned miner |
|---|---:|---:|---:|---:|---:|
| Clean | 30 | 8 | 8 | 0 | +26.67 [13.33, 43.33] |
| Labels only | 60 | 9 | 9 | 0 | +15.00 [5.00, 25.00] |
| Symbols only | 90 | 11 | 14 | 0 | +12.22 [5.56, 18.89] |
| Labels and symbols | 180 | 15 | 13 | 0 | +8.33 [3.89, 13.33] |

The strict miner and true-symbol oracle miner also had zero exact set recoveries. On clean traces the miners retained all planted rules, with 52.58% mean precision and 99.95% held-out accuracy. They returned a language-equivalent conjunction in 18/30 clean conditions, compared with 15/30 for gates. Under combined corruption, both gate variants returned an equivalent language in 16/180 conditions, and the tuned miner returned zero. Every language comparison finished within the search cap.

Each pair below gives **soft gates / tuned miner**. All values are percentages averaged across conditions. Constraint precision is zero for an empty output. Both accuracy columns score the extracted symbolic conjunction against clean labels. Argmax accuracy uses the corrupted observations.

| Corruption | Constraint precision | Constraint recall | Clean-event accuracy | Argmax accuracy |
|---|---:|---:|---:|---:|
| Clean | 89.91 / 52.58 | 77.92 / 100.00 | 99.82 / 99.95 | 99.82 / 99.95 |
| Labels only | 80.50 / 24.35 | 76.98 / 85.21 | 99.50 / 85.16 | 99.50 / 85.16 |
| Symbols only | 74.22 / 23.92 | 54.65 / 74.17 | 93.71 / 83.00 | 81.61 / 73.62 |
| Labels and symbols | 67.94 / 19.58 | 47.40 / 64.38 | 90.97 / 75.24 | 80.26 / 68.20 |

Under combined corruption, soft gates gained 1.85 points in argmax accuracy over hard gates (95% interval 1.39 to 2.31), with both variants read out symbolically. The exact-recovery gain was 1.11 points (−2.22 to 4.44). Under symbol-only corruption, soft gates recovered three fewer exact sets than hard gates (−3.33 points, −8.89 to 2.22). With soft product inference at test time, soft gates scored 79.36% under combined corruption and 80.46% under symbol-only corruption.

Four-constraint soft-gate recoveries below are out of 10 workflows per cell. Across the noisy grid this is 35/110 for four constraints, 0/110 for eight, and 0/110 for sixteen. On the clean grid, gates recovered 5/10, 2/10, and 1/10 respectively. Under combined corruption, their clean-event accuracy fell from 97.99% to 91.44% to 83.46% as plant size increased.

| Label flips | 0% symbol error | 5% | 10% | 20% |
|---|---:|---:|---:|---:|
| 0% | 5 | 6 | 5 | 0 |
| 10% | 5 | 3 | 3 | 3 |
| 20% | 4 | 5 | 1 | 0 |

The local DFA, CILP, and MONA verdicts agreed on all 258 short traces for each of the 378 candidate modules. Local soft beliefs matched exhaustive categorical enumeration, and the gate gradient matched finite differences. A further 7,312 crisp test evaluations agreed with CILP across 457 per-plant extracted conjunctions. [Verification record](../../results/learn_spec/h7_v1/verification.json)

## Protocol

The candidate library instantiates the pilot Declare templates over six activities. It has 438 instances and 378 distinct languages on nonempty single-event traces. I merged equivalent instances before learning and scoring. This removes aliases such as reversing the arguments of a symmetric constraint. The learner receives the full library and the observed training traces and labels. It does not receive the number of planted constraints. [Pilot Declare generator](../../experiments/declare_pilot/gen_models.py)

Each of 10 seeded pilot workflows supplies a mined pool. I planted nested sets of 4, 8, and 16 rules from each pool. A separate 8,000-trace screen required at least 10% positives and at least eight traces violating each planted rule in isolation. Thus dropping any one rule changes the planted language. Each plant has 800 training, 200 validation, and 1,000 test traces from pilot-log perturbations and uniform traces. Splits contain unique traces disjoint from each other and from the screen within each workflow. Positives and negatives are balanced, and half the negatives violate exactly one planted rule. Every method sees the same splits and corruptions.

I crossed symmetric label flips of 0%, 10%, and 20% in training and validation with top-symbol error rates of 0%, 5%, 10%, and 20% across all splits. A corrupted event is either certain or has a two-activity categorical distribution with masses 0.65 and 0.35. At an ambiguous event, the generator samples a distractor and puts it first with probability 0.35. The ambiguity rate sets the expected top-symbol error. The hard-input methods receive the most likely activity. Test accuracy uses the unflipped trace labels throughout.

The strict miner retains every constraint that satisfies every observed positive training trace. The threshold miner tunes its minimum positive support using validation balanced accuracy. The oracle support miner sees true training and validation symbols and the same possibly flipped labels. Both gate learners use all training labels and optimize binary cross-entropy with a sparsity penalty and a fitted symmetric label-contamination rate. Validation selects the sparsity penalty and gate threshold by balanced accuracy, favoring fewer selected constraints in a tie. The hard-gate ablation replaces soft inputs with the same argmax symbols given to the miner. Methods use their own input representation at validation and share the same observed labels.

Exact recovery requires equality of the canonical candidate sets. I also check whether the learned and planted conjunctions accept the same nonempty single-event traces. A held-out disagreement proves inequivalence. For the remaining cases I search the product of local residual states for a counterexample with a 4,000-state cap. Accuracy is reported for the extracted conjunction on the original and argmax test events. Its approximate product-belief accuracy is available as an additional diagnostic. Uncertainty intervals resample the 10 workflows as paired groups, preserving the dependency across sizes and noise levels. I use exact recovery as the H7 endpoint and require evidence of a gain over the tuned miner in label-only, symbol-only, and combined corruption for a positive verdict.

## Relaxation and symbolic extraction

Each constraint uses the pilot’s root-local graph from the structured progression network. I lift the graph’s union-of-successors update to a DFA on a single constraint’s reachable active-root sets. A state accepts if all its roots accept the empty suffix. For a categorical event distribution, the step is the sum of deterministic transitions weighted by their activity probabilities. Propagating those steps yields the exact marginal acceptance probability $p_i$ of constraint $i$ under independent event draws across time. This exactness is relative to the input product distribution. The benchmark’s workflow and class balancing can induce dependencies in the latent trace distribution. [Pilot monitor](../../experiments/declare_pilot/measure.py) · [Structured progression network](../../src/monitors/progression/structured.py)

The trainable head computes $\prod_i[1-g_i(1-p_i)]$, with gates $g_i \in [0,1]$. On a crisp trace this is the exact probability that every independently selected constraint passes under independent Bernoulli gates. On a soft trace it generally approximates the probability of the conjunction. For example, if a one-cell trace has equal probability of activities `a` and `b`, `F(a)` and `F(b)` each have marginal probability 0.5. Their conjunction has probability zero, while the product is 0.25. A joint belief over the selected constraints’ residual states handles this dependence exactly at potentially exponential state cost.

For a binary gate vector and a crisp trace, each inactive gate contributes 1 and each active gate contributes its Boolean verdict. The product equals the verdict of the conjunction of the selected formulas, with `true` for the empty set. This gives an exact LTLf/Declare read-out for every selected set and expresses every conjunction in the library. Training differentiates the smooth gate head over fixed module features. The sign-activated CILP modules run in the crisp verification and extracted monitor. Delays and template internals stay fixed.

## Caveats

Exact set recovery depends on how a specification is written. The screen establishes that each planted rule changes the language when omitted. Different conjunctions can still define the same language, and finite samples can make different languages agree. The positive-support baselines also retain entailed constraints whenever they meet support. Their intended output is a set of supported rules, which can be larger than a minimal specification. The language and trace metrics quantify these effects alongside exact set recovery.

The comparison covers two positive-support miners. Both gate variants exploit negative training labels and sparsity, so their gain over mining combines those choices with the gated parameterization. The hard-gate ablation measures the additional effect of giving the gate learner soft symbols. The observation channel contains the true symbol in the reported pair by construction. The results cover this channel, six activities, and selected compatible pilot workflows with a known template library. They leave joint perception training and larger-alphabet scaling open.

Keeping all clean training and validation labels fixed, a one-rule replacement was possible in 3/10 four-rule plants, 7/10 eight-rule plants, and 9/10 sixteen-rule plants. Across those sizes, 1/40, 2/80, and 5/160 planted rules had no isolated violation in those splits. The optimizer also reached its 150-iteration cap in 710/1,080 soft-gate fits and 816/1,080 hard-gate fits, counting the three validation penalty candidates per condition. Among selected soft-gate fits, 114/360 met the convergence criterion. The results measure recovery with this training budget, with both sample ambiguity and optimization as potential contributors to the failures on larger plants.

## Proposed H9 experiment

Plant $n = 2,\ldots,12$ disjoint responses $G(a_i \to F(b_i))$ over $2n$ single-event activities. Randomize the activity pairing per workflow and give the gate learner the library of ordered response pairs. Keep the trace and label budgets fixed at 800/200/1,000 and match trace-length distributions across values of $n$. Balance the labels and vary which obligations remain pending in negative traces. Start with clean symbols and labels so the comparison isolates the effect of state count. The gate learner's deployed conjunction has $n$ bounded-size modules, while its training library has $2n(2n-1)$ candidates. Measure both.

The target has exactly $2^n$ minimal DFA states. A state can track which responses are pending. Every subset is reachable by emitting its triggers. Two different subsets can be distinguished by a suffix that answers all obligations in one of them and leaves an obligation pending in the other. Fit trainable DeepDFA from the same labelled traces with state budgets below and at $2^n$, under common time and memory caps. Compare held-out accuracy, language equivalence after extraction, training time, and peak memory. Record capped runs separately from completed fits. The repository's DeepDFA monitor compiles a known formula and can serve as a forward-pass control. Fitting the baseline requires the trainable DeepDFA implementation. [Local DeepDFA monitor](../../src/monitors/deep_dfa.py)

## Reproduction

Run from the repository root in the `nesy-monitoring` environment with MONA on `PATH`.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.learn_spec.run results/learn_spec/reproduction
python -m experiments.learn_spec.summarize results/learn_spec/reproduction --replay-splits
```

The run writes to a fresh directory. Candidate IDs in the condition records map to the extracted Declare formulas in the candidate file. [Run configuration](../../results/learn_spec/h7_v1/config.json) · [Candidate formulas](../../results/learn_spec/h7_v1/candidates.json) · [Plant and split metadata](../../results/learn_spec/h7_v1/plants.jsonl) · [Condition records](../../results/learn_spec/h7_v1/results.jsonl) · [Numerical summary](../../results/learn_spec/h7_v1/summary.txt)
