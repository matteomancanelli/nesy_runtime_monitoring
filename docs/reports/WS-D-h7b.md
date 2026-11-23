# WS-D · H7b matched discriminative selection

**H7b finds no consistent advantage from continuous gates over discriminative symbolic selection.** On H7's original noisy grid, the hard symbolic selector recovered 45/330 planted sets, versus 35/330 for each gate learner. Calibrated soft inputs improved trace classification over hard gates at all three sizes under high ambiguity. A symbolic selector given the same soft inputs matched the resulting accuracy and recovered the only exact set in that regime. The two narrower effects were a four-rule recovery gain for hard gates against the hard selector under moderate Gaussian corruption, which the soft symbolic selector matched, and a prediction gain for soft gates at 16 rules against the soft symbolic search under moderate corruption. No method recovered a 16-rule specification in any noisy condition.

## Original H7 grid

| Planted rules | Noisy conditions | Exact sets, hard symbolic / hard gates / soft gates | Equivalent languages, same order | Argmax test accuracy, same order |
|---:|---:|---:|---:|---:|
| 4 | 110 | 42 / 35 / 35 | 62 / 44 / 42 | 89.87% / 88.57% / 89.33% |
| 8 | 110 | 3 / 0 / 0 | 9 / 6 / 10 | 84.89% / 83.04% / 84.11% |
| 16 | 110 | 0 / 0 / 0 | 0 / 3 / 2 | 79.66% / 77.99% / 79.00% |

The hard symbolic selector exceeded hard gates by 3.03 percentage points in pooled noisy exact recovery (paired 95% interval 0.30 to 6.67) and 1.61 points in argmax test accuracy (1.25 to 1.97). The exact counts for hard symbolic, hard gates and soft gates were 12/9/9 under label noise alone, 16/14/11 under symbol noise alone, and 17/12/15 under combined noise. On the 30 clean conditions all three recovered eight exact sets. The tuned positive-support miner recovered zero exact sets across the entire 360-condition grid. The gain H7 measured over mining therefore also occurs with a sparse, discriminative symbolic selector.

Under combined corruption, soft gates gained 1.96 points over hard gates in argmax accuracy (1.44 to 2.46) while trailing the hard symbolic selector by 1.08 points (0.63 to 1.46). Applying the same soft decoder to all three extracted rule sets gave 79.65% for the hard symbolic selector, 77.56% for hard gates and 79.48% for soft gates.

## Calibrated soft inputs

| Event channel | Argmax error | Events with top confidence below 0.75 | Pooled top-label ECE | Mean per-plant ECE |
|---|---:|---:|---:|---:|
| H7 fixed 0.65/0.35, strongest setting | 19.96% | 57.16% | — | — |
| Gaussian moderate | 12.67% | 21.95% | 0.07% | 0.55% |
| Gaussian high | 35.07% | 60.73% | 0.15% | 0.85% |

The two Gaussian rows each cover 330,160 held-out events. Event error and ambiguity are averaged per plant. Expected calibration error (ECE) uses ten equal-width confidence bins. The high channel distributes posterior mass across all six activities, and many events have top confidence below 0.5.

Each row below covers 30 conditions across the three label-noise rates. Values in each cell are ordered **hard symbolic / hard gates / soft gates / soft symbolic**. Accuracy and AUROC use the shared soft decoder.

| Channel | Planted rules | Exact sets | Soft accuracy (%) | Soft AUROC (%) |
|---|---:|---:|---:|---:|
| Moderate | 4 | 6 / 12 / 8 / 12 | 85.66 / 84.94 / 85.49 / 86.00 | 94.78 / 93.72 / 94.18 / 95.04 |
| Moderate | 8 | 0 / 0 / 1 / 0 | 79.01 / 76.02 / 78.31 / 79.45 | 90.28 / 85.83 / 89.08 / 89.03 |
| Moderate | 16 | 0 / 0 / 0 / 0 | 70.72 / 70.49 / 71.62 / 71.55 | 82.47 / 79.02 / 82.31 / 80.60 |
| High | 4 | 0 / 0 / 0 / 1 | 69.21 / 62.76 / 70.21 / 71.14 | 79.21 / 69.44 / 79.40 / 79.61 |
| High | 8 | 0 / 0 / 0 / 0 | 63.14 / 57.73 / 64.89 / 64.94 | 72.84 / 62.84 / 71.79 / 71.94 |
| High | 16 | 0 / 0 / 0 / 0 | 58.58 / 56.92 / 61.84 / 61.76 | 68.02 / 62.71 / 68.49 / 67.76 |

At high ambiguity, learning from soft features improved the gate learner's shared-decoder accuracy by 7.45, 7.16 and 4.92 points at 4, 8 and 16 rules. With argmax decoding for both, the improvements were 6.77, 5.22 and 4.11 points. In aggregate, soft gates and the soft symbolic selector scored 65.65% and 65.95% with soft decoding, a gap of −0.30 points (−0.87 to +0.24). The hard symbolic selector scored 63.64% with the same decoder and 64.86% with argmax, versus 64.23% for soft gates with argmax. The hard selector and soft gates also had nearly identical soft AUROC (73.35% and 73.23%). The soft-training gain against hard gates thus survives a common decoder, and symbolic learning from the same marginals delivers comparable results.

Under moderate Gaussian corruption at four rules, hard gates improved exact recovery over hard symbolic selection by 20 points (6.67 to 33.33). Soft symbolic selection achieved the same 12/30 recoveries and gave 16 language-equivalent conjunctions, versus 12 for hard gates. At 16 rules in that channel, soft gates exceeded soft symbolic selection by 1.71 points in soft AUROC (0.39 to 2.92) and 2.86 points in clean-event test accuracy (1.14 to 4.24). The hard symbolic selector scored 82.47% AUROC, close to the soft gates' 82.31%, and both recovered zero exact sets. The 16-rule result supports a limited gain over this particular soft discrete search on prediction metrics.

## Optimization and checks

The full sweep took 469 seconds on the CPU with eight workflow workers. Zero of 5,940 attempted gate fits hit an iteration or evaluation cap, counting both restarts for every penalty and counting the shared clean-input fit once. SciPy reported success for all fits. Relative objective improvement triggered the stop in 108 attempts, and 86 attempts still had a projected gradient above 0.001.

| Planted rules | Hard-gate caps / attempts | Hard iterations, median / 95th percentile / max | Soft-gate caps / attempts | Soft iterations, median / 95th percentile / max |
|---:|---:|---:|---:|---:|
| 4 | 0 / 1,080 | 157 / 310 / 564 | 0 / 900 | 135 / 269 / 515 |
| 8 | 0 / 1,080 | 179 / 412 / 1,049 | 0 / 900 | 163 / 330 / 606 |
| 16 | 0 / 1,080 | 197 / 545 / 1,151 | 0 / 900 | 190 / 395 / 740 |

The candidate and plant files match the frozen H7 files byte for byte. The recorded corruption statistics and tuned miner metrics reproduce all 360 original conditions. The module audit compared local verdicts with CILP and MONA on 258 short traces per candidate and checked soft beliefs against enumeration. It also checked 18,368 crisp evaluations for 1,148 per-plant extracted conjunctions against CILP. Every language-equivalence check resolved within the state cap.

## Protocol

The main sweep pairs ten workflows at 4, 8 and 16 planted constraints with the same H7 candidate library, split construction and corruption seeds. The library contains 378 distinct single-event languages over six activities. The training, validation and test budgets are 800, 200 and 1,000 traces. Classes are balanced before corruption and half of the negative traces violate exactly one planted rule. Learners receive all candidate features without the planted set or its size. Training and validation receive the same realization of 0%, 10% or 20% symmetric label noise for every learner. Test labels are clean. The original four symbol conditions and the two new Gaussian channels give 540 conditions in total. The tuned H7 positive-support miner serves as a continuity check. [H7 protocol](WS-D-learnable-spec.md)

For a candidate verdict feature $p_i$ and gate $g_i$, the score is $A=\prod_i[1-g_i(1-p_i)]$. All discriminative learners minimize mean training cross-entropy on $q+(1-2q)A$, with a symmetric label-contamination rate $q$ fitted in $[0,0.30]$. The shared penalty grid is $\lambda\in\{0,0.002,0.01\}$, applied to the sum of gates or the number of rules. For hard features and binary gates, this loss depends on the count of misclassified traces and $q$ has a closed-form optimum. The symbolic selector searches all single-rule additions, deletions and swaps around its current selection, using packed Boolean verdicts. It starts from the empty set, the result from the higher penalty, and the second-best training singleton when these starts differ. It keeps the lowest training objective for each penalty. The continuous fit keeps the lowest training objective across its two starts per penalty, then tries H7's four gate thresholds. Every method selects among its candidates on observed validation balanced accuracy at score threshold 0.5, breaking accuracy ties in favor of fewer rules. Soft-feature methods use soft validation scores.

The continuous optimizer uses bounded L-BFGS-B with a line search allowing 50 steps, a 1,200-iteration cap and a 40,000-evaluation cap. It starts from small gates at the strongest penalty, warm-starts the weaker penalties from the previous solution, and tries a second start seeded by the eight largest single-rule differences in mean verdicts between observed positives and negatives. Workflow 10 was used for optimizer checks outside the ten-workflow sweep. The final relative objective tolerance was $10^{-10}$ and the projected-gradient tolerance was $10^{-4}$. The sparse gradient evaluation was checked against H7's dense implementation on hard and soft verdicts, including zero gates. [Learners](../../experiments/learn_spec_b/learn.py)

The Gaussian simulator samples a strength $s$ uniformly from either $[1.5,4.0]$ or $[0.5,2.8]$ for each event. It observes $x=s\,\mathrm{onehot}(a)+\epsilon$ with standard Gaussian noise. The perceptor uses the known likelihood and estimates the activity prior by EM on unlabeled training sensor observations. It emits the posterior proportional to $\pi_a\exp(sx_a)$ over all six activities. Hard learners receive its argmax. Soft learners receive each rule's marginal acceptance under independent draws from the event posteriors. The soft symbolic control uses those same marginals with binary gates and alternates single-rule moves with profiling the fitted contamination rate. It tries empty, warm, and hard-selector starts when distinct. Its search can miss improvements that require a simultaneous swap. Both selectors are local searches and the continuous objective is nonconvex.

Exact recovery is equality of the canonical rule sets. A clean test disagreement disproves language equivalence. For the remaining cases, residual-product search checks equivalence over all nonempty single-event traces with a 4,000-state cap. The report uses the same extracted conjunction for clean-event and argmax accuracy. Soft accuracy and AUROC use the product of selected-rule marginals for every learner, with accuracy at threshold 0.5. The soft product can differ from joint conjunction probability because the rules share events. The fitted per-event posterior does not model the dependencies induced by the workflow or the sampling scheme. Paired 95% percentile intervals resample workflows, preserving each workflow's repeated conditions. With ten workflows, these intervals describe pilot-scale uncertainty.

H7's identifiability caveat still applies to the reused splits. A single planted rule could be replaced while preserving every clean training and validation label in 3/10 four-rule, 7/10 eight-rule and 9/10 sixteen-rule plants. The sweep fixes the library, alphabet and trace budget. It tests learning the selection layer with synthetic observations and a fixed perceptor. [H7 identifiability audit](WS-D-learnable-spec.md#caveats)

## Reproduction

From the repository root with the `nesy-monitoring` Python environment and MONA on `PATH`, run the sweep into a fresh directory. `--jobs` controls parallelism across workflows. Each worker uses one Torch thread.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.learn_spec_b.run results/learn_spec_b/reproduction --jobs 8
python -m experiments.learn_spec_b.summarize results/learn_spec_b/reproduction > results/learn_spec_b/reproduction/summary.txt
```

[Configuration](../../results/learn_spec_b/h7b_v1/config.json) · [Candidate formulas](../../results/learn_spec_b/h7b_v1/candidates.json) · [Plant and split metadata](../../results/learn_spec_b/h7b_v1/plants.jsonl) · [Perceptor records](../../results/learn_spec_b/h7b_v1/observations.jsonl) · [Condition records](../../results/learn_spec_b/h7b_v1/results.jsonl) · [Verification](../../results/learn_spec_b/h7b_v1/verification.json) · [Numerical summary](../../results/learn_spec_b/h7b_v1/summary.txt)
