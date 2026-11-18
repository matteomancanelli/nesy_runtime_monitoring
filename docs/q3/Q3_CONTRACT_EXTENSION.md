# Q3 follow-up: a focused sensor-contract study

Completed 2026-10-04. This addresses the requested experimental extension before
the conference rewrite. Earlier Q3 records, figures and draft text are preserved.
This is synthetic CPU evidence, not a real-world sensor deployment or a NeSyA run.

## Question and scenario

Can the fixed probabilistic monitor train an upstream perceptor for more than
one temporal pattern, including repeated events and composed requirements?
Does the same implementation preserve exact probabilities/gradients and
compact streaming state when the delay and trace length change?

Consider a sensor episode with latent Boolean warning channels and noisy,
three-feature observations. These illustrative requirements use an exact
sample delay k, not an interval of possible delays:

| Family | Formula | Meaning |
|---|---|---|
| Delayed event | `F(a & X^k b)` | At least once, warning a is followed by warning b exactly k samples later |
| Recurrence | `F(a & X^k a)` | The same warning occurs at two positions exactly k samples apart; intermediate positions are unconstrained |
| Persistence | `G(a -> WX^k a)` | Each warning must also be present k samples later when that position is inside the trace; terminal obligations are waived |
| Composed | `F(a & X^k b) & G(c -> WX^k c)` | A delayed two-channel episode and a persistence requirement on an independent third channel |

`X^k` and `WX^k` abbreviate k nested Strong/Weak Next operators. Persistence
does not require every intermediate cell to remain true. These scores evaluate
the observed finite episode; they do not predict future unseen sensor values.

## Controlled protocol

The grid is `(k,L) = (1,8), (2,8), (4,8), (2,16)` for each family: 16
configurations. Delay varies at fixed L; length varies at fixed k. Each cell
has five seeds (6501--6505), 2,048 training and 4,096 test traces, 240 Adam
updates, learning rate 0.015, batch size 512, float64, one CPU thread.
No hyperparameter search or successful-seed selection is performed.

Features are iid standard Gaussian triples. The true atom posterior is
`sigmoid(2.4*x0*x1 + 1.5*x2 + bias_channel)`. Hidden bits are drawn independently
at every atom/time position, conditional on these features. The observation
model thus deliberately satisfies the monitoring input law. Whole-trace
labels are computed directly from those bits; monitors do not generate labels.

Family biases are calibrated once on 65,536 independent feature triples
(seed 6599), targeting roughly balanced episode labels at k=2/L=8. The composed
case targets delayed/persistence clause rates 0.70/0.72. Calibration uses the
known generator, not training/test labels, and biases stay fixed throughout
each family's grid. All generated traces are retained: no label balancing,
rejection sampling or length-dependent prior adjustment. The test prevalence
therefore changes with the temporal requirement and episode length. This is a
benchmark design choice, not a learned or deployed calibration procedure.

One independent `3 -> 12 -> 1` tanh/sigmoid head per channel gives 61, 122 or
183 trainable parameters. Training sees only whole-trace labels and the fixed
specification. Atomic truth and known posteriors are evaluation diagnostics.
Each grid cell trains its own perceptor; this is not a test of one frozen
perceptor generalizing across specifications or lengths.

Controls are the initial perceptor, a constant predictor fitted to **training**
label prevalence, the known-posterior exact marginal, rounded known atoms, and
a deliberately naive product over event witnesses. Sparse DFA flow and a
time-ordered finite-trace ROBDD audit probability, input-gradient and sampled
Boolean agreement in every cell. At k=2/L=8 for each family, sparse flow also
trains with the same initialization, data, minibatches and objective.
There are 80 streaming fits and 20 paired sparse fits; ROBDD is a checking tool,
not a trained efficiency baseline here. Original NeSyA was pending at this
checkpoint; the later [official comparison](Q3_NESYA_COMPARISON.md) pairs
the same four reference contracts and integrates their results in the draft.

## Learning results, including failures

At the reference delay and length, test BCE means and seed SDs are:

| Family, k=2/L=8 | Trained BCE, mean ± SD | Training-prevalence constant | Known-posterior BCE |
|---|---:|---:|---:|
| Delayed | 0.57849 ± 0.00684 | 0.69311 | 0.54763 |
| Recurrence | 0.53887 ± 0.01120 | 0.69354 | 0.52181 |
| Persistence | 0.62777 ± 0.06395 | 0.69334 | 0.47686 |
| Composed | 0.62713 ± 0.02067 | 0.69321 | 0.52345 |

All 16 configuration means improve on the constant baseline; **78 of 80**
individual streaming fits improve. The exceptions are persistence k=4/L=8:
seed 6501 gives BCE 0.64985 versus constant 0.64568, and seed 6502 gives
0.64926 versus 0.64644. They are retained. Seed SD is descriptive variation,
not a significance test or confidence interval. Do not average performance
across these different label distributions as one universal accuracy score.

Longer episodes show why prevalence must be reported: delayed k=2 changes
from about 50.0% positives at L=8 to 80.4% at L=16; persistence instead changes
from 50.3% to 18.7%. The known-posterior and constant controls distinguish
easier class balance from successful use of features. See the
[full 16-cell summary](../../results/q3_contracts/summary.csv) and
[learning figure](../../results/q3_contracts/figures/contract_learning.pdf).

The 20 paired trained automaton models agree in parameters within 3.94e-14.
This supports equality of the training objective and useful upstream
derivatives, not an accuracy advantage for one exact representation.

**Trace improvement does not guarantee meaningful atomic recovery.** At
k=2/L=8, atom balanced accuracy is 0.767 for delayed events and 0.780 for
recurrence, but only 0.515 for persistence. Four persistence seeds predict
positives at about 98.6--99.5% of positions, whereas true positives are about
11.4%; their atom posterior MSE is about 0.69. Seed 6504 finds a much better
atomic interpretation (balanced accuracy 0.718, posterior MSE 0.004).
The composed task also leaves a substantial posterior gap. These are observed
optimization/grounding failures. They do not prove a formal non-identifiability
theorem, and no atomic supervision or chosen initialization was added to hide
them. Exact gradients alone do not guarantee recovery of the intended symbols
or calibrated confidence from a learned perceptor.

## Confidence and dependency handling

With the **known** observation model, selecting episode predictions with
confidence at least 0.9 gives the following pooled counts/rates over each
family's four cells and five seeds:

| Family | Coverage | Observed error among selected | Model-expected error |
|---|---:|---:|---:|
| Delayed | 20.38% | 4.88% | 4.99% |
| Recurrence | 21.22% | 4.73% | 4.86% |
| Persistence | 32.01% | 3.73% | 3.83% |
| Composed | 17.28% | 3.92% | 4.30% |

Each row pools equal numbers of episodes per grid cell. Raw records include
per-seed selection counts, Wilson intervals and proper scores. This extends
the original conditional-model confidence check; it does not establish
calibration of learned probabilities or a distribution-free guarantee.
The earlier [alarm/risk and input-correlation study](Q3_CAPABILITIES.md)
remains the evidence for those distinct interfaces and their limits.

Across all cells, exact probability error against sparse flow/ROBDD is at most
5.56e-16, and input-gradient error at most 6.67e-16. The naive witness product
has positive expected excess Brier on overlapping recurrence/persistence and
composed cases. For recurrence k=2/L=8 it is 0.002034, despite exact atom
posteriors. For delayed events the product is exact. At k=4/L=8 even the
repeated-atom cases have disjoint finite witness supports, so the naive product
also becomes exact. This is a useful boundary check rather than an assumed
universal advantage of dependency tracking.

[Dependency and state figure](../../results/q3_contracts/figures/contract_dependencies.pdf).

## Compact streaming and explicit admission limits

For each fixed formula, live float64 forward tensor backing storage at batch
16 is unchanged at stream lengths 8, 16, 128 and 2,048. Cells are views into a
large allocation, so accidental history aliasing would be counted.

| Family | k=1 bytes | k=2 bytes | k=4 bytes |
|---|---:|---:|---:|
| Delayed | 384 | 640 | 1,152 |
| Recurrence | 256 | 512 | 1,024 |
| Persistence | 256 | 512 | 1,024 |
| Composed | 640 | 1,152 | 2,176 |

This excludes the external input, static compiled artifacts and autograd
history. The earlier ordinary-autograd growth measurement remains applicable.
There is no new timing ranking against optimized circuit software.

The [admission catalogue](../../results/q3_contracts/admission.json) reports
eight selected cases, including five explicit rejections: three occurrences
of one atom, shared clause atom scopes, unbounded response, shifted repeated
occurrences, and duplicate same-offset syntax. These are conservative compiler
boundaries, not impossibility results or corpus coverage estimates. Some
logically equivalent syntax can be admitted after simplification; this study
does not search for such rewrites or perform specification adaptation.

## Artifacts, verification and reproduction

[Frozen raw run](../../results/q3_contracts/) includes the generator parameters,
all audit/learning rows, admission outcomes, source ZIP and environment record,
and SHA-256 manifests. Python 3.11.15 / Torch 2.6.0+cu124; CPU only. No earlier
raw record is modified. Derived summaries/plots are generated from these rows.

```bash
conda activate nesy-monitoring
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python experiments/q3_contracts.py --output /tmp/q3-contracts-new-run
MPLCONFIGDIR=/tmp/nesy-q3-mpl python scripts/summarize_q3_contracts.py
python scripts/summarize_q3_contracts.py --check
python scripts/check_documentation_links.py
python -m pytest -q tests/test_q3_contracts.py
```

The experiment requires an empty output path. To summarize a reproduced run,
pass that path with `--data`. Checks verify hashes, the complete grid/seeds,
parity and storage, without requiring good learning results or rerunning fits.
The new suite passes 24 tests, including exhaustive short-trace labels against
an independent finite semantics and paired repeated/composed learning checks.
The combined capability/probability suite passes 171 tests; the existing
DeepDFA/scan suite passes another 165. Ruff, frozen-artifact checks, documentation
links and diff whitespace checks also pass. This is focused verification,
not a rerun of every historical experiment or the full repository test suite.

The standalone report/tables/figures are ready for later paper selection.
The author deferred the conference rewrite; this follow-up does not claim
the current PDF already contains these new results. Scientific positioning
and the proposed independent review are discussed
[separately](../paper/CONTRIBUTION_POSITIONING.md).
