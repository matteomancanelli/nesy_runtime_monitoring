# Initial Q3 capability results

Dated initial checkpoint. Later controls and all three scoped capabilities are
completed in [the consolidated report](Q3_CAPABILITIES.md). Prospective next
steps below describe the state at this checkpoint, not the active checklist.

2026-10-04. **Synthetic CPU pilots, not submission performance evidence.**
The subsequent sparse-flow and general compiled-circuit controls, controlled
CPU measurements and updated interpretation are in
[Q3_BASELINE_RESULTS.md](Q3_BASELINE_RESULTS.md). Results below describe the
initial pilot artifacts.
Reproduce with the Python 3.11 `nesy-monitoring` environment:

```bash
python experiments/q3_probabilistic_pilot.py
python -m pytest -q tests/test_probabilistic_bounded_events.py tests/test_q3_probability_pilot.py
```

The driver runs audit, confidence, scaling and learning panels, saves a source
archive/environment manifest and hashes the raw JSON outputs. Torch threads are
1/1, effective device CPU, and dtype float64. No CUDA run or process-peak memory
measurement is represented by these records.

Validation: 178 tests passed across the new probability/pilot suites and existing
DeepDFA suite. Ruff passes for all new Python files; raw artifact, executable
source and source-archive hashes verify. The tests used one CPU thread.

## What now exists

An exact **arithmetic probabilistic bounded-event extension**, with admission
limited to `F beta` or `G beta` and bounded, occurrence-read-once beta. It shares
RuleRunner's existing event extraction and atomic temporal-skeleton organization.
It does not run a relaxed version of the published CILP weights or admit arbitrary
RuleRunner formulas. Independent atom-time Bernoulli inputs are required.

The API supports differentiable streaming and batched final probabilities,
ragged final-probability compatibility, finite-trace Strong/Weak Next and END,
and conservative permanent-satisfaction/violation bounds. Stop-now readout
does not flush the stream, so observations can continue after querying it.

The proof of the supported class, semantic distinctions and follow-up sequence
are in [Q3_PROBABILISTIC_PLAN.md](Q3_PROBABILISTIC_PLAN.md).

## Exactness and gradients

Independent direct finite-trace enumeration checks fifteen formulas and every
prefix through length three, including constants, negation, implication and
truncated Strong/Weak Next. Boolean inputs agree with existing bounded RuleRunner
on the delay-one family. Canonical accepting-sink/trap mass bounds are checked
separately from stop-now acceptance. Autograd gradcheck and exact-gradient
comparisons pass.

The six-formula batch pilot compares the extension, an offline arithmetic-circuit
control, and the local exact factored DeepDFA implementation. Maximum probability
disagreement is `1.11e-16`; maximum gradient disagreement is `2.22e-16`.

The compiler rejects `F(a & X a)`. At three independent p=0.5 observations,
its true acceptance is 0.375 but naive independent-witness composition gives
0.4375. This is an executable boundary example, not an approximate supported case.

## Confidence and online decisions

4,096 traces of length eight use independent known probabilities sampled from
Uniform(0.05,0.60), followed by independent Bernoulli truth draws. For
`F(a & X X b)`:

| Method | Sample Brier score | Sample accuracy |
|---|---:|---:|
| Exact satisfaction marginal | 0.23849 | 0.58643 |
| Threshold each atom, then monitor | 0.45996 | 0.54004 |

The marginal is Bayes-optimal for this correctly specified model; the experiment
does not establish performance under perceptor misspecification. Calibration bins
and sample/conditional-expected errors are retained. Confidence 0.6 selects 1,586
traces (38.7% coverage), with sample error 34.6%, compared with 41.4% error without
abstention. Confidence 0.8 selects only fifteen traces, so that tail is too small
for a useful empirical risk estimate. Confidence 0.9 selects none.

For `G(a -> X X b)`, alarms threshold the mature-window violation mass. The
ground-truth target is permanent violation **by the alarm cell**, not merely
by END. Threshold 0.7 gives 3,275 alarms and 25.6% sampled false declarations;
threshold 0.9 gives 166 alarms and 9.6%. Conditional expected rates and first
alarm indices are in the raw artifact. These are model-based diagnostics, not
a distribution-free sequential-testing guarantee. END-only violations are
excluded from the online alarm target.

## Representation and forward/backward diagnostics

On `F(a & X^k b)`, k=(1,2,4,6,8), all methods return equal marginals.
The streaming forward state contains at most `B*(2*k+1)` floating-point values
with the present two-atom buffer. The DFA distribution contains `B*(2^k+1)`.
Input storage, AST/Python objects and temporary values are separate.

At k=8, B=16, L=24, the stream state uses 2,176 tensor bytes and the explicit
DFA distribution uses 32,896. An alias-aware saved-tensor hook counts 19,328
bytes of saved autograd storage for streaming, 12,416 for the offline circuit,
and 201,651,216 for local factored DeepDFA. This metric includes saved input or
weight storage and excludes unsaved temporaries, gradients and optimizer state.
It is **not total or peak training memory**.

The large DeepDFA autograd figure primarily reflects its construction of dense
per-cell Q-by-Q transition matrices. Sparse exact flow could greatly reduce it;
the follow-up must include that control before promoting a memory advantage.

Three unisolated forward repeats per method put streaming near 1 ms, the offline
circuit near 0.13 ms and DeepDFA near 20 ms at this endpoint. These are diagnostic
observations, not publishable speed ratios. The offline circuit is faster on
this batch workload: factorization, rather than neural execution, explains the
useful representation. It retains the whole sequence rather than a bounded
online history; the two execution modes must be distinguished in the final grid.

## Fixed-specification perceptor learning

Three paired seeds train two scalar logistic event recognizers using only
sequence-level `F(a & X X b)` labels. Training uses 512 length-eight traces,
evaluation 2,048, Adam lr=0.08, and 120 full-batch steps. The independent feature
channels have true posteriors sigmoid(2*x_a-1) and sigmoid(-1.8*x_b-0.8).
Event labels are used only for evaluation; no specification parameter is learned.

All three reasoning backends have identical initialization, data and loss.
Learned parameters agree within `1.34e-15`; mean training BCE falls from 0.85146
to 0.58135. Mean test event accuracy is 78.38%, sequence accuracy 69.60%, and
test BCE 0.58318 for every backend. These results demonstrate useful gradient
flow and scoped capability parity, not improved accuracy over exact DeepDFA.
The four-parameter perceptor and stationary independent features are deliberately
small; real perception, identifiability and out-of-distribution grounding remain
untested.

## Interpretation

The extension can compute meaningful probabilities, support confidence-based
decisions, and train an upstream perceptor without changing its specification.
Its compact representation is promising against explicit automata. A factored
arithmetic circuit already shares the advantage, so no capability exclusive to
RuleRunner has been established. The next block is stronger baselines and useful
dependency coverage, followed by controlled resource measurements.
