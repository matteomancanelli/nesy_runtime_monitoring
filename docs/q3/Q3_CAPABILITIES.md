# Q3 completed: confidence, perception gradients and compact streaming

2026-10-04. The three scoped capabilities now have implemented semantics,
independent checks and reproducible synthetic CPU evidence. RuleRunner-derived
monitoring can expose these interfaces; probability and gradient support are
shared capabilities, not an exclusive advantage over NeSyA or circuits.
The strongest supported angle is **correct temporal alignment plus explicitly
admitted compact probabilistic recurrence**, with honest dependency boundaries.

The later [focused contract extension](Q3_CONTRACT_EXTENSION.md) adds four
sensor-contract families, 16 delay/length cells and 100 learning fits, including
negative grounding and optimization outcomes. Its standalone results await
the deferred conference rewrite; the earlier figures/numbers below remain
their original evidence checkpoint.

Start with [semantics and proofs](Q3_CAPABILITY_SEMANTICS.md) for assumptions,
[the active/completed plan](Q3_PROBABILISTIC_PLAN.md) for allocation, and
[the thesis narrative](../thesis/THESIS_RESEARCH_NARRATIVE.md) for the Golog bridge.
This report supersedes the pilot as the main capability entry point; earlier
[pilot](Q3_PROBABILISTIC_RESULTS.md) and [control](Q3_BASELINE_RESULTS.md) records
remain dated checkpoints.

## Implemented interface and dependency scope

[Compile an admitted probabilistic monitor](../../src/monitors/rulerunner/probabilistic_dependencies.py)
and pass independent Bernoulli atom probabilities in its sorted `atoms` order:

```python
import torch
from src.monitors.rulerunner.probabilistic_dependencies import compile_probabilistic_monitor

monitor = compile_probabilistic_monitor("F(a & X X a)")
p = torch.full((8, 1), 0.4, dtype=torch.float64, requires_grad=True)
score = monitor.acceptance_probability_tensor(p)  # exact stop-now marginal
score.backward()                                 # gradients to every input

monitor.reset()
with torch.no_grad():
    for cell in p:
        readout = monitor.step(cell)
# readout also gives conservative permanent satisfaction/violation bounds
```

The original read-once event compiler is retained. A new residue-chain backend
handles two occurrences of one atom at offsets 0 and k, including Boolean
combinations, Strong/Weak Next and their finite boundaries. Disjoint-atom
Boolean compositions of admitted clauses are also supported. General overlap,
unbounded nested events, and correlated input laws remain unsupported.

This is an **arithmetic extension derived from RuleRunner's bounded-event
organization**. It does not make the published sign-activated CILP network
differentiable. Chain messages extend the event evaluator's representation.
The admission proof is part of the proposed method, not an automatic
consequence of the crisp correctness theorem.

## Confidence, marginal probabilities and risk-based decisions

Five seeds each generate 8,192 length-eight uncertain traces. Hidden atom/time
bits are conditionally independent given their known probabilities. Monitoring
`F(a & X X b)` gives the following mean test results (seed SD for exact Brier:
0.00185):

| Inference inputs | Brier score | Accuracy | Ten-bin ECE |
|---|---:|---:|---:|
| Exact marginal | 0.12903 | 81.18% | 0.00961 |
| Round atoms, then monitor | 0.20847 | 79.15% | 0.20847 |
| Overconfident atom marginals | 0.14236 | 80.48% | 0.08448 |

Confidence>=0.9 retains 39.66% of traces with 3.51% observed prediction error
and 3.50% model-expected error. Miscalibrated marginals instead retain 62.42%
with 9.21% observed error while reporting 2.10%. Exact inference cannot repair
the observation model. [Calibration and selection figure](../../results/q3_capabilities/figures/confidence.pdf).

For `G(a -> X X b)`, alarms use the permanent violation bound from mature
windows. At a first crossing of 0.9, 10,945 of 40,960 traces alarm: mean
observed false declaration rate is 6.75%, versus model expectation 7.00%.
At 0.95, 5,280 alarm with 3.12% observed versus 3.50% expected. Raw records
include counts, timing and per-seed Wilson intervals. Targets are violations
already witnessed at the alarm cell; END-only failures are excluded.

Terminal cost-sensitive decisions use the separate exact END violation
marginal. Mean observed cost per trace is 0.1002 versus 0.1511 for rounding
with equal costs. With missed-violation cost four and false-alarm cost one,
the values are 0.1108 versus 0.4682. These are conditional-model decision
benefits, not a superiority result against other exact probabilistic engines.

A separate Markov stress preserves atom marginals at 0.5 but correlates time
steps. For `F(a & X a)` at length eight and correlation parameter rho=0.9,
the independent model predicts 0.7852; the exact Markov value is 0.6068 and
the sampled frequency is 0.6077. Tracking shared witnesses does not remove
the independent-input assumption.

## Gradients into a nonlinear upstream perceptor

A new synthetic sensor task replaces the four-parameter logistic pilot with
two independent nonlinear three-feature channels. A 122-parameter MLP perceptor
is trained using **only whole-sequence satisfaction labels**, with the temporal
specification fixed. Atomic labels and known posteriors are used only for
evaluation. Each of five seeds uses 2,048 training and 4,096 test traces,
length eight, and 240 identical Adam updates across three exact backends.

| Evaluation | Mean test BCE |
|---|---:|
| Initial perceptor | 0.90992 |
| Sequence-trained perceptor + exact monitor | 0.56547 |
| Known-posterior control | 0.54260 |

The trained mean Brier score is 0.19224, sequence accuracy 70.42%, and diagnostic
atomic accuracy 81.05%. Stream, sparse DFA flow and ROBDD controls learn the same
parameters within 4.43e-14. The earlier five-backend logistic experiment also
includes the exact factored DeepDFA and offline arithmetic control. These
results demonstrate usable gradients and parity on a matched objective, not
an accuracy advantage of RuleRunner or unique recovery of atomic semantics.
[Learning figure](../../results/q3_capabilities/figures/learning.pdf).

## Compact streaming probabilistic monitoring

The extension processes uncertain traces without retaining their full history
under `no_grad`. Actual distinct backing storage was measured at lengths 16,
128, 2,048 and 16,384; input cells are views into a large tensor, so accidental
retention of its backing storage would be detected. All use float64, batch 16.

| Specification | Live state at every measured length |
|---|---:|
| `F(a & X^4 b)` | 1,152 bytes |
| `F(a & X^4 a)` | 1,024 bytes |
| `F(a & X^4 b) & G(c -> WX^2 d)` | 1,792 bytes |

For ordinary full-trace autograd, retained computation grows. At batch four,
the first specification saves 3,168 bytes at length 16 and 98,400 at length
512. These are distinct saved tensor storages, not total/peak training RAM.
[Inference versus training storage figure](../../results/q3_capabilities/figures/retention.pdf).

The earlier controlled CPU comparison establishes the representation context:
on `F(a & X^8 b)`, explicit sparse DFA flow has 257 states; streaming retains
2,176 live-state bytes at batch 16. A favorable-order ROBDD is also compact
(32 decision nodes at length 24), and both circuit controls beat this streaming
implementation's batch evaluation time. Compactness comes from factorization,
not neural execution. The circuit's fixed-horizon compilation and the monitor's
incremental unbounded stream are different interfaces; no impossibility or
broad efficiency separation is claimed. Detailed timing/order diagnostics
remain in [the control checkpoint](Q3_BASELINE_RESULTS.md).

## Verification, provenance and reproduction

The seven-formula new batched dependency audit has maximum probability error
1.11e-16 and gradient error 2.22e-16 against exact sparse flow and finite-trace
weighted counting. The relevant combined suite passes 291 tests: 287 monitor,
baseline and existing DeepDFA checks, plus four capability-generation checks.
Checks include direct trace enumeration, input derivatives, Boolean limits,
finite X/WX boundaries, ragged/empty traces, conservative bounds against
canonical sink/trap mass, support rejection and actual storage retention.

[Raw evidence](../../results/q3_capabilities/) contains four JSON panels,
hashes and the actual source ZIP/software/thread record. This run uses CPU,
float64, Python 3.11.15, Torch 2.6.0+cu124, one intra/inter-op thread; no CUDA.
The earlier raw evidence is untouched. A source-only failed driver attempt is
retained separately; its metadata-field mistake produced no completed panel.

```bash
conda activate nesy-monitoring
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python experiments/q3_capabilities.py --output /tmp/q3-new-run
MPLCONFIGDIR=/tmp/nesy-q3-mpl python scripts/summarize_q3_capabilities.py
python scripts/summarize_q3_capabilities.py --check
python scripts/check_documentation_links.py
python -m pytest -q tests/test_probabilistic_dependencies.py tests/test_q3_capabilities.py
```

The experiment requires an empty output directory. The summarizer validates
the frozen run and regenerates derived figures/LaTeX tables without rerunning
training. Its separate analysis provenance preserves code added after the run.

## Paper decision and remaining boundaries

Q3 is complete for the scoped synthetic capability exploration. The paper can
now show an arithmetic RuleRunner-derived interface that preserves admitted
semantics, accounts for selected witness dependencies, provides confidence
and upstream learning, and retains bounded streaming state. Confidence and
gradients are useful capability parity; compactness over explicit-state flow
is a representation result shared with factored circuits. These findings do
not establish a field-wide exclusive selling point or top-tier acceptance.

The draft now includes [a short extension and capability section](../../latex/q3_capabilities.tex)
and [the derivation/protocol appendix](../../latex/q3_capability_details.tex),
with generated tables and standalone figures. Replaced author text is kept
as labelled LaTeX comments. Detailed circuit controls stay marginal to the
RuleRunner contribution. At this checkpoint original NeSyA was not run;
the later [official comparison](Q3_NESYA_COMPARISON.md) now supplies that
baseline and is integrated separately. GPU, real-data perception and application-distribution validation
remain unmeasured. Specification repair/register explanations and the
Golog/DeepDFA generation/control work stay deferred. The thesis connection
is documented separately and is not an experimental result of this paper.
