# Official NeSyA comparison

2026-10-05. Completed matched synthetic CPU experiments with the official
implementation. This follows the [capability checkpoint](Q3_CAPABILITIES.md)
and [four-family contract extension](Q3_CONTRACT_EXTENSION.md); their original
raw records and source archives are unchanged. Repository statements remain
working hypotheses; the evidence below has specific boundaries.

## Implementation and reproducibility

The [IJCAI 2025 paper](https://www.ijcai.org/proceedings/2025/662) links
[nmanginas/nesya](https://github.com/nmanginas/nesya). Git submodule
`third_party/nesya` pins commit `aa5830e12b81b9a618e52739de6de629afebd10e`.
Its working tree is clean and its GPL-3.0 license is preserved. The baseline
calls the bundled `deepfa/automaton.py` and `deepfa/utils.py`, including
MONA compilation, DSHARP guard compilation, smoothing and determinism checks.
It is not our local sparse-DFA implementation with a different name.

[The adapter](../../src/monitors/nesya.py) isolates ltlf2dfa scratch files,
matches Torch's default allocations to the input dtype, and supplies explicit
empty/ragged/atom-free handling. Nonempty fixed-length timed cases invoke
the unmodified native forward implementation. Dtype context is process-global;
calls are serial, and cost workers are separate processes. NeSyA's literal
`true`/`false` parser fails in this snapshot; both omissions are recorded,
not described as logical limitations of its approach.

The isolated `.venv-nesya` inherits the existing Python 3.11/Torch 2.6.0
environment and adds nnf 0.4.1, graphviz 0.20.3 and more-itertools 10.6.0.
DSHARP is built from commit `dacd791f11071d0e8fd02103c84a45c455aced9f`
with its no-GMP Makefile. Source/build pins and setup commands are in
[third_party/README.md](../../third_party/README.md).

Main raw evidence lives in [results/q3_nesya](../../results/q3_nesya/):
parent/upstream source ZIPs, a compiler binary/build ZIP, teacher calibration,
37 audit records, confidence, learning and all 135 worker records/logs.
The manifest hashes these artifacts. The aborted source-only audit attempt
is retained separately under `results/q3_nesya_attempts/`; it supplies no
paper results. The later corpus and float32 runs have separate provenance.

## Capability and semantic results

The observation law is shared across methods: atom bits are mutually
independent across atoms and time conditional on the input probabilities.
Exact inference does not certify that this law is appropriate for real sensors.

- **35 successful formula/length audits**, plus two documented upstream
  literal-constant parser rejections. All 16 contract-grid cells, repeated
  atoms, Strong/Weak Next boundaries, empty/ragged traces and extra formulas
  are covered. NeSyA agrees with exact sparse flow and fixed-trace ROBDD
  weighted counting; RuleRunner agrees wherever its extension admits the formula.
  Maximum probability/input-gradient discrepancies are
  **5.56e-16 / 3.06e-16**. Guard valuations are exhausted separately to verify
  deterministic transition correspondence, initial state and acceptance.
- **All three formulas declared in upstream driving training compile and pass.**
  The RuleRunner probability extension admits only the first, the bounded
  weak-next response. The unbounded-until and shared-dependency examples
  exceed its current supported class. NeSyA has broader logical scope.
- **17/17 formulas in the paper's frozen crisp corpus** pass exhaustive guard,
  initial-state and acceptance correspondence. This establishes final-language
  equivalence for all traces, not only empirical accuracy on sampled traces.
  It does not establish equivalence of native runtime-monitor APIs or earliest
  labels. Separate evidence: [semantic corpus](../../results/nesya_semantic_corpus/).
- **Confidence and risk:** five seeds, 8,192 traces each, reproduce the original
  known-posterior tasks. Mean Brier **0.1290296883** and **10,945** first-crossing
  alarms at threshold 0.9 match the event stream. Terminal risk decisions
  and other thresholds also match. Permanent-prefix alarms use canonical
  trap classification of native accumulated state mass; terminal satisfaction
  alone must not be described as an earliest permanent alarm.

## Matched gradients and learning

Forty fits are twenty paired runs: four contract families at `k=2,L=8`, five
seeds (6501--6505), each through the event stream and native NeSyA. Data,
perceptor initialization, minibatches and optimizer are identical. Each uses
2,048 training and 4,096 independently generated held-out traces, 240 Adam
steps, batch 512, learning rate 0.015, float64. The nonlinear independent
sensor heads and fixed teacher priors are those of the contract extension.
No seeds or examples are selected based on success. Native NeSyA's original
CNN/driving/CAVIAR training suite is not reproduced by this experiment.

| Contract | Event stream BCE | NeSyA BCE | Constant BCE | Known-posterior BCE |
|---|---:|---:|---:|---:|
| Delayed event | 0.5785 | 0.5785 | 0.6931 | 0.5476 |
| Recurrence | 0.5389 | 0.5389 | 0.6935 | 0.5218 |
| Persistence | 0.6278 | 0.6278 | 0.6933 | 0.4769 |
| Disjoint composition | 0.6271 | 0.6271 | 0.6932 | 0.5234 |

These are five-seed means, not best runs. Maximum paired parameter discrepancy
is **2.08e-14**. Equal exact probabilities yield equal objectives, gradients
and learning outcomes; no predictive improvement is attributed to a backend.

Both backends inherit the persistence task's poor atomic grounding: mean atom
balanced accuracy about **0.515**, four seeds predicting warnings nearly
everywhere although the true rate is about 11%. Better trace prediction does
not ensure meaningful atomic interpretations. This is an observed limitation,
not a proved non-identifiability theorem. The earlier 16-cell grid's 78/80
successful individual improvements and two failed fits remain in the report.

The upstream driving snapshot initializes its test loader with the training
dataset. Our harness uses independent held-out data. This source observation
does not establish how the published paper's archived results were generated;
those archived numbers are not used here.

## Representation and CPU cost

Nine workloads x three methods x five fresh workers = **135/135 completed**
float64 measurements. Methods: event recurrence, native NeSyA and exact sparse
automaton flow. Workloads include delayed events at `k=1,2,4,8,L=24`, repeated,
persistence and composed contracts at `k=2,L=8`, and delayed events at
`k=2,L=128,512`. The host is an Intel Core i7-12700H; workers are pinned to
logical CPU 0 with one intra/inter-op thread and batch 16.
Order rotates across repetitions. Each audits probabilities/gradients at
batch one; the timed forward and input-backward paths use batch 16.

Smaller workloads use a warm call, adaptive inner repetitions and five samples.
Delay-eight cases use one timed call per metric after audits and the graph
storage pass, across every method, with five fresh processes. Supervisor caps
are 180 seconds and 2,000,000,000 bytes sampled process-tree RSS. All logs and
partial checkpoints are retained, including unsuccessful attempts if any.

| Delay | Event F / F+B (ms) | NeSyA F / F+B (ms) | Sparse F / F+B (ms) |
|---|---:|---:|---:|
| 1 | 0.658 / 2.209 | 1.352 / 5.366 | 1.059 / 4.123 |
| 4 | 0.779 / 2.312 | 6.919 / 34.307 | 1.254 / 4.771 |
| 8 | 0.948 / 2.476 | 203.934 / 51218.853 | 5.361 / 18.618 |

Medians across five fresh workers; delayed-event batch 16, length 24. F+B
is inference plus input gradient, excluding the perceptor and optimizer.
Full grid and compile/storage/RSS measurements are in
[cost_summary.csv](../../results/q3_nesya/cost_summary.csv). These are current
implementation measurements, not lower bounds on NeSyA or every automaton.

The native batch implementation allocates `B*L*Q*Q` transition entries and
uses repeated in-place tensor updates in its autograd path. This is expensive
at `Q=257` for delay eight. The sparse control avoids that dense tensor and
substantially reduces the observed overhead. The event recurrence retains
the formula's bounded input buffer and accumulator. Distinct saved graph
storage at delay eight is about **0.018 MiB** for the event recurrence,
**199.9 MiB** for native NeSyA and **9.43 MiB** for sparse flow. Saved backing
storage is not peak memory; sampled RSS includes runtime/compiler/allocator.
Ordinary full-trace autograd grows with trace length even for RuleRunner.
Bounded live streaming state applies to its gradient-free inference.

NeSyA already factorizes its transition guards; it still propagates explicit
automaton state mass in the evaluated path. The useful RuleRunner regime is
therefore an admitted dependency pattern permitting a compact recurrence.
Circuits and symbolic factorizations can share compactness. This evidence
supports neither unique probabilistic capability nor general circuit or
NeSyA superiority. GPU and real-data perception remain unmeasured.

### Float32 sensitivity

The native source allocates float32 by default. A separate matched float32
study repeats delays 1/4/8, length 24, all three methods and five fresh workers:
**45/45 complete**. Maximum probability/input-gradient errors are
**1.20e-7 / 1.12e-7**, within the declared 2e-6 audit tolerance.
The CPU, batch, thread, sampling and supervision settings match float64.

At delay eight, median event / native / sparse F+B times are
**2.640 / 27734.132 / 20.152 ms**. Saved graph storage is
**0.009 / 99.949 / 4.719 MiB**. Smaller cases also retain the qualitative
ordering. The dtype check does not remove the native dense backward bottleneck;
it prevents attributing it solely to the shared float64 evaluation.
Separate source/raw manifests live under
[nesya_dtype_sensitivity](../../results/nesya_dtype_sensitivity/).

## Draft and reproduction

[Main comparison](../../latex/q3_nesya_comparison.tex),
[protocol appendix](../../latex/q3_nesya_details.tex) and the conclusion now
incorporate these results; the sensor extension is also summarized.
Generated tables and plots derive from frozen raw data.

After [dependency setup](../../third_party/README.md), use new empty output paths:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-nesya/bin/python experiments/q3_nesya.py --output /tmp/nesya-replication
.venv-nesya/bin/python scripts/summarize_q3_nesya.py --check
.venv-nesya/bin/python scripts/summarize_nesya_dtype.py --check
.venv-nesya/bin/python experiments/nesya_semantic_corpus.py --output /tmp/nesya-corpus
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-nesya/bin/python experiments/nesya_dtype_sensitivity.py --output /tmp/nesya-f32
.venv-nesya/bin/python -m pytest -q tests/test_nesya.py tests/test_q3_contracts.py
```

For a fresh run, `scripts/summarize_q3_nesya.py --data <output>` regenerates
its summaries and the draft's table bodies. The complete frozen run remains
under `results/q3_nesya`; no training rerun is needed to check its hashes.
The broad conference rewrite and independent scientific assessment remain
later tasks; a successful baseline integration does not imply acceptance.
