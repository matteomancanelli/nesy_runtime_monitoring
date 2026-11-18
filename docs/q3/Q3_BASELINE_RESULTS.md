# Q3: sparse automaton and compiled-circuit controls

Dated control checkpoint. See [the consolidated report](Q3_CAPABILITIES.md)
for the completed repeated-atom/disjoint-composition extension, five-seed
capability evidence and paper integration. The narrower compiler discussed
below retains its original rejection policy.

2026-10-04. The stronger controls preserve the useful result against explicit
automata, but do **not** establish a RuleRunner-specific capability or a gain
over factorized probabilistic circuits. All measurements below are scoped CPU
experiments on local implementations, not executions of the NeSyA or original
DeepDFA repositories.

## Implemented controls

[SparseProbabilityDFA](../../src/monitors/sparse_probability.py) uses the same
minimal DFA and exact disjoint guard cubes as the existing factored DeepDFA.
It sends each cube's weighted source-state mass directly to its destination,
using `index_add`. It never constructs a batch of Q-by-Q transition matrices.
This isolates a substantial implementation cost while keeping the state space
and probability semantics fixed. The API supports empty traces, batches,
integer ragged lengths and input gradients.

[TraceBDDCircuit](../../src/monitors/trace_bdd.py) compiles the finite-trace Boolean
function to a reduced ordered binary decision diagram (ROBDD). Evaluation uses
`(1-p_v)*value(low) + p_v*value(high)` at every decision node. Variables refer to
atom/time pairs and are shared across formula occurrences, so overlapping
witnesses are handled exactly. All operators in the current LTLf AST are
supported, including Until, Release and finite Strong/Weak Next. Construction
has an explicit 100,000-node default budget.

This is a general knowledge-compilation control, beyond the hand-derived offline
event circuit. Its compilation is specific to a trace length and variable order.
It is a small local ROBDD implementation; its Python/Torch timing cannot represent
all probabilistic-circuit systems. Knowledge-compilation approaches should be
compared by representation size and supported queries as well as execution cost.
See [Darwiche and Marquis, A Knowledge Compilation Map](https://arxiv.org/abs/1106.1819).

NeSyA compiles **transition guards** and propagates an explicit automaton-state
distribution; our ROBDD compiles the **whole finite-trace acceptance function**.
These are different controls. NeSyA's probabilistic semantics and differentiable
inference already establish that these capabilities are shared, but no NeSyA
runtime or accuracy comparison has been performed here. See
[NeSyA, Sections 2.3 and 3.1](https://www.ijcai.org/proceedings/2025/0662.pdf).

## Correctness and learning

**222 tests pass** across the new baseline suite, bounded-event probability
suite, capability pilot suite and existing DeepDFA suite. The new suite checks
eighteen formulas against direct finite-trace truth enumeration through length
three, probabilities and every input derivative, repeated variables, Until and
Release, empty/constant traces, ragged padding, all Boolean assignments for an
ordering example, ROBDD invariants and autograd gradcheck. It also verifies that
sparse inference works when the dense-matrix operation is forbidden.

The twelve-formula batched audit compares exact automaton flow and compiled
circuits. On six admitted formulas it also compares both event backends. Maximum
probability disagreement is `2.22e-16`, and maximum gradient disagreement is
`3.33e-16`. Both new controls handle `F(a & X a)`, `F(a | a)`, `G(a -> F b)`,
conjoined F/G clauses, Until and Release; the present bounded-event compiler
rejects these explicitly. At three independent p=0.5 cells, `F(a & X a)` has
probability 0.375; independently combining its overlapping witnesses gives the
incorrect value 0.4375.

The fixed-specification learning experiment is repeated with all five backends
on the original three paired seeds, initialization, data, loss and 120-step
optimizer schedule. The maximum learned-parameter difference from streaming is
`1.78e-15`. All five have mean test BCE 0.58318, event accuracy 78.38%, and sequence
accuracy 69.60%. Confidence and gradient capabilities remain useful parity
results; exact reasoning backends do not gain predictive accuracy simply by
changing their representation in this controlled setting.

## Controlled CPU costs

Raw records are in [results/q3_probabilistic_baselines](../../results/q3_probabilistic_baselines).
The final run follows completed validation and executes the scaling panel before
the other panels. Each method/delay/repetition has a fresh sequential process,
one CPU core (affinity `[0]`), Torch threads 1/1 and float64. Hardware is an Intel
i7-12700H, Torch 2.6.0+cu124, Python 3.11. There is no CUDA measurement.

There are 45 successful workers: five methods, delays 1/4/8, and three fresh
process repetitions. Each worker validates its probability and gradient against
the analytical independent-witness marginal before timing. Every forward or
forward/backward result has five calibrated timing blocks, with warm-up and
at least 10 ms per block unless the 128-iteration cap is reached. The figures
below are medians of the three within-worker medians. Compilation has a cold
formula cache, includes parser/MONA where used, and excludes Python/Torch imports.
The parent enforces a 90-second wall limit and a sampled 1.5 GB process-tree RSS
limit. No worker hit either limit.

For `F(a & X^8 b)`, batch 16 and trace length 24:

| Backend | Compile (ms) | Forward (ms) | Forward + input gradients (ms) | Saved autograd storage |
|---|---:|---:|---:|---:|
| Bounded-event stream | 46.16 | 0.825 | 2.170 | 18.9 KiB |
| Specialized offline arithmetic circuit | 44.93 | 0.107 | 0.374 | 12.1 KiB |
| Existing exact factored DeepDFA | 656.72 | 18.541 | 60.252 | 192.3 MiB |
| Exact sparse DFA flow | 511.87 | 4.439 | 13.302 | 9.4 MiB |
| Compiled ROBDD, event order | 62.95 | 0.353 | 1.603 | 14.1 KiB |

The sparse control reduces the old dense-matrix saved-storage figure by about
20 times. Streaming remains smaller and faster on this workload than sparse
explicit-state flow. Both circuit controls are faster than this streaming
implementation for batch evaluation, and require less saved autograd storage.
These are implementation- and workload-specific observations.

Forward live state is a separate comparison: the stream's bounded buffer and
accumulator use at most 2,176 tensor bytes under `no_grad`; the explicit DFA
distribution uses 32,896. There are 257 DFA states and 641 guard cubes. Sparse
compiled tensors occupy 13,077 bytes, excluding the cached DFA/Python objects.
The event-order ROBDD has 32 reachable decision nodes, but its logical 768-byte
int64 node-triple encoding is **not** a measurement of resident Python memory.
The input tensor itself is 6,144 bytes for every method.

Saved autograd storage counts distinct backing storages kept by PyTorch's saved
tensor hooks. It includes any saved inputs and weights, and excludes unsaved
temporaries, input-gradient outputs and optimizer state. It is not total or peak
training memory. Gradients retain sequence-dependent computation even though
streaming forward state is bounded under `no_grad`.

Absolute process-tree RSS is sampled every 5 ms. At this endpoint, median sampled
forward/backward phase peaks are approximately 472.9 MB (stream), 470.4 MB
(offline circuit), 722.2 MB (existing factored DeepDFA), 493.1 MB (sparse flow), and
472.6 MB (compiled ROBDD). All include roughly 460 MB of imported/runtime state
and allocator retention from earlier phases. Summed process-tree RSS can count
shared pages more than once when MONA descendants are forked; compilation and
whole-lifetime peaks must not be interpreted as physical-memory use attributable
to a representation. Brief peaks may be missed. Raw phase, self-process and
supervisor records are retained instead of claiming an exact peak-allocation
measurement.

## Variable ordering explains circuit compactness

The compiler offers time-major, atom-major and declared event-scope orderings.
The measured ordering panel compares time-major with event-scope ordering:
each event's variables are placed together using the certified event's offsets,
then unused variables are appended. There is no order search or selection by
measured performance. The ordering audit verifies probabilities and gradients.

| Delay k, length 24 | Time-major decision nodes | Event-scope decision nodes |
|---|---:|---:|
| 1 | 90 | 46 |
| 2 | 166 | 44 |
| 4 | 542 | 40 |
| 6 | 1,662 | 36 |
| 8 | 4,606 | 32 |

For this family, event scopes are disjoint. Putting each two-variable witness
together gives two decision nodes per valid start: `2*(L-k)`. The event-order
circuit therefore already recovers the important factorization. At fixed length
24, increasing k also reduces the number of valid witnesses; this contributes
to the declining circuit size and evaluation time. It is not evidence of a
general improvement as temporal horizons grow.

The fixed-length circuit and offline control consume an entire trace. The event
extension provides an arbitrary-length streaming schedule, finite-END handling
and conservative permanent-decision bounds with a bounded forward buffer.
That API is useful, but no impossibility result prevents a circuit approach
from using an equivalent streaming schedule.

## Consequence for the paper and next gate

The defensible claim is currently **exact probabilistic capability parity plus
compact event factorization relative to explicit automata**. The evidence does
not support exclusive probabilistic/gradient capabilities, superior learned
accuracy, or superiority over compiled circuits. Adding these capabilities
removes a deficiency of the crisp-only presentation, but it does not by itself
supply the missing major contribution for a top AI venue.

The next discriminating question is whether a structural compiler can retain
compact exact streaming when witnesses **share variables**, and specify when it
must instead retain a joint frontier distribution. A concrete first candidate is
`F(a & X^k a)`: overlapping witnesses connect observations in residue-class
chains modulo k. A two-state no-witness message per chain suggests an O(k)
streaming factorization despite witness dependence. This remains an unimplemented
research gate, not an established novelty claim. Compare it with sparse DFA and
compiled circuits using enumeration and gradients before measuring it.

After that gate: characterize a useful dependency class, evaluate a small
perception task with realistic correlations/model mismatch, run the original
NeSyA implementation with matched semantics, and measure CUDA separately. Defer
syntax-local specification repair and register explanations as requested.

## Reproduce and audit

Use the Python 3.11 `nesy-monitoring` environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python experiments/q3_probabilistic_baselines.py --panels scaling audit orders learning
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q \
  tests/test_q3_probability_baselines.py tests/test_probabilistic_bounded_events.py \
  tests/test_q3_probability_pilot.py tests/test_deep_dfa.py
```

The output includes a recoverable source archive, environment manifest, 49 raw
JSON SHA-256 hashes and worker logs. All 49 raw hashes, 72 archived source hashes
and their corresponding current source files were verified after the final run.
Ruff passes on the new and modified Python files. Initial capability artifacts
in `results/q3_probabilistic_pilot/` remain separate.
