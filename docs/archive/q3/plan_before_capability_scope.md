> Historical planning snapshot. Superseded active scope: [Q3 capability plan](../../q3/Q3_PROBABILISTIC_PLAN.md). Preserve for deferred ideas and provenance; this is not the current execution checklist.

# Q3: exact probabilities, confidence, gradients, and compact streaming

Started 2026-10-04. This is an experimental extension, not a claim that the
published RuleRunner or its existing sign-activated CILP networks accept soft
inputs. Specification repair and explanation learning remain deferred.

## Sequence and completion gates

1. **Define semantics and conservative admission.** Assume mutually independent
   Bernoulli variables for every atom/time pair. Start with `F beta` and `G beta`,
   where beta uses Boolean connectives and Strong/Weak Next, and each nonconstant
   atom occurs exactly once in beta. Reject unsupported formulas explicitly.
2. **Implement an arithmetic bounded-event extension.** Evaluate event probabilities
   on delayed windows and use the probabilistic `F`/`G` skeleton recurrence.
   Retain a bounded buffer, handle END and empty traces, and preserve autograd.
3. **Validate before measuring.** Compare against independent direct finite-trace
   evaluation summed over all assignments, the existing exact DeepDFA API,
   Boolean inputs, batch/ragged inputs, and autograd gradcheck. Include a rejected
   overlapping-dependency example and its numerical approximation error.
4. **Demonstrate confidence-based decisions.** On a declared synthetic observation
   model, report proper scores, calibration diagnostics, abstention coverage,
   and alarm thresholds. Separate stop-now acceptance from permanent decisions;
   do not infer future-execution risk without a future-event model.
5. **Measure representation and execution.** Use `F(a & X^k b)` with increasing k.
   Compare the streaming extension, exact factored DeepDFA, and an explicit
   offline arithmetic-circuit control. Report construction, forward storage,
   execution, and input/temporary/training memory separately. Preserve CPU/GPU
   identity, repetitions, source provenance, and explicit budget omissions.
6. **Run one fixed-specification perceptor-learning pilot.** Independent noisy
   channels avoid the categorical-symbol assumption. Match initialization,
   data, supervision, optimizer, seeds, and loss between reasoning backends.
   Measure event and sequence performance and check gradient agreement.
7. **Decide paper scope and integrate reviewed evidence.** Pilot results are
   engineering/research gates, not final hardware measurements or an application
   case study. Broader NeSyA, compiled probabilistic-circuit and realistic-data
   comparisons, multiple training seeds, and CUDA remain necessary before
   claiming a distinctive advantage. Keep current crisp artifacts intact.

## Why this class is exact

A leaf atom a in beta has one fixed offset d_a determined by its enclosing Next
operators. At starting position t, its variable is (a, t+d_a), if that position
exists. Different starts t and u cannot refer to the same variable: equality
would require t+d_a = u+d_a. Distinct leaves also use distinct atoms.
Consequently all event instances depend on disjoint random-variable sets.
Boundary Next results are constants, so this remains true for truncated tails.

Within an event, disjoint supports license the product rule for conjunction
and independent-union rule for disjunction; negation is complement and
implication is `1 - P(left)*(1-P(right))`. If e_t is its exact probability,

```
P(F beta on a length-L trace) = 1 - product_t(1-e_t)
P(G beta on a length-L trace) = product_t(e_t)
```

For `F(a & X^k b)`, only starts t < L-k contribute, giving
`1 - product_t(1-p[t,a]*p[t+k,b])`. The accumulator plus a history buffer avoids
enumerating `2^k+1` explicit DFA states. This is a representation comparison,
not an impossibility result for factored symbolic/probabilistic circuits.

Admission counts **occurrences**, not deduplicated DAG nodes. For example,
`F(a & X a)` and even `F(a | a)` are rejected by this first compiler. The latter
could be admitted after simplification, but a conservative rejection is safer
than silently asserting independence. Correlated input distributions, including
mutually exclusive categorical atoms, do not satisfy the input assumption.

## Online readouts

`acceptance_if_stopped` includes the unresolved tail evaluated with finite-trace
END semantics. It is the exact acceptance marginal **if the prefix ends now**.
It is not a probability of future success.

The running F accumulator gives a lower bound on permanent satisfaction mass;
one minus the running G accumulator gives a lower bound on permanent violation
mass. Only fully observed windows contribute to these bounds. They can be late,
and are not claimed to reproduce the canonical three-valued probability vector.
The remaining mass is an upper bound on undecided mass. At END the exact binary
distribution is `(s, 1-s)`. Alarm thresholds on a conservative bound do not
constitute a distribution-free repeated-testing false-alarm guarantee.

## Naming and baselines

Call this a **probabilistic bounded-event extension**. It reuses the existing
RuleRunner event extraction and safe atomic F/G skeleton organization, while
replacing hard Boolean operations with justified arithmetic probability rules.
It does not soften arbitrary Horn/CILP weights, nor support all LTLf formulas.

The existing DeepDFA exact probability API is a local implementation baseline,
not an execution of the original authors' code or NeSyA. The offline arithmetic
circuit is a transparent factorization control, not a benchmark of the whole
probabilistic-circuit literature. Equality with this control is expected and
helps identify whether a gain comes from factorization rather than neural form.

Relevant prior work: [NeSyA](https://www.ijcai.org/proceedings/2025/0662.pdf),
[DeepDFA](https://arxiv.org/abs/2602.03486), and
[bounded monitor circuits](https://finkbeiner.groups.cispa.de/_assets/paper.C4-2svLT.pdf).

## Progress

- Steps 1--3: implemented and validated. See
  `src/monitors/rulerunner/probabilistic.py` and
  `tests/test_probabilistic_bounded_events.py`.
- Steps 4--6: initial synthetic CPU pilots completed. Raw probabilities,
  confidence diagnostics, scaling records and three paired learning seeds are
  under `results/q3_probabilistic_pilot/`. The inference/training timings are
  within-process diagnostics, not the controlled final comparison of step 5.
- Initial interpretation is in [Q3_PROBABILISTIC_RESULTS.md](../../q3/Q3_PROBABILISTIC_RESULTS.md).
- Stronger controls and a controlled CPU cost follow-up are complete. Exact
  sparse DFA flow avoids Q-by-Q matrices; a general finite-trace ROBDD compiler
  handles shared variables. All five backends are compared on paired learning
  seeds. See [Q3_BASELINE_RESULTS.md](../../q3/Q3_BASELINE_RESULTS.md) and
  `results/q3_probabilistic_baselines/`. The relevant 222 tests pass.
- Step 7: broader evidence review and paper integration pending. No
  current-paper claims or existing crisp experimental artifacts were changed.

## Next execution block

1. **Completed:** exact sparse automaton-flow control. It substantially reduces
   the dense-matrix baseline's training storage; the event advantage over
   explicit states survives on the measured delayed-witness family.
2. **Compiled-circuit control completed; original NeSyA pending:** a general
   local ROBDD compiler with time- and event-order sensitivity. Event ordering
   already matches compactness and beats streaming batch evaluation here.
   Both new controls give exact outputs, gradients and matched learning.
3. Expand the dependency class or demonstrate why its present boundaries cover
   useful specifications. Plain conjunctions of arbitrary F/G clauses are not
   yet admitted: clauses can share random variables even when each is safe alone.
   First falsifiable candidate: `F(a & X^k a)` with dependent witnesses and
   residue-class chain factorization; validate before claiming a broader class.
4. **Initial controlled CPU grid completed:** 45 fresh process workers,
   compilation/forward/backward timings, bounded budgets, phase RSS and raw
   provenance. Separate online inference from offline batch evaluation in
   interpretation. More perceptor seeds, a small realistic task and CUDA remain.
5. Only then decide which claims enter the paper. The existing CPU pilots
   establish scoped parity and an advantage over explicit-state flow, but
   not a unique RuleRunner advantage over factorized circuits.
