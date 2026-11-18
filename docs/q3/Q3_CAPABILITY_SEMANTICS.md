# Probabilistic capabilities: semantics and guarantees

Validated implementation scope, 2026-10-04. Start with the
[consolidated results](Q3_CAPABILITIES.md); this note supplies the derivations.
All exactness statements concern the declared input distribution and arithmetic
semantics. They do not establish correctness of learned probabilities.

## Input law and admission

Given the observations, each atom/time variable Z[a,t] is Bernoulli with
parameter p[a,t], and these variables are mutually independent. Parameters
may vary over time and depend on sensor features. Input marginals alone cannot
specify a correlated trace distribution. Categorical exclusive labels violate
this product law unless represented by a different observation model.

The public [compiler](../../src/monitors/rulerunner/probabilistic_dependencies.py)
admits three constructions and explicitly rejects the rest:

1. `F beta` / `G beta`, beta using Boolean operators, Strong/Weak Next and
   constants, with each nonconstant atom occurring once. The earlier
   [read-once compiler](../../src/monitors/rulerunner/probabilistic.py) retains
   this narrower API and rejection policy.
2. `F beta` / `G beta` with exactly two occurrences of one atom, at offsets
   0 and k>=1, and syntactic horizon k. Boolean operators and X/WX remain
   supported, including different negation/boundary placements.
3. Boolean NOT/AND/OR/IMPLIES compositions of admitted clauses, with disjoint
   atom scopes at every binary composition. Negation does not require a second
   scope. General shared-atom conjunctions are rejected.

This is an arithmetic extension derived from the bounded-event organization.
It does not change published RuleRunner/CILP weights or soften sign activation.
The second construction adds chain messages to handle event dependencies;
those messages are not the old one-register truth-state representation.
Correctness of crisp RuleRunner repairs does not by itself prove this extension.

## Disjoint event supports

In a read-once event, atom a has a fixed Next offset d[a]. Instance t uses
Z[a,t+d[a]] if present. Different starts cannot share that variable; different
leaves use different atoms. Truncated X/WX subexpressions become constants.
All instance supports are therefore disjoint, including finite tails.

Let e[t] be the exact finite-window event marginal. Boolean conjunction uses
products, disjunction uses x+y-xy, negation uses 1-x and implication uses
1-x(1-y), since sibling supports are disjoint. Independence across instances
then gives

```
P(F beta at END) = 1 - product_t (1-e[t])
P(G beta at END) = product_t e[t].
```

Only mature windows enter the live accumulator. A buffer of at most H cells
resolves future offsets. Stop-now readout evaluates the remaining tails with
actual finite semantics without mutating the stream. Empty traces give F=0
and G=1, including constant events.

## Overlapping events: residue-chain messages

The two-occurrence class links Z[t] with Z[t+k]. Its dependency graph is k
disjoint chains, one per time residue modulo k. Event instances on the same
chain are dependent. The input variables themselves still obey the product law.

For G let A(x,y) be the mature event truth table; for F let A(x,y) be its
complement. Define an unnormalized two-component message on each chain:

```
q[x] = P(all mature edges of this chain obey A, last bit = x).
```

The first variable initializes q=(1-p,p). When a new variable with parameter p
extends its chain:

```
q'[0] = (q[0]*A(0,0) + q[1]*A(1,0)) * (1-p)
q'[1] = (q[0]*A(0,1) + q[1]*A(1,1)) * p.
```

This follows by conditioning on the previous bit and summing two disjoint
assignments; the new bit is independent of the past. Chain independence makes
the mature allowed mass `product_j sum_x q_j[x]`.

At a length-n END, each active chain has exactly one not-yet-mature event,
starting at its last observed variable. Its available suffix length r is in
1..k. The compiler evaluates beta on that actual finite suffix and records
allowed mask T[r,x]. The final allowed mass is

```
product_j sum_x q_j[x]*T[r_j,x].
```

Return that mass for G and its complement for F. No event beginning before
the last variable is left unhandled: every earlier chain edge is mature.
Evaluating the syntax at END is necessary: `!(X a)` and `X(!a)` differ at
the last cell, as do mixed Strong/Weak Next paths.

There are at most 2k message scalars per batch member. Updating the one active
chain takes constant arithmetic after compilation; the full readout/product
costs O(k). This is standard sum-product inference on a particularly simple
dependency graph. The contribution claimed here is a scoped RuleRunner-derived
interface with proved admission and verified finite boundaries, not invention
of chain inference or a separation from probabilistic circuits.

At three fair independent cells, `F(a & X a)` has probability 3/8; independently
combining its two witness marginals gives the incorrect 7/16. Temporal input
correlation is a different issue and is not solved by witness-dependency tracking.

## Disjoint contract composition

Disjoint atom scopes imply disjoint variable supports over the entire trace.
Consequently exact clause scores combine by the same independent Boolean
probability identities. Reusing an atom in separate clauses is rejected.

Let s_i and v_i be clause lower bounds on permanent satisfaction and violation.
Each bound is the probability of a witnessed event sufficient for permanence.
Independence between clause supports licenses the following conservative bounds:

| Composition | Satisfaction lower bound | Violation lower bound |
|---|---|---|
| NOT left | v1 | s1 |
| left AND right | s1*s2 | v1+v2-v1*v2 |
| left OR right | s1+s2-s1*s2 | v1*v2 |
| left IMPLIES right | v1+s2-v1*s2 | s1*v2 |

The bounds can be late. The compiler does not promise canonical earliest
three-valued masses, even when the binary stop-now marginal is exact.

## Confidence, risk and alarms

Stop-now acceptance is P(the observed prefix satisfies the formula if it ends
now). It is not a forecast of an unobserved continuation. Confidence for a
binary prediction is max(s,1-s); under the correct conditional input model,
its conditional error is min(s,1-s). Selecting traces by this confidence
preserves the model-based conditional interpretation.

For F, mature witness probability lower-bounds permanent satisfaction. For G,
one minus mature allowed mass lower-bounds permanent violation. The remaining
mass 1-s_lower-v_lower upper-bounds undecided mass. Canonical sink/trap mass
enumeration verifies the bound direction separately from END acceptance tests.

An alarm triggered when violation bound v>=tau has conditional probability of
a false permanent-violation declaration at most 1-tau under the correct input
model. A first crossing chosen using observed probabilities retains this
interpretation by conditioning on the observed alarm prefix. This is not a
distribution-free guarantee over repeated tests, future behavior, deployments,
or miscalibrated/correlated observations. Latent truth does not choose the
alarm time in the experiment.

For a terminal binary violation decision with probability v, false-alarm cost
C_FA and missed-violation cost C_M, the Bayes rule alarms when
`v >= C_FA/(C_FA+C_M)`. That statement uses the exact terminal marginal, not a
conservative online bound; the two experiments have different targets.

## Upstream gradients and memory

For a fixed admitted specification, the marginal is a multilinear polynomial
in the Bernoulli inputs, evaluated by differentiable arithmetic. Setting
p=f_theta(x) allows the ordinary chain rule to train a perceptor from sequence
labels via binary cross entropy. This does not learn or repair the formula.
Empty/constant scores retain a zero gradient connection to the inputs.

Exact backends implementing the same marginal and loss should give the same
input gradients and matched optimization. Predictive superiority of one such
backend would need an additional cause; it is not implied by its representation.
Sequence supervision need not uniquely identify atomic semantics, and learned
perceptors need not be calibrated. Synthetic event-label evaluation is a
diagnostic, not training supervision or a general identifiability theorem.

Under `torch.no_grad()`, live forward tensor storage is bounded independently
of trace length. Stored cells are copied so views into a large trace do not
retain its backing storage. Chain messages are newly allocated arithmetic
outputs. Ordinary full-trace autograd retains past computations and grows with
length. Checkpointing/truncation/recomputation are separate future choices.
Memory measurements separate live state, input backing storage and distinct
saved autograd backing storage; none is a claim about whole-process peak RAM.
Floating-point saturation/underflow remains possible on very long traces.

## Relation to circuits and existing systems

Exact marginal inference and perceptor training already exist in
[NeSyA](https://www.ijcai.org/proceedings/2025/0662.pdf). Its knowledge-compiled
guards accompany explicit automaton-state flow. Our local finite-trace ROBDD
is a correctness/factorization control; it compiles a whole fixed-length
acceptance function. It does not execute the NeSyA implementation.

[Probabilistic circuits](https://yoojungchoi.github.io/files/ProbCirc20.pdf)
provide tractable sum/product representations under appropriate structural
conditions. These factorization principles also explain the extension's
compactness. Unrolling the recurrence gives an arithmetic computation graph;
being presented as a RuleRunner-derived recurrent monitor does not exclude
circuit interpretations. Neither probability/gradient capabilities nor compact
factorization are exclusively neural. Broad circuit-efficiency claims would
require an established compiler and fair experiments; they are outside this Q3.
