# Contribution positioning and scientific review

2026-10-04. A suggested argument for the later conference rewrite, not a
verified claim of field-wide novelty or a prediction of acceptance.

## Recommended research question

When does formula-indexed temporal compilation preserve the information
needed for correct monitoring, and which repairs retain compact inference?

Suggested central statement:

> We establish semantic limits and repair tradeoffs of RuleRunner's
> formula-indexed compilation, then recover compact exact probabilistic
> monitoring on an explicitly admitted class.

RuleRunner is the concrete architecture and the subject of the repairs.
The broader AI relevance is trustworthy temporal reasoning layers for
uncertain or learned behavior: temporal alignment matters before tensorization
or learning. Generalizing the specific obstruction to every formula-based or
neural monitor would exceed the current results.

## Three contribution claims to assess

| Claim | Specific evidence | Scope / prior-art boundary |
|---|---|---|
| Identify and characterize temporal-instance information loss in the published shared-register construction | Counterexample, carried-state/network replay, safe fragment, exact certification and shortest witnesses | Verify correspondence with the published rules and semantics; this is not a lower bound on all fixed-size formula monitors |
| Give two semantically justified repairs with explicit representation and decision costs | Bounded-event and progression constructions/proofs; final language, prefix soundness and exact decision timing; factored symbolic and CPU controls | Progression, sliding windows and language-equivalence checking are established tools; the proposed contribution is their architecture-specific construction, guarantees and tradeoffs |
| Extend the repaired event organization to exact, differentiable, bounded-state probabilistic interfaces for specified dependencies | Product input law, support admission, residue-chain messages and disjoint-clause composition; confidence, perceptor and retention evidence | Sum-product inference is established; probabilities and gradients are shared with NeSyA/DeepDFA/circuits. Ordinary full-trace autograd is not bounded-memory |

The experiments support these claims, rather than becoming a fourth disconnected
contribution. The [contract extension](../q3/Q3_CONTRACT_EXTENSION.md) broadens
the perceptor demonstration and reports cases where trace prediction does not
recover the intended atom meanings. Specification adaptation remains later work.
The subsequent [official NeSyA comparison](../q3/Q3_NESYA_COMPARISON.md)
confirms matched inference/learning and broader NeSyA logical scope. Its
controlled CPU measurements support a compact admitted-recurrence regime,
with a strong sparse automaton control preventing dense implementation
overhead from becoming a method-wide claim.

## Why RuleRunner remains in this paper

The architecture-specific defect, repair and cost analysis already justify
RuleRunner as the object of study. The positive contribution should explain
when keeping formula/event structure is useful, under explicit assumptions.
The probability module is a separate arithmetic extension of that organization;
the paper must show the derivation and distinguish it from the published CILP
network. A generic independent two-state chain should not be renamed an
unprecedented neural inference algorithm.

Compactness is demonstrated against explicit-state representations. It is
shared with other factorizations; favorable circuit controls are already compact.
The new study does not support an accuracy advantage among exact backends with
the same objective. Broad GPU or circuit superiority is not part of the claim.

Reserve Golog/differentiable execution, generation/control and automata
engineering for the companion line. Baseline use does not consume those
contributions. The [thesis allocation](../thesis/THESIS_RESEARCH_NARRATIVE.md)
provides a direct associated-contract monitoring role without claiming a
generic Golog-to-LTLf compilation result.

## What an independent scientific review means

A colleague or coauthor reads the core argument as a skeptical reviewer.
This is ordinary research feedback, not another experiment, a required external
certification, or a prerequisite imposed by an approval policy. Useful questions:

1. Does the witness faithfully execute the original published rules, including
   syntax sharing, scheduling and finite-trace boundaries, or only our port?
2. Do the repair and arithmetic proofs cover every formula in their stated
   class? Are exact END values, sound permanent bounds and earliest decisions
   kept distinct? Are input independence and witness dependence separate?
3. Which claims are new relative to progression, bounded temporal monitoring,
   weighted counting and differentiable automata? Could the same theorem be
   obtained by a straightforward existing construction?
4. Does the paper establish a useful scientific lesson beyond reproducing and
   correcting an older framework? Do the observed storage/learning results
   support that lesson without depending on weak controls or selected seeds?

Provide the original publication, counterexample/replay, the key proofs and
the empirical summaries. They need not audit every line of code. Another pass
by the implementing assistant is useful checking but not fully independent
judgment. No colleague has been contacted or review conducted as part of this
experiment extension.

## Prior-art anchors verified for this discussion

- [NeSyA, IJCAI 2025](https://www.ijcai.org/proceedings/2025/662): probabilistic
  automata reasoning and end-to-end learning from subsymbolic sequences are
  existing capabilities. These alone cannot carry the novelty argument.
- [DeepDFA, 2026 manuscript](https://arxiv.org/abs/2602.03486): temporal
  knowledge injection and subsymbolic learning are already explored. Do not
  reduce its scope to the local crisp baseline implementation.
- [Bacchus and Kabanza, temporally extended goals](https://www.cs.toronto.edu/~fbacchus/Papers/BKAMAI98.pdf)
  and [Gabaldon, KR 2004](https://cdn.aaai.org/KR/2004/KR04-066.pdf): progression
  predates this project and already connects temporal requirements to planning.
- [Thati and Roşu, bounded metric temporal monitoring](https://doi.org/10.1016/j.entcs.2004.01.029):
  efficient monitoring without storing full traces is an established research
  problem. Different logic/semantics; this is a prior-art anchor, not a matched
  implementation or a proof that the present architecture-specific claims
  are already known.

These checks identify obvious non-novel ingredients. They are not an exhaustive
novelty audit. The proposed synthesis remains a hypothesis to defend precisely.
