# Thesis narrative and allocation of the NeSy work

Author-approved organization recorded 2026-10-04. This is a proposed connection,
not a generic compilation theorem or an implemented Golog/RuleRunner integration.

## Shared question

How can symbolic specifications of sequential behavior support synthesis,
neural learning and execution monitoring?

Golog programs and action theories provide high-level task semantics. The
author's symbolic work uses finite behavioral/game representations for FOND
planning and adversarial synthesis. A later neural-execution line can reuse
suitable compiled representations for differentiable generation and control.
Associated LTLf execution contracts give RuleRunner a direct monitoring role.

```mermaid
flowchart TD
    G["Golog tasks and action theories"] --> B["Finite behavioral / game representations"]
    B --> S["Symbolic planning and synthesis"]
    B --> N["Neural generation and control"]
    G -->|associated requirements| C["Temporal execution contracts"]
    C --> R["RuleRunner-derived monitoring"]
    S -->|execution traces| R
    N -->|execution traces| R
```

The neural and contract arrows describe proposed integration. They do not
assert a generic automatic Golog-to-LTLf transformation.

## Current RuleRunner paper

Ask which RuleRunner constructions preserve temporal semantics, what state
repairs require, and what probabilistic learning interface the repaired event
organization supports. Include the original limitation, certified admission,
bounded/progression repairs and scoped Q3 capabilities. DeepDFA, sparse flow
and weighted counting are comparison controls. Using them as baselines does
not consume a later automata/Golog contribution.

No Golog-specific experiment or compilation theorem is required here. A short
motivation about checking temporal requirements of symbolic or learned systems
is enough. Do not claim the thesis connection as an evaluated paper result.
The current LaTeX includes the scoped Q3 section and its appendix. The thesis
allocation remains conceptual; it does not add a Golog experiment to this paper.

## Companion Golog / differentiable-execution line

Reserve Golog compilation and action-theory semantics, autoregressive BPM,
RL/control, richer guard representations and scan optimization for this line.
Allocate papers by research question/results, not exclusive algorithm ownership.

Feeding an existing automaton to a differentiable engine is a coherent thesis
bridge but may be a modest standalone contribution. Stronger candidate questions
concern semantic preservation, sparse supervision, task generalization and
constrained closed-loop execution. Their novelty remains to be established.

Preserve the distinction between a trace recognizer and a game arena: choice
ownership, environmental nondeterminism, observability and strategy guarantees
cannot be discarded by tensorization. General first-order Golog need not yield
a finite representation. State the author's fragment/abstraction assumptions.
Action/fluent dependencies do not automatically satisfy independent Bernoulli
monitoring semantics.

## Thesis integration

RuleRunner can monitor associated LTLf requirements and, within its proved
probabilistic fragment, supply temporal supervision. This connects it directly
to verified/learned sequential behavior. It does not establish monitoring of
arbitrary full Golog-program semantics.

An integration chapter can explain shared execution semantics, representation
choices, synthesis versus monitoring, and fixed contracts versus learned
perception/control. Separate completed results, proposed connections and future
experiments. The thesis can make the conceptual connection while the companion
paper develops its empirical contribution; two additional completed papers are
not a prerequisite to writing that chapter.
