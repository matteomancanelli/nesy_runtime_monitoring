# Project guidance and navigation

Updated 2026-10-05. Start with [the documentation index](docs/README.md).
Repository prose is a working hypothesis; verify claims against proofs, code,
tests and versioned evidence. The author's current instructions supersede
inherited scope decisions.

## Current paper and completed work

The RuleRunner paper asks which constructions preserve finite-trace semantics,
what the repairs cost, and which probabilistic interfaces the repaired event
organization supports. Original RuleRunner, bounded-event and progression
repairs remain the core. Symbolic DFA and local exact automata representations
are references; measured CPU steady-state speed favors symbolic DFA.

- [Crisp CPU integration](docs/paper/PAPER_FOLLOWUP.md) and
  [Q1 follow-up](docs/paper/Q1_FOLLOWUP.md) are completed evidence checkpoints.
- [Q3 capabilities](docs/q3/Q3_CAPABILITIES.md) are completed within their scoped
  synthetic CPU model: confidence/alarms, upstream perceptor gradients and
  compact streaming. [Semantics](docs/q3/Q3_CAPABILITY_SEMANTICS.md) state the
  support and input-law assumptions. The draft includes this section/appendix.
- [Official NeSyA](docs/q3/Q3_NESYA_COMPARISON.md): pinned clean submodule,
  completed matched semantics, confidence, learning and CPU comparison.
  This does not reproduce its entire original training suite. GPU and real-data
  perception remain unmeasured; no field-wide superiority claim is supported.
- [Focused contract extension](docs/q3/Q3_CONTRACT_EXTENSION.md): four families,
  16 delay/length cells, 100 fits, exact audits and negative grounding outcomes.
  Evidence is complete and summarized with NeSyA in the draft; the author
  deferred the broader conference rewrite.
  [Contribution positioning](docs/paper/CONTRIBUTION_POSITIONING.md) is advice,
  not an exhaustive novelty audit or a completed independent scientific review.
- Specification repair, learned rule weights and register explanations remain
  deferred. [Thesis allocation](docs/thesis/THESIS_RESEARCH_NARRATIVE.md)
  reserves Golog/DeepDFA generation/control and representation engineering for
  the companion line. The thesis bridge is conceptual, not an integration result.

## Technical references

- [RuleRunner handoff](docs/rulerunner/rulerunner_status.md),
  [bounded-event construction](docs/rulerunner/bounded_event_rulerunner.md),
  [progression analysis](docs/rulerunner/rulerunner_progression_analysis.md),
  [shared-register limitation](docs/rulerunner/nested_temporal_limitation.md).
- [Automata handoff](docs/automata/deepdfa_status_and_future_work.md).
- [Crisp protocol/history](docs/experiments/EXPERIMENTAL_EVALUATION_PLAN.md).
  RQ3 there means structural scaling, distinct from the discussion's Q3.
- [Companion docs](deepdfa_paper/docs/README.md) and
  [historical fork docs](artur_future_work/docs/README.md) retain independent
  source trees and provenance. Do not mix their code/results with the parent.
- [Previous detailed agent guidance](docs/archive/plans/agent_guidance_before_capabilities.md)
  preserves old implementation walkthroughs and hypotheses. Its scope
  restrictions, TODOs and test counts are historical.

## Claim and artifact discipline

The original shared-register defect is an instance-alignment obstruction, not
an impossibility theorem for all bounded syntax-indexed neural state. Progression
raw residual counts need not equal minimal language classes. Certification,
construction, final-only batching and streaming label costs are distinct.

Published sign-activated CILP is exact on admitted crisp inputs and does not
supply useful ordinary gradients. The arithmetic extension is separately
proved; it requires independent Bernoulli atom/time inputs and certified event
supports. Witness overlap and correlated inputs are different problems.
Stop-now acceptance is not future success; conservative permanent bounds are
not always canonical earliest masses. Bounded forward state does not bound
ordinary full-trace autograd storage.

NeSyA already supplies exact guard weighted counting and perceptor gradients.
Circuits share probability factorization and compactness. The local ROBDD is a
correctness/factorization control, not a SOTA efficiency baseline. Disjoint
cubes do not guarantee polynomial guard storage; scan changes launch depth,
not asymptotic arithmetic work. No GPU claim follows from requested-CUDA rows
on a CPU host.

Preserve raw records and source ZIPs. New experiment runs use new/empty output
paths; regenerate only derived tables/figures from frozen records. Retain
useful superseded ideas under [the archive](docs/archive/README.md). For
replaced user LaTeX blocks, preserve the original as line comments labelled
`Your old text`. `CHATGPT.md` is the chronological audit.

## Environment and focused verification

Use Python 3.11 in the `nesy-monitoring` environment from `environment.yml`;
MONA is needed for exact automaton compilation. Start commands from the parent
root. Companion/fork environments are independent.

```bash
python scripts/check_documentation_links.py
python scripts/summarize_q3_capabilities.py --check
python experiments/rq1_semantic_characterization.py --check
python scripts/validate_paper_cpu_results.py
python -m pytest -q tests/test_probabilistic_dependencies.py tests/test_q3_capabilities.py
```

These are checks, not instructions to rerun timing/training grids. Consult the
linked reports for measured environments, complete reproduction and limitations.
Venue, final title and publication order remain author decisions.
