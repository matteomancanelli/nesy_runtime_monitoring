# Documentation: start here

Updated 2026-10-05. Repository prose is a working hypothesis, not established
truth. User decisions supersede inherited plans; assess scientific claims
against proofs, code, tests and versioned evidence.

## Current work and navigation

| Area | Start with | Role |
|---|---|---|
| Q3 capabilities | [Consolidated results](q3/Q3_CAPABILITIES.md), [semantics](q3/Q3_CAPABILITY_SEMANTICS.md), [completed plan](q3/Q3_PROBABILISTIC_PLAN.md) | Confidence/alarms, perceptor gradients and compact streaming; synthetic CPU scope |
| Official NeSyA comparison | [Completed matched study](q3/Q3_NESYA_COMPARISON.md), [dependency setup](../third_party/README.md) | Official pinned source, semantic coverage, confidence/learning parity and controlled CPU costs |
| Paper draft / CPU results | [Crisp CPU integration](paper/PAPER_FOLLOWUP.md), [Q1 follow-up](paper/Q1_FOLLOWUP.md) | Dated crisp evidence; the draft now also includes scoped Q3 |
| RuleRunner semantics | [Implementation handoff](rulerunner/rulerunner_status.md) | Original encoding, bounded and progression repairs; dated technical claims |
| Experiments and protocols | [Evaluation design](experiments/EXPERIMENTAL_EVALUATION_PLAN.md) | Inherited RQ1--RQ5 protocol with current scope override |
| Automata baseline | [DeepDFA handoff](automata/deepdfa_status_and_future_work.md) | Local exact automaton implementation and deferred ideas |
| Thesis / paper allocation | [Golog and NeSy narrative](thesis/THESIS_RESEARCH_NARRATIVE.md) | Approved conceptual organization; proposed integration, not measured evidence |
| Companion paper | [DeepDFA work area](../deepdfa_paper/README.md), [local docs](../deepdfa_paper/docs/README.md) | Deferred representation / Golog / neural-execution line |
| Future-work fork | [Historical fork](../artur_future_work/README.md), [local docs](../artur_future_work/docs/README.md) | Preserve earlier uncertainty/adaptation ideas and artifacts |
| History | [Archive index](archive/README.md), [older quarantine](../to_delete/) | Superseded plans and material retained for restoration |

Q3 from the discussion means capabilities. `RQ3_STRUCTURAL_SCALING.md` and
older RQ3 drivers mean crisp structural scaling, a different research question.

## Detailed reading routes

- **Understand the RuleRunner defect:**
  [shared temporal-instance limitation](rulerunner/nested_temporal_limitation.md),
  [bounded-event construction](rulerunner/bounded_event_rulerunner.md),
  [progression analysis](rulerunner/rulerunner_progression_analysis.md).
- **Inspect crisp evidence:**
  [RQ1 semantics](experiments/RQ1_SEMANTIC_CHARACTERIZATION.md),
  [RQ2 correctness costs](experiments/RQ2_COST_OF_CORRECTNESS.md),
  [RQ3 structure](experiments/RQ3_STRUCTURAL_SCALING.md),
  [RQ4 cross-architecture](experiments/RQ4_CROSS_ARCHITECTURE.md),
  [instrumentation](experiments/E2_INSTRUMENTATION.md).
- **Follow capability evidence:**
  [initial pilot](q3/Q3_PROBABILISTIC_RESULTS.md),
  [sparse/circuit checkpoint](q3/Q3_BASELINE_RESULTS.md), then
  [consolidated capabilities](q3/Q3_CAPABILITIES.md). Earlier results are evidence
  checkpoints, not active checklists.
- **Prepare appendix material:** [appendix candidates](paper/appendix_ideas.md).
- **Review the latest experiment extension:**
  [sensor-contract study](q3/Q3_CONTRACT_EXTENSION.md), including repeated
  events, composed requirements, length/delay variation and learning failures.
- **Prepare the later conference argument:**
  [contribution positioning and independent review](paper/CONTRIBUTION_POSITIONING.md).

## Maintenance rules

Keep one active scope document per research line. Label dates and distinguish
plans, hypotheses and experiment records. Archive obsolete instructions while
preserving useful theories/failed attempts and raw source/result provenance.
Companion/fork docs stay beside their independent implementations, with these
central links; do not merge their incompatible code/evidence silently.

`CHATGPT.md` is a chronological audit and `CLAUDE.md` is inherited agent
guidance. Their older scope statements must not override the current capability
plan or the user's latest instructions.
