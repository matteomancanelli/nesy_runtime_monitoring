# Evidence summary

Numbers behind the [roadmap](../ROADMAP.md) claims. Each entry is marked:
- **[E]**: frozen evidence or a proof.
- **[P]**: a pilot, measured once, not yet a protocol.

The hardware for the [E] timings was an Intel i7-12700H CPU with one thread.
There are no GPU claims.

## C1: the original RuleRunner defect [E]

- **The defect.** The shared register of the original construction cannot keep
  separate instances of nested temporal subformulas apart. This is an
  instance-alignment obstruction, not an impossibility theorem. See
  [nested_temporal_limitation](theory/nested_temporal_limitation.md).
- **Exact characterization.** Exact final-language products cover 17 formulas
  and four monitor variants: original, bounded-default, bounded-exact-online
  and progression. Raw data: [results/rq1](../results/rq1/). Check the artifact
  with `python experiments/rq1_semantic_characterization.py --check`.
- **Corpus.** It has 63 generated workflow specifications and one published
  university-admission excerpt. Original RuleRunner is refuted on:
  - 44/64 formulas with arbitrary proposition sets;
  - 43/64 with single-event observations.

  The published excerpt fails on `[pay, pre]`. Bounded admission accepts 36 of
  the 64. Progression is correct on all of them. Raw data:
  [results/q1_followup](../results/q1_followup/) (`corpus*.csv`).

## C2: the repairs and their costs [E]

- **Specifications.**
  [Bounded-event construction](theory/bounded_event_rulerunner.md) and
  [progression construction](theory/rulerunner_progression_analysis.md).
- **Compactness on `F(a & X^k b)` at k=12, against the DFA (4,097 states).**

  | | DFA | Bounded CILP |
  |---|---|---|
  | Storage | 4.82 MB | 117,695 B (about 41× smaller) |
  | Compilation | 8.97 s | 0.083 s |
  | Streaming per trace | 0.039 ms | 12.9 ms (about 329× slower) |

  A hand-written symbolic ring buffer needs 938 B, so compactness comes from
  factorization and is not exclusive to neural networks. Raw data:
  [results/q1_followup](../results/q1_followup/) (`compact*.csv`).
- **Crisp CPU integration (RQ2–RQ4, paper_cpu).** Symbolic DFA has the fastest
  steady-state throughput. RuleRunner variants pay for correctness through the
  repair and its decision head. Raw data is archived (see below).
- **Waiting for data.** The exact-online head versus the default "stop now"
  readout matters when observations arrive slowly. In one scenario the
  difference is 127 minutes. Raw data: `arrival*.csv` in `results/q1_followup`.

## C3: root-factored progression network [P]

Code: [experiments/declare_pilot](../experiments/declare_pilot/). Raw data:
[results/declare_pilot](../results/declare_pilot/).

**Network.** The aggregate head for permanent verdicts is dropped and only the
"stop now" output is kept.

**Specifications.** The models come from simulated workflow logs:
- 6–16 activities;
- every Declare constraint that holds on all traces is mined;
- 41 models in total, with 4–484 constraints.

**Construction, 180 s and 2.5 GB caps:**

| Tool | Models built | Notes |
|---|---|---|
| ltlf2dfa/MONA (the NeSyA and DeepDFA pipeline) | 17/41 | 8 timeouts measured. 16 models skipped after two failures in the same family |
| Lydia | 41/41 | ≤16,362 states, ≤6.3 s |
| Root network | 41/41 | ≤495 roots, ≤1.13 M nonzero weights, ≤15.3 s |

**Exactness.**
- 0 mismatches against per-constraint progression, on 92,177 prefixes.
- 0 mismatches against the MONA DFA, on 32,825 prefixes.

**Roots of a conjunction equal the union of the per-constraint roots.**
- m10_p0_n219: 222 = 222.
- m6_p1_n138: 149 = 149.
- Each Declare template has at most 6 roots.

**Aggregate root sets** (needed by the permanent-verdict head, and by exact
probabilistic belief over roots):
- 70,902 sets with 10 activities;
- more than 300,000 with 16 activities.

So existing progression RuleRunner is *worse* than the DFA on these models.

**Synthetic families.** These were run inline; script task E3.

| Family | Tools | Root network |
|---|---|---|
| n disjoint responses (minimal DFA 2ⁿ states) | MONA: 28.6 s at n=4, timeout from n=5. Lydia: 262,144 states at n=18, out of memory at n=20 (1.5 GB cap) | 2n roots, exact at n=32 |
| `G(a → X^k b)` (2^k+1 states) | Lydia: 1,048,577 states at k=20, out of memory at k=24 | k+3 roots, exact at k=32 |
| `F(a ∧ X^k b)` | — | 2^k roots: no gain |

**Cost per step.** High, because of a Python loop over modules: about 188 ms
per step at batch 240 with 235 constraints (H10).

## C4: probabilistic inputs [E] / [P]

- **Semantics and admission.** Independent Bernoulli atom/time inputs.
  Admitted:
  - read-once F/G bounded bodies;
  - one atom repeated at offsets 0 and k;
  - Boolean compositions over disjoint scopes.

  See [probabilistic_semantics](theory/probabilistic_semantics.md).
- **Comparison with official NeSyA** (pinned submodule; raw data in
  [results/q3_nesya](../results/q3_nesya/)) [E]:
  - 35 audits, maximum probability error 5.56e-16 and gradient error 3.06e-16;
  - 17/17 corpus formulas are equivalent in final language;
  - matched learning gives identical BCE, with parameters differing by at most
    2.08e-14;
  - on the persistence task, both methods ground atoms poorly (balanced
    accuracy 0.515);
  - our extension admits only 1 of the 3 upstream driving formulas, so NeSyA
    has broader scope.
- **Cost at delay k=8, L=24, batch 16, forward plus backward** [E]:

  | Method | Time | Saved autograd storage |
  |---|---|---|
  | Event stream (ours) | 2.5 ms | 0.018 MiB |
  | Official NeSyA | 51.2 s | 199.9 MiB |
  | Sparse DFA control | 18.6 ms | 9.43 MiB |

  NeSyA's cost comes from its dense implementation, not from automata as
  such. Attribute it to that.
- **Capabilities** (confidence and alarms, perceptor gradients, compact
  streaming): [results/q3_capabilities](../results/q3_capabilities/) [E].
- **Fuzzy versus exact** [P]. Script:
  [experiments/fuzzy_vs_exact.py](../experiments/fuzzy_vs_exact.py).
  Inputs are independent and random; the fuzzy side is ∂LTLf's product
  semantics.
  - `F a` matches the probability (error about 1e-14).
  - `G(a → F b)` reaches an error of 0.33 at L=8. At p=0.5 the fuzzy value is
    0.579 against an exact 0.667.

## Archived material

The 2026-11-21 cleanup removed the following from the working tree. Every item
is at commit `831de90`; restore one with `git checkout 831de90 -- <path>`.

| Path | Content |
|---|---|
| `results/rq2`, `rq2_streaming`, `rq3`, `rq4`, `paper_cpu`, `e2` | Crisp CPU timing grids and derived tables (C2) |
| `results/q3_contracts`, `q3_probabilistic_*`, `nesya_*`, `*_attempts` | Contract study (16 cells, 100 fits), pilots, sparse/circuit controls, NeSyA corpus/dtype runs |
| `experiments/*.py` (except rq1), `scripts/*` (except two) | Drivers and table/figure generators for the above |
| `docs/paper`, `docs/q3`, `docs/experiments`, `docs/rulerunner/rulerunner_status.md`, `docs/automata`, `docs/thesis`, `docs/archive` | Detailed reports and plans, including `Q3_NESYA_COMPARISON.md`, `Q3_CONTRACT_EXTENSION.md`, `PAPER_FOLLOWUP.md`, `Q1_FOLLOWUP.md` |
| `CHATGPT.md`, `REVIEW_codex_changes_2026-10-07.md`, `demo/demo_output` | Chronological audit, review notes, generated figures |
| `tests/test_rq4_cross_architecture.py` | Test of a removed driver |
