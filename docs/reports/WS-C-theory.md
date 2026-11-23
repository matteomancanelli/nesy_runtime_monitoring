# WS-C theory report

21 November 2026

| Roadmap item | Verdict |
| --- | --- |
| T1, root union | Proved for separately initialized, root-local residuals. The identity holds at each prefix and for the compiled vocabulary when each component uses the same alphabet. Global normalization can change the structural keys. |
| T1, size | Proved an additive bound on local circuit size and an `O(n)` bound for uniformly bounded per-constraint compilations, including the pilot's fixed Declare templates. The pilot's padded tensor entries and its nonzero counter, which includes biases, can both grow quadratically. |
| T1, stop now | Exact on every crisp prefix, including length one. The empty-prefix case follows from `holds_empty`. |
| T2, permanent satisfaction | Exact when each active root is classified over the same set of continuations as the conjunction. This applies to single-event input alphabets. |
| T2, permanent violation | Sound and incomplete. After one event, `X true` and `WX false` emit `F true` and `G false`. Both roots have a model, and their languages are disjoint. Two active roots are minimal. |

[Roadmap](../../ROADMAP.md) · [Proofs](../theory/root_factorization.md)

## Code audit

- The pilot's `build_root_local` normalizes each constraint separately
  and interns roots by key. It enumerates unrestricted local valuations.
  Its `run_root` feeds one-hot events and checks the network's stop-now
  bit against per-constraint lazy progression. Its aggregate label head
  has empty sink and trap sets. The separate `run_agg` worker counts
  reachable sets under the one-hot alphabet.
  [Pilot workers](../../experiments/declare_pilot/measure.py)
- The structured compiler normalizes the input formula before splitting,
  then advances roots locally and derives exact permanent labels from
  aggregate reachability over Boolean valuations. The eager and flat
  paths use globally normalized residuals. The lazy engine's literal
  tests can detect permanent verdicts later than exact reachability.
  [Structured monitor](../../src/monitors/progression/structured.py) · [Eager monitor](../../src/monitors/progression/eager.py) · [Flat monitor](../../src/monitors/progression/flat.py) · [Lazy engine](../../src/monitors/progression/engine.py)

## Evidence and checks

- The frozen results cover 41 mined models, with the two large root
  builds taken from `run1_big`. There were 0 mismatches on 92,177
  prefix comparisons against per-constraint progression and 0 on
  32,825 comparisons against ltlf2dfa/MONA. Lydia built all 41 models.
  The largest root build had 495 roots, 928 closure nodes, 5,804,317
  dense tensor entries and 1,127,732 nonzero entries. These are
  measurements of the stop-now construction.
  [Frozen pilot results](../../results/declare_pilot/) · [Evidence summary](../EVIDENCE.md)
- The two largest models both exceeded 300,000 reachable aggregate
  root sets under one-hot events before the pilot's cap ended the search.
  [372-constraint aggregate run](../../results/declare_pilot/run1_big/m16_p0_n372.agg.json) · [484-constraint aggregate run](../../results/declare_pilot/run1_big/m16_p1_n484.agg.json)
- Across 31 compilations covering all 17 Declare templates and both
  activity orders for binary templates, the maximum was six roots
  and two guard atoms. Rebuilding the root vocabulary for each of the
  41 frozen models gave exact key-set equality with the union of the
  individual constraints' vocabularies in all 41.
  [Template definitions](../../experiments/declare_pilot/gen_models.py) · [Model inputs](../../results/declare_pilot/models.json)
- The pilot network checked the minimal counterexample and
  `[G !(a & b), F (a & X b)]` on all one-hot traces of lengths one
  through four over two activities. All 196 prefix bits agreed with the
  lazy reference and the expected verdicts.
  [Pilot worker](../../experiments/declare_pilot/measure.py)
- For `F aᵢ` on distinct atoms, the pilot's dense and nonzero counts
  were 232 and 116 at four constraints, 912 and 424 at eight, and
  3,616 and 1,616 at sixteen. Each reactivation module had exactly
  `2n − 1` nonzero output biases, as in the quadratic size example.
  [Counting code](../../experiments/declare_pilot/measure.py) · [Weight allocation](../../src/monitors/rulerunner/cilp.py)
- Three regression tests cover the factorized successor union versus
  whole-residual normalization, the one-event permanence counterexample,
  and the validity change between one-hot and unrestricted alphabets.
  [Regression tests](../../tests/test_root_factorization.py)
- The full test suite reported 1,086 passed, 31 skipped and six expected
  failures. The documentation link check passed and the RQ1
  characterization artifact was current.
  [Link check](../../scripts/check_documentation_links.py) · [RQ1 check](../../experiments/rq1_semantic_characterization.py)
