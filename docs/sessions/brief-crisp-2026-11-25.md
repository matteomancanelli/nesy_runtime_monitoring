# Brief: crisp results (WS-A, Phases 1–2)

Dashboard, 2026-11-25. A 15-minute reading guide to
[WS-A-crisp](../reports/WS-A-crisp.md) (982 lines). The dashboard recomputed the
Phase 2 headlines from `results/crisp/p2_e3/raw/` and `p2_replay/raw/`, and
they reproduce. Phase 1 was checked on 2026-11-23/24.

## 1. What the paper's crisp section can keep, lose and gain

| Current claim in `5_crisp.tex` | Now | Why |
|---|---|---|
| Symbolic DFA is fastest in every mode and batch size | **Keep, broader:** 42/42 cells, all 7 formulas | — |
| Progression is the fastest RuleRunner construction | **Keep** | 0 violations |
| Repair costs, streaming table, decision delay, semantic validation | **Keep**, new numbers within ~10% | Observation counts, storage and delay values equal the archive exactly |
| Break-even 191 / 1,691 traces (b=128), ~7 / 13 (b=1) | **Drop** | Against Spot the DFA is cheapest at every K. The old break-evens came from MONA's 114 ms construction (Spot: 13–21 ms) |
| Only DFA and progression on the Pareto front | **Reword**: DFA dominates latency (56× faster than P at b=128); construction and memory tied within noise | — |
| Compactness at k=12: 40.9× storage, 107.5× construction, 329.5× latency | **Rewrite** | Against a plain int32 table, B is *larger* from k=11 (1.79× at k=12) and builds faster only from k=12 (full DFA build) or k=14 (Spot alone). Latency gap is larger (2,466× at b=1). The old ratios came from the Python DFA object and MONA |
| DeepDFA 16.8 MB at k=10 | **Keep** (released code) | Reproduced |

**New material.**

1. **Real log, BPIC 2017** (31,509 cases, 478-constraint model).
   - Only Spot (24 states, 87 ms), released DeepDFA (115 ms) and the root
     network (8.2 s) build the whole model. O, B and P hit their caps.
   - Monitoring the full log takes 0.2 s with the DFA, 1.8 s with DeepDFA
     (b=128) and **2 h 15 min** with the root network.
   - The root network has 0 mismatches over 1.2 M prefixes. 45.5% of cases
     are rejected, all of them before their last event (median at 30% of the
     case), so anticipation matters. No case is ever permanently satisfied.
2. **Real-data counterpart of the defect (C1), the strongest new result for
   the paper.** Per constraint on BPIC 2017:
   - the original RuleRunner, where not admitted, is wrong on real cases
     for **184 of 230** constraints, 163 of them on final verdicts (e.g.
     Chain Precedence wrong on all 31,509 cases; Response wrong on 147);
   - every admitted construction agrees with Spot everywhere (O 248, B 376,
     B+ 376, P 478 constraints).
3. **Synthetic DFA-wall families (C3).**
   - Under a 2.5 GB cap, Spot fails at k=22 on `G(a → X^k b)` and
     `F(a ∧ X^k b)`, and at n=12 on n disjoint responses (Spot's own
     `bad_alloc` / BDD out of memory).
   - The root network builds and is exact past the wall on `G(a → X^k b)`
     (k ≤ 24, 0.04 s) and on n disjoint responses (n ≤ 32, 0.5 s).
   - It fails on `F(a ∧ X^k b)` from k=12 (2^k roots), the expected
     negative case.
4. **Independent replay closes REVIEW E2.** Spot tables replayed against
   the frozen root bits on 96 runs (41 pilot, 55 PM): 0 mismatches over
   234,140 prefixes. 13 of the 15 G-wrapped PM models have an empty
   language, so they test nothing non-trivial.

## 2. Where the report's wording goes further than the data

1. **"The root network wins end to end at every K up to 1,000"** (just below
   the wall). That holds only when the DFA's construction includes our
   pure-Python HOA parser:
   - on n=10 responses, 301 of 310 s is our parser, and Spot alone takes
     31.8 s;
   - on k=21, Spot alone takes 24.2 s of 84.7 s.

   With Spot's own time, the DFA is cheaper at **b=1, K=1000**
   (24.2 vs 53.3 s; 31.8 vs 69.2 s). The break-even is about 450 traces.
   At **b=128** the root network stays cheaper up to roughly 4×10⁴ traces.
   Phase 1 reported both construction definitions; Phase 2's table should
   too. The DFA's K-dependence in that table (329 → 407 s) is construction
   noise (328–489 s across runs), not monitoring (< 0.01 s).
2. **"Past the wall" depends on the cap.** Spot's memory doubles per unit of
   k (1.7 GB at k=21), so on Winkler et al.'s 32 GB host it would reach about
   k=25. The root network was tested only to k=24 on `G(a → X^k b)`, so the
   separation is not shown beyond a 32 GB Spot. The claim that survives any
   cap is the growth rate: linear roots vs doubling states. Extending the
   root runs to k=32 costs seconds (the pilot was exact at k=32).
3. **The real-log admission check runs through MONA** (decision D-c), which
   cannot certify the whole conjunction in 25 min. Say "not certified",
   never "not admitted".

## 3. Decisions for you (after reading)

1. **Combined-cost framing:** report both DFA construction definitions
   (full, and Spot alone) in Phase 2, as in Phase 1. Recommended, derived
   from existing rows, no rerun.
2. **Extend the root network on `G(a → X^k b)` to k=32**, and run one Spot
   point at n=11 to place the responses wall. Both cheap; recommended.
3. **H10 (vectorizing the root network).** Without it, the real-log number
   (0.21 s/trace, 2 h for the log) stays the weak point of C3. It changes our
   implementation, so it is your call; 1–2 days.
4. **Paper text:** the writer should not touch the compactness, break-even
   and Pareto paragraphs until you have read this. The new real-log and C1
   per-constraint results need a paragraph each.

The ROADMAP/EVIDENCE merge diff of 2026-11-23 is stale: its C2 compactness
numbers and C3 wording change. I will refresh it once you confirm decisions 1
and 2, since they fix the wording.
