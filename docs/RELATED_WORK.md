# Related work and positioning

Version 2026-11-21. Facts were read from the papers where marked "read";
everything else needs checking before citing. Marco Montali co-authors T-ILR,
∂LTLf and Winkler et al., so expect his group among reviewers. Position the work
as complementary.

## 1. The map

| | Input | Verdict | Semantics | Controller | Spec learnable |
|---|---|---|---|---|---|
| Symbolic RV (DFA; Lydia/Spot) | Crisp | Prefix, anticipatory | Exact | Symbolic | No |
| Winkler et al. (ProgMon) | Crisp | Prefix, anticipatory (SAT) | Exact | Symbolic, lazy | No |
| NeSyA | Soft or perceptual | Whole trace (prefix possible by forward pass) | Exact (WMC) | Symbolic automaton | No |
| DeepDFA / Umili et al. | Soft or perceptual | Whole trace | Fuzzy or probabilistic | Neural DFA | **Yes** (DFA) |
| T-ILR | Perceptual | Whole trace, offline | Fuzzy (Zadeh/Gödel), approximate | Fixed evaluator | No |
| ∂LTLf | Perceptual | Whole trace, offline | Fuzzy (product default), approximate | Fixed evaluator | No (listed as future work) |
| **RuleRunner, repaired (ours)** | Crisp or soft | Prefix ("stop now"; permanent with head) | Exact crisp; exact soft on certified fragment | Neural, compiled | **[H] via gated modules** |

## 2. Per-paper notes

**T-ILR** (Andreoni et al., NeSy 2025, PMLR v284; read).
- Iterative local refinement over a fuzzy LTLf computation graph.
- Inputs: MNIST sequences; 20 Declare patterns with ≤2 atoms; ≤4 atoms and
  length ≤20 in the scaling grid.
- Baseline: the Umili et al. fuzzy DFA, which times out at |P|=4, L=20.
- No RuleRunner, progression or monitoring.
- Effectively superseded by ∂LTLf, where Gödel semantics collapses to 19.9%
  image accuracy at 8 classes.
- *Our line:* min/max fuzzy values are not probabilities, and there are no
  prefix verdicts.

**∂LTLf** ("Time to Reason", arXiv 2608.16443, header says *Artificial
Intelligence*; read).
- Evaluation: backward tensor recursion, no automaton, product t-norm by
  default.
- Benchmark:
  - 3 MNIST/F-MNIST streams with mutually exclusive classes;
  - conjunctions of K≤4 Declare patterns;
  - L≤200.
- Baselines: FuzzyA, NeSyA (their own d-DNNF re-implementation), T-ILR,
  GRU/Transformer.
- Accuracy is close to NeSyA's (within ±0.5 points). Per-epoch time is "one to
  nearly three orders of magnitude" lower, and NeSyA's numbers exclude
  automaton construction.
- Outputs only a whole-trace label. Perotti 2014 appears only in a footnote.
- *Our line:*
  - the product value equals the probability only on read-once formulas
    (C4/T3);
  - for prefix monitoring, the backward recursion recomputes at every step
    (C6/T4);
  - we certify exactness, they approximate without saying so;
  - **do not race them on MNIST training cost.**

**Winkler, Klassen, McIlraith, Montali** (arXiv 2609.32912; read).
- Lazy anticipatory monitoring by progression plus LTLf satisfiability checks
  (BLACK, cached), against DfaMon (Lydia or Spot).
- SC set: 4,471 pairs. PM set: about 36 Declare4Py conjunctions × 100 real
  traces = 3,637 pairs, average 7 and at most 24 propositions.
- PM results: Lydia 2,621, Spot 2,621, ProgMon 3,535, combined 3,577.
- They find DFA construction takes more than 90% of the time, and DfaMon is
  faster whenever the DFA can be built.
- They mention per-conjunct states (Bauer & Falcone 2016). Their future work is
  cross-trace caching, i.e. a lazy DFA.
- *Our line:* a fixed, batched, soft-input network with the same
  per-constraint scaling. We lose completeness of permanent violation (T2) and
  per-trace laziness.

**NeSyA** (Manginas et al., IJCAI 2025; official code pinned in `third_party/nesya`).
- Exact WMC over a symbolic automaton (ltlf2dfa/MONA + DSHARP), dense backward
  pass.
- Benchmarks: synthetic MNIST and CAVIAR event recognition.
- *Our line:*
  - an exact match on our fragment, at lower cost (attributed to their dense
    implementation);
  - broader scope on their side;
  - the construction wall is a property of the ltlf2dfa pipeline. Report Lydia
    alongside.

**DeepDFA / Umili et al.** (arXiv 2602.03486; KR 2023 grounding; Matteo is a co-author).
- Learns or uses a DFA as a recurrent network with a symbolic reading.
- *Our line:* this is the closest learnable-controller baseline for C5. The
  difference is formula-level modules with size linear in the number of
  constraints, against |Q| states (2ⁿ for n independent obligations).

**Symbolic factorization (prior art for C3):**
- Maggi et al., RV/BPM 2011: local automata per Declare constraint.
- Bauer & Falcone 2016: decentralized and per-conjunct monitoring.

C3's novelty is only the *neural, fixed-size, soft-input* realization and its
guarantees.

## 3. Learnable temporal rules (for C5)

| Work | Venue | Note |
|---|---|---|
| Neuro-Symbolic Temporal Point Processes (Yang et al.) | ICML 2024 | Differentiable rule learning on event sequences |
| Clock-logic neural networks / wCL point process (Yan et al.) | ICLR 2023 | Interpretable temporal rules learned by relaxation |
| Declare miners (Declare4Py) | — | Symbolic upper bound when true symbols are given |

Also relevant: reasoning shortcuts (Marconato et al., NeurIPS 2023), the risk
when perception and specification are learned jointly. LTL/LTLf learning from
examples (e.g. Camacho & McIlraith 2019) is a symbolic baseline family.

## 4. Benchmark candidates

This is a preliminary survey (WS-E). Few LTLf-NeSy papers appeared at ICML
2024–2026 itself.

| Benchmark | Source | Fit |
|---|---|---|
| LTLZinc generator + 10 tasks | Lorello, Manginas, Lippi, Melacci, arXiv 2507.17482 (workshop version at ANSyA 2025); used by ∂LTLf | Known-spec perception tasks; most ML-recognizable |
| ∂LTLf tasks | arXiv 2608.16443 | Direct comparison; mutually exclusive classes (H5) |
| Umili et al. MNIST sequences | DeepDFA, T-ILR | Shared with DeepDFA and T-ILR |
| NeSyA synthetic + CAVIAR | IJCAI 2025 | Real event recognition |
| Winkler PM (IEEE Task Force logs + Declare4Py) | arXiv 2609.32912 | Crisp, real, large conjunctions (H1) |
| NS-TPP event-sequence datasets | ICML 2024 | Rule learning (C5); not LTLf |

## 5. Sources

- [T-ILR, PMLR v284](https://proceedings.mlr.press/v284/andreoni25a.html) · [arXiv 2508.15943](https://arxiv.org/abs/2508.15943)
- [∂LTLf / Time to Reason, arXiv 2608.16443](https://arxiv.org/abs/2608.16443)
- [Winkler et al., arXiv 2609.32912](https://arxiv.org/abs/2609.32912)
- [NeSyA, IJCAI 2025](https://www.ijcai.org/proceedings/2025/662)
- [DeepDFA, arXiv 2602.03486](https://arxiv.org/abs/2602.03486)
- [LTLZinc, arXiv 2507.17482](https://arxiv.org/abs/2507.17482)
- [Neuro-Symbolic Temporal Point Processes, ICML 2024](https://proceedings.mlr.press/v235/yang24ag.html)
- [Weighted Clock Logic Point Process, ICLR 2023](https://mlanthology.org/iclr/2023/yan2023iclr-weighted)
- [Neurosymbolic Learning of Interpretable World Models, arXiv 2610.19955](https://arxiv.org/abs/2610.19955) (uses ∂LTLf; venue unverified)
