# Roadmap: neural runtime monitors for LTLf

Version 2026-11-21. This is the steering document for the project and for
parallel agent sessions. Revise it when a hypothesis is resolved or a decision
is taken. Record the outcome here and the numbers in
[docs/EVIDENCE.md](docs/EVIDENCE.md). Related work and positioning details are
in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

Status labels used below:
- **[E]** established: frozen evidence or proof in the repo.
- **[P]** pilot: measured once, not yet a protocol.
- **[H]** hypothesis.
- **[D]** decision pending.

## 1. One-paragraph vision

RuleRunner compiles temporal rules into a fixed neural network that monitors a
trace online. The original construction is wrong on nested temporal formulas.
We diagnose why, repair it (bounded-event and progression constructions) and
measure what the repairs cost.

The repaired, *root-factored* progression network has two key properties:
- Its local circuit for the exact crisp "stop now" verdict is linear in
  the number of constraints when each constraint has bounded compiled size.
  The pilot's padded tensors can grow quadratically.
- It is a network, so it can take soft or perceptual inputs and, Artur's
  direction, its specification can be made learnable while staying readable
  as rules.

Three neighbours each solve a different problem:
- **NeSyA:** an exact automaton combined with weighted model counting.
- **T-ILR and ∂LTLf:** offline fuzzy evaluation of whole traces.
- **Winkler et al.:** symbolic progression for anticipatory crisp monitoring.

We do not claim to beat any of them on its own task. Our contribution is a
*correct, compact, neural-native monitor* together with a precise map of when
its verdicts are exact.

## 2. Contributions and status

| ID | Contribution | Status |
|---|---|---|
| C1 | **Diagnosis.** Original RuleRunner has an instance-alignment defect (not an impossibility result). Refuted on 44/64 corpus formulas, including a published model excerpt. | [E] |
| C2 | **Repairs with proofs and costs.** Bounded-event construction: exact on an admitted fragment, compact on `F(a & X^k b)`. Progression construction: all of LTLf. Symbolic DFA remains fastest on crisp CPU throughput. | [E] |
| C3 | **Root factorization.** The factored residual of separately compiled conjuncts is the union of their active root sets at each prefix. The local circuit gives exact crisp "stop now" verdicts and has linear size when the per-constraint compilations have bounded size. The pilot's padded tensor counts can grow quadratically. The stop-now pilot builds on models where ltlf2dfa/MONA fails and on synthetic families where Lydia runs out of memory. | Theory [E], pilot measurements [P]. [Proofs](docs/theory/root_factorization.md) · [Evidence](docs/EVIDENCE.md#c3-root-factored-progression-network-e--p) |
| C4 | **Exactness map for probabilistic inputs.** The RuleRunner extension is exact on a certified fragment and matches official NeSyA to 5.6e-16, at about 20,000× lower forward-plus-backward cost at delay 8. ∂LTLf's product semantics is exact only on read-once formulas. Together these form a hierarchy: none / root-level / gate-level independence. | NeSyA part [E]; fuzzy part [P]→[H] |
| C5 | **Learnable specification (Artur).** Gated rule modules learn a conjunctive specification from labelled traces and can be read back as LTLf/Declare. This should scale with the number of constraints, where DeepDFA would need about 2ⁿ states. | [H], no evidence yet |
| C6 | **Streaming separation.** Exact probability over prefixes is finite-state (DFA belief). Product-fuzzy prefix semantics seems to need state that grows with trace length. | [H] |

What we must **not** claim:
- That factorization is exclusively neural. Lazy progression, local automata
  (Maggi et al. 2011) and per-conjunct states (Bauer & Falcone 2016) achieve it
  symbolically.
- That "the DFA does not exist". It always exists, and Lydia builds the mined
  pilot DFAs in seconds.
- Any GPU result.
- That sign-activated CILP has useful gradients.
- That the "stop now" verdict means future success.
- That fuzzy values are probabilities.

## 3. Artur's email (2026-11): how it reshapes the plan

His four points:
1. Look for benchmarks in recent ICML papers.
2. The network is a controller whose property is learnable; finite-trace
   monitoring has practical value.
3. A network controller on top of a perception network is fully neural but
   symbolically interpretable, so compare with hybrids whose controller is
   symbolic.
4. On the theory side, stay with the synthetic evaluations and the RuleRunner
   and DeepDFA comparisons.

Assessment:
- **Learnability (2) is the strongest ML hook, and it is not yet supported.**
  The July supervisor decision put adaptation out of scope. Artur now puts it
  in. This must be agreed explicitly ([D2]).
- **The learnable controller overlaps with DeepDFA.** DeepDFA (Matteo's own
  line) already learns an automaton with a symbolic reading. Our difference has
  to be the *parameterization*: formula-level modules, readable as LTLf/Declare,
  with a linear-size local circuit for constraints of bounded compiled size
  (C3). C3 connects the current paper to Artur's direction.
- **Hybrids with a known specification (3).** Controllers are fixed in all of
  them. Equal exact probabilities give equal learning: our matched NeSyA fits
  differed by 2e-14 in parameters. So, against symbolic controllers, the neural
  controller wins only on (a) construction cost and scope and (b) learnability.
  Experiments should therefore be designed as:
  - known specification: show parity, cost and scope;
  - unknown or partially known specification: compare only against learnable
    controllers.
- **Learning risks.**
  - Weakly supervised grounding can fail even with the correct specification.
    The persistence task reached atom balanced accuracy 0.515 while
    trace-level loss improved.
  - Learning the specification and the perception jointly multiplies these
    reasoning shortcuts.
  - Start with crisp symbols, then add perception with anchors (a partially
    known specification).
- **Benchmarks (1).** The preliminary survey found almost no LTLf-NeSy work at
  ICML itself. The candidates are in [RELATED_WORK §4](docs/RELATED_WORK.md#4-benchmark-candidates).
  The survey is task WS-E.

## 4. Hypotheses to test

Each row says what the result decides. Workstreams (WS) can run as parallel
sessions.

| ID | Hypothesis | Minimal test | Cost | Decides | WS |
|---|---|---|---|---|---|
| H1 | The root network builds on the *real* PM models where Lydia and Spot fail | Rebuild Winkler's PM set: IEEE Task Force logs → Declare4Py → about 36 conjunctions. Run [declare_pilot](experiments/declare_pilot/) plus Lydia, Spot and ltlf2dfa | ~1 day | Whether C3 is a practical headline or only a proposition | A |
| H2 | ∂LTLf's product semantics equals our certified exact values on the admitted fragment, and differs outside it | Product recursion (seed: [fuzzy_vs_exact.py](experiments/fuzzy_vs_exact.py)) against the exact monitor and NeSyA on the corpus with random inputs | hours | Whether C4 becomes a hierarchy section or stays a paragraph | B |
| H3 | The fuzzy error matters: alarm decisions flip at realistic thresholds | Same harness on ∂LTLf's 8 Declare templates and the mined models | hours | Whether exactness is a selling point (it helps NeSyA as much as us) | B |
| H4 | Product-fuzzy prefix semantics is not finite-state, e.g. for `G(a→F b)` | Proof in a restricted model (polynomial or multilinear updates) | 1–2 days, may fail | Whether C6 is a theorem or a cost remark | C |
| H5 | Our extension does not admit ∂LTLf's benchmark (mutually exclusive softmax classes break atom independence) | Admission check on their formulas | <1 h | Whether we run their learning benchmark | B |
| H6 | Root-independent factorization covers real specifications | Fraction of corpus and mined formulas with disjoint root supports | hours | Whether the middle level of the hierarchy matters (expected: rarely in Declare) | B |
| H7 | Gated root modules recover planted conjunctive specifications **under label noise and soft/noisy symbols** better than a symbolic Declare miner run on thresholded symbols. Read-out must be exactly symbolic. (On crisp, noise-free symbols, mining already solves the task, so the network must win where mining is brittle.) | Candidate library of Declare templates × activities; learnable gates (and delays); a relaxation such as product semantics on gates; report recovery rate as noise varies, against the miner | 2–4 days | **Gate for the ICML track** | D |
| H8 | Joint perception plus specification learning works with anchors | H7 on image sequences (LTLZinc or ∂LTLf style), with part of the specification given | 1 week | ICML strength | D |
| H9 | DeepDFA's learning degrades as n grows when the target needs 2ⁿ states; gated modules do not | n disjoint responses, n=2..12, same data budget | 2–3 days | ICML headline experiment | D |
| H10 | A vectorized root network (grouped or block-sparse matmul) reaches usable throughput | Remove the Python loop over modules; compare with batched Lydia-DFA lookup | 1–2 days | Whether we can report any timing for C3 | F |

## 5. Work items

**Theory (WS-C).** Each item should yield a short note under `docs/theory/` with
the proof and its assumptions.

| ID | Item |
|---|---|
| T1 | **Proved [E].** Root union for separately compiled constraints, additive local circuit size, linear size under bounded per-constraint compilation, and exact crisp "stop now" verdicts. [Proof](docs/theory/root_factorization.md#t1-root-union-and-size) |
| T2 | **Proved [E].** Exact individual-root labels over the shared continuation alphabet give exact permanent satisfaction and sound but incomplete permanent violation. This covers single-event traces and one-hot input alphabets. [Proof and minimal counterexample](docs/theory/root_factorization.md#t2-permanent-verdicts-from-individual-roots) |
| T3 | Product-fuzzy semantics equals the probability on read-once unrollings. Characterize the gap. Relate it to our certified fragment (H2). |
| T4 | Streaming separation (H4). |
| T5 | Exactness hierarchy: joint belief (NeSyA) ⊇ root-independent ⊇ gate-independent (fuzzy). For each level: assumptions, state size, cost. |
| T6 | If C5 proceeds: expressivity of the gated parameterization and extraction soundness (gates at 0/1 give an exact LTLf formula). |

**Empirics.** Use new output folders. Never overwrite frozen results.

| ID | Item |
|---|---|
| E1 | Winkler PM replication (H1). Report ltlf2dfa *and* Lydia/Spot. |
| E2 | Fuzzy-versus-exact harness (H2, H3, H5, H6). |
| E3 | Synthetic DFA-wall families as a proper script, replacing inline pilots: n disjoint responses, `G(a→X^k b)`, and `F(a∧X^k b)` as the negative case. |
| E4 | Learnable specification: H7 → H9 → H8, in that order. |
| E5 | Benchmark survey (WS-E). Pick one or two perception benchmarks; LTLZinc is the default candidate. |
| E6 | Vectorized root network (H10). |

## 6. Open decisions

| ID | Decision | Depends on | Suggested gate |
|---|---|---|---|
| D1 | ICML track (learnable monitors) or IJCAI track (correct constructions + exactness map) | H7 (and H9) | Decide by about 2026-12-10. Both deadlines are usually in January; check the 2027 calls |
| D2 | Bring adaptation/learnability into this paper, against the July supervisor decision | Team (Artur, supervisors), H7 | With D1 |
| D3 | Probabilistic part: paragraph or hierarchy section | H2, H3, H6 | After WS-B |
| D4 | C3 as a headline or a proposition | H1, H10 | After WS-A |
| D5 | Whether to run a learning benchmark against ∂LTLf | H5 | After WS-B |
| D6 | Venue, title, author order | Author decision | — |

## 7. Paper outlines

### 7.1 ICML version (requires H7 positive; H9 strongly desired)

Working title: *Neural monitors that are temporal specifications: correct
compilation and learnable rules for LTLf*.

Expected contributions:
1. A correct, root-factored compilation of LTLf monitors into fixed networks.
   The local stop-now circuit has linear size for constraints of bounded
   compiled size (T1). Root-level permanent verdicts have the guarantees
   in T2 (C1–C3).
2. A learnable parameterization that keeps a symbolic reading (C5, T6).
3. Evidence on three things:
   - with a known specification: parity with symbolic-controller hybrids, plus
     cost and scope advantages;
   - with an unknown specification: recovery and scaling where automaton
     learners degrade;
   - on real process logs: construction succeeds where the DFA wall applies.

| § | Content | Results used |
|---|---|---|
| 1 | Introduction: finite-trace monitoring in practice (process and agent traces); fixed versus learnable controllers | — |
| 2 | Background: LTLf, "stop now" versus permanent verdicts, NeSy hybrids (NeSyA, ∂LTLf, DeepDFA) | — |
| 3 | Compiling monitors correctly: the RuleRunner defect (brief), progression repair, root factorization theorem, permanent verdicts | C1 (corpus 44/64), T1, T2 |
| 4 | Learnable monitors: gated modules, relaxation, extraction, identifiability caveats | T6 |
| 5 | Soft inputs: exact on the certified fragment, the hierarchy, and the fuzzy gap (one subsection) | C4, H2, H3 |
| 6.1 | Experiments, known specification: perception benchmark (LTLZinc or ∂LTLf style); accuracy parity, cost against NeSyA and ∂LTLf | E5, NeSyA [E] |
| 6.2 | Experiments, DFA wall: synthetic families + Winkler PM; ltlf2dfa and Lydia | E1, E3 |
| 6.3 | Experiments, learning the specification: planted Declare specifications; against DeepDFA, GRU/Transformer, a rule learner (NS-TPP style) and a symbolic miner on true symbols (oracle) | H7, H9, H8 |
| 7 | Related work | RELATED_WORK |
| 8 | Limitations: CPU only, conjunctive structure, sound but incomplete root-level permanent violation, grounding failures | — |
| App. | Proofs; bounded-event repair; full corpus; NeSyA audit | C2 |

If H7 fails, ICML is not the right venue. Use the IJCAI track and present
learnability as future work.

### 7.2 IJCAI version (feasible with current evidence plus H1–H6)

Working title: *Which neural constructions monitor LTLf correctly? Repairs,
costs and probabilistic interfaces*.

Expected contributions:
1. Diagnosis (C1) and two proved repairs with measured costs (C2).
2. Root factorization with a linear-size local circuit for constraints of
   bounded compiled size and proved verdict guarantees (C3). Evaluation
   on real Declare models is planned under H1.
3. An exactness hierarchy for soft inputs. It places RuleRunner, NeSyA and
   ∂LTLf in one picture, with a certified fragment, an official NeSyA
   comparison and the measured fuzzy gap (C4, possibly C6).

| § | Content | Results used |
|---|---|---|
| 1 | Introduction: what a neural monitor must preserve | — |
| 2 | Preliminaries: LTLf, monitor verdicts, CILP | — |
| 3 | RuleRunner and the alignment defect: theorem, corpus (44/64), published excerpt | C1, rq1 and q1 corpus [E] |
| 4 | Repairs: bounded-event (exact fragment, compactness k=12: 41× smaller than the DFA); progression (all LTLf); root factorization (T1, T2) | C2, C3 |
| 5 | Costs: crisp CPU versus symbolic DFA and DeepDFA (symbolic DFA fastest); construction wall, ltlf2dfa versus Lydia; Winkler PM | C2 [E], E1, E3 |
| 6 | Probabilistic monitoring: hierarchy (T5); certified fragment; official NeSyA (exact match, cost at delay 8); fuzzy gap (T3, H2, H3); streaming (T4, optional) | C4, C6 |
| 7 | Related work: NeSyA, DeepDFA, T-ILR, ∂LTLf, Winkler, Maggi, Bauer–Falcone | RELATED_WORK |
| 8 | Conclusion: learnable monitors as next step | — |

Artur's "theory front" (synthetic evaluations + RuleRunner + DeepDFA) is
§3–§5 of this version.

### 7.3 Workshop version (NeSy or a similar 4–8-page venue)

Pick one:
- **W1:** "Fuzzy is not probabilistic: an exactness map for temporal NeSy"
  (T3, T5, H2, H3, optionally T4). Small and self-contained; it does not
  depend on the main paper.
- **W2:** "Root-factored neural monitors for Declare" (C3, T1, T2, H1).

### 7.4 Journal version (AIJ / JAIR / MLJ)

The IJCAI content plus:
- the full probabilistic extension (contract study, learning, alarms);
- anticipatory verdicts;
- all cost grids (rq2–rq4, paper_cpu, archived at commit `831de90`);
- learnable monitors, if H7–H9 hold.

## 8. Rules for every session

- Compare against **released implementations** and attribute gaps to the
  implementation, not the paradigm. Report Lydia next to ltlf2dfa. Do not
  invent improved competitors; a sparse-DFA control belongs only in ablations.
- Keep "stop now" and permanent verdicts separate. Keep fuzzy values and
  probabilities separate. Keep crisp and soft settings separate.
- Experiments write to new output paths. Raw records are frozen; only derived
  tables are regenerated.
- Parallel sessions report in `docs/reports/<WS>-<topic>.md`. The author
  merges verdicts into §4 and §6 here and the numbers into
  [docs/EVIDENCE.md](docs/EVIDENCE.md).
- Material removed in the 2026-11-21 cleanup is at commit `831de90`. Restore
  it with `git checkout 831de90 -- <path>`. See
  [docs/EVIDENCE.md](docs/EVIDENCE.md#archived-material).
