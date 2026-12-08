# Project state as of 2026-12-05

A factual brief for a strategy discussion. It records results, constraints
and open options, and it makes no recommendation. The numbers were recomputed
from the raw results in the repository unless marked otherwise. Repository
files are cited only for traceability; the brief is meant to be read on its
own.

## 1. The project

RuleRunner (Perotti et al.) compiles LTLf rules into a fixed neural network
that monitors a trace online. The original construction gives wrong verdicts
on nested temporal formulas. The project:
- diagnoses the defect as an instance-alignment problem (it is not an
  impossibility result);
- repairs the construction in several ways and proves the repairs correct;
- measures their costs against released symbolic and neural monitors.

The constructions:
- **O**: the original;
- **B** and **B+**: bounded-event and anticipatory, exact on an admitted
  fragment;
- **P**: eager formula progression, covering all of LTLf;
- a **root-factored progression network**: separately compiled constraints
  whose combined state is the union of their active "root" sets.

The baselines are Spot 2.16.3 (`ltlf2dfa`, MTDFA backend) as the symbolic
tool, and the released DeepDFA. The team:
- Matteo (first author; DeepDFA, process mining);
- Antonio (LTLf);
- Artur (neurosymbolic AI; has proposed a learnable specification).

## 2. Results

### C1. The defect on real data

Declare models were mined from 20 public process-mining logs: the BPIC
family, Sepsis and Road Traffic Fines (6,865 constraints).
- Every admitted repaired construction agrees with Spot on every constraint
  (0 disagreements).
- Where O is not admitted, it gives wrong verdicts on real cases for
  2,962 of 3,222 constraints:
  - BPIC 2017: 184/230;
  - the other 19 logs: 2,778/2,992, of which 2,754 are on final verdicts.
- The five BPIC 2015 municipalities share one process and supply 4,315 of
  the 6,373 constraints of the 19-log set. Per-log results exist.
- 14 constraints hit a 1.2 GB memory cap and have no result.

### C2. Repairs and their costs

Each repair has a proof, and the costs were re-measured under one protocol.
- **Speed.** The symbolic DFA is fastest in every mode and batch size tested
  (42/42 cells). Among RuleRunner constructions, progression is fastest.
- **Size.** On `F(a ∧ X^k b)`, a plain int32 DFA table is smaller than the
  bounded construction from k=11 onward.
- **Earlier claims that do not reproduce.** The previous compactness ratios
  and break-even counts were measured against MONA and a Python DFA object.
  Against Spot they do not reproduce.

### C3. Root factorization

- **Theory (proved).** The factored state is the union of per-constraint root
  sets. Its local circuit is linear in the number of constraints when each
  constraint's compiled size is bounded.
- **Correctness.** Replayed against Spot: 0 mismatches over 234,140 prefixes.
  On the full BPIC 2017 log: 0 mismatches over 1.2 M prefixes.
- **Scaling.** Under a 2.5 GB memory cap:
  - Spot runs out of memory at k=22 on `G(a → X^k b)` and at n=11 disjoint
    responses;
  - the root network builds in under 1 s and is exact up to k=32 and n=32,
    checked against each family's reference evaluator.

  Spot's memory roughly doubles per step of k, so the failure point depends
  on the cap. The root network's size grows linearly on these families. On
  `F(a ∧ X^k b)` it grows as 2^k and fails from k=12, as the theory predicts.
- **Run time on real data.** Monitoring all of BPIC 2017 takes 2 h 15 min
  with the current root-network implementation, 1.8 s with DeepDFA and 0.2 s
  with the Spot DFA. Vectorizing the implementation (H10, estimated at 1–2
  days) is approved and not started.
- **Winkler et al.** Their paper is on anticipatory monitoring by progression
  (arXiv 2609.32912). On our reconstruction of their process-mining
  instances, Spot builds 80/80 models, Lydia 79/80 and the root network 77/80
  within 600 s (80/80 with more time). No instance is built only by the root
  network. An email
  asking them for the original instances is drafted and not sent.

### C4. Probabilistic inputs

- With independent Bernoulli inputs, the arithmetic extension is exact on a
  certified fragment. It matches NeSyA (exact weighted model counting) to
  5.6e-16, with about 20,000× lower forward-plus-backward cost at delay 8.
- ∂LTLf's product t-norm equals the probability exactly when the formula's
  unrolling is read-once. This is a proof sketch for the Bernoulli case, and
  a literature novelty check is pending.
- 0 of 10 ∂LTLf benchmark formulas fall in the certified fragment.

### Learning experiments

| Experiment | Result |
|---|---|
| Learning the specification by selecting clauses with learned gates (H7/H7b), against a symbolic selector given the same candidates and labels | Exact recovery of planted specifications: symbolic 45/330; each gate variant 35/330 |
| Whether RuleRunner makes local formula edits cheaper to re-evaluate | Analysis: a table of subformula × trace position reuses the same amount of computation |
| Local formula repair, small formulas (5–14 nodes, 200 clean traces) | Plain cost-ordered enumeration solves 141/150 single edits (median 3 ms) and 22/23 double edits |
| Local formula repair, large formulas (60–150 nodes, 50 traces, 0% and 10% noise; 1,200 double-edit tasks) | See below |
| Joint perception and specification learning (H8) | Not run |

Details of the large-formula repair run:
- **The pre-registered gate passed.** The gate asked whether the best
  symbolic search (S1, which localizes the error first) finds a fix within
  100 candidate checks. It does so on only 7–11% of double-edit tasks, so the
  gate counts room for a learned ranker.
- **Within its full budget** of 10^5 checks, S1 solves 83%, with a median
  time of 0.76 s per task.
- **"Success" means consistency with the 50 training traces.** Of S1's 992
  successes, 141 are language-equivalent to the intended formula, and 5
  recover the exact edit.
- **Not compared:** released repair tools such as ATLAS (ICSE 2025, code
  released) and MaxSAT-based learners.

## 3. Constraints

- **Deadlines.**
  - IJCAI 2027: abstract 2027-01-04, paper 2027-01-11, 7 pages.
  - ICML 2027: abstract 2027-01-14, paper 2027-01-22, 8 pages.
  - Internal venue decision: 2026-12-10.
- **Effort estimates** from the project's reports: a learned-repair paper for
  ICML is about 20–25 person-days; vectorizing the root network is 1–2 days.
- **LLM policy.** IJCAI allows LLMs only to polish text the authors wrote.
- **Host.** A 7 GB laptop; long runs go overnight.

## 4. Collaborator input (Artur, 2026-11-30)

> Controller repair and process mining are promising directions for
> application. […] It may be a good idea to consolidate the current results
> into an arxiv paper and build on it with a follow up paper with application
> results.

He suggested Georgescu et al., *Adaptive GR(1)-Specification Repair for
Liveness-Preserving Shielding in RL* (NeSy 2026, code released) for a possible
empirical comparison. In that paper:
- the formalism is GR(1) over infinite traces;
- the task is controller synthesis and shielding for reinforcement learning;
- environment-assumption violations are detected at runtime;
- specifications are repaired with symbolic ILP;
- the case studies are Minepump and Atari Seaquest.

## 5. Options on the table

These are listed without ranking.
- A paper on C1–C3, with C4 in some form, at IJCAI 2027.
- A learning paper at ICML 2027, built on one of the learning routes above.
- An arXiv preprint of the current results, as Artur suggests. Whether this
  is compatible with the chosen venue's double-blind policy is not yet
  checked.
- A follow-up application paper, as Artur suggests: process mining,
  controller or shield repair, or both.
- Other venues for C1–C3: Runtime Verification (RV), a workshop, or a
  journal.

## 6. Open questions

1. Venue and timing.
2. Where learning goes: in the first paper, in a later one, or dropped.
3. If there is a follow-up paper, what its research question is.
4. Whether to vectorize the root network before the first submission.
5. How much of the probabilistic part (C4) goes into the first paper.
