# Board

Maintained by the dashboard session. Updated 2026-12-05 11:30. Steering:
[ROADMAP](../../ROADMAP.md) · numbers: [EVIDENCE](../EVIDENCE.md) · reports:
[docs/reports/](../reports/). Status labels as in the ROADMAP: [E] established,
[P] pilot, [H] hypothesis, [D] decision pending.

Host limit for every session: 7 GB RAM, 20 cores, **one memory-heavy job at a
time** (DFA builds, aggregate search, sweeps). Check this board before starting one.

Interruptions: the author's laptop is switched off at unannounced times, and long
runs go overnight. Every computation must be stoppable at any moment and
resumable with one documented command, losing at most a few minutes of work
(incremental records, skip completed units on restart, status and resume
command at the top of the session's report).

## Active sessions

| Session | Tool | WS | Owned paths | Status | Last report |
|---|---|---|---|---|---|
| dashboard | Claude Code | — | `docs/sessions/`; ROADMAP/EVIDENCE after approval | running | this file |
| writer | ? | paper | `overleaf/` | running; **scope pending, see Q2** | — |
| crisp | Claude Code | A | `experiments/crisp/`, `results/crisp/`, `docs/reports/WS-A-crisp.md` | Phases 1–4 done (2026-12-05 05:35). Phase 3 and 4 headlines **verified by dashboard 2026-12-05**. Idle. **Host free** | [WS-A-crisp](../reports/WS-A-crisp.md) |
| repair | Claude Code | D | `docs/reports/WS-D-repair.md`, `docs/theory/repair_reuse.md`, `experiments/repair/`, `results/repair/` | Stage 0 done 2026-12-05 10:00: **HEADROOM by the pre-registered rule**, with two strong caveats (sub-second S1; success ≠ recovery). Verified by dashboard. Idle | [WS-D-repair](../reports/WS-D-repair.md) |

Closed (reports delivered, nothing merged yet):

| Session | Tool | WS | Report |
|---|---|---|---|
| WS-A Winkler PM | Claude Code | A | [WS-A-winkler-pm](../reports/WS-A-winkler-pm.md) |
| WS-B fuzzy vs exact | Claude Code | B | [WS-B-fuzzy-vs-exact](../reports/WS-B-fuzzy-vs-exact.md) |
| WS-C theory | Codex | C | [WS-C-theory](../reports/WS-C-theory.md) (superseded by REVIEW) |
| WS-D H7, H7b | Codex | D | [WS-D-learnable-spec](../reports/WS-D-learnable-spec.md), [WS-D-h7b](../reports/WS-D-h7b.md) |
| WS-E benchmarks | Claude Code | E | [WS-E-benchmarks](../reports/WS-E-benchmarks.md) |
| Review of C, D | Claude Code | — | [REVIEW-WS-C-WS-D](../reports/REVIEW-WS-C-WS-D.md) |
| Summary, direction | Claude Code, Codex | — | [SUMMARY](../reports/SUMMARY-2026-11-22.md), [DIRECTION-codex](../reports/DIRECTION-codex.md) |

## Hypotheses

Verified by the dashboard means the headline numbers were recomputed from raw data
on 2026-11-23.

| ID | Status | One line | Evidence |
|---|---|---|---|
| H1 | **negative** (verified) | 0/120 rebuilt models where only the root network builds. Spot 2.16.3 MTDFA 80/80, Lydia 79/80, root 77/80 at 600 s (80/80 longer); 0 stop-now mismatches | [WS-A](../reports/WS-A-winkler-pm.md), `results/winkler_pm/` |
| H2 | refuted as stated, refined (verified) | Exactness boundary is read-once unrolling (2320/2320 cells at L≤10); incomparable with our certified fragment | [WS-B](../reports/WS-B-fuzzy-vs-exact.md), `results/fuzzy_exact/h2.csv` |
| H3 | supported, moderate (verified) | Mined conjunctions, ε=0.05: per-model max error 0.207 fuzzy vs 0.184 for product of exact roots (18/41 models within oracle cap) | `results/fuzzy_exact/h3_models.csv` |
| H4 | open | Codex sketch (invariance of domain), unreviewed | [DIRECTION §2](../reports/DIRECTION-codex.md) |
| H5 | supported (verified) | 0/10 ∂LTLf benchmark formulas admitted | `results/fuzzy_exact/h5_admission.csv` |
| H6 | supported, coverage ~0 (verified) | Disjoint root supports: Bernoulli 0/58 corpus, 1/41 mined; categorical 0 everywhere | `results/fuzzy_exact/h6_supports.csv` |
| H7 | partially supported [P] → superseded by H7b | Gains over positive-support miner only; exact-set metric unfair to miners | [REVIEW §2.5](../reports/REVIEW-WS-C-WS-D.md) |
| H7b | **negative** (verified) | Matched symbolic selector 45/330 exact vs 35/330 for each gate variant; soft symbolic ≈ soft gates | [WS-D-h7b](../reports/WS-D-h7b.md), `results/learn_spec_b/h7b_v1/` |
| Repair | **weak, reopened by rule** (verified) | Desk: NO-GO in the easy regime; claim 2 fails. Stage 0 (hard regime: 60–150 nodes, 50 traces, 0/10% noise, 1,200 double units): h = 1 − success@100(S1) = 0.93 / 0.91 / 0.89 (D/P/BPIC), so the gate passes. But S1 already solves 83% of doubles at 10^5 evals, median 0.76 s; only 141/992 successes are language-equivalent to the plant, 5 exact. No ATLAS or MaxSAT control yet | [WS-D-repair](../reports/WS-D-repair.md), `results/repair/stage0_v1/` |
| C1 real data | **supported, 20 logs** (verified) | 19 added logs, 6,387 constraints (14 capped): admitted O/B/B+/P agree with Spot on all 3,381/5,297/5,297/6,373; non-admitted O wrong on 2,778/2,992 (2,754 on final verdicts). 4,315 of 6,373 constraints are the five BPIC 2015 municipalities: report per log | `results/crisp/p3_multilog/` |
| C3 wall | updated (verified) | Root exact on `G(a → X^k b)` to k=32 (40/40, reference = family evaluator); Spot `bad_alloc` at n=11 responses (1.9 GB, 2.5 GB cap). Wall still cap-dependent | `results/crisp/p4_wall/` |
| H8 | untested | Only remaining ICML route; two-stage baseline expected to win | [WS-E](../reports/WS-E-benchmarks.md) |
| H9 | deprioritized | Pruned miner solves the proposed setting; template prior favours gates | [REVIEW §2.6](../reports/REVIEW-WS-C-WS-D.md) |
| H10 | open, optional | Quadratic storage is a layout artifact (~16k circuit params vs 1.13 M nonzeros at n=484) | [REVIEW §1.3](../reports/REVIEW-WS-C-WS-D.md) |
| T1, T2 | proved [E], with review qualifications | Root union is definitional; guard factor 2^k; T2 alphabet-dependent | [root_factorization](../theory/root_factorization.md) |
| T3 | proof sketch [P] | Bernoulli iff; checker bug on discarded subtrees; categorical converse open; **novelty vs read-once lineage literature unchecked** | [fuzzy_exactness](../theory/fuzzy_exactness.md) |

## Decisions

| ID | Status | Recommendation |
|---|---|---|
| D1 venue | **open, Q1**; Artur (2026-11-30) suggests consolidating current results into an arXiv paper, with a follow-up application paper (controller repair, process mining) | IJCAI 2027 main track: abstract 2027-01-04, paper 2027-01-11 AoE, 7 body pages (verified on the call 2026-11-23). ICML 2027: 01-14 / 01-22 AoE |
| D2 learnability | open, with D1 | Out of the paper; one negative paragraph. Discuss with Artur |
| D3 probabilistic part | open | SUMMARY says full section, DIRECTION says compact subsection; dashboard: compact subsection for a 7-page IJCAI paper |
| D4 C3 role | recommend: proposition | H1 negative |
| D5 ∂LTLf benchmark | recommend: no | H5 0/10 |
| D6 venue/title/authors | author | — |
| D7 ask Winkler et al. for instances | open, author action | Cheap; only way to settle H1 on their instances |
| D8 run H8 | open, depends on D1 | Only if the team keeps ICML open; timebox to 2026-12-10 |
| D9 sparse layout / H10 | **author approved H10 2026-11-30** (brief 2.3); separate task, plan first | Only if the paper reports root-network sizes or timings |

## Queue

| # | Task | Why | Decides | Owner |
|---|---|---|---|---|
| 1 | Merge the five reports into ROADMAP/EVIDENCE | Reports are verified; working tree already holds unapproved Codex edits | Baseline for writer and new sessions | dashboard, after approval |
| 1b | Reproduce the crisp section's tables and figures under one protocol; released baselines only; build, monitoring and combined cost | Author request 2026-11-23; TODO in §5 "Setup" | What the crisp section can claim | crisp session — **done** (Phase 1) |
| 2 | Independent DFA replay of root stop-now bits (chosen symbolic tool) on the 41 pilot models and the satisfiable PM subset; split build and monitor cost | Current reference shares code with the network (REVIEW E2); Codex's 20,285-bit replay has no frozen artifact | Whether "correct at real scale" can be claimed | crisp session, phase 2 |
| 3 | E3: synthetic DFA-wall families as a script (one released symbolic tool; no in-house controls) | Only place C3 shows an advantage | C3 scope in paper | crisp session, phase 2 |
| 4 | T3 full Bernoulli proof, checker fix and regression test, novelty check (read-once lineage, dissociation); T1/T2 wording; T5 note | T3 is the paper's newest claim | D3, C4 wording | theory session |
| 5a | Local-repair desk check | Only ICML route the author wants to test | D1 by 2026-12-10 | repair session — **done, NO-GO** |
| 5c | Repair Stage 0 ([prompt](repair-stage0.md)) | Only open part of the repair route | D1 by 2026-12-10 | repair session — **done 2026-12-05, HEADROOM with caveats** |
| 5b | H8 pilot | Fallback ICML route | D1 (only if repair is NO-GO) | learning session, if opened |
| 1c | Refresh the 2026-11-23 merge diff with the crisp results (C2 compactness, C3 wall and replay, C1 real-log counts) | Diff is stale. Author approved the merge in principle and brief decision 2.1 (2026-11-30); 2.2 unconfirmed | EVIDENCE baseline for the writer | dashboard — **unblocked** (2.1, 2.2 done); concrete diff to author for approval |
| 8 | C1 on 19 more real logs ([prompt](crisp-phase3.md)) | Strongest result rests on one log; process-mining application direction (Artur) | C1 scope in paper | crisp session — **done 2026-12-05, verified** |
| 8b | Decision 2.2: root network on `G(a → X^k b)` to k=32; Spot at n=11 (2.5 GB cap) | Cap-dependence flag on the DFA-wall claim | C3 wording | crisp session — **done 2026-12-05, verified** |
| 9 | H10: vectorize the root network (brief 2.3) | Real-log 2 h 15 min is C3's weak point | C3 real-log timing | session to be opened; plan first |
| 10 | Assess Georgescu et al., NeSy 2026 (adaptive GR(1) repair for shielding), suggested by Artur | Possible comparison or application | Follow-up paper scope | dashboard |
| 7 | Send the D7 email ([draft](draft-email-winkler.md)) | Only way to settle H1 on the original instances | H1, ProgMon comparison | author |
| 6 | Rewrite ROADMAP §7.2 outline around C1–C4 | Outline still assumes H1 pending | Writer scope | dashboard, after D1 |

## Parked for later (author decisions, do not run now)

| Date | Item | Note |
|---|---|---|
| 2026-11-23 | In-house controls as **ablations**: cube-factored DeepDFA, hand-written symbolic ring buffer (938 B on `F(a ∧ X^12 b)`), sparse-DFA and BDD/circuit controls | Dropped from the main comparison (released baselines only). Author may add them back as ablations. Old data: `results/q1_followup/compact*.csv` (in tree); `results/rq4`, `results/paper_cpu` at `831de90` |
| 2026-11-23 | Probabilistic circuits and NeSyA in the crisp section | Dropped from crisp; probabilistic part to be discussed later |

## Merge log

| Date | Report | Into | Changes |
|---|---|---|---|
| 2026-11-21/22 | WS-C (by Codex, unapproved) | ROADMAP C3, T1, T2, §1, §7; EVIDENCE C3 | Uncommitted edits made by the WS-C session against the session rule; REVIEW Part 3 lists four fixes. Pending author approval together with merge #1 |

## Writer requests

| Date | Request | Answered |
|---|---|---|
| — | none received | — |
