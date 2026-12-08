# Session prompt: repair, Stage 0 (WS-D): symbolic headroom test in the hard regime

Dashboard, 2026-12-05. For the **repair** session (resume it, or start a fresh
Claude Code session that first reads `docs/reports/WS-D-repair.md`). The
author approved this plan when dispatching it, and it is meant to run
**unattended**. Do not wait for further approval while you stay inside the
envelope below. If something falls outside it, stop, write down what happened
and why, and leave it for the author.

---

You are the **repair** session, workstream **WS-D**. Your only task is **Stage
0** of your own report (`docs/reports/WS-D-repair.md`, §Q3 "Decision rule" and
§Q4): the symbolic headroom test in the hard regime. **No learning, no ranker,
no ATLAS** in this stage.

## 1. Question

Does matched symbolic search leave headroom for a learned ranker when tasks
are hard: larger planted formulas, few traces, label noise?

Use the decision rule you fixed in advance, unchanged:
- On held-out double-interacting tasks, compute `h = 1 − success@100(S1)`.
- **NO-GO** if h < 0.20 in every family.
- **NO-GO** if S0's median time to success is below 1 s per task.
- Otherwise **headroom exists**, and Stage 1 becomes a candidate. Stage 1
  needs separate approval.

## 2. Setting, as in your report

- **Formulas.** The H7 plants as LTLf, with 8 and 16 constraints (60–150
  nodes). Families as defined in your §Q3 (D, P, BPIC), about 300 tasks per
  family.
- **Traces.** 50 training traces per task; label noise 0% and 10%.
- **Edits.** The grammar closed under inverses, so it fixes the 9/150 gap of
  the desk run. Single edits, then double interacting edits.
- **Methods.**
  - S0: cost-ordered enumeration.
  - S1: the sensitivity localiser.
  - Both use the same verifier (numpy table) and the same budget, at most
    10^5 evaluations per task.
- **Metrics.**
  - success@k for k ∈ {10, 100, 1000, 10^4, 10^5};
  - evaluations and wall time to success;
  - language equivalence to the planted formula, checked with Spot;
  - exact edit recovery, as a separate count.

**Fix every definition before the first timed task, and freeze it in
`results/repair/stage0_v1/config.json`.** This includes success under noisy
labels, for example "consistent with at least the planted formula's training
accuracy". Do not change a definition after you have seen results. If a
definition turns out to be unworkable, stop and report it.

## 3. Order of work

1. Write `docs/reports/WS-D-repair.md` → new section "Stage 0" containing:
   - the frozen definitions;
   - the task counts;
   - the exact run and resume commands;
   - a status line at the top of the report.
2. Implement under `experiments/repair/`, adding new modules. The frozen
   `desk_v1` behaviour must stay reproducible.
3. Correctness checks before the run:
   - on 20 tasks per family, the planted formula scores as expected on clean
     labels;
   - S0 and S1 agree on what counts as a success;
   - the Spot equivalence check agrees with brute-force comparison over all
     traces up to length 6 on 20 random pairs.
4. Smoke run: 10 tasks per family. Check the time per evaluation against the
   compute estimate. If the full run would take more than 12 CPU-hours,
   shrink the task count per family (never below 100) and record why.
5. Launch the full run detached (`setsid nohup`). When it ends, write the
   verdict with numbers and confidence, plus caveats. Target date: by
   **2026-12-08**, so the dashboard can verify before D1 on 2026-12-10.

## 4. Envelope

- **Resources.** The host has 7 GB RAM and 20 cores. Tonight the crisp
  session's Phase 3/4 is the one memory-heavy job (up to 2.5 GB for a Spot
  build). This run must stay **light**: at most 2 processes, an RSS cap of
  1 GB each, and 1 thread each. Do not start heavy Spot builds. If free memory
  drops below 1.5 GB, pause the run and resume later.
- **Interruptions.** The laptop may be switched off at any moment. Every
  computation must be stoppable at any moment and resumable with a single
  documented command, losing at most a few minutes of work:
  - write one JSONL record per (family, task, method, noise) unit;
  - skip recorded units on restart;
  - keep the status and the resume command at the top of your report.
- **Claim discipline** (`CLAUDE.md`):
  - S0 and S1 receive the same information;
  - report the result as headroom for a ranker, not as evidence that learning
    works;
  - "no headroom" closes the route.

## 5. Owned paths

- `experiments/repair/` (new modules), `results/repair/stage0_v1/`.
- `docs/reports/WS-D-repair.md` (append; update the status line).
- Read-only everywhere else, including `results/repair/desk_v1/`,
  `results/learn_spec_b/`, `results/crisp/`, `src/`, `overleaf/`, ROADMAP,
  EVIDENCE and `docs/sessions/`. Commit nothing. Do not clone ATLAS or any
  other code.

## 6. Wait for the crisp session

Added by the author's request, 2026-12-05. Write and unit-test your code now;
the correctness checks of step 3 are fine if each takes seconds. Do **not**
start the smoke run (step 4) or the full run (step 5) until the crisp
session's jobs are finished. To launch them, use a detached waiter
(`setsid nohup`) that starts the smoke run, and then the full run, only when
both of these hold:

- `results/crisp/p3_multilog/driver.log` contains `ALL_DONE`;
- `pgrep -f experiments/crisp/` has found no process for 10 consecutive
  minutes, polling every 60 s. This covers the queued Phase 4, whatever its
  file names.

If the smoke run shows the full run would exceed 12 CPU-hours, the waiter
shrinks the task count as in step 4; it does not stop to ask. Record in your
report when the waiter started and when the run began.

Put the waiter in a script file under `experiments/repair/`, so that the string
`experiments/crisp/` never appears in any process's command line, and check
that `pgrep -f experiments/crisp/` does not match your own waiter.
