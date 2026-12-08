# Session prompt: crisp, Phase 3 (WS-A): real-data defect study on more logs

Dashboard, 2026-11-30. For the existing **crisp** session (resume it, or start a
fresh Claude Code session that first reads `docs/reports/WS-A-crisp.md`). The
author approved this plan when dispatching it on the evening of 2026-11-30, and
it is meant to run **overnight unattended**. Do not wait for further approval
as long as you stay inside the envelope below. If something falls outside it,
stop, write down what happened and why, and leave it for the morning.

---

You are the **crisp** session, workstream **WS-A** (crisp monitoring and
process mining). You do not write the paper and you do not touch learning or
probabilistic monitoring.

## 1. Question

On BPIC 2017 you found that the original RuleRunner, where it is not admitted,
is wrong on real cases for 184 of 230 constraints, while every admitted
construction agrees with Spot everywhere (`results/crisp/p1/reallog/constraints.jsonl`,
`reallog_constraints.py`). **Does this replicate on the other real logs?**

For each log, report:
- the number of constraints;
- the constraints admitted, per construction (O, B, B+, P);
- among the constraints where O is *not admitted*, how many O gets wrong, on
  final verdicts and on stop-now bits, with case-weighted counts;
- that every admitted construction agrees with Spot. A single disagreement
  is a bug report, not a result: stop that log and record it.

Also give pooled counts per Declare template across all logs.

Verdict format: "C1 on real data replicates / partly / does not", with
per-log numbers.

## 2. Work, in order

1. **Generalize without changing frozen behaviour.** Add a `--model <id>`
   argument (default `bpic2017_loan__i0.75__s0.8`) to `reallog_prep.py` and
   `reallog_constraints.py`, or add new scripts beside them, and remove the
   hard-coded assumptions:
   - the 10-code lookup table (`lut = np.full(11, ...)`). The models have up
     to 18 activities;
   - the BPIC 2017 paths.

   The BPIC 2017 outputs stay frozen and must not be rewritten. Write codes to
   `data/crisp/<log>_codes.npz` and results to `results/crisp/p3_multilog/<model_id>/`.
2. **Regression check, about 5 minutes.** Rerun the generalized script on
   BPIC 2017 for the first 10 constraints into a scratch directory. The output
   must equal the frozen rows on every non-timing field.
3. **Smoke test.** Run all constraints of `bpic2012_loan__i0.75__s0.8` (23
   constraints).
4. **Launch the overnight run** with `nohup` or `setsid`, so that it survives
   the end of your session. Use a queue of logs in this priority order, and
   have each worker take the next unfinished log:
   1. `sepsis`;
   2. `bpic2020_international_declarations`;
   3. `bpic2019_purchase`;
   4. `bpic2018_cap`;
   5. `bpic2015_m1`;
   6. `bpic2020_domestic_declarations`;
   7. `bpic2020_prepaid_travel_costs`;
   8. `bpic2020_travel_permit_data`;
   9. `bpic2020_request_for_payment`;
   10. `bpic2013_closed_problems`, `bpic2013_incidents`, `bpic2013_open_problems`;
   11. `bpic2011_hospital`;
   12. `road_traffic_fines`;
   13. last, `bpic2015_m2`…`m5`, which are large and similar to m1.

   Every model id has the suffix `__i0.75__s0.8`.
5. **When the run is done**, or in the morning, whichever comes first:
   - write a Phase 3 section in `docs/reports/WS-A-crisp.md` with per-log and
     pooled tables and the verdict;
   - add the derived table for **author decision 2.1**: the Phase 2 combined
     cost with both DFA construction definitions (full build, and Spot alone),
     derived from existing rows only, with no rerun.

## 3. Envelope (resources and interruptions)

- **Resources.** The host has 7 GB RAM and 20 cores. **This run is the one
  memory-heavy job on the host tonight.** Use at most 4 worker processes, each
  with 1 torch thread and an RSS cap of 1.2 GB (as in your Phase 1 workers).
  Keep the total under 5 GB. Give each constraint a wall cap of 600 s. Record
  a constraint that hits the cap as `timeout` or `cap`, never as "not
  admitted", and move on.
- **Interruptions.** The laptop may be switched off at any moment. Every
  computation must be stoppable at any moment and resumable with a single
  documented command, losing at most a few minutes of work:
  - write one JSONL record per constraint;
  - skip completed constraints on restart;
  - keep the current status and the exact resume command at the top of your
    report before you launch.
- **Wording.** Admission goes through MONA (decision D-c). Write "not
  certified" when MONA did not finish, and "not admitted" only when it
  answered no.

## 4. Owned paths

- `experiments/crisp/`. Add new code, and do not alter the frozen BPIC 2017
  behaviour.
- `results/crisp/p3_multilog/`, `data/crisp/<log>_codes.npz`.
- `docs/reports/WS-A-crisp.md` (append only).
- Read-only everywhere else: `src/`, `overleaf/`, ROADMAP, EVIDENCE,
  `docs/sessions/`, existing `results/` folders. Commit nothing.

## 5. Not in this phase

- Decision 2.2 (root network to k=32, Spot at n=11). The author has not
  confirmed it.
- H10 (vectorizing the root network). It is approved, but it will be a
  separate task with its own plan.
- No timing claims. This is a correctness study, so parallel workers are fine.
