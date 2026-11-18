# Remaining work after semantic/structural draft integration

Status checked 2026-10-03. This is a scoped follow-up of existing artifacts,
not an instruction to launch new research experiments. Repository notes and
candidate timing outcomes remain claims to verify.

**Clarification after the user's hardware context:** the experiments ran on the
same local machine. Missing metadata is not evidence of different hardware or
an unfair comparison, and it does not automatically require rerunning a grid.
The goal is a sufficient reproducibility statement, not an exhaustive hardware
inventory. RQ4 already records the CPU model, software versions and Torch thread
settings. Check the implementation, workload and timing boundaries first;
repeat measurements only when a material unresolved issue warrants it.

## Completed for this scope

- RQ1 semantic characterization and shortest witnesses are in the draft.
- RQ2 exhaustive decision-delay results and END-index convention are in the draft.
- RQ1 representation counts, bounded head graph sizes, and RQ2 persistent tensor bytes are in the draft.
- Existing RQ3 exponential-family automata counts are in the appendix, explicitly without a RuleRunner comparison.
- RQ4 processed-cell accounting and its current-implementation scope are in the draft.
- The exact-head construction and theorem premises, cost-routing language, and capability matrix were corrected.
- Seven table bodies have a reproducible generator and consistency check.
- Replaced multi-sentence draft blocks and tables are preserved as labelled `Your old text` comments. Subsequent user edits were retained.
- The obsolete pre-E0 suite is quarantined intact at `to_delete/old/`.

## Almost-ready results and their specific blockers

| Existing evidence | What remains before a paper timing claim |
| --- | --- |
| RQ2: 210 compilation, 420 runtime, 30 offline-certificate records | Identify the measured implementation and describe its software/timing settings. Separate construction comparisons from flat/structured ablations and native compilation from offline certification. A rerun is conditional on an unresolved implementation or measurement issue, not automatically required by incomplete metadata. |
| RQ2 exact-head runtime interpretation | The bounded `batch_run()` path precomputes derived windows and delegates final verdicts to the skeleton; it does not evaluate the exact-online head per prefix. Existing batch timings can support final-verdict throughput, not streaming readout overhead. A claim about that overhead requires a matched `step()` timing boundary, or that claim must be omitted. This does not invalidate the separate exact semantic/delay checks or allocated-storage counts. |
| RQ3 balanced/left-deep RuleRunner timing ablation | The paired formulas and raw measurements already exist. Check the measured implementation and available environment information, then generate the shape-ablation table using the recorded depths and rule counts. The currently reported 2.31x endpoint is a candidate result, not an integrated paper claim. Missing thread metadata alone does not establish a confound. |
| RQ3 automata runtime/state scaling | Structural counts are integrated. Check the runtime interpretation and software/timing settings before integrating the curves. Guard-complexity and scan panels are assigned to the companion paper; they are not missing RuleRunner-paper results. Existing state-growth panels contain no repaired RuleRunner data. |
| RQ4 CPU landscape: 315 compilation and 840 runtime records | Describe the actual recorded environment and identify the measured implementation. Python 3.10.13 versus the project's declared >=3.11 is a reproducibility/setup discrepancy to resolve, not proof that the measurements are invalid. Preserve capacity/deployment and end-to-end/predecoded-interface boundaries and requested/effective device labels. There are 24 paired CPU workloads, represented by 168 monitor summaries; symbolic has the lowest candidate steady-state latency in all 24. |
| RQ4 cold-start break-even and Pareto summaries | Numerical estimates and Pareto membership already exist. Validate underlying timings, distinguish native compilation from offline admission certification, label break-even values as amortized estimates rather than observed lifetime crossovers, and assess uncertainty. Account for whole batches when interpreting a trace-count threshold. RSS-based Pareto points are implementation/measurement dependent. |
| CUDA performance | No effective-CUDA success record exists. GPU claims need an actual controlled accelerator run. A CPU-only scope can instead omit those claims; GPU execution is not necessary to preserve the semantic/structural results. Unsupported rows remain audit records. |

## Common direct follow-up for the timing candidates

1. Identify the implementation used for each existing run and check for material
   changes since measurement. For future runs, retain a source revision or
   snapshot that includes relevant uncommitted code. The current commit field
   and RQ4 status hash do not recover that code by themselves; this is a
   traceability limitation, not proof that the benchmark was unfair.
2. Give a concise environment statement: CPU model, accelerator model if used,
   relevant software versions, and important execution settings such as Torch
   threads. Add RAM when interpreting memory limits. Recover historical settings
   only where evidence exists; otherwise state that they were not recorded.
   RQ3's dependency/thread metadata is less complete than RQ4's. Describe the
   actual measured Python environments and resolve the project's setup mismatch;
   do not silently pool RQ3 and RQ4 absolute timings across environments.
3. Decide whether the checks expose a concrete need for remeasurement, such as
   changed monitoring code, a material thread-setting confound, or an incorrect
   timing boundary. If so, rerun the affected comparisons rather than the whole
   evaluation by default. Save any new artifacts separately. RQ2's
   `--summarize-existing` rewrites raw CSV fields too, so it is not a purely
   read-only validation command.
4. Recheck semantic gates, pairing, failures, device labels, and confidence
   summaries. For head overhead, resolve the batch/streaming boundary before
   running the relevant timings.
5. Integrate validated runtime/compilation results and conditional total-cost
   estimates into the draft, keeping detailed grids in the appendix. Finalize
   the performance reproducibility statement from the actual runs.

## Remaining draft integration and work outside this scope

The old E7 list in `EXPERIMENTAL_EVALUATION_PLAN.md` is only partly complete:
the experimental placeholder, semantic/structural claims, artifact commands,
and full semantic appendix are handled. Timing claims and their reproducibility
statement are still pending. The current draft also retains an introduction
results TODO, the abstract TODO, the empty conclusion, a proof-review marker,
and two missing progression citations (`emerson90`, `bacchus&kabanza98`).
The broad noisy-sensor/adaptation/RNN/Transformer framing still needs alignment
with whichever paper scope is chosen.

E6/RQ5 realistic Declare/BPIC workloads are not completed. They would be new
external-validity work rather than a blocker to rendering or validating the
existing results. Likewise, a capabilities experiment, comparisons with other
NeSy systems, learning, and uncertainty/calibration remain later scope choices.
The companion paper and `artur_future_work/` are retained, not retired.
