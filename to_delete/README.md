# Material excluded from the current project evidence

This folder is a reversible quarantine. Nothing here has been deleted.

| Location | Why it is here |
| --- | --- |
| `old/` | Complete pre-E0 benchmark suite: July CPU/GPU results, generated figures, obsolete experiment drivers, launcher, notebook, and superseded findings. These predate the current RuleRunner repairs and measurement protocol and must not support claims in the draft. |

The archive was moved intact from the repository's former `old/` directory on
2026-10-03. Its internal historical files are preserved for inspection.

The following remain outside this quarantine:

- `results/e2/`: active infrastructure smoke checks, excluded from paper timing evidence;
- `results/rq1/` through `results/rq4/`: current semantic/structural evidence and timing candidates awaiting validation;
- unsupported CUDA records within RQ4: required failure accounting, not GPU measurements;
- `deepdfa_paper/` and `artur_future_work/`: separately scoped work, not discarded work.

Add material here only when it is actually retired. Excluding a measurement
from a paper claim does not necessarily retire its diagnostic or audit role.

## Superseded RQ4 Pareto summary

`results/rq4/rq4_pareto.csv` is quarantined here because the old calculation
treated a measured zero RSS delta as missing. Raw compilation/runtime records
remain active. The corrected CPU-only derivative is
`../results/paper_cpu/pareto.csv`; 16 CPU membership flags change. The historical
manifest retains the original record counts as an audit of that run.
