# Declare pilot: root-factored progression network against the DFA pipelines

This is the pilot for C3/H1 in the [roadmap](../../ROADMAP.md); results are
summarized in [EVIDENCE](../../docs/EVIDENCE.md). Run from the repo root. Lydia
must be on `PATH`, and MONA is needed for ltlf2dfa.

```bash
python experiments/declare_pilot/gen_models.py <new>/models.json     # simulate logs, mine Declare models
python experiments/declare_pilot/run.py <new>/models.json <new>/run  # root | mona | lydia | agg workers
python experiments/declare_pilot/analyze.py <new>/run                # table and cross-checks
```

| Worker | What it does | Caps |
|---|---|---|
| `root` | Root-local network without the aggregate permanence head, checked against per-constraint `ProgressionEngine` | 600 s |
| `mona` | `compile_ltlf` (ltlf2dfa/MONA) | 180 s, 2.5 GB |
| `lydia` | Lydia DFA | 180 s, 2.5 GB |
| `agg` | Breadth-first search over reachable aggregate root sets | 300k sets / 150 s |

After two consecutive failures in a family, larger models are skipped.

To reuse the code for H1 (Winkler's PM benchmark), replace `gen_models.py` with
a loader for Declare4Py output and keep the workers.
