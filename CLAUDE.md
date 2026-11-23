# Project guidance

Updated 2026-11-21. **Read [ROADMAP.md](ROADMAP.md) first.** It is the steering
document: contributions C1–C6, hypotheses H1–H10, work items, open decisions
D1–D6, and paper outlines (ICML, IJCAI, workshop, journal). Numbers are in
[docs/EVIDENCE.md](docs/EVIDENCE.md) and positioning in
[docs/RELATED_WORK.md](docs/RELATED_WORK.md).

Repository prose is a working hypothesis. Verify claims against proofs, code,
tests and frozen results. The author's current instructions supersede the
roadmap. Venue, title and author order are author decisions.

## Working in a parallel session

- Take one workstream (WS-A … WS-F in ROADMAP §4) and stay inside it.
- Write new experiments under `experiments/<name>/` and outputs under a new
  `results/<name>/`. Never overwrite frozen results.
- Do not edit ROADMAP.md or docs/EVIDENCE.md from a parallel session.
  Write findings to `docs/reports/<WS>-<topic>.md`, with the verdict on each
  hypothesis, the numbers, paths and caveats. The author merges them.
- Put proofs in `docs/theory/`.
- Archived material is at commit `831de90`. Restore it with
  `git checkout 831de90 -- <path>`.
- `other/` (the companion DeepDFA paper, the historical fork, old LaTeX),
  `to_delete/` and `papers/` are not part of the active project. Do not mix
  their code or results with the parent.
- Reuse what exists before building anything: put papers you find in `papers/`
  and released code in `third_party/` (pinned to a commit), and use them
  rather than reimplementing.

## Claim discipline

- **The original defect.** The shared-register defect is an instance-alignment
  obstruction, not an impossibility theorem.
- **Progression counts.** Raw residual counts are not minimal language classes.
- **Kinds of verdict.**
  - "Stop now" acceptance is not future success.
  - Root-level permanent violation is sound but incomplete.
  - Conservative permanent bounds are not canonical earliest masses.
- **Gradients and probability.**
  - Sign-activated CILP is exact on crisp inputs and has no useful gradients.
  - The arithmetic extension requires independent Bernoulli atom/time inputs
    and certified supports.
  - Fuzzy (t-norm) values are not probabilities.
- **Factorization.** It is not exclusive to neural networks (local automata,
  progression). Disjoint cubes do not guarantee polynomial guard storage.
- **Comparisons.**
  - Compare with released implementations and attribute gaps to the
    implementation, not the paradigm.
  - Report Lydia alongside ltlf2dfa.
  - Do not build improved competitors; controls belong in ablations.
- **Hardware.** No GPU claim follows from runs on a CPU host. Bounded forward
  state does not bound full-trace autograd storage.

## Environment and checks

Use Python 3.11 in the `nesy-monitoring` environment (`environment.yml`). MONA
is needed for ltlf2dfa and Lydia for the Declare pilot. Start commands from the
repo root.

```bash
python scripts/check_documentation_links.py
python experiments/rq1_semantic_characterization.py --check
python -m pytest -q
```
