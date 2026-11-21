# Neuro-symbolic runtime monitoring

A research workspace on neural runtime monitors for LTLf. The work covers:
- RuleRunner's defect and its repairs (bounded-event, progression);
- root-factored progression networks;
- probabilistic and soft inputs, compared with NeSyA, DeepDFA, T-ILR, ∂LTLf
  and Winkler et al.

Start with the [ROADMAP](ROADMAP.md), then the [documentation index](docs/README.md).

| Path | Content |
|---|---|
| `src/` | Monitors: symbolic DFA, DeepDFA, RuleRunner (original, bounded, progression), the NeSyA adapter, and benchmark harnesses |
| `tests/` | Unit and regression tests |
| `experiments/` | Active drivers: RQ1 semantic gate, Declare pilot, fuzzy-versus-exact check |
| `results/` | Frozen raw evidence ([index](results/README.md)) |
| `docs/` | Roadmap companions and theory notes |
| `scripts/` | Documentation link check, NeSyA setup |
| `third_party/` | Official NeSyA submodule ([setup](third_party/README.md)) |
| `overleaf/` | Paper draft |

Use Python 3.11 in the `nesy-monitoring` conda environment
(`environment.yml`). MONA is needed for ltlf2dfa, and Lydia for the Declare
pilot. Material removed in the 2026-11-21 cleanup is at commit `831de90`.
