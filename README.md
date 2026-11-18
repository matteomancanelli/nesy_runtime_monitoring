# Neuro-symbolic runtime monitoring

Research workspace for a RuleRunner-focused LTLf monitoring paper and a
companion automata/neural-execution line. Scientific statements in the code,
notes and draft are working hypotheses to be checked against evidence.

Start with the [documentation index](docs/README.md). The completed scoped
[Q3 capability report](docs/q3/Q3_CAPABILITIES.md) covers: satisfaction
probabilities and confidence, upstream perceptor gradients, and compact
streaming probabilistic monitoring. The paper draft is [latex/main.tex](latex/main.tex).
The [focused sensor-contract extension](docs/q3/Q3_CONTRACT_EXTENSION.md) adds
delay/length variation and learning limitations. The
[official NeSyA comparison](docs/q3/Q3_NESYA_COMPARISON.md) now integrates
that extension and matched baseline results into the draft. Its dependencies
and pinned Git submodule are described in [third_party](third_party/README.md).
The conference rewrite remains a later task.

Use the Python 3.11 `nesy-monitoring` environment described in `environment.yml`.
The exact automaton compiler requires MONA. Existing raw results and source
archives are evidence checkpoints; retain them when starting new runs.

The [companion work area](deepdfa_paper/README.md) and
[historical future-work fork](artur_future_work/README.md) have independent source
trees. Their code and earlier results must not be mixed with parent artifacts.
