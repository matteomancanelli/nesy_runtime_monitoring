# WS-B: ∂LTLf product semantics against exact probabilities

Tests H2, H3, H5 and H6 of the [roadmap](../../ROADMAP.md). The report is
[WS-B-fuzzy-vs-exact](../../docs/reports/WS-B-fuzzy-vs-exact.md) and the theory
note is [fuzzy_exactness](../../docs/theory/fuzzy_exactness.md) (T3). Run
everything from the repo root in the `nesy-monitoring` environment; MONA must be
installed.

```bash
python -m experiments.fuzzy_exact.upstream_check --output <new>    # ours vs released ∂LTLf evaluator
python -m experiments.fuzzy_exact.run --output <new>               # H2, H3, mined conjunctions
python -m experiments.fuzzy_exact.admission --output <new>         # H5, H6
python -m experiments.fuzzy_exact.analyze <new>                    # summary.md (derived)
python -m pytest -q tests/test_fuzzy_exact.py
```

| File | Role |
|---|---|
| `semantics.py` | ∂LTLf product recursion, reimplemented from the paper; read-once test on the unrolling; exact forward beliefs for the Bernoulli law (reusing `SparseProbabilityDFA`) and the categorical law (product of per-root MONA DFAs over joint letters) |
| `formulas.py` | Formula sets: Q1 corpus, Q3 formulas, ∂LTLf's 8 templates, ∂LTLf's benchmark formulas (read from the pinned upstream), the pilot's mined models |
| `upstream_check.py`, `upstream_worker.py` | Cross-check against `third_party/DiffLTLf` (`vectorized_eval_product.py`), run in a separate process |
| `run.py` | H2 (Bernoulli law, random traces) and H3 (both laws; synthetic traces and pilot traces with noise; all prefixes) |
| `admission.py` | H5 (our compiler on their formulas; monitor vs categorical truth) and H6 (overlap of root supports) |

Input laws:
- **Bernoulli:** independent atom/time cells. This is our certified fragment's law.
- **Categorical:** one class per stream and step, independent across streams and
  steps. This is how ∂LTLf's generator samples, and how a single-event log behaves.
  Fuzzy inputs are the class marginals, which is what ∂LTLf feeds from a softmax.

Input regimes:
- `uniform` (Bernoulli) and `dirichlet` (categorical): uninformative inputs.
- `noisy_ε`: a crisp trace (random, or a pilot test trace) where the true value or
  class gets mass 1−e, with e ~ U(0, 2ε).
