# Official NeSyA dependency

[nesya](https://github.com/nmanginas/nesya) is the implementation linked by the
[IJCAI 2025 paper](https://www.ijcai.org/proceedings/2025/662). It is included
as a Git submodule at `aa5830e12b81b9a618e52739de6de629afebd10e`.
Its GPL-3.0 license and bundled source are preserved without modification.
The inference engine is its `deepfa/automaton.py`, not our sparse DFA control.

Initialize it from a new parent checkout:

```bash
git submodule update --init third_party/nesya
```

Use the existing `nesy-monitoring` environment as the base. The separate venv
inherits Torch/ltlf2dfa and installs only the three inference dependencies:

```bash
conda activate nesy-monitoring
python -m venv --system-site-packages .venv-nesya
.venv-nesya/bin/python -m pip install -r requirements-nesya.txt
.venv-nesya/bin/python scripts/setup_nesya.py
```

The setup script builds [DSHARP](https://github.com/QuMuLab/dsharp) commit
`dacd791f11071d0e8fd02103c84a45c455aced9f` using its no-GMP Makefile and g++.
It places the executable and build record under ignored `third_party/bin/`;
it does not install system binaries or change the NeSyA source. A compiler,
make and MONA must be available. The experiment archives the compiler binary,
build record and pinned NeSyA source alongside its own source snapshot.

Matched comparison, using an empty output path:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-nesya/bin/python experiments/q3_nesya.py --output /tmp/nesya-new-run
.venv-nesya/bin/python experiments/nesya_semantic_corpus.py --output /tmp/nesya-corpus
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-nesya/bin/python experiments/nesya_dtype_sensitivity.py --output /tmp/nesya-f32
.venv-nesya/bin/python -m pytest -q tests/test_nesya.py
```

The adapter calls upstream compilation and inference unchanged. It aligns
default-allocated tensor dtype, isolates MONA scratch files, and supplies
explicit empty/ragged/atom-free API shims. Dtype context is process-global;
benchmarks use serial workers. Timed fixed-length, nonempty cases call the
native batch path. Scope, measurement boundaries and current results are in
[the evidence summary](../docs/EVIDENCE.md) (full report: `docs/q3/Q3_NESYA_COMPARISON.md` at commit `831de90`).

Our experiments pair the reasoning engines on the paper's synthetic sensor
tasks. They do not rerun NeSyA's complete driving/CAVIAR/DeepStochlog benchmark
suite, and do not report the submodule's archived results as new measurements.

# ∂LTLf (DiffLTLf) — cross-check only

[DiffLTLf](https://github.com/andreoniriccardo/DiffLTLf) is the implementation
linked by "Time to Reason" (arXiv 2608.16443; PDF in `papers/dLTLf_TimeToReason.pdf`).
It is a Git submodule pinned at `a71820dc15c7c4343e8c868619d5d7546ed86e68`, GPL-3.0,
unmodified. WS-B reimplements its product recursion from the paper and uses
`src/logic/vectorized_eval_product.py` only as a cross-check
([upstream_check.py](../experiments/fuzzy_exact/upstream_check.py)). Its package is
also named `src`, so it runs in a separate process. The released evaluator has no
Release operator and returns nothing for constant formulas.

# Spot 2.16.3 (`ltlf2dfa`, MTDFA backend) — WS-A

Winkler et al. (arXiv 2609.32912) build their Spot DFAs with MTDFAs (Duret-Lutz
et al. 2025), i.e. Spot's `ltlf2dfa` tool, which Spot 2.12 (the system install in
`/usr/local/bin`) lacks. WS-A therefore uses the released Spot 2.16.3, unmodified,
built from the release tarball (pinned by its SHA-256) into the git-ignored
`data/`:

```bash
mkdir -p data/spot_src && cd data/spot_src
curl -O https://www.lrde.epita.fr/dload/spot/spot-2.16.3.tar.gz
sha256sum spot-2.16.3.tar.gz   # c17eb7f3d7634c8b4e1587ab37303a118805bbf5740bdd28e90589db3c7d2034
tar xzf spot-2.16.3.tar.gz && cd spot-2.16.3
./configure --prefix="$PWD/../../spot-2.16.3" --disable-python && make -j2 && make install
```

[spot_mtdfa_worker.py](../experiments/winkler_pm/spot_mtdfa_worker.py) calls
`data/spot-2.16.3/bin/ltlf2dfa` with its defaults (or `$SPOT_LTLF2DFA`). Spot is
GPL-3.0. The Spot 2.12 column (`ltlfilt | ltl2tgba | autfilt --to-finite`) is
kept as a second Spot route.

# LTLZinc and DeepDFA — WS-E candidates (not yet used by any experiment)

Both are Git submodules, unmodified:

| Path | Upstream | Commit | License | Role |
|---|---|---|---|---|
| `third_party/LTLZinc` | [continual-nesy/LTLZinc](https://github.com/continual-nesy/LTLZinc) | `76044413b3da2ed73c7bcd11afcfa755ff466bac` | CC BY-NC-SA 4.0 (README badge) | Generator and tasks for an H8 image-sequence benchmark (arXiv 2507.17482). Images are fetched separately by its `download_images.py`. |
| `third_party/DeepDFA` | [whitemech/DeepDFA](https://github.com/whitemech/DeepDFA) | `e74c5f5b7371952060d7b2abfae29b42fba784ce` | none stated in the repository | Official trainable ECAI 2024 baseline for H7/H9. Its forward step indexes transitions by discrete symbols. |

```bash
git submodule update --init third_party/LTLZinc third_party/DeepDFA
```

Audit: [WS-E report](../docs/reports/WS-E-benchmarks.md).

# ATLAS and LTL-Sketcher — RP1 repair baselines

| Path | Upstream | Commit | License | Role |
|---|---|---|---|---|
| `third_party/ATLAS` | [cmu-soda/ATLAS](https://github.com/cmu-soda/ATLAS) | `e0cd7f88b309126421103d858617a0042138e39c` | MIT | Constrained LTL learning and repair (ICSE 2025; AlloyMax + Open-WBO). Built from source with `mvn -q -DskipTests package` (Java 17); the classpath is written to `target/classpath.txt` by `experiments/rp1_repair/tools.py`. Its bundled `lib/open-wbo` (Open-WBO 2.1, static binary) is also the solver of the RP1 direct MaxSAT encoding. |
| `third_party/LTLSketcher` | [rajarshi008/LTLSketcher](https://github.com/rajarshi008/LTLSketcher) | `17723afb1ae4d32c98a43376187e83350411fbbb` | MIT | LTL sketching (z3). Run in `data/venv-rp1` (z3-solver 4.13.4.0, lark, pytictoc, graphviz, hiredis). Atoms must be single lower-case letters; the alphabet line of a `.trace` file must not end with a newline. |

Both tools work on lasso (infinite) traces; RP1 encodes a finite trace w as
w.{end}^omega (see `experiments/rp1_repair/core.py`).
