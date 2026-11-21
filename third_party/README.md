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
