# Q3 synthetic CPU pilot artifacts

These are initial capability demonstrations, separate from existing crisp paper
evidence. Interpretation and limitations:
[Q3_PROBABILISTIC_RESULTS.md](../../docs/Q3_PROBABILISTIC_RESULTS.md).

- `audit.json`: six formula-level probability/gradient comparisons.
- `confidence.json`: proper scores, calibration, abstention and online alarms.
- `scaling.json`: fifteen within-process diagnostic rows for five delays and
  three exact representations; state tensor bytes and saved autograd storage.
- `learning.json`: nine matched learning rows, three seeds and three backends.
- `manifest.json`: protocol limitations, device identity and raw-output hashes.
- `source_manifest.json`, `source.zip`: executable source and environment provenance.

Regenerate with `python experiments/q3_probabilistic_pilot.py`. Use `--output`
to retain a separate run. These timings are not independent-process measurements
and saved autograd storage is not peak or total training memory. No result is a
measurement of the original DeepDFA authors' code, NeSyA, a general PC library,
or GPU performance.
