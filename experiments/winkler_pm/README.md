# WS-A: rebuild of Winkler et al.'s PM benchmark (H1)

Tests H1 of the [roadmap](../../ROADMAP.md): does the root-factored network build
on real mined Declare models where Lydia and Spot fail? The report is
[WS-A-winkler-pm](../../docs/reports/WS-A-winkler-pm.md). The paper is
`papers/Winkler_ProgMon_2609.32912.pdf`. Its authors released no formulas or traces
("supplementary material", no link), so the set is rebuilt from their description:
- all IEEE Task Force event logs;
- Declare4Py mining;
- each conjunction monitored on 100 random traces, with a 180 s cap.

```bash
python3 -I experiments/winkler_pm/fetch_logs.py data/winkler_pm/raw          # 4TU API, MD5-checked
python -m venv .venv-declare4py                                              # nesy-monitoring python, isolated
.venv-declare4py/bin/python -m pip install -r requirements-declare4py.txt
python3 -I experiments/winkler_pm/slim_xes.py <raw.xes.gz> <slim.xes.gz>      # BPIC 2017-2019 only: fit in memory
python3 experiments/winkler_pm/mine_all.py data/winkler_pm/raw <new>/mined    # Declare4Py, one process per log
.venv-declare4py/bin/python -I experiments/winkler_pm/mine.py <slim.xes.gz> <new>/mined/<log> --itemsets 0.75 0.2 0.8
python3 -I experiments/winkler_pm/activity_stats.py data/winkler_pm/slim <new>/activity_frequencies.json
python experiments/winkler_pm/build_models.py <new>/mined <new>/models_i0.75__s0.2.json i0.75__s0.2
python experiments/winkler_pm/wrap_g.py <new>/models_i0.75__s0.2.json <new>/models_i0.75__s0.2__G.json
python experiments/winkler_pm/run.py <new>/models_i0.75__s0.2.json <new>/run_i0.75__s0.2   # root | mona | lydia | spot | agg
python experiments/winkler_pm/run.py <new>/models_i0.75__s0.2.json <new>/spotmt_i0.75__s0.2 spotmt   # Spot 2.16.3 ltlf2dfa (MTDFA)
python experiments/winkler_pm/analyze.py <new>/models_i0.75__s0.2.json <new>/run_i0.75__s0.2 <new>/spotmt_i0.75__s0.2
python experiments/winkler_pm/diagnose.py <models.json> <new>/diag <kind> <timeout_s> <cap_bytes|0> <id>...
```

Settings are named `i<itemsets support>__s<min support>`. `i0.75` is the primary
setting: it is calibrated so that the proposition counts (mean 7.5, max 18) match
Winkler et al.'s (mean 7, max 24). `i0.9` is Declare4Py's documented default
(mean 4.2, max 10). `__G` models are the paper's stated form G(psi_1 & ... & psi_n)
(see `wrap_g.py`). `diagnose.py` reruns single cells with other caps and records
peak memory; the headline runs keep the pilot caps.

| Step | Choice | Why |
|---|---|---|
| Logs | Every real-life XES log on tf-pm.org/resources/logs: BPIC 2011, 2012, 2013 (3), 2015 (5), 2017, 2018, 2019, 2020 (5), Road Traffic Fines, Sepsis (20 logs) | "All event logs" of the Task Force. The Process Discovery Contest collections are synthetic and number in the hundreds. BPIC 2014 and 2016 are published only as CSV, and Declare4Py mines XES |
| Miner | Declare4Py 2.2.0 `DeclareMiner(consider_vacuity=False, min_support=0.2, itemsets_support=0.75, max_declare_cardinality=3)` | Declare4Py's documented discovery example, except `itemsets_support`, lowered from 0.9 to 0.75 to match Winkler et al.'s proposition counts; they give no parameters. 0.9 is kept as a second setting and `min_support=0.8` as a sensitivity setting |
| LTLf | Declare4Py's own `LTLTemplate` formulas for the 12 binary templates it translates; standard formulas for the rest; three Declare4Py formulas replaced (see `build_models.py`) | Winkler et al.: "a standard translation (Donadello et al. 2022)". The three replaced formulas disagree with Declare4Py's checker; every translation is checked against it on all sampled traces (`*.translation_check.json`) |
| Traces | 100 random traces per log, seed 20261121 | As in the paper |
| Formula form | Plain conjunction (Declare semantics); `__G` variant G(conjunction) | Winkler et al.'s appendix: "all of the form G(/\\ psi_i)" |
| Workers | `experiments/declare_pilot/measure.py` unchanged (root 600 s; MONA and Lydia 180 s and 2.5 GB; agg) plus two Spot routes at 180 s and 2.5 GB: `spot_worker.py` (Spot 2.12, LTL→TGBA→finite) and `spot_mtdfa_worker.py` (Spot 2.16.3 `ltlf2dfa`, MTDFA; build in [third_party/README.md](../../third_party/README.md)) | Same workers and caps as the pilot. MTDFA is the backend Winkler et al. used |
| Event logs in memory | BPIC 2017, 2018 and 2019 mined from slim XES (`slim_xes.py`) | Full logs exhaust memory in pm4py. Checked on Sepsis: same constraints and verdicts |

`data/` is git-ignored; `results/winkler_pm/download_manifest.json` records DOIs,
4TU article ids and MD5s.
