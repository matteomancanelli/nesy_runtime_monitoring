# WS-A derived summary

Models: results/winkler_pm/models_i0.9__s0.2.json; runs: results/winkler_pm/run_i0.9__s0.2, results/winkler_pm/spotmt_i0.9__s0.2

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 4.2 / 10 | 7 / 24 |
| constraints | 152 / 616 | not stated |
| formula characters | 3884 / 15247 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 499 / 1910 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road_traffic_fines__i0.9__s0.2 | 1 | 5 | 97 | ok 2.1s | 8 | 0 | 3 st, 0.04s | 3 st, 0.01s | 3 st, 0.01s | 2 st, 0.01s | 3 | 1.00 |
| bpic2011_hospital__i0.9__s0.2 | 1 | 8 | 216 | ok 20.9s | 17 | 0 | 1 st, 0.04s | 1 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 4 | 0.00 |
| bpic2013_open_problems__i0.9__s0.2 | 1 | 9 | 221 | ok 2.7s | 18 | 0 | 1 st, 0.03s | 1 st, 0.01s | 1 st, 0.01s | 1 st, 0.01s | 4 | 0.00 |
| bpic2012_loan__i0.9__s0.2 | 2 | 23 | 561 | ok 8.9s | 34 | 0 | 4 st, 0.08s | 4 st, 0.02s | 4 st, 0.02s | 3 st, 0.01s | 7 | 1.00 |
| bpic2019_purchase__i0.9__s0.2 | 2 | 25 | 604 | ok 7.2s | 36 | 0 | 1 st, 0.05s | 1 st, 0.03s | 1 st, 0.03s | 1 st, 0.01s | 6 | 0.00 |
| bpic2013_incidents__i0.9__s0.2 | 2 | 25 | 651 | ok 5.3s | 42 | 0 | 1 st, 0.04s | 1 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 18 | 0.00 |
| bpic2013_closed_problems__i0.9__s0.2 | 2 | 27 | 685 | ok 4.2s | 44 | 0 | 1 st, 0.04s | 1 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 12 | 0.00 |
| bpic2020_travel_permit_data__i0.9__s0.2 | 3 | 55 | 1384 | ok 10.3s | 71 | 0 | 6 st, 0.10s | 6 st, 0.06s | 6 st, 0.02s | 5 st, 0.01s | 15 | 0.74 |
| bpic2020_prepaid_travel_costs__i0.9__s0.2 | 4 | 101 | 2592 | ok 14.2s | 126 | 0 | 7 st, 0.14s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.65 |
| bpic2020_domestic_declarations__i0.9__s0.2 | 4 | 102 | 2597 | ok 11.1s | 127 | 0 | 7 st, 0.15s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.81 |
| bpic2020_request_for_payment__i0.9__s0.2 | 4 | 102 | 2597 | ok 11.0s | 127 | 0 | 7 st, 0.13s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.66 |
| bpic2015_m1__i0.9__s0.2 | 4 | 112 | 2890 | ok 49.4s | 138 | 0 | 1 st, 0.09s | 1 st, 0.16s | 1 st, 0.02s | 1 st, 0.01s | 48 | 0.00 |
| sepsis__i0.9__s0.2 | 5 | 172 | 4516 | ok 31.5s | 218 | 0 | 1 st, 0.16s | 1 st, 0.35s | 1 st, 0.03s | 1 st, 0.02s | 1789 | 0.00 |
| bpic2015_m4__i0.9__s0.2 | 5 | 182 | 4801 | ok 76.1s | 217 | 0 | 1 st, 0.17s | 1 st, 0.39s | 1 st, 0.04s | 1 st, 0.02s | 231 | 0.00 |
| bpic2015_m3__i0.9__s0.2 | 5 | 191 | 5077 | ok 77.9s | 232 | 0 | 1 st, 0.18s | 1 st, 0.45s | 1 st, 0.03s | 1 st, 0.02s | 231 | 0.00 |
| bpic2015_m5__i0.9__s0.2 | 6 | 233 | 6108 | ok 109.9s | 278 | 0 | 1 st, 0.23s | 1 st, 0.60s | 1 st, 0.04s | 1 st, 0.03s | 1146 | 0.00 |
| bpic2015_m2__i0.9__s0.2 | 6 | 238 | 6288 | ok 111.7s | 285 | 0 | 1 st, 0.23s | 1 st, 0.63s | 1 st, 0.04s | 1 st, 0.03s | 1146 | 0.00 |
| bpic2020_international_declarations__i0.9__s0.2 | 7 | 285 | 7322 | ok 43.9s | 337 | 0 | 1 st, 0.30s | 1 st, 0.88s | 1 st, 0.05s | 1 st, 0.03s | 13882 | 0.00 |
| bpic2017_loan__i0.9__s0.2 | 9 | 523 | 13218 | ok 226.4s | 609 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 2.37s | Spot >32 acc. sets | 1 st, 0.06s | killed (OOM) | 0.00 |
| bpic2018_cap__i0.9__s0.2 | 10 | 616 | 15247 | ok 325.6s | 700 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 3.04s | Spot >32 acc. sets | 1 st, 0.23s | killed (OOM) | 0.00 |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 2000 | 1800 | 2000 | 1800 | 2000 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 14 of 20.
