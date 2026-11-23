# WS-A derived summary

Models: results/winkler_pm/models_i0.9__s0.8.json; runs: results/winkler_pm/run_i0.9__s0.8, results/winkler_pm/spotmt_i0.9__s0.8

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 4.2 / 10 | 7 / 24 |
| constraints | 127 / 534 | not stated |
| formula characters | 3056 / 12015 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 405 / 1559 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bpic2011_hospital__i0.9__s0.8 | 1 | 1 | 5 | ok 1.9s | 1 | 0 | 2 st, 0.03s | 2 st, 0.00s | 2 st, 0.01s | 1 st, 0.00s | 2 | 1.00 |
| bpic2013_open_problems__i0.9__s0.8 | 1 | 2 | 10 | ok 1.5s | 3 | 0 | 3 st, 0.03s | 3 st, 0.00s | 3 st, 0.01s | 1 st, 0.00s | 2 | 0.90 |
| road_traffic_fines__i0.9__s0.8 | 1 | 5 | 97 | ok 2.0s | 8 | 0 | 3 st, 0.04s | 3 st, 0.01s | 3 st, 0.01s | 2 st, 0.01s | 3 | 1.00 |
| bpic2013_incidents__i0.9__s0.8 | 2 | 16 | 304 | ok 2.8s | 25 | 0 | 7 st, 0.07s | 7 st, 0.01s | 7 st, 0.08s | 5 st, 0.02s | 15 | 0.79 |
| bpic2013_closed_problems__i0.9__s0.8 | 2 | 19 | 442 | ok 3.0s | 27 | 0 | 5 st, 0.07s | 5 st, 0.01s | 5 st, 0.03s | 4 st, 0.01s | 6 | 0.95 |
| bpic2019_purchase__i0.9__s0.8 | 2 | 20 | 508 | ok 6.7s | 28 | 0 | 4 st, 0.09s | 4 st, 0.03s | 4 st, 0.04s | 3 st, 0.01s | 7 | 0.83 |
| bpic2012_loan__i0.9__s0.8 | 2 | 23 | 561 | ok 8.9s | 34 | 0 | 4 st, 0.07s | 4 st, 0.02s | 4 st, 0.02s | 3 st, 0.01s | 7 | 1.00 |
| bpic2020_travel_permit_data__i0.9__s0.8 | 3 | 55 | 1384 | ok 10.2s | 71 | 0 | 6 st, 0.09s | 6 st, 0.06s | 6 st, 0.01s | 5 st, 0.01s | 15 | 0.74 |
| bpic2015_m1__i0.9__s0.8 | 4 | 86 | 2093 | ok 36.3s | 102 | 0 | 10 st, 0.14s | 10 st, 0.12s | 10 st, 0.02s | 9 st, 0.01s | 43 | 0.60 |
| bpic2020_prepaid_travel_costs__i0.9__s0.8 | 4 | 101 | 2592 | ok 14.3s | 126 | 0 | 7 st, 0.13s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.65 |
| bpic2020_domestic_declarations__i0.9__s0.8 | 4 | 102 | 2597 | ok 11.0s | 127 | 0 | 7 st, 0.14s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.81 |
| bpic2020_request_for_payment__i0.9__s0.8 | 4 | 102 | 2597 | ok 11.0s | 127 | 0 | 7 st, 0.14s | 7 st, 0.14s | 7 st, 0.02s | 6 st, 0.01s | 54 | 0.66 |
| sepsis__i0.9__s0.8 | 5 | 132 | 3033 | ok 21.8s | 151 | 0 | 9 st, 0.18s | 9 st, 0.20s | 9 st, 0.02s | 8 st, 0.02s | 198 | 0.65 |
| bpic2015_m3__i0.9__s0.8 | 5 | 125 | 3040 | ok 47.1s | 144 | 0 | 21 st, 0.37s | 21 st, 0.19s | 21 st, 0.02s | 20 st, 0.02s | 171 | 0.18 |
| bpic2015_m4__i0.9__s0.8 | 5 | 136 | 3279 | ok 51.5s | 155 | 0 | 16 st, 0.30s | 16 st, 0.20s | 16 st, 0.02s | 15 st, 0.02s | 170 | 0.32 |
| bpic2015_m2__i0.9__s0.8 | 6 | 168 | 4087 | ok 72.4s | 191 | 0 | 26 st, 1.47s | 26 st, 0.31s | 26 st, 0.03s | 25 st, 0.02s | 697 | 0.19 |
| bpic2015_m5__i0.9__s0.8 | 6 | 170 | 4128 | ok 72.7s | 193 | 0 | 23 st, 1.15s | 23 st, 0.31s | 23 st, 0.04s | 22 st, 0.02s | 697 | 0.30 |
| bpic2020_international_declarations__i0.9__s0.8 | 7 | 271 | 6802 | ok 41.5s | 314 | 0 | 13 st, 2.56s | 13 st, 0.75s | 13 st, 0.05s | 12 st, 0.03s | 9324 | 0.56 |
| bpic2017_loan__i0.9__s0.8 | 9 | 478 | 11536 | ok 165.8s | 541 | 0 | ltlf2dfa MONA 30 s timeout | 24 st, 1.95s | Spot >32 acc. sets | 23 st, 0.06s | killed (OOM) | 0.58 |
| bpic2018_cap__i0.9__s0.8 | 10 | 534 | 12015 | ok 236.7s | 568 | 0 | ltlf2dfa MONA 30 s timeout | 502 st, 1.96s | Spot >32 acc. sets | 501 st, 0.15s | killed (OOM) | 0.32 |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 2000 | 1800 | 2000 | 1800 | 2000 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 0 of 20.
