# WS-A derived summary

Models: results/winkler_pm/models_i0.75__s0.8.json; runs: results/winkler_pm/run_i0.75__s0.8, results/winkler_pm/spotmt_i0.75__s0.8

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 7.5 / 18 | 7 / 24 |
| constraints | 343 / 1249 | not stated |
| formula characters | 8136 / 30529 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 1045 / 3764 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bpic2013_open_problems__i0.75__s0.8 | 1 | 2 | 10 | ok 1.5s | 3 | 0 | 3 st, 0.03s | 3 st, 0.00s | 3 st, 0.01s | 1 st, 0.01s | 2 | 0.90 |
| bpic2011_hospital__i0.75__s0.8 | 2 | 6 | 87 | ok 3.7s | 5 | 0 | 4 st, 0.03s | 4 st, 0.00s | 4 st, 0.01s | 3 st, 0.01s | 4 | 0.84 |
| road_traffic_fines__i0.75__s0.8 | 1 | 5 | 97 | ok 1.8s | 8 | 0 | 3 st, 0.03s | 3 st, 0.01s | 3 st, 0.01s | 2 st, 0.01s | 3 | 1.00 |
| bpic2013_incidents__i0.75__s0.8 | 2 | 16 | 304 | ok 2.7s | 25 | 0 | 7 st, 0.06s | 7 st, 0.01s | 7 st, 0.07s | 5 st, 0.01s | 15 | 0.79 |
| bpic2013_closed_problems__i0.75__s0.8 | 2 | 19 | 442 | ok 2.7s | 27 | 0 | 5 st, 0.06s | 5 st, 0.01s | 5 st, 0.02s | 4 st, 0.01s | 6 | 0.95 |
| bpic2012_loan__i0.75__s0.8 | 2 | 23 | 561 | ok 7.9s | 34 | 0 | 4 st, 0.08s | 4 st, 0.02s | 4 st, 0.02s | 3 st, 0.01s | 7 | 1.00 |
| bpic2019_purchase__i0.75__s0.8 | 4 | 74 | 1744 | ok 12.4s | 88 | 0 | 7 st, 0.14s | 7 st, 0.08s | 7 st, 0.03s | 6 st, 0.01s | 49 | 0.73 |
| bpic2020_domestic_declarations__i0.75__s0.8 | 5 | 122 | 3018 | ok 11.6s | 147 | 0 | 8 st, 0.19s | 8 st, 0.18s | 8 st, 0.02s | 7 st, 0.02s | 151 | 0.81 |
| bpic2020_request_for_payment__i0.75__s0.8 | 5 | 122 | 3018 | ok 11.5s | 147 | 0 | 8 st, 0.19s | 8 st, 0.18s | 8 st, 0.02s | 7 st, 0.01s | 151 | 0.66 |
| sepsis__i0.75__s0.8 | 8 | 219 | 4802 | ok 29.9s | 236 | 0 | timeout | 115 st, 0.41s | Spot >32 acc. sets | 114 st, 0.03s | 10586 | 0.20 |
| bpic2020_travel_permit_data__i0.75__s0.8 | 9 | 222 | 4917 | ok 30.2s | 241 | 0 | 56 st, 57.63s | 56 st, 0.42s | Spot >32 acc. sets | 55 st, 0.03s | 9681 | 0.28 |
| bpic2020_prepaid_travel_costs__i0.75__s0.8 | 6 | 210 | 5303 | ok 24.4s | 245 | 0 | 9 st, 0.44s | 9 st, 0.42s | 9 st, 0.04s | 8 st, 0.02s | 1152 | 0.54 |
| bpic2015_m1__i0.75__s0.8 | 11 | 292 | 6512 | ok 92.1s | 310 | 0 | 53 st, 34.69s | 53 st, 0.81s | Spot >32 acc. sets | 52 st, 0.04s | 55812 | 0.23 |
| bpic2020_international_declarations__i0.75__s0.8 | 9 | 407 | 9945 | ok 54.2s | 451 | 0 | ltlf2dfa MONA 30 s timeout | 15 st, 1.32s | Spot >32 acc. sets | 14 st, 0.05s | 129782 | 0.48 |
| bpic2017_loan__i0.75__s0.8 | 9 | 478 | 11536 | ok 168.2s | 541 | 0 | ltlf2dfa MONA 30 s timeout | 24 st, 1.86s | Spot >32 acc. sets | 23 st, 0.06s | 300005+ | 0.58 |
| bpic2018_cap__i0.75__s0.8 | 11 | 625 | 14086 | ok 258.8s | 656 | 0 | ltlf2dfa MONA 30 s timeout | 997 st, 2.39s | Spot >32 acc. sets | 996 st, 0.58s | 300001+ | 0.29 |
| bpic2015_m3__i0.75__s0.8 | 15 | 807 | 19105 | ok 273.9s | 835 | 0 | ltlf2dfa MONA 30 s timeout | 155 st, 5.47s | Spot >32 acc. sets | 154 st, 0.79s | killed (OOM) | 0.10 |
| bpic2015_m2__i0.75__s0.8 | 15 | 927 | 21552 | ok 365.8s | 933 | 0 | ltlf2dfa MONA 30 s timeout | 135 st, 6.09s | Spot >32 acc. sets | 134 st, 3.71s | killed (OOM) | 0.09 |
| bpic2015_m4__i0.75__s0.8 | 16 | 1040 | 25155 | ok 399.6s | 1061 | 0 | ltlf2dfa MONA 30 s timeout | 221 st, 10.26s | Spot >32 acc. sets | 220 st, 9.06s | killed (OOM) | 0.07 |
| bpic2015_m5__i0.75__s0.8 | 18 | 1249 | 30529 | ok 567.7s | 1276 | 0 | ltlf2dfa MONA 30 s timeout | memory cap | timeout | 209 st, 16.18s | killed (OOM) | 0.11 |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 2000 | 1200 | 1900 | 1000 | 2000 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 0 of 20.
