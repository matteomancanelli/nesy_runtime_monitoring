# WS-A derived summary

Models: results/winkler_pm/models_i0.75__s0.8__G.json; runs: results/winkler_pm/run_i0.75__s0.8__G, results/winkler_pm/spotmt_i0.75__s0.8__G

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 7.5 / 18 | 7 / 24 |
| constraints | 343 / 1249 | not stated |
| formula characters | 8139 / 30532 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 1046 / 3765 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bpic2013_open_problems__i0.75__s0.8__G | 1 | 2 | 13 | ok 1.5s | 4 | 0 | 2 st, 0.03s | 2 st, 0.00s | 3 st, 0.01s | 1 st, 0.00s | 1 | 0.39 |
| bpic2011_hospital__i0.75__s0.8__G | 2 | 6 | 90 | ok 27.1s | 11 | 0 | 2 st, 0.08s | 2 st, 0.02s | 2 st, 0.03s | 1 st, 0.01s | 3 | 0.00 |
| road_traffic_fines__i0.75__s0.8__G | 1 | 5 | 100 | ok 1.9s | 10 | 0 | 3 st, 0.03s | 3 st, 0.00s | 3 st, 0.01s | 2 st, 0.01s | 3 | 0.00 |
| bpic2013_incidents__i0.75__s0.8__G | 2 | 16 | 307 | ok 4.2s | 35 | 0 | 2 st, 0.04s | 2 st, 0.01s | 1 st, 0.06s | 1 st, 0.00s | 10 | 0.00 |
| bpic2013_closed_problems__i0.75__s0.8__G | 2 | 19 | 445 | ok 3.6s | 37 | 0 | 2 st, 0.04s | 2 st, 0.01s | 1 st, 0.06s | 1 st, 0.00s | 6 | 0.00 |
| bpic2012_loan__i0.75__s0.8__G | 2 | 23 | 564 | ok 13.9s | 44 | 0 | 2 st, 0.06s | 2 st, 0.02s | 1 st, 0.02s | 1 st, 0.00s | 7 | 0.00 |
| bpic2019_purchase__i0.75__s0.8__G | 4 | 74 | 1747 | ok 22.1s | 126 | 0 | 2 st, 0.07s | 2 st, 0.08s | 1 st, 0.03s | 1 st, 0.01s | 113 | 0.00 |
| bpic2020_domestic_declarations__i0.75__s0.8__G | 5 | 122 | 3021 | ok 16.3s | 200 | 0 | 2 st, 0.10s | 2 st, 0.17s | 1 st, 0.03s | 1 st, 0.01s | 378 | 0.00 |
| bpic2020_request_for_payment__i0.75__s0.8__G | 5 | 122 | 3021 | ok 16.4s | 200 | 0 | 2 st, 0.10s | 2 st, 0.16s | 1 st, 0.02s | 1 st, 0.01s | 378 | 0.00 |
| sepsis__i0.75__s0.8__G | 8 | 219 | 4805 | ok 56.3s | 338 | 0 | 2 st, 0.18s | 2 st, 0.37s | Spot >32 acc. sets | 1 st, 0.01s | 29489 | 0.00 |
| bpic2020_travel_permit_data__i0.75__s0.8__G | 9 | 222 | 4920 | ok 55.3s | 340 | 0 | 2 st, 0.27s | 2 st, 0.38s | Spot >32 acc. sets | 1 st, 0.16s | 13432 | 0.00 |
| bpic2020_prepaid_travel_costs__i0.75__s0.8__G | 6 | 210 | 5306 | ok 42.3s | 337 | 0 | 2 st, 0.19s | 2 st, 0.37s | 1 st, 0.05s | 1 st, 0.01s | 5572 | 0.00 |
| bpic2015_m1__i0.75__s0.8__G | 11 | 292 | 6515 | ok 267.3s | 433 | 0 | 2 st, 0.76s | 2 st, 0.89s | Spot >32 acc. sets | 1 st, 9.72s | 256814 | 0.00 |
| bpic2020_international_declarations__i0.75__s0.8__G | 9 | 407 | 9948 | ok 100.0s | 625 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 1.21s | Spot >32 acc. sets | 1 st, 0.46s | 300001+ | 0.00 |
| bpic2017_loan__i0.75__s0.8__G | 9 | 478 | 11539 | ok 349.4s | 761 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 1.64s | Spot >32 acc. sets | 1 st, 2.17s | killed (OOM) | 0.00 |
| bpic2018_cap__i0.75__s0.8__G | 11 | 625 | 14089 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 2.24s | Spot >32 acc. sets | 1 st, 0.85s | killed (OOM) | nan |
| bpic2015_m3__i0.75__s0.8__G | 15 | 807 | 19108 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 5.60s | Spot >32 acc. sets | timeout | killed (OOM) | nan |
| bpic2015_m2__i0.75__s0.8__G | 15 | 927 | 21555 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 6.14s | Spot >32 acc. sets | timeout | killed (OOM) | nan |
| bpic2015_m4__i0.75__s0.8__G | 16 | 1040 | 25158 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 11.31s | Spot >32 acc. sets | timeout | killed (OOM) | nan |
| bpic2015_m5__i0.75__s0.8__G | 18 | 1249 | 30532 | timeout |  |  | ltlf2dfa MONA 30 s timeout | memory cap | timeout | timeout | killed (OOM) | nan |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 1500 | 1300 | 1900 | 1000 | 1600 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 0 of 20.
