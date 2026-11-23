# WS-A derived summary

Models: results/winkler_pm/models_i0.75__s0.2__G.json; runs: results/winkler_pm/run_i0.75__s0.2__G, results/winkler_pm/spotmt_i0.75__s0.2__G

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 7.5 / 18 | 7 / 24 |
| constraints | 541 / 1978 | not stated |
| formula characters | 14432 / 54171 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 1754 / 6390 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road_traffic_fines__i0.75__s0.2__G | 1 | 5 | 100 | ok 2.9s | 10 | 0 | 3 st, 0.04s | 3 st, 0.01s | 3 st, 0.02s | 2 st, 0.01s | 3 | 0.00 |
| bpic2013_open_problems__i0.75__s0.2__G | 1 | 9 | 224 | ok 18.9s | 26 | 0 | 2 st, 0.03s | 2 st, 0.01s | 1 st, 0.01s | 1 st, 0.01s | 3 | 0.00 |
| bpic2012_loan__i0.75__s0.2__G | 2 | 23 | 564 | ok 12.2s | 44 | 0 | 2 st, 0.04s | 2 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 7 | 0.00 |
| bpic2013_incidents__i0.75__s0.2__G | 2 | 25 | 654 | ok 55.5s | 60 | 0 | 2 st, 0.04s | 2 st, 0.02s | 1 st, 0.01s | 1 st, 0.01s | 18 | 0.00 |
| bpic2013_closed_problems__i0.75__s0.2__G | 2 | 27 | 688 | ok 25.0s | 60 | 0 | 2 st, 0.04s | 2 st, 0.02s | 1 st, 0.01s | 1 st, 0.01s | 13 | 0.00 |
| bpic2011_hospital__i0.75__s0.2__G | 2 | 33 | 823 | ok 102.5s | 78 | 0 | 2 st, 0.04s | 2 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 23 | 0.00 |
| bpic2019_purchase__i0.75__s0.2__G | 4 | 119 | 3061 | ok 34.1s | 196 | 0 | 2 st, 0.10s | 2 st, 0.17s | 1 st, 0.03s | 1 st, 0.01s | 180 | 0.00 |
| bpic2020_request_for_payment__i0.75__s0.2__G | 5 | 170 | 4359 | ok 22.3s | 277 | 0 | 2 st, 0.14s | 2 st, 0.28s | 1 st, 0.02s | 1 st, 0.01s | 1211 | 0.00 |
| bpic2020_domestic_declarations__i0.75__s0.2__G | 5 | 182 | 4722 | ok 24.6s | 292 | 0 | 2 st, 0.16s | 2 st, 0.30s | 1 st, 0.02s | 1 st, 0.01s | 1211 | 0.00 |
| bpic2020_prepaid_travel_costs__i0.75__s0.2__G | 6 | 224 | 5755 | ok 47.1s | 364 | 0 | 2 st, 0.21s | 2 st, 0.44s | 1 st, 0.06s | 1 st, 0.01s | 8048 | 0.00 |
| sepsis__i0.75__s0.2__G | 8 | 454 | 11966 | ok 186.4s | 724 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 1.55s | Spot >32 acc. sets | 1 st, 0.01s | 300003+ | 0.00 |
| bpic2020_travel_permit_data__i0.75__s0.2__G | 9 | 466 | 12122 | ok 138.3s | 726 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 1.61s | Spot >32 acc. sets | 1 st, 0.01s | 300002+ | 0.00 |
| bpic2017_loan__i0.75__s0.2__G | 9 | 523 | 13221 | ok 442.7s | 852 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 1.94s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | 0.00 |
| bpic2020_international_declarations__i0.75__s0.2__G | 9 | 524 | 13609 | ok 142.3s | 824 | 0 | ltlf2dfa MONA 30 s timeout | 2 st, 2.00s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | 0.00 |
| bpic2018_cap__i0.75__s0.2__G | 11 | 768 | 19375 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 4.23s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | nan |
| bpic2015_m1__i0.75__s0.2__G | 11 | 773 | 20520 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 4.77s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | nan |
| bpic2015_m3__i0.75__s0.2__G | 15 | 1330 | 36034 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 12.61s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | nan |
| bpic2015_m2__i0.75__s0.2__G | 15 | 1553 | 42136 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 18.68s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | nan |
| bpic2015_m4__i0.75__s0.2__G | 16 | 1643 | 44546 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 20.33s | Spot >32 acc. sets | 1 st, 0.01s | killed (OOM) | nan |
| bpic2015_m5__i0.75__s0.2__G | 18 | 1978 | 54171 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 2 st, 28.95s | timeout | 1 st, 0.01s | killed (OOM) | nan |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 1400 | 1000 | 2000 | 1000 | 2000 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 0 of 20.
