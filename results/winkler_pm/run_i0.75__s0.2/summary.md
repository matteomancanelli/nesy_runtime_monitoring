# WS-A derived summary

Models: results/winkler_pm/models_i0.75__s0.2.json; runs: results/winkler_pm/run_i0.75__s0.2, results/winkler_pm/spotmt_i0.75__s0.2

## Dataset vs Winkler et al.

| Quantity | Ours (mean / max) | Winkler (mean / max) |
|---|---|---|
| models / pairs | 20 / 2000 | not stated / 3637 |
| propositions | 7.5 / 18 | 7 / 24 |
| constraints | 541 / 1978 | not stated |
| formula characters | 14430 / 54168 | size 2000 / 12000 (unit not stated) |
| formula DAG nodes | 1753 / 6389 | |
| trace length | 27.7 / 1432 | 18 / 1350 |

## Per model

| model | props | constraints | chars | root | roots | mismatches | MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | aggregate sets | accepted test traces |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| road_traffic_fines__i0.75__s0.2 | 1 | 5 | 97 | ok 1.9s | 8 | 0 | 3 st, 0.04s | 3 st, 0.01s | 3 st, 0.01s | 2 st, 0.01s | 3 | 1.00 |
| bpic2013_open_problems__i0.75__s0.2 | 1 | 9 | 221 | ok 3.2s | 18 | 0 | 1 st, 0.04s | 1 st, 0.01s | 1 st, 0.02s | 1 st, 0.01s | 4 | 0.00 |
| bpic2012_loan__i0.75__s0.2 | 2 | 23 | 561 | ok 10.4s | 34 | 0 | 4 st, 0.09s | 4 st, 0.02s | 4 st, 0.03s | 3 st, 0.01s | 7 | 1.00 |
| bpic2013_incidents__i0.75__s0.2 | 2 | 25 | 651 | ok 5.9s | 42 | 0 | 1 st, 0.04s | 1 st, 0.02s | 1 st, 0.02s | 1 st, 0.01s | 18 | 0.00 |
| bpic2013_closed_problems__i0.75__s0.2 | 2 | 27 | 685 | ok 4.9s | 44 | 0 | 1 st, 0.05s | 1 st, 0.03s | 1 st, 0.02s | 1 st, 0.01s | 12 | 0.00 |
| bpic2011_hospital__i0.75__s0.2 | 2 | 33 | 820 | ok 54.6s | 57 | 0 | 1 st, 0.05s | 1 st, 0.05s | 1 st, 0.03s | 1 st, 0.01s | 25 | 0.00 |
| bpic2019_purchase__i0.75__s0.2 | 4 | 119 | 3058 | ok 21.9s | 147 | 0 | 1 st, 0.11s | 1 st, 0.18s | 1 st, 0.03s | 1 st, 0.01s | 54 | 0.00 |
| bpic2020_request_for_payment__i0.75__s0.2 | 5 | 170 | 4356 | ok 15.5s | 204 | 0 | 1 st, 0.14s | 1 st, 0.30s | 1 st, 0.02s | 1 st, 0.02s | 255 | 0.00 |
| bpic2020_domestic_declarations__i0.75__s0.2 | 5 | 182 | 4719 | ok 16.6s | 213 | 0 | 1 st, 0.15s | 1 st, 0.33s | 1 st, 0.02s | 1 st, 0.02s | 231 | 0.00 |
| bpic2020_prepaid_travel_costs__i0.75__s0.2 | 6 | 224 | 5752 | ok 26.4s | 267 | 0 | 1 st, 0.19s | 1 st, 0.47s | 1 st, 0.04s | 1 st, 0.02s | 1312 | 0.00 |
| sepsis__i0.75__s0.2 | 8 | 454 | 11963 | ok 73.6s | 518 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 1.70s | Spot >32 acc. sets | 1 st, 0.04s | 300001+ | 0.00 |
| bpic2020_travel_permit_data__i0.75__s0.2 | 9 | 466 | 12119 | ok 70.3s | 525 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 1.73s | Spot >32 acc. sets | 1 st, 0.04s | 300001+ | 0.00 |
| bpic2017_loan__i0.75__s0.2 | 9 | 523 | 13218 | ok 207.1s | 609 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 2.12s | Spot >32 acc. sets | 1 st, 0.05s | 300001+ | 0.00 |
| bpic2020_international_declarations__i0.75__s0.2 | 9 | 524 | 13606 | ok 75.6s | 597 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 2.18s | Spot >32 acc. sets | 1 st, 0.05s | 300001+ | 0.00 |
| bpic2018_cap__i0.75__s0.2 | 11 | 768 | 19372 | ok 390.4s | 865 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 4.61s | Spot >32 acc. sets | 1 st, 0.16s | 300005+ | 0.00 |
| bpic2015_m1__i0.75__s0.2 | 11 | 773 | 20517 | ok 373.4s | 847 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 5.46s | Spot >32 acc. sets | 1 st, 0.08s | 300003+ | 0.00 |
| bpic2015_m3__i0.75__s0.2 | 15 | 1330 | 36031 | ok 580.0s | 1472 | 0 | ltlf2dfa MONA 30 s timeout | 1 st, 14.44s | Spot >32 acc. sets | 1 st, 0.12s | killed (OOM) | 0.00 |
| bpic2015_m2__i0.75__s0.2 | 15 | 1553 | 42133 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 1 st, 20.85s | Spot >32 acc. sets | 1 st, 0.20s | killed (OOM) | nan |
| bpic2015_m4__i0.75__s0.2 | 16 | 1643 | 44543 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 1 st, 22.22s | Spot >32 acc. sets | 1 st, 0.29s | killed (OOM) | nan |
| bpic2015_m5__i0.75__s0.2 | 18 | 1978 | 54168 | timeout |  |  | ltlf2dfa MONA 30 s timeout | 1 st, 32.15s | Spot >32 acc. sets | 1 st, 21.79s | killed (OOM) | nan |

## Formula/trace pairs solved within caps

| | root network | ltlf2dfa/MONA | Lydia | Spot 2.12 (TGBA) | Spot 2.16.3 (MTDFA) | total |
|---|---|---|---|---|---|---|
| ours | 1700 | 1000 | 2000 | 1000 | 2000 | 2000 |
| Winkler et al. | (ProgMon 3535) | — | 2621 | — | 2621 (MTDFA) | 3637 |

Models where the root network builds but neither Lydia nor Spot (either backend) does: 0 []

Root network vs per-constraint progression: 0 mismatching prefix verdicts.

Lydia DFAs with one state and no accepted test prefix (empty language): 15 of 20.
