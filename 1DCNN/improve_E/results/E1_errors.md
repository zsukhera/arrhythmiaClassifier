# E1: DS2 error analysis of FZ (5-seed ensemble; per-seed means in brackets)

Analysis only; it was not used to choose anything.

Ensemble: N->S 389, S->N 285, V->S 14, S->V 37, N->V 132, V->N 122. Seed mean N->S 506, S->N 306.

## Per record (ensemble)

| record | n N | n S | N->S | (seed mean) | S->N | (seed mean) | S correct | PPV_S rec | local RR CV (median) | main S symbols |
|---|---|---|---|---|---|---|---|---|---|---|
| 222 | 2274 | 209 | 188 | 216 | 99 | 106 | 108 | 36 | 0.234 | A:208, J:1 |
| 231 | 1568 | 1 | 128 | 170 | 1 | 1 | 0 | 0 | 0.041 | A:1 |
| 234 | 2700 | 50 | 0 | 0 | 49 | 46 | 1 | 100 | 0.020 | J:50 |
| 202 | 2061 | 55 | 20 | 30 | 19 | 18 | 26 | 57 | 0.144 | A:36, a:19 |
| 200 | 1743 | 30 | 1 | 3 | 29 | 27 | 0 | 0 | 0.200 | A:30 |
| 232 | 398 | 1382 | 1 | 2 | 25 | 44 | 1345 | 100 | 0.544 | A:1382 |
| 113 | 1789 | 6 | 25 | 30 | 0 | 0 | 6 | 19 | 0.073 | a:6 |
| 213 | 2641 | 28 | 0 | 0 | 25 | 25 | 1 | 100 | 0.030 | A:25, a:3 |
| 219 | 2082 | 7 | 9 | 25 | 7 | 7 | 0 | 0 | 0.175 | A:7 |
| 210 | 2423 | 22 | 0 | 0 | 15 | 14 | 1 | 33 | 0.157 | a:22 |
| 221 | 2031 | 0 | 13 | 18 | 0 | 0 | 0 | 0 | 0.246 |  |
| 100 | 2239 | 33 | 0 | 0 | 8 | 10 | 25 | 100 | 0.033 | A:33 |
| 228 | 1688 | 3 | 0 | 0 | 3 | 3 | 0 | 0 | 0.188 | A:3 |
| 103 | 2082 | 2 | 1 | 2 | 1 | 1 | 1 | 50 | 0.034 | A:2 |
| 123 | 1515 | 0 | 2 | 5 | 0 | 0 | 0 | 0 | 0.075 |  |
| 233 | 2230 | 7 | 0 | 0 | 2 | 3 | 1 | 50 | 0.216 | A:7 |
| 117 | 1534 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0.019 | A:1 |
| 121 | 1861 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | 0.018 | A:1 |
| 212 | 2748 | 0 | 1 | 5 | 0 | 0 | 0 | 0 | 0.043 |  |
| 105 | 2526 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.031 |  |
| 111 | 2123 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0.032 |  |
| 214 | 2003 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.214 |  |

Top-3 records hold 341/389 (88%) of N->S: 222 (188), 231 (128), 113 (25).
Top-3 records hold 177/285 of S->N: 222 (99), 234 (49), 200 (29).

## RR prematurity (pre_RR / 80-beat local mean; pre_RR / mean of 8 previous RR)

| group | pre_loc | pre_short |
|---|---|---|
| N correct | n=43738, median 1.004, IQR 0.968-1.049 | n=43738, median 1.003, IQR 0.969-1.044 |
| N->S (FP) | n=389, median 0.717, IQR 0.620-0.783 | n=389, median 0.855, IQR 0.727-0.953 |
| S correct (TP) | n=1515, median 0.714, IQR 0.679-0.748 | n=1515, median 0.704, IQR 0.611-0.802 |
| S->N (FN) | n=285, median 0.748, IQR 0.644-0.833 | n=285, median 0.756, IQR 0.603-0.871 |

N->S beats with pre_loc > 0.95 (not premature vs local mean): 10 / 389; > 0.90: 30.
S->N beats with pre_loc > 0.90 (S beats that are not premature): 32 / 285.

## Morphology (Pearson r of the derivative window with the record's mean correctly-classified N beat)

| group | r |
|---|---|
| N correct | n=43738, median 0.948, IQR 0.903-0.974 |
| N->S (FP) | n=389, median 0.908, IQR 0.836-0.955 |
| S correct (TP) | n=1515, median 0.929, IQR 0.875-0.965 |
| S->N (FN) | n=285, median 0.907, IQR 0.831-0.957 |
