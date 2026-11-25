# paper7 LSTM summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 352773 | 41.60 ± 1.20 | 8.83 ± 6.29 | 9.78 ± 5.46 | 87.59 ± 5.92 | 56.73 ± 2.15 | 42.94 |
| R_last | 5 | 352773 | 40.95 ± 1.07 | 14.54 ± 4.29 | 19.49 ± 8.07 | 78.20 ± 2.54 | 44.16 ± 1.13 | 41.50 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 87.23 ± 1.64 | 89.03 ± 0.00 | 94.89 ± 0.66 | 87.23 ± 1.64 | 36.25 ± 1.98 | 45.31 ± 2.47 | 59.78 ± 3.13 | 88.50 ± 1.35 | 0.47 ± 0.04 | 11.08 ± 3.48 | 6.77 ± 1.68 | 89.71 ± 3.79 | 69.48 ± 11.10 |
| R_last | 85.80 ± 2.04 | 89.03 ± 0.00 | 94.32 ± 0.81 | 85.80 ± 2.04 | 34.35 ± 1.92 | 42.93 ± 2.40 | 57.12 ± 3.23 | 87.31 ± 1.55 | 0.44 ± 0.04 | 10.78 ± 2.50 | 5.95 ± 0.95 | 89.16 ± 1.93 | 59.91 ± 10.81 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 89.33 | 89.03 | 95.73 | 89.33 | 37.72 | 47.15 | 62.09 | 10.02 | 6.30 | 90.16 | 78.44 | 0.0441 → 0.0230 (T=1.54) | n/a |
| R_last | 88.53 | 89.03 | 95.41 | 88.53 | 36.34 | 45.43 | 60.57 | 8.98 | 5.53 | 92.30 | 71.74 | 0.0345 → 0.0770 (T=1.87) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.599 | 91.21 | 67.39 | 58.64 | 62.71 | 94.14 | 78.87 | 91.21 | 90.47 | 61.36 |
| R_last | collapsed P(arr)=1-P(N) | 0.415 | 88.25 | 71.26 | 47.62 | 57.09 | 90.34 | 75.14 | 88.25 | 89.57 | 59.34 |

## Essa & Xie replication vs the paper (DS2, 4-class N,S,V,F)

| row | acc | kappa | macro-F1 | Se S | PPV S | Se V | PPV V | Se F | PPV F |
|---|---|---|---|---|---|---|---|---|---|
| paper (reported, not reproduced) | 95.81 | 0.79 | 71.06 | 65.51 | 66.19 | 93.91 | 94.55 | 19.33 | 41.67 |

## Reference rows (not computed by this code)

| model | task | DS2 acc | macro-F1 | Se S | PPV S | Se V | source |
|---|---|---|---|---|---|---|---|
| paper3 Farag 1D-CNN p1_best (5 seeds) | 3-class N,S,V; DS1-all train | 97.63 | 90.27 | 81.2 | 75.0 | 94.9 | reports/cnn-improve.md sec. 4 |
| paper4 KAN-Former teacher_v2 (3 seeds) | 3-class N,S,V; DS1-all train | 94.94 | 68.30 | 17.1 | 45.2 | 94.2 | reports/kanformer2.md |
| Essa & Xie 2021 (bagging + fusion + cascade) (reported, not reproduced) | 4-class N,S,V,F | 95.81 | 71.06 (avg F1) | 65.51 | 66.19 | 93.91 | IEEE Access 2021, Table 5 (re-check per-class values) |
