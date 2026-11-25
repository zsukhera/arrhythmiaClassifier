# paper7 LSTM summary

Computed by the code from saved predictions. Selection = DS1-val macro-F1 over N,S,V,F (`sel`); DS2 is evaluated once per frozen configuration. `OvR acc` = mean one-vs-rest accuracy 1 - 2e/K (paper-style 'accuracy', for comparison only); `micro-F1` = plain accuracy (asserted). `all-N` = accuracy of predicting N for every beat.

**Protocol all_ds1.** E* = median best epoch count of a patient-grouped K-fold CV over all DS1 records (seed 0, early stopping on the held-out fold); every seed is then refitted on ALL DS1 records for exactly E* epochs (same lr schedule, last weights). The 'DS1-val' columns below are the CV's out-of-fold DS1 predictions (held-out patients, identical for every seed, so their std is 0); temperature, binary threshold and offsets are fitted on them. DS2 is evaluated once.

| config | E* | fold best epochs | fold sel F1 (mean ± std) | OOF DS1 sel F1 |
|---|---|---|---|---|
| DEFAULT | 11 | [4, 9, 11, 59, 15] | 74.22 ± 17.64 | 58.97 |

## DS1-val (patient-wise validation), mean ± std over seeds

| config | seeds | params | macro-F1 sel | Se S | PPV S | Se V | PPV V | ens. macro-F1 sel |
|---|---|---|---|---|---|---|---|---|
| DEFAULT | 5 | 352643 | 58.97 ± 0.00 | 51.38 ± 0.00 | 8.39 ± 0.00 | 87.06 ± 0.00 | 60.00 ± 0.00 | 58.97 |

## DS2 (inter-patient test), mean ± std over seeds

| config | acc (plain) | all-N | OvR acc (paper metric) | micro-F1 | macro-F1 (all K) | N,S,V,F | N,S,V | weighted-F1 | kappa | Se S | PPV S | Se V | PPV V |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 94.06 ± 1.36 | 89.74 ± 0.00 | 96.04 ± 0.91 | 94.06 ± 1.36 | 73.01 ± 2.80 | n/a | 73.01 ± 2.80 | 94.24 ± 0.90 | 0.71 ± 0.05 | 35.25 ± 6.73 | 34.82 ± 9.48 | 93.64 ± 1.38 | 83.04 ± 4.26 |

## DS2, logit-averaged ensemble of the seeds

| config | acc | all-N | OvR acc | micro-F1 | macro-F1 | N,S,V,F | N,S,V | Se S | PPV S | Se V | PPV V | ECE before → after T | offsets macro-F1 sel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | 95.05 | 89.74 | 96.70 | 95.05 | 74.61 | n/a | 74.61 | 33.97 | 38.98 | 94.23 | 85.76 | 0.0155 → 0.0440 (T=1.36) | n/a |

## Binary (Normal vs Arrhythmia), ensemble; threshold fitted on DS1-val

| config | source | thr | DS2 acc | Se arr | PPV arr | F1 arr | Spe | macro-F1 | micro-F1 | acc @0.5 | F1 arr @0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DEFAULT | collapsed P(arr)=1-P(N) | 0.932 | 96.10 | 65.94 | 94.29 | 77.60 | 99.54 | 87.73 | 96.10 | 95.95 | 80.56 |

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
